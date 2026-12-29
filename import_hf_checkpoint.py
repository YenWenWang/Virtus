#!/usr/bin/env python3
"""
Download an official MyoSuite 3 pretrained PPO checkpoint from Hugging Face
(myohub/myosuite-3-baselines) and convert its RSL-RL PyTorch weights +
observation normalizer into a Stable-Baselines3 PPO + VecNormalize checkpoint
compatible with train.py (--resume) and evaluate.py.

Example:
    python import_hf_checkpoint.py --env myoLegWalk-v0 --out results_slopes
    python train.py --env myoLegHillyTerrainWalk-v0 --algo ppo \
        --resume results_slopes/checkpoints/pretrained \
        --timesteps 200000 --constant-lr --lr 1e-4 --out results_slopes
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import HfApi, hf_hub_download
from myosuite.utils import gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


DEFAULT_REPO = "myohub/myosuite-3-baselines"


def _find_checkpoint_files(repo_id: str, env_id: str) -> Tuple[str, str]:
    """Locate the manifest.json and latest model_*.pt inside checkpoints/<env_id>/."""
    api = HfApi()
    prefix = f"checkpoints/{env_id}/"
    files = [f for f in api.list_repo_files(repo_id) if f.startswith(prefix)]
    if not files:
        raise FileNotFoundError(
            f"No checkpoints found for '{env_id}' in {repo_id}. "
            f"Check available environments at https://huggingface.co/{repo_id}"
        )

    manifest_rel = f"{prefix}manifest.json"
    pt_files = sorted(f for f in files if f.endswith(".pt"))
    if not pt_files:
        raise FileNotFoundError(f"No .pt checkpoint files found under {prefix} in {repo_id}")

    # Prefer the file listed in manifest.json if present, otherwise the last sorted .pt
    ckpt_rel = pt_files[-1]
    if manifest_rel in files:
        manifest_local = hf_hub_download(repo_id=repo_id, filename=manifest_rel)
        manifest = json.loads(Path(manifest_local).read_text())
        listed = [f for f in manifest.get("files", []) if f.endswith(".pt")]
        if listed:
            candidate = f"{prefix}{listed[-1]}"
            if candidate in files:
                ckpt_rel = candidate
    else:
        manifest_rel = ""

    return ckpt_rel, manifest_rel


def _infer_mlp_layers(state_dict: Dict[str, torch.Tensor]) -> Tuple[List[int], List[int]]:
    """Return (linear_indices, hidden_sizes) for an RSL-RL sequential MLP state dict."""
    weight_indices = sorted(
        int(k.split(".")[1])
        for k in state_dict.keys()
        if k.startswith("mlp.") and k.endswith(".weight")
    )
    if len(weight_indices) < 2:
        raise ValueError(f"Unexpected MLP keys in checkpoint: {list(state_dict.keys())}")
    hidden_sizes = [int(state_dict[f"mlp.{idx}.weight"].shape[0]) for idx in weight_indices[:-1]]
    return weight_indices, hidden_sizes


def _copy_rslrl_to_sb3(
    ckpt: Dict[str, object],
    model: PPO,
    vec_env: VecNormalize,
    pi_indices: List[int],
    vf_indices: List[int],
    obs_count_override: float = 0.0,
) -> None:
    """Copy actor, critic, log_std, and obs_normalizer weights into SB3 PPO + VecNormalize."""
    actor_sd: Dict[str, torch.Tensor] = ckpt["actor_state_dict"]
    critic_sd: Dict[str, torch.Tensor] = ckpt["critic_state_dict"]

    # 1. Copy observation normalizer stats into VecNormalize
    mean = actor_sd["obs_normalizer._mean"].detach().cpu().numpy().reshape(-1).astype(np.float64)
    var = actor_sd["obs_normalizer._var"].detach().cpu().numpy().reshape(-1).astype(np.float64)
    raw_count = float(actor_sd["obs_normalizer.count"].item())
    vec_env.obs_rms.mean = mean
    vec_env.obs_rms.var = np.maximum(var, 0.0)
    vec_env.obs_rms.count = float(obs_count_override) if obs_count_override > 0 else raw_count

    policy = model.policy
    with torch.no_grad():
        # 2. Copy actor hidden layers -> policy.mlp_extractor.policy_net
        policy_linears = [m for m in policy.mlp_extractor.policy_net if isinstance(m, nn.Linear)]
        if len(policy_linears) != len(pi_indices) - 1:
            raise ValueError("Mismatch between SB3 policy_net depth and checkpoint actor depth")
        for linear, idx in zip(policy_linears, pi_indices[:-1]):
            linear.weight.copy_(actor_sd[f"mlp.{idx}.weight"])
            linear.bias.copy_(actor_sd[f"mlp.{idx}.bias"])

        # Actor output head -> policy.action_net
        last_pi = pi_indices[-1]
        policy.action_net.weight.copy_(actor_sd[f"mlp.{last_pi}.weight"])
        policy.action_net.bias.copy_(actor_sd[f"mlp.{last_pi}.bias"])

        # Action std -> SB3 log_std
        if "distribution.std_param" in actor_sd:
            std_param = actor_sd["distribution.std_param"].detach().cpu().float().clamp(min=1e-4)
            policy.log_std.copy_(torch.log(std_param))
        elif "std" in actor_sd:
            std_param = actor_sd["std"].detach().cpu().float().clamp(min=1e-4)
            policy.log_std.copy_(torch.log(std_param))

        # 3. Copy critic hidden layers -> policy.mlp_extractor.value_net
        value_linears = [m for m in policy.mlp_extractor.value_net if isinstance(m, nn.Linear)]
        if len(value_linears) != len(vf_indices) - 1:
            raise ValueError("Mismatch between SB3 value_net depth and checkpoint critic depth")
        for linear, idx in zip(value_linears, vf_indices[:-1]):
            linear.weight.copy_(critic_sd[f"mlp.{idx}.weight"])
            linear.bias.copy_(critic_sd[f"mlp.{idx}.bias"])

        # Critic output head -> policy.value_net
        last_vf = vf_indices[-1]
        policy.value_net.weight.copy_(critic_sd[f"mlp.{last_vf}.weight"])
        policy.value_net.bias.copy_(critic_sd[f"mlp.{last_vf}.bias"])


def _verify_rollout(model: PPO, vec_env: VecNormalize, env_id: str, seed: int = 0) -> Dict[str, float]:
    """Run one deterministic episode through the converted SB3 PPO + VecNormalize stack."""
    vec_env.training = False
    vec_env.norm_reward = False
    obs = vec_env.reset()
    total_rew = 0.0
    steps = 0
    for _ in range(1000):
        action, _ = model.predict(obs, deterministic=True)
        obs, rew, dones, infos = vec_env.step(action)
        total_rew += float(rew[0])
        steps += 1
        if dones[0]:
            break
    # Note: DummyVecEnv auto-resets on done, so read final y-distance from a fresh raw env check if needed
    raw = gym.make(env_id)
    o, _ = raw.reset(seed=seed)
    dist = 0.0
    for _ in range(steps):
        o_norm = vec_env.normalize_obs(o)
        act, _ = model.predict(o_norm, deterministic=True)
        o, _, term, trunc, _ = raw.step(act)
        dist = abs(float(raw.unwrapped.data.qpos[1]))
        if term or trunc:
            break
    raw.close()
    return {"steps": steps, "reward": round(total_rew, 2), "distance_m": round(dist, 2)}


def import_checkpoint(args: argparse.Namespace) -> Path:
    print(f"Checking {args.repo} for {args.env}...", flush=True)
    ckpt_rel, manifest_rel = _find_checkpoint_files(args.repo, args.env)
    print(f"Downloading {ckpt_rel}...", flush=True)
    ckpt_local = hf_hub_download(repo_id=args.repo, filename=ckpt_rel)

    manifest = {}
    if manifest_rel:
        manifest_local = hf_hub_download(repo_id=args.repo, filename=manifest_rel)
        manifest = json.loads(Path(manifest_local).read_text())

    ckpt = torch.load(ckpt_local, map_location="cpu", weights_only=False)
    pi_indices, pi_arch = _infer_mlp_layers(ckpt["actor_state_dict"])
    vf_indices, vf_arch = _infer_mlp_layers(ckpt["critic_state_dict"])
    print(
        f"Detected architecture: pi={pi_arch}, vf={vf_arch}, activation=ELU, "
        f"pretrained_steps={int(ckpt['actor_state_dict']['obs_normalizer.count'].item()):,}",
        flush=True,
    )

    def _make():
        return Monitor(gym.make(args.env))

    raw_env = DummyVecEnv([_make])
    vec_env = VecNormalize(raw_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=1e-4,
        n_steps=2048,
        batch_size=128,
        n_epochs=5,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.001,
        policy_kwargs=dict(
            net_arch=dict(pi=pi_arch, vf=vf_arch),
            activation_fn=nn.ELU,
        ),
        device="cpu",
        verbose=0,
    )

    _copy_rslrl_to_sb3(
        ckpt=ckpt,
        model=model,
        vec_env=vec_env,
        pi_indices=pi_indices,
        vf_indices=vf_indices,
        obs_count_override=args.obs_count,
    )
    model.num_timesteps = 0

    out_dir = Path(args.out)
    ckpt_dir = out_dir / "checkpoints" / args.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(ckpt_dir / "model"))
    vec_env.save(str(ckpt_dir / "vec_normalize.pkl"))

    meta = {
        "algo": "ppo",
        "source_repo": args.repo,
        "source_env": args.env,
        "source_file": ckpt_rel,
        "pretrained_steps": int(ckpt["actor_state_dict"]["obs_normalizer.count"].item()),
        "net_arch": {"pi": pi_arch, "vf": vf_arch},
        "activation": "ELU",
        "manifest_success_percent": manifest.get("success_percent"),
        "manifest_myosuite_version": manifest.get("myosuite_version"),
    }
    (ckpt_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    if args.verify:
        stats = _verify_rollout(model, vec_env, args.env)
        print(
            f"[Verify {args.env}] steps={stats['steps']}, reward={stats['reward']}, "
            f"distance={stats['distance_m']}m",
            flush=True,
        )
        if args.verify_env and args.verify_env != args.env:
            raw_t = DummyVecEnv([lambda: Monitor(gym.make(args.verify_env))])
            vn_t = VecNormalize.load(str(ckpt_dir / "vec_normalize.pkl"), raw_t)
            m_t = PPO.load(str(ckpt_dir / "model"), env=vn_t, device="cpu")
            t_stats = _verify_rollout(m_t, vn_t, args.verify_env)
            print(
                f"[Verify {args.verify_env}] steps={t_stats['steps']}, reward={t_stats['reward']}, "
                f"distance={t_stats['distance_m']}m",
                flush=True,
            )
            vn_t.close()

    vec_env.close()
    print(f"\nSaved SB3 checkpoint to: {ckpt_dir}", flush=True)
    print(
        f"Next step (fine-tune on slopes):\n"
        f"  python train.py --env myoLegHillyTerrainWalk-v0 --algo ppo "
        f"--resume {ckpt_dir} --timesteps 200000 --constant-lr --lr 1e-4 --out {out_dir}",
        flush=True,
    )
    return ckpt_dir


def main() -> None:
    p = argparse.ArgumentParser(
        description="Import a pretrained MyoSuite 3 Hugging Face checkpoint into SB3 format."
    )
    p.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face repo ID")
    p.add_argument("--env", default="myoLegWalk-v0", help="Source MyoSuite environment ID")
    p.add_argument("--out", default="results_slopes", help="Output run directory")
    p.add_argument("--name", default="pretrained", help="Checkpoint subfolder name under checkpoints/")
    p.add_argument(
        "--obs-count",
        type=float,
        default=0.0,
        help="Override VecNormalize obs_rms.count (0 = keep original 404M count for stable fine-tuning)",
    )
    p.add_argument("--verify", action="store_true", default=True, help="Run a quick deterministic check")
    p.add_argument("--no-verify", action="store_false", dest="verify", help="Skip verification rollout")
    p.add_argument(
        "--verify-env",
        default="myoLegHillyTerrainWalk-v0",
        help="Optional target terrain env to benchmark zero-shot transfer",
    )
    import_checkpoint(p.parse_args())


if __name__ == "__main__":
    main()