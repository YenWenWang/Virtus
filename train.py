#!/usr/bin/env python3
"""
MyoSuite Walking Trainer (myoLegWalk-v0 + Stable-Baselines3 PPO / SAC / TD3)
Supports:
  - Adjustable algorithm: --algo ppo | sac | td3
  - Step-based OR time-based training: --timesteps 300000  OR  --time-limit 30m (e.g. 90s, 30m, 1.5h, 1h30m)
  - Adjustable replay buffer & memory optimization: --buffer-size, --optimize-memory, --save-replay-buffer
  - Adjustable network architecture & parallel workers: --net-arch 256 256 --n-envs 4 --vec-env subproc|dummy
  - Resuming any saved checkpoint: --resume results/checkpoints/final
"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from myosuite import make_env
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize


ALGO_MAP = {"ppo": PPO, "sac": SAC, "td3": TD3}
UNBOUNDED_TIMESTEPS = 1_000_000_000


def parse_duration(spec: str) -> float:
    """Parse a duration string like '90s', '30m', '1.5h', '1h30m', or bare minutes ('45') into seconds."""
    s = spec.strip().lower()
    if not s:
        raise ValueError("Empty duration string.")
    # Bare number -> minutes
    if re.fullmatch(r"\d+(\.\d+)?", s):
        sec = float(s) * 60.0
        if sec <= 0:
            raise ValueError("Duration must be positive.")
        return sec
    tokens = re.findall(r"(\d+(?:\.\d+)?)\s*([hms])", s)
    reconstructed = "".join(f"{val}{unit}" for val, unit in tokens)
    if not tokens or reconstructed != re.sub(r"\s+", "", s):
        raise ValueError(
            f"Invalid --time-limit '{spec}'. Use e.g. '90s', '30m', '1.5h', '1h30m', or bare minutes like '45'."
        )
    mult = {"h": 3600.0, "m": 60.0, "s": 1.0}
    sec = sum(float(val) * mult[unit] for val, unit in tokens)
    if sec <= 0:
        raise ValueError("Duration must be positive.")
    return sec


def format_duration(seconds: float) -> str:
    """Format seconds as a compact human-readable string like '45s', '12m05s', or '1h30m'."""
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s" if s > 0 else f"{h}h{m:02d}m"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def make_myo_env(env_id: str, seed: int, rank: int = 0):
    def _init():
        env = make_env(env_id)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env
    return _init


def linear_schedule(initial_value: float, final_value: float = 5e-5):
    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)
    return func


def time_linear_schedule(start_time: float, time_limit_sec: float, initial_value: float, final_value: float = 5e-5):
    def func(_progress_remaining: float) -> float:
        elapsed = time.time() - start_time
        frac_remaining = max(0.0, 1.0 - elapsed / max(time_limit_sec, 1e-6))
        return final_value + frac_remaining * (initial_value - final_value)
    return func


class WalkTelemetryCallback(BaseCallback):
    """Records locomotion metrics at regular step intervals, saves checkpoints, and enforces optional wall-clock time limits."""

    def __init__(
        self,
        out_dir: Path,
        algo: str,
        target_timesteps: Optional[int],
        checkpoint_steps: List[int],
        log_every: int = 2048,
        save_replay_buffer: bool = False,
        initial_history: Optional[List[Dict[str, Any]]] = None,
        prior_elapsed_sec: float = 0.0,
        time_limit_sec: Optional[float] = None,
        start_time: Optional[float] = None,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.out_dir = out_dir
        self.algo = algo
        self.target_timesteps = target_timesteps
        self.checkpoint_steps = sorted(checkpoint_steps)
        self.log_every = max(256, log_every)
        self.save_replay_buffer = save_replay_buffer
        self.saved_checkpoints = set()
        self.history: List[Dict[str, Any]] = list(initial_history or [])
        self.prior_elapsed_sec = prior_elapsed_sec
        self.start_time = start_time if start_time is not None else time.time()
        self.time_limit_sec = time_limit_sec
        self.mid_time_saved = False
        self.stopped_by_time = False
        self.start_timesteps = self.history[-1]["timesteps"] if self.history else 0
        self.last_logged_step = self.start_timesteps

        self._vel_y: List[float] = []
        self._height: List[float] = []
        self._rwd_vel: List[float] = []
        self._rwd_rot: List[float] = []
        self._rwd_joint: List[float] = []
        self._rwd_hip: List[float] = []
        self._act_mag: List[float] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            od = info.get("obs_dict")
            if od is not None:
                cv = np.asarray(od.get("com_vel", [0.0, 0.0])).reshape(-1)
                if cv.size >= 2:
                    self._vel_y.append(float(cv[1]))
                h = np.asarray(od.get("height", 0.0)).reshape(-1)
                if h.size >= 1:
                    self._height.append(float(h[0]))
            rd = info.get("rwd_dict")
            if rd is not None:
                self._rwd_vel.append(float(np.mean(rd.get("vel_reward", 0.0))))
                self._rwd_rot.append(float(np.mean(rd.get("ref_rot", 0.0))))
                self._rwd_joint.append(float(np.mean(rd.get("joint_angle_rew", 0.0))))
                self._rwd_hip.append(float(np.mean(rd.get("cyclic_hip", 0.0))))
                self._act_mag.append(float(np.mean(rd.get("act_mag", 0.0))))

        for ckpt_step in self.checkpoint_steps:
            if ckpt_step not in self.saved_checkpoints and self.num_timesteps >= ckpt_step:
                self._save_checkpoint(f"ckpt_{ckpt_step}")
                self.saved_checkpoints.add(ckpt_step)

        if self.time_limit_sec is not None:
            session_elapsed = time.time() - self.start_time
            if not self.mid_time_saved and session_elapsed >= (self.time_limit_sec * 0.5):
                self._save_checkpoint(f"ckpt_{self.num_timesteps}")
                self.mid_time_saved = True
            if session_elapsed >= self.time_limit_sec:
                self.stopped_by_time = True
                if self.num_timesteps > self.last_logged_step:
                    self._flush_log()
                    self.last_logged_step = self.num_timesteps
                if self.verbose:
                    print(
                        f"[TimeLimit] Reached {format_duration(self.time_limit_sec)} "
                        f"at {self.num_timesteps:,} steps. Stopping cleanly...",
                        flush=True,
                    )
                return False

        if self.algo != "ppo" and (self.num_timesteps - self.last_logged_step) >= self.log_every:
            self._flush_log()
            self.last_logged_step = self.num_timesteps
        return True

    def _on_rollout_end(self) -> None:
        if self.algo == "ppo" and not self.stopped_by_time:
            self._flush_log()
            self.last_logged_step = self.num_timesteps

    def _save_checkpoint(self, name: str):
        ckpt_dir = self.out_dir / "checkpoints" / name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.model.save(str(ckpt_dir / "model"))
        if isinstance(self.training_env, VecNormalize):
            self.training_env.save(str(ckpt_dir / "vec_normalize.pkl"))
        (ckpt_dir / "meta.json").write_text(json.dumps({"algo": self.algo, "timesteps": int(self.num_timesteps)}))
        if self.save_replay_buffer and hasattr(self.model, "save_replay_buffer"):
            self.model.save_replay_buffer(str(ckpt_dir / "replay_buffer.pkl"))
        if self.verbose:
            print(f"[Checkpoint] Saved {name} ({self.algo.upper()}) at {self.num_timesteps:,} steps", flush=True)

    def _flush_log(self) -> None:
        session_elapsed = time.time() - self.start_time
        total_elapsed = self.prior_elapsed_sec + session_elapsed
        session_steps = max(1, self.num_timesteps - self.start_timesteps)
        ep_buf = list(self.model.ep_info_buffer)
        mean_r = float(np.mean([e["r"] for e in ep_buf])) if ep_buf else 0.0
        mean_l = float(np.mean([e["l"] for e in ep_buf])) if ep_buf else 0.0
        max_l = int(np.max([e["l"] for e in ep_buf])) if ep_buf else 0
        fps = session_steps / max(session_elapsed, 1e-6)

        entry = {
            "timesteps": int(self.num_timesteps),
            "elapsed_sec": round(total_elapsed, 2),
            "fps": round(fps, 1),
            "ep_rew_mean": round(mean_r, 3),
            "ep_len_mean": round(mean_l, 2),
            "ep_len_max": max_l,
            "mean_vel_y": round(float(np.mean(self._vel_y)) if self._vel_y else 0.0, 4),
            "mean_height": round(float(np.mean(self._height)) if self._height else 0.0, 4),
            "vel_reward": round(float(np.mean(self._rwd_vel)) if self._rwd_vel else 0.0, 4),
            "ref_rot": round(float(np.mean(self._rwd_rot)) if self._rwd_rot else 0.0, 4),
            "joint_angle_rew": round(float(np.mean(self._rwd_joint)) if self._rwd_joint else 0.0, 4),
            "cyclic_hip": round(float(np.mean(self._rwd_hip)) if self._rwd_hip else 0.0, 4),
            "act_mag": round(float(np.mean(self._act_mag)) if self._act_mag else 0.0, 4),
        }
        self.history.append(entry)

        with open(self.out_dir / "training_history.json", "w") as f:
            json.dump(self.history, f, indent=2)

        if self.verbose:
            if self.time_limit_sec is not None:
                progress_str = (
                    f"Time {format_duration(session_elapsed)}/{format_duration(self.time_limit_sec)} "
                    f"(Step {self.num_timesteps:7d})"
                )
            else:
                progress_str = f"Step {self.num_timesteps:7d}/{self.target_timesteps}"
            print(
                f"[{self.algo.upper()}] {progress_str} | "
                f"Rew: {mean_r:8.2f} | Len: {mean_l:6.1f} (max {max_l:4d}) | "
                f"Vy: {entry['mean_vel_y']:+.3f} m/s | Z: {entry['mean_height']:.3f}m | "
                f"FPS: {fps:.0f}",
                flush=True,
            )

        self._vel_y.clear()
        self._height.clear()
        self._rwd_vel.clear()
        self._rwd_rot.clear()
        self._rwd_joint.clear()
        self._rwd_hip.clear()
        self._act_mag.clear()


def _resolve_model_file(ckpt_dir: Path) -> Path:
    for stem in ("model", "ppo_model"):
        p = ckpt_dir / f"{stem}.zip"
        if p.exists():
            return ckpt_dir / stem
    raise FileNotFoundError(f"No model.zip or ppo_model.zip found in {ckpt_dir}")


def _detect_ckpt_algo(ckpt_dir: Path, fallback: str) -> str:
    meta = ckpt_dir / "meta.json"
    if meta.exists():
        return json.loads(meta.read_text()).get("algo", fallback).lower()
    if (ckpt_dir / "ppo_model.zip").exists():
        return "ppo"
    return fallback.lower()


def _estimate_buffer_gb(obs_dim: int, act_dim: int, buffer_size: int, optimize_memory: bool) -> float:
    obs_bytes = obs_dim * 4 * (1 if optimize_memory else 2)
    per_step = obs_bytes + act_dim * 4 + 12
    return (per_step * buffer_size) / (1024 ** 3)


def train(args: argparse.Namespace) -> Dict[str, Any]:
    torch.set_num_threads(args.threads)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    time_limit_sec: Optional[float] = parse_duration(args.time_limit) if args.time_limit else None
    if args.timesteps is None:
        learn_timesteps = UNBOUNDED_TIMESTEPS if time_limit_sec is not None else 300000
    else:
        learn_timesteps = args.timesteps

    algo = args.algo.lower()
    if args.resume:
        algo = _detect_ckpt_algo(Path(args.resume), algo)
    AlgoCls = ALGO_MAP[algo]

    env_fns = [make_myo_env(args.env, args.seed, i) for i in range(args.n_envs)]
    if args.vec_env == "subproc" and args.n_envs > 1:
        raw_env = SubprocVecEnv(env_fns)
    else:
        raw_env = DummyVecEnv(env_fns)

    initial_history: List[Dict[str, Any]] = []
    prior_elapsed_sec = 0.0
    prior_timesteps = 0
    resumed_from: Optional[str] = None
    session_start_time = time.time()

    if args.constant_lr:
        lr_arg = args.lr
    elif time_limit_sec is not None and args.timesteps is None:
        lr_arg = time_linear_schedule(session_start_time, time_limit_sec, args.lr, 5e-5)
    else:
        lr_arg = linear_schedule(args.lr, 5e-5)

    budget_desc = (
        f"{format_duration(time_limit_sec)}"
        + (f" (or {learn_timesteps:,} steps max)" if args.timesteps is not None else "")
        if time_limit_sec is not None
        else f"{learn_timesteps:,} steps"
    )

    if args.resume:
        resume_dir = Path(args.resume)
        model_stem = _resolve_model_file(resume_dir)
        vn_file = resume_dir / "vec_normalize.pkl"
        if vn_file.exists():
            env = VecNormalize.load(str(vn_file), raw_env)
            env.training = True
            env.norm_reward = (algo == "ppo")
        else:
            env = VecNormalize(raw_env, norm_obs=True, norm_reward=(algo == "ppo"), clip_obs=10.0)

        model = AlgoCls.load(
            str(model_stem),
            env=env,
            device=args.device,
            custom_objects={"learning_rate": lr_arg},
        )
        rb_file = resume_dir / "replay_buffer.pkl"
        if rb_file.exists() and hasattr(model, "load_replay_buffer"):
            model.load_replay_buffer(str(rb_file))
            print(f"[Resume] Loaded replay buffer from {rb_file}", flush=True)

        prior_timesteps = int(model.num_timesteps)
        resumed_from = str(resume_dir)

        hist_path = out_dir / "training_history.json"
        if hist_path.exists():
            initial_history = json.loads(hist_path.read_text())
            if initial_history:
                prior_elapsed_sec = float(initial_history[-1].get("elapsed_sec", 0.0))

        print(
            f"Resuming {algo.upper()} from {resume_dir} (at {prior_timesteps:,} steps) "
            f"for {budget_desc}...",
            flush=True,
        )
    else:
        # VecNormalize obs for all algos; normalize reward only for PPO (SAC/TD3 prefer raw rewards)
        env = VecNormalize(raw_env, norm_obs=True, norm_reward=(algo == "ppo"), clip_obs=10.0)
        obs_dim = int(env.observation_space.shape[0])
        act_dim = int(env.action_space.shape[0])

        if algo == "ppo":
            policy_kwargs = dict(
                activation_fn=nn.Tanh,
                net_arch=dict(pi=args.net_arch, vf=args.net_arch),
                log_std_init=args.log_std_init,
            )
            model = PPO(
                "MlpPolicy",
                env,
                learning_rate=lr_arg,
                n_steps=args.n_steps,
                batch_size=args.batch_size,
                n_epochs=args.n_epochs,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=args.ent_coef,
                vf_coef=0.5,
                max_grad_norm=0.5,
                policy_kwargs=policy_kwargs,
                seed=args.seed,
                device=args.device,
                verbose=0,
            )
        else:
            est_gb = _estimate_buffer_gb(obs_dim, act_dim, args.buffer_size, args.optimize_memory)
            print(
                f"[{algo.upper()}] Replay buffer: {args.buffer_size:,} steps "
                f"(optimize_memory={args.optimize_memory}, ~{est_gb:.2f} GB RAM)",
                flush=True,
            )
            rb_kwargs = {"handle_timeout_termination": False} if args.optimize_memory else {}
            common_offpolicy = dict(
                policy="MlpPolicy",
                env=env,
                learning_rate=lr_arg,
                buffer_size=args.buffer_size,
                learning_starts=args.learning_starts,
                batch_size=args.batch_size,
                tau=0.005,
                gamma=0.99,
                train_freq=args.train_freq,
                gradient_steps=args.gradient_steps,
                optimize_memory_usage=args.optimize_memory,
                replay_buffer_kwargs=rb_kwargs,
                policy_kwargs=dict(net_arch=args.net_arch),
                seed=args.seed,
                device=args.device,
                verbose=0,
            )
            if algo == "sac":
                model = SAC(**common_offpolicy, ent_coef="auto")
            else:
                action_noise = NormalActionNoise(mean=np.zeros(act_dim), sigma=0.15 * np.ones(act_dim))
                model = TD3(**common_offpolicy, action_noise=action_noise)

        ckpt0 = out_dir / "checkpoints" / "ckpt_0"
        ckpt0.mkdir(parents=True, exist_ok=True)
        model.save(str(ckpt0 / "model"))
        env.save(str(ckpt0 / "vec_normalize.pkl"))
        (ckpt0 / "meta.json").write_text(json.dumps({"algo": algo, "timesteps": 0}))
        print(f"Starting fresh {algo.upper()} training on {args.env} for {budget_desc}...", flush=True)

    target_timesteps = None if (time_limit_sec is not None and args.timesteps is None) else (prior_timesteps + learn_timesteps)
    checkpoint_steps = [] if time_limit_sec is not None else [prior_timesteps + (learn_timesteps // 2)]

    callback = WalkTelemetryCallback(
        out_dir=out_dir,
        algo=algo,
        target_timesteps=target_timesteps,
        checkpoint_steps=checkpoint_steps,
        log_every=args.log_every,
        save_replay_buffer=args.save_replay_buffer,
        initial_history=initial_history,
        prior_elapsed_sec=prior_elapsed_sec,
        time_limit_sec=time_limit_sec,
        start_time=session_start_time,
        verbose=1,
    )

    t0 = session_start_time
    model.learn(
        total_timesteps=learn_timesteps,
        callback=callback,
        reset_num_timesteps=not bool(args.resume),
        progress_bar=False,
    )
    session_time = time.time() - t0
    total_time = prior_elapsed_sec + session_time
    session_steps = max(0, int(model.num_timesteps) - prior_timesteps)

    final_dir = out_dir / "checkpoints" / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(final_dir / "model"))
    env.save(str(final_dir / "vec_normalize.pkl"))
    (final_dir / "meta.json").write_text(json.dumps({"algo": algo, "timesteps": int(model.num_timesteps)}))
    if args.save_replay_buffer and hasattr(model, "save_replay_buffer"):
        model.save_replay_buffer(str(final_dir / "replay_buffer.pkl"))

    config = {
        "env_id": args.env,
        "algorithm": f"{algo.upper()} (Stable-Baselines3)",
        "algo_key": algo,
        "total_timesteps": int(model.num_timesteps),
        "time_limit_sec": time_limit_sec,
        "n_envs": args.n_envs,
        "vec_env": args.vec_env,
        "n_steps": args.n_steps if algo == "ppo" else None,
        "buffer_size": args.buffer_size if algo != "ppo" else None,
        "optimize_memory": args.optimize_memory if algo != "ppo" else None,
        "batch_size": args.batch_size,
        "n_epochs": args.n_epochs if algo == "ppo" else None,
        "learning_rate_start": args.lr,
        "learning_rate_end": args.lr if args.constant_lr else 5e-5,
        "ent_coef": args.ent_coef if algo == "ppo" else "auto",
        "log_std_init": args.log_std_init if algo == "ppo" else None,
        "net_arch": args.net_arch,
        "activation": "Tanh" if algo == "ppo" else "ReLU",
        "vec_normalize": True,
        "seed": args.seed,
        "wall_time_sec": round(total_time, 2),
        "avg_fps": round(session_steps / max(session_time, 1e-6), 1),
        "obs_dim": int(env.observation_space.shape[0]),
        "act_dim": int(env.action_space.shape[0]),
        "resumed_from": resumed_from,
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(
        f"Training complete ({algo.upper()}) in {format_duration(session_time)} ({config['avg_fps']} FPS). "
        f"Session steps: {session_steps:,} | Total cumulative timesteps: {config['total_timesteps']:,}.",
        flush=True,
    )
    env.close()
    return config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train or resume a MyoSuite musculoskeletal walking policy (PPO / SAC / TD3).")
    p.add_argument("--env", default="myoLegWalk-v0")
    p.add_argument("--algo", choices=["ppo", "sac", "td3"], default="sac", help="RL algorithm (default: sac).")
    p.add_argument("--timesteps", type=int, default=None, help="Additional timesteps to train (default: 300000 unless --time-limit is set).")
    p.add_argument("--time-limit", default=None, help="Train by wall-clock duration instead of steps, e.g. '30m', '1.5h', '1h30m', '90s', or bare minutes ('45').")
    p.add_argument("--resume", default=None, help="Checkpoint dir to continue from (e.g. results/checkpoints/final).")
    p.add_argument("--n-envs", type=int, default=1, help="Parallel envs (1-2 for SAC/TD3; 4-8 with --vec-env subproc for PPO).")
    p.add_argument("--vec-env", choices=["dummy", "subproc"], default="dummy")
    p.add_argument("--net-arch", type=int, nargs="+", default=[256, 256], help="Hidden layer sizes, e.g. --net-arch 256 256.")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--constant-lr", action="store_true", help="Keep learning rate constant instead of linear decay.")
    p.add_argument("--batch-size", type=int, default=256)
    # Off-policy (SAC/TD3) adjustable memory & update params
    p.add_argument("--buffer-size", type=int, default=300000, help="Replay buffer capacity (~1.1 GB at 300k, ~0.6 GB with --optimize-memory).")
    p.add_argument("--optimize-memory", action="store_true", help="Halve replay buffer RAM by not duplicating next_observations.")
    p.add_argument("--save-replay-buffer", action="store_true", help="Also save replay_buffer.pkl in checkpoints (uses ~0.6-3.6 GB disk).")
    p.add_argument("--learning-starts", type=int, default=5000, help="Warmup random steps before SAC/TD3 gradient updates.")
    p.add_argument("--train-freq", type=int, default=1, help="Env steps per gradient update cycle for SAC/TD3.")
    p.add_argument("--gradient-steps", type=int, default=1, help="Gradient updates per train-freq for SAC/TD3.")
    p.add_argument("--log-every", type=int, default=2048, help="Logging interval in timesteps for SAC/TD3.")
    # On-policy (PPO) params
    p.add_argument("--n-steps", type=int, default=2048)
    p.add_argument("--n-epochs", type=int, default=6)
    p.add_argument("--ent-coef", type=float, default=0.003)
    p.add_argument("--log-std-init", type=float, default=-0.5)
    # Runtime
    p.add_argument("--device", default="cpu", help="cpu, cuda, or mps")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default="results")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())