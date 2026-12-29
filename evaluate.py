#!/usr/bin/env python3
"""
MyoSuite Walking Evaluator & MuJoCo Video/Frame Exporter.
Uses a clean two-phase pipeline (rollout with PyTorch/SB3, then offscreen
MuJoCo rendering) to evaluate Baseline/Pretrained, Mid-Training, and Final
checkpoints (PPO / SAC / TD3) and export real telemetry, frames, and MP4.
"""

import argparse
import base64
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


MUSCLE_GROUPS = {
    "Hip & Glutes": ("glmax", "glmed", "glmin", "iliacus", "psoas", "piri", "tfl", "add"),
    "Quadriceps": ("recfem", "vaslat", "vasmed", "vasint"),
    "Hamstrings": ("bflh", "bfsh", "semimem", "semiten", "grac", "sart"),
    "Calves & Ankle": ("gaslat", "gasmed", "soleus", "tibant", "tibpost", "perbrev", "perlong", "fdl", "fhl", "edl", "ehl"),
}


def map_muscle_groups(model) -> Dict[str, List[int]]:
    import mujoco
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]
    groups: Dict[str, List[int]] = {k: [] for k in MUSCLE_GROUPS}
    for idx, nm in enumerate(names):
        low = (nm or "").lower()
        for gname, prefixes in MUSCLE_GROUPS.items():
            if any(low.startswith(p) for p in prefixes):
                groups[gname].append(idx)
                break
    return groups


def _has_model_file(ckpt_dir: Optional[Path]) -> bool:
    if ckpt_dir is None or not ckpt_dir.exists():
        return False
    return (ckpt_dir / "model.zip").exists() or (ckpt_dir / "ppo_model.zip").exists()


def _discover_checkpoints(res_dir: Path, cfg: Dict[str, Any]) -> List[Tuple[str, str, Path]]:
    """Discover (baseline, mid, final) checkpoint dirs for fresh, resumed, time-limited, or pretrained-only runs."""
    ckpt_root = res_dir / "checkpoints"
    numeric_ckpts: List[Tuple[int, Path]] = []
    if ckpt_root.exists():
        for p in ckpt_root.iterdir():
            if p.is_dir() and _has_model_file(p):
                m = re.fullmatch(r"ckpt_(\d+)", p.name)
                if m:
                    numeric_ckpts.append((int(m.group(1)), p))
    numeric_ckpts.sort(key=lambda t: t[0])

    ckpt0 = ckpt_root / "ckpt_0"
    pretrained = ckpt_root / "pretrained"
    final_dir = ckpt_root / "final"
    resumed_from = Path(cfg["resumed_from"]) if cfg.get("resumed_from") else None

    # 1. Final checkpoint
    if _has_model_file(final_dir):
        total_steps = cfg.get("total_timesteps")
        final_label = f"Trained ({total_steps:,} steps)" if isinstance(total_steps, int) else "Trained (Final)"
        final_choice = (final_label, final_dir)
    elif _has_model_file(pretrained):
        final_choice = ("Pretrained (HF)", pretrained)
    elif numeric_ckpts:
        step_n, p = numeric_ckpts[-1]
        final_choice = (f"Checkpoint ({step_n:,} steps)", p)
    else:
        raise FileNotFoundError(f"No valid checkpoints found under {ckpt_root}")

    # 2. Baseline checkpoint
    if _has_model_file(ckpt0):
        base_choice = ("Untrained (Step 0)", ckpt0)
    elif _has_model_file(pretrained):
        base_choice = ("Pretrained (Start)", pretrained)
    elif _has_model_file(resumed_from):
        base_choice = (f"Resumed ({resumed_from.name})", resumed_from)
    elif numeric_ckpts:
        step_n, p = numeric_ckpts[0]
        base_choice = (f"Start ({step_n:,} steps)", p)
    else:
        base_choice = final_choice

    # 3. Mid checkpoint
    mid_step = cfg.get("mid_checkpoint_step")
    mid_candidate = ckpt_root / f"ckpt_{mid_step}" if mid_step is not None else None
    nonzero_ckpts = [(n, p) for n, p in numeric_ckpts if n > 0]
    if _has_model_file(mid_candidate):
        mid_choice = (f"Mid-Training ({mid_step:,} steps)", mid_candidate)
    elif nonzero_ckpts:
        mid_n, mid_p = nonzero_ckpts[len(nonzero_ckpts) // 2]
        mid_choice = (f"Mid-Training ({mid_n:,} steps)", mid_p)
    else:
        mid_choice = base_choice

    return [
        ("baseline", base_choice[0], base_choice[1]),
        ("mid", mid_choice[0], mid_choice[1]),
        ("final", final_choice[0], final_choice[1]),
    ]


def run_rollouts(env_id: str, res_dir: Path, seeds: List[int]) -> None:
    import mujoco
    from myosuite import make_env
    from stable_baselines3 import PPO, SAC, TD3
    ALGO_MAP = {"ppo": PPO, "sac": SAC, "td3": TD3}
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    cfg_path = res_dir / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    checkpoints = _discover_checkpoints(res_dir, cfg)

    rollout_bundle: Dict[str, Any] = {}

    for key, label, ckpt_dir in checkpoints:
        print(f"[Rollout] Evaluating {label} ({ckpt_dir})...", flush=True)
        vec = DummyVecEnv([lambda: make_env(env_id)])
        vn_path = ckpt_dir / "vec_normalize.pkl"
        if vn_path.exists():
            vec = VecNormalize.load(str(vn_path), vec)
            vec.training = False
            vec.norm_reward = False
        meta_p = ckpt_dir / "meta.json"
        algo_key = (
            json.loads(meta_p.read_text()).get("algo", cfg.get("algo_key", "ppo")).lower()
            if meta_p.exists()
            else cfg.get("algo_key", "ppo").lower()
        )
        model_stem = ckpt_dir / ("model" if (ckpt_dir / "model.zip").exists() else "ppo_model")
        model = ALGO_MAP.get(algo_key, PPO).load(str(model_stem), device="cpu")

        base_env = vec.venv.envs[0]
        u = base_env.unwrapped
        muscle_map = map_muscle_groups(u.model)

        ep_summaries = []
        best_seed = seeds[0]
        best_score = -1e9
        best_actions: List[List[float]] = []

        for seed in seeds:
            base_env.reset(seed=seed)
            obs = vec.reset()
            total_r = 0.0
            vels, heights, acts = [], [], []
            r_vel, r_rot, r_jnt, r_hip = [], [], [], []
            ep_actions: List[List[float]] = []
            steps = 0

            for _ in range(1000):
                action, _ = model.predict(obs, deterministic=True)
                ep_actions.append(action[0].astype(float).tolist())
                obs, rewards, dones, infos = vec.step(action)
                info = infos[0]
                od = info.get("obs_dict", {})
                rd = info.get("rwd_dict", {})
                raw_r = float(rewards[0])
                total_r += raw_r
                steps += 1

                cv = np.asarray(od.get("com_vel", [0.0, 0.0])).reshape(-1)
                vy = float(cv[1]) if cv.size >= 2 else 0.0
                hz = float(np.asarray(od.get("height", 0.0)).reshape(-1)[0])
                act_arr = np.asarray(u.data.act, dtype=float)
                vels.append(vy)
                heights.append(hz)
                acts.append(float(np.mean(act_arr)))
                if rd:
                    r_vel.append(float(np.mean(rd.get("vel_reward", 0.0))))
                    r_rot.append(float(np.mean(rd.get("ref_rot", 0.0))))
                    r_jnt.append(float(np.mean(rd.get("joint_angle_rew", 0.0))))
                    r_hip.append(float(np.mean(rd.get("cyclic_hip", 0.0))))
                if dones[0]:
                    break

            dist_m = float(np.sum(vels) * float(u.dt))
            ep_summaries.append({
                "seed": seed,
                "steps": steps,
                "duration_sec": round(steps * float(u.dt), 2),
                "total_reward": round(total_r, 2),
                "distance_m": round(dist_m, 3),
                "mean_vel_y": round(float(np.mean(vels)), 3),
                "max_vel_y": round(float(np.max(vels)), 3),
                "mean_height": round(float(np.mean(heights)), 3),
                "mean_muscle_act": round(float(np.mean(acts)), 3),
                "mean_vel_reward": round(float(np.mean(r_vel)) if r_vel else 0.0, 3),
                "mean_ref_rot": round(float(np.mean(r_rot)) if r_rot else 0.0, 3),
                "mean_joint_rew": round(float(np.mean(r_jnt)) if r_jnt else 0.0, 3),
                "mean_cyclic_hip": round(float(np.mean(r_hip)) if r_hip else 0.0, 3),
            })
            if total_r > best_score:
                best_score = total_r
                best_seed = seed
                best_actions = ep_actions

        vec.close()

        summary = {
            "label": label,
            "episodes": ep_summaries,
            "best_seed": best_seed,
            "best_actions": best_actions,
            "mean_steps": round(float(np.mean([e["steps"] for e in ep_summaries])), 1),
            "std_steps": round(float(np.std([e["steps"] for e in ep_summaries])), 1),
            "mean_duration_sec": round(float(np.mean([e["duration_sec"] for e in ep_summaries])), 2),
            "mean_reward": round(float(np.mean([e["total_reward"] for e in ep_summaries])), 2),
            "std_reward": round(float(np.std([e["total_reward"] for e in ep_summaries])), 2),
            "mean_distance_m": round(float(np.mean([e["distance_m"] for e in ep_summaries])), 3),
            "mean_vel_y": round(float(np.mean([e["mean_vel_y"] for e in ep_summaries])), 3),
            "mean_height": round(float(np.mean([e["mean_height"] for e in ep_summaries])), 3),
            "mean_muscle_act": round(float(np.mean([e["mean_muscle_act"] for e in ep_summaries])), 3),
            "mean_vel_reward": round(float(np.mean([e["mean_vel_reward"] for e in ep_summaries])), 3),
            "mean_ref_rot": round(float(np.mean([e["mean_ref_rot"] for e in ep_summaries])), 3),
        }
        rollout_bundle[key] = summary
        print(
            f"  -> {label}: steps={summary['mean_steps']:.1f}±{summary['std_steps']:.1f}, "
            f"reward={summary['mean_reward']:.1f}±{summary['std_reward']:.1f}, "
            f"dist={summary['mean_distance_m']:.3f}m, vy={summary['mean_vel_y']:.3f}m/s",
            flush=True,
        )

    with open(res_dir / "rollouts_raw.json", "w") as f:
        json.dump(rollout_bundle, f)


def run_render(env_id: str, res_dir: Path, frame_size: Tuple[int, int] = (400, 304)) -> None:
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "osmesa")
    import imageio.v2 as imageio
    import mujoco
    from myosuite import make_env
    from PIL import Image, ImageDraw

    with open(res_dir / "rollouts_raw.json") as f:
        rollout_bundle = json.load(f)

    env = make_env(env_id)
    u = env.unwrapped
    muscle_map = map_muscle_groups(u.model)
    renderer = mujoco.Renderer(u.model, height=frame_size[1], width=frame_size[0])

    eval_data: Dict[str, Any] = {}
    video_stages = []

    for key in ("baseline", "mid", "final"):
        item = rollout_bundle[key]
        actions = item["best_actions"]
        seed = item["best_seed"]
        label = item["label"]

        env.reset(seed=seed)
        frames_b64: List[str] = []
        frames_rgb: List[np.ndarray] = []
        trace: List[Dict[str, Any]] = []
        cum_dist = 0.0
        cum_rew = 0.0
        stride = max(1, len(actions) // 60)

        for step_i, act in enumerate(actions):
            obs, r, term, trunc, info = env.step(np.asarray(act, dtype=np.float32))
            od = info.get("obs_dict", {})
            rd = info.get("rwd_dict", {})
            raw_r = float(rd.get("dense", r)) if rd else float(r)
            cum_rew += raw_r

            cv = np.asarray(od.get("com_vel", [0.0, 0.0])).reshape(-1)
            vy = float(cv[1]) if cv.size >= 2 else 0.0
            vx = float(cv[0]) if cv.size >= 1 else 0.0
            hz = float(np.asarray(od.get("height", 0.0)).reshape(-1)[0])
            feet_h = np.asarray(od.get("feet_heights", [0.0, 0.0])).reshape(-1)
            cum_dist += vy * float(u.dt)

            act_arr = np.asarray(u.data.act, dtype=float)
            group_acts = {
                g: round(float(np.mean(act_arr[idxs])) if idxs else 0.0, 3)
                for g, idxs in muscle_map.items()
            }

            if step_i % stride == 0 or step_i == len(actions) - 1:
                renderer.update_scene(u.data, camera="side_view")
                rgb = renderer.render()
                frames_rgb.append(rgb.copy())
                buf = io.BytesIO()
                Image.fromarray(rgb).save(buf, format="JPEG", quality=78, optimize=True)
                frames_b64.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"))
                trace.append({
                    "step": step_i + 1,
                    "time_s": round((step_i + 1) * float(u.dt), 2),
                    "vel_y": round(vy, 3),
                    "vel_x": round(vx, 3),
                    "height": round(hz, 3),
                    "distance_m": round(cum_dist, 3),
                    "step_reward": round(raw_r, 3),
                    "cum_reward": round(cum_rew, 2),
                    "left_foot_h": round(float(feet_h[0]) if feet_h.size >= 1 else 0.0, 3),
                    "right_foot_h": round(float(feet_h[1]) if feet_h.size >= 2 else 0.0, 3),
                    "mean_act": round(float(np.mean(act_arr)), 3),
                    "muscles": group_acts,
                })
            if term or trunc:
                break

        cleaned = {k: v for k, v in item.items() if k != "best_actions"}
        cleaned["rendered_frames"] = frames_b64
        cleaned["trace"] = trace
        eval_data[key] = cleaned
        if key in ("baseline", "final"):
            video_stages.append((label, frames_rgb, trace))
        print(f"[Render] {label}: rendered {len(frames_b64)} frames ({len(actions)} steps)", flush=True)

    renderer.close()
    env.close()

    with open(res_dir / "eval_results.json", "w") as f:
        json.dump(eval_data, f)

    # Save side-by-side comparison MP4
    mp4_path = res_dir / "walk_comparison.mp4"
    max_len = max(len(f) for _, f, _ in video_stages)
    writer = imageio.get_writer(str(mp4_path), fps=15, codec="libx264", quality=7)
    for i in range(max_len):
        panels = []
        for title, frames, trace in video_stages:
            idx = min(i, len(frames) - 1)
            img = Image.fromarray(frames[idx].copy())
            draw = ImageDraw.Draw(img)
            t = trace[idx]
            draw.rectangle([0, 0, img.width, 30], fill=(15, 23, 42))
            draw.text((8, 8), f"{title} | t={t['time_s']:.2f}s | v={t['vel_y']:+.2f}m/s | z={t['height']:.2f}m", fill=(248, 250, 252))
            panels.append(np.asarray(img))
        writer.append_data(np.concatenate(panels, axis=1))
    writer.close()
    print(f"[Render] Saved {mp4_path} ({mp4_path.stat().st_size / 1024:.1f} KB)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="results")
    p.add_argument("--env", default="myoLegWalk-v0")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--phase", choices=["all", "rollout", "render"], default="all")
    args = p.parse_args()

    res_dir = Path(args.results_dir)
    if args.phase == "all":
        subprocess.run(
            [sys.executable, __file__, "--results-dir", str(res_dir), "--env", args.env, "--phase", "rollout", "--seeds", *map(str, args.seeds)],
            check=True,
        )
        env = dict(os.environ)
        if sys.platform.startswith("linux"):
            env.setdefault("MUJOCO_GL", "osmesa")
        subprocess.run(
            [sys.executable, __file__, "--results-dir", str(res_dir), "--env", args.env, "--phase", "render"],
            check=True,
            env=env,
        )
    elif args.phase == "rollout":
        run_rollouts(args.env, res_dir, args.seeds)
    elif args.phase == "render":
        run_render(args.env, res_dir)


if __name__ == "__main__":
    main()