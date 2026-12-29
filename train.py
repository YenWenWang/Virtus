#!/usr/bin/env python3
"""
MyoSuite Walking Trainer (myoLegWalk-v0 + Stable-Baselines3 PPO)
Trains an 80-muscle, 29-DOF musculoskeletal lower body to walk using
Proximal Policy Optimization with observation/reward normalization.
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from myosuite import make_env
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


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


class WalkTelemetryCallback(BaseCallback):
    """Records per-rollout locomotion metrics and saves intermediate checkpoints."""

    def __init__(
        self,
        out_dir: Path,
        total_timesteps: int,
        checkpoint_steps: List[int],
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.out_dir = out_dir
        self.total_timesteps = total_timesteps
        self.checkpoint_steps = sorted(checkpoint_steps)
        self.saved_checkpoints = set()
        self.history: List[Dict[str, Any]] = []
        self.start_time = time.time()

        # Per-rollout accumulators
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

        # Save mid-training checkpoints
        for ckpt_step in self.checkpoint_steps:
            if ckpt_step not in self.saved_checkpoints and self.num_timesteps >= ckpt_step:
                self._save_checkpoint(f"ckpt_{ckpt_step}")
                self.saved_checkpoints.add(ckpt_step)
        return True

    def _save_checkpoint(self, name: str):
        ckpt_dir = self.out_dir / "checkpoints" / name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.model.save(str(ckpt_dir / "ppo_model"))
        if isinstance(self.training_env, VecNormalize):
            self.training_env.save(str(ckpt_dir / "vec_normalize.pkl"))
        if self.verbose:
            print(f"[Checkpoint] Saved {name} at {self.num_timesteps:,} steps", flush=True)

    def _on_rollout_end(self) -> None:
        elapsed = time.time() - self.start_time
        ep_buf = list(self.model.ep_info_buffer)
        mean_r = float(np.mean([e["r"] for e in ep_buf])) if ep_buf else 0.0
        mean_l = float(np.mean([e["l"] for e in ep_buf])) if ep_buf else 0.0
        max_l = int(np.max([e["l"] for e in ep_buf])) if ep_buf else 0
        fps = self.num_timesteps / max(elapsed, 1e-6)

        entry = {
            "timesteps": int(self.num_timesteps),
            "elapsed_sec": round(elapsed, 2),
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

        # Flush incrementally
        with open(self.out_dir / "training_history.json", "w") as f:
            json.dump(self.history, f, indent=2)

        if self.verbose:
            print(
                f"Step {self.num_timesteps:7d}/{self.total_timesteps} | "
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


def train(args: argparse.Namespace) -> Dict[str, Any]:
    torch.set_num_threads(args.threads)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build vectorized environment + VecNormalize
    raw_env = DummyVecEnv([make_myo_env(args.env, args.seed, i) for i in range(args.n_envs)])
    env = VecNormalize(raw_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    policy_kwargs = dict(
        activation_fn=nn.Tanh,
        net_arch=dict(pi=[128, 128], vf=[128, 128]),
        log_std_init=args.log_std_init,
    )

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=linear_schedule(args.lr, 5e-5),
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
        device="cpu",
        verbose=0,
    )

    # Save Step-0 untrained baseline checkpoint
    ckpt0 = out_dir / "checkpoints" / "ckpt_0"
    ckpt0.mkdir(parents=True, exist_ok=True)
    model.save(str(ckpt0 / "ppo_model"))
    env.save(str(ckpt0 / "vec_normalize.pkl"))

    mid_step = args.timesteps // 2
    callback = WalkTelemetryCallback(
        out_dir=out_dir,
        total_timesteps=args.timesteps,
        checkpoint_steps=[mid_step],
        verbose=1,
    )

    t0 = time.time()
    print(f"Starting PPO training on {args.env} for {args.timesteps:,} timesteps...", flush=True)
    model.learn(total_timesteps=args.timesteps, callback=callback, progress_bar=False)
    total_time = time.time() - t0

    # Save final checkpoint
    final_dir = out_dir / "checkpoints" / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(final_dir / "ppo_model"))
    env.save(str(final_dir / "vec_normalize.pkl"))

    config = {
        "env_id": args.env,
        "algorithm": "PPO (Stable-Baselines3)",
        "total_timesteps": args.timesteps,
        "n_envs": args.n_envs,
        "n_steps": args.n_steps,
        "batch_size": args.batch_size,
        "n_epochs": args.n_epochs,
        "learning_rate_start": args.lr,
        "learning_rate_end": 5e-5,
        "ent_coef": args.ent_coef,
        "log_std_init": args.log_std_init,
        "net_arch": [128, 128],
        "activation": "Tanh",
        "vec_normalize": True,
        "seed": args.seed,
        "wall_time_sec": round(total_time, 2),
        "avg_fps": round(args.timesteps / max(total_time, 1e-6), 1),
        "obs_dim": int(env.observation_space.shape[0]),
        "act_dim": int(env.action_space.shape[0]),
        "mid_checkpoint_step": mid_step,
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"Training complete in {total_time:.1f}s ({config['avg_fps']} FPS).", flush=True)
    env.close()
    return config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a MyoSuite musculoskeletal body to walk with PPO.")
    p.add_argument("--env", default="myoLegWalk-v0")
    p.add_argument("--timesteps", type=int, default=120000)
    p.add_argument("--n-envs", type=int, default=2)
    p.add_argument("--n-steps", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--n-epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.002)
    p.add_argument("--log-std-init", type=float, default=-0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", default="results")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
