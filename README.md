# MyoSuite Walk Trainer (`myoLegWalk-v0`)

An end-to-end reinforcement learning application built with **MyoSuite 3.1**, **MuJoCo**, and **Stable-Baselines3 (PPO)** to train an 80-muscle, 29-DOF human lower-body musculoskeletal model to walk.

## Included Files
- `train.py` — Trains a PPO policy with `VecNormalize` on `myoLegWalk-v0`, logging per-rollout telemetry (`results/training_history.json`) and saving Step-0, mid-training, and final checkpoints.
- `evaluate.py` — Two-phase evaluator that benchmarks checkpoints across seeds, extracts biomechanics & muscle-group activations, renders MuJoCo 3D frames (`side_view`), and exports `results/walk_comparison.mp4`.
- `server.py` — FastAPI backend to serve the interactive studio and launch new training runs locally.
- `myosuite_walk_studio.html` — Self-contained interactive results & playback studio preloaded with the trained 200,000-step run.
- `results/` — Pre-trained PPO checkpoints (`ckpt_0`, `ckpt_100000`, `final`), `training_history.json`, `eval_results.json`, and `walk_comparison.mp4`.

## Quick Start
```bash
pip install -r requirements.txt

# 1. Train a new policy (default: 200,000 timesteps on CPU)
python train.py --env myoLegWalk-v0 --timesteps 200000 --n-envs 2 --n-steps 512 --lr 5e-4

# 2. Evaluate checkpoints & render MuJoCo video
python evaluate.py --results-dir results --env myoLegWalk-v0

# 3. Launch the local web studio
uvicorn server:app --reload --port 8000
```
# Virtus
