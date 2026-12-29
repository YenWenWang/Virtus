# MyoSuite Walk Trainer (`myoLegWalk-v0`)

An end-to-end reinforcement learning application built with **MyoSuite 3.1**, **MuJoCo**, and **Stable-Baselines3 (SAC / TD3 / PPO)** to train an 80-muscle, 29-DOF human lower-body musculoskeletal model to walk.

## Included Files
- `train.py` — Trains or resumes a **SAC**, **TD3**, or **PPO** policy with `VecNormalize`, adjustable replay buffer size/memory optimization, configurable network architecture, parallel environments (`DummyVecEnv` / `SubprocVecEnv`), and per-interval telemetry logging (`results/training_history.json`).
- `evaluate.py` — Two-phase evaluator (works on macOS, Windows, and headless Linux) that auto-detects PPO/SAC/TD3 checkpoints, benchmarks across seeds, extracts biomechanics & muscle-group activations, renders MuJoCo 3D frames, and exports `results/walk_comparison.mp4`.
- `server.py` — FastAPI backend that dynamically injects the latest `results/` into `myosuite_walk_studio.html` on every page load and exposes `/api/results`, `/api/video`, `/api/status`, and `/api/train`.
- `myosuite_walk_studio.html` — Interactive playback, biomechanics, and training-curve studio.
- `results/` — Pre-trained 200k-step PPO baseline checkpoints (`ckpt_0`, `ckpt_100000`, `final`), `training_history.json`, `eval_results.json`, and `walk_comparison.mp4`.

## Conda Setup (Python 3.11)
```bash
conda create -n myowalk python=3.11 -y
conda activate myowalk

# CPU-only PyTorch (saves ~4.5 GB on Linux/Windows; macOS Apple Silicon installs native PyTorch)
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```
> **Headless Linux servers:** install OSMesa (`conda install -c conda-forge mesalib -y` or `sudo apt-get install -y libosmesa6`) so `evaluate.py` can render with `MUJOCO_GL=osmesa`. On macOS/Windows desktops, MuJoCo's native OpenGL backend is used automatically.

## Training Examples

### 1. SAC (Recommended for Sample Efficiency on CPU/Mac)
```bash
python train.py --env myoLegWalk-v0 --algo sac --timesteps 300000 \
  --buffer-size 300000 --optimize-memory --net-arch 256 256 --constant-lr \
  --out results_sac
```

### 2. Multi-Core PPO
```bash
python train.py --env myoLegWalk-v0 --algo ppo --timesteps 1000000 \
  --n-envs 8 --vec-env subproc --n-steps 2048 --net-arch 256 256 --constant-lr \
  --out results_ppo
```

### 3. Resume / Continue Training Any Checkpoint
Preserves model weights, `VecNormalize` stats, and appends to `training_history.json`:
```bash
python train.py --env myoLegWalk-v0 --resume results_sac/checkpoints/final \
  --timesteps 300000 --lr 2e-4 --constant-lr --out results_sac
```
*(Pass `--save-replay-buffer` during SAC/TD3 training if you also want `--resume` to reload the full replay buffer from disk.)*

### Key Adjustable Flags (`train.py`)
| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--algo` | `sac` | `sac`, `td3`, or `ppo` |
| `--buffer-size` | `300000` | Replay buffer capacity for SAC/TD3 (~1.1 GB RAM at 300k; ~3.6 GB at 1M) |
| `--optimize-memory` | `False` | Halves replay buffer RAM (~0.58 GB at 300k; ~1.95 GB at 1M) |
| `--save-replay-buffer` | `False` | Saves `replay_buffer.pkl` inside checkpoints for full-buffer resume |
| `--net-arch` | `256 256` | Policy/critic hidden layer sizes |
| `--n-envs` / `--vec-env` | `1` / `dummy` | Parallel envs (`subproc` recommended for multi-core PPO) |
| `--constant-lr` | `False` | Keeps `--lr` constant instead of linearly decaying to `5e-5` |
| `--resume` | `None` | Checkpoint directory to continue training from |

## Evaluate, Render Video & Launch Studio
```bash
# Run full evaluation + MuJoCo video render (writes eval_results.json and walk_comparison.mp4)
python evaluate.py --results-dir results_sac --env myoLegWalk-v0

# Open the side-by-side comparison video (macOS)
open results_sac/walk_comparison.mp4

# Launch the live local web studio (serves results/ at http://localhost:8000)
uvicorn server:app --reload --port 8000
```
*(If macOS requests a main-thread OpenGL context during rendering, run `mjpython evaluate.py --results-dir results_sac --env myoLegWalk-v0 --phase render`.)*
