#!/usr/bin/env python3
"""
FastAPI backend for the MyoSuite Walking Studio.
Run locally with: uvicorn server:app --reload --port 8000
Serves the interactive studio UI and exposes endpoints to inspect results
or launch new MyoSuite PPO training runs.
"""

import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
STUDIO_HTML = BASE_DIR / "myosuite_walk_studio.html"

app = FastAPI(title="MyoSuite Walk Trainer", version="1.0.0")

_train_state = {"running": False, "last_exit": None, "timesteps": 0, "env": "myoLegWalk-v0"}


class TrainRequest(BaseModel):
    env: str = Field(default="myoLegWalk-v0")
    timesteps: int = Field(default=50000, ge=2048, le=2000000)
    lr: float = Field(default=5e-4, gt=1e-6, lt=1e-1)
    n_steps: int = Field(default=512, ge=128, le=4096)
    seed: int = Field(default=42)
    resume: bool = Field(default=True)


def _run_pipeline(req: TrainRequest):
    _train_state.update({"running": True, "last_exit": None, "timesteps": req.timesteps, "env": req.env})
    try:
        r1 = subprocess.run(
            [
                sys.executable,
                str(BASE_DIR / "train.py"),
                "--env", req.env,
                "--timesteps", str(req.timesteps),
                "--lr", str(req.lr),
                "--n-steps", str(req.n_steps),
                "--seed", str(req.seed),
                "--out", str(RESULTS_DIR),
                *(["--resume", str(RESULTS_DIR / "checkpoints" / "final")] if req.resume and (RESULTS_DIR / "checkpoints" / "final" / "ppo_model.zip").exists() else []),
            ],
            cwd=str(BASE_DIR),
        )
        if r1.returncode == 0:
            r2 = subprocess.run(
                [sys.executable, str(BASE_DIR / "evaluate.py"), "--results-dir", str(RESULTS_DIR), "--env", req.env],
                cwd=str(BASE_DIR),
            )
            _train_state["last_exit"] = r2.returncode
        else:
            _train_state["last_exit"] = r1.returncode
    finally:
        _train_state["running"] = False


@app.get("/", response_class=HTMLResponse)
def index():
    if STUDIO_HTML.exists():
        return STUDIO_HTML.read_text(encoding="utf-8")
    return "<h1>MyoSuite Walk Trainer</h1><p>Run train.py and evaluate.py to generate results.</p>"


@app.get("/api/status")
def status():
    return _train_state


@app.get("/api/results")
def results():
    cfg_p = RESULTS_DIR / "config.json"
    hist_p = RESULTS_DIR / "training_history.json"
    eval_p = RESULTS_DIR / "eval_results.json"
    if not (cfg_p.exists() and hist_p.exists() and eval_p.exists()):
        raise HTTPException(status_code=404, detail="No training results found yet. Run train.py first.")
    return {
        "config": json.loads(cfg_p.read_text()),
        "history": json.loads(hist_p.read_text()),
        "evaluation": json.loads(eval_p.read_text()),
    }


@app.get("/api/video")
def video():
    mp4 = RESULTS_DIR / "walk_comparison.mp4"
    if not mp4.exists():
        raise HTTPException(status_code=404, detail="Comparison video not found.")
    return FileResponse(str(mp4), media_type="video/mp4", filename="walk_comparison.mp4")


@app.post("/api/train")
def start_training(req: TrainRequest):
    if _train_state["running"]:
        raise HTTPException(status_code=409, detail="Training is already running.")
    t = threading.Thread(target=_run_pipeline, args=(req,), daemon=True)
    t.start()
    return {"status": "started", "config": req.model_dump()}
