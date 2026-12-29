#!/usr/bin/env python3
"""
FastAPI backend for the MyoSuite Walking Studio.
Run locally with: uvicorn server:app --reload --port 8000
Dynamically injects the latest results/ (config.json, training_history.json,
eval_results.json) into myosuite_walk_studio.html on every page load so
resumed training runs (400k, 600k, 1M+ steps) appear immediately on refresh.
"""

import json
import subprocess
import sys
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
STUDIO_HTML = BASE_DIR / "myosuite_walk_studio.html"

app = FastAPI(title="MyoSuite Walk Trainer", version="1.1.0")

_train_state = {"running": False, "last_exit": None, "timesteps": 0, "env": "myoLegWalk-v0"}


class TrainRequest(BaseModel):
    env: str = Field(default="myoLegWalk-v0")
    timesteps: int = Field(default=200000, ge=2048, le=5000000)
    lr: float = Field(default=3e-4, gt=1e-6, lt=1e-1)
    n_steps: int = Field(default=512, ge=128, le=4096)
    seed: int = Field(default=42)
    resume: bool = Field(default=True)


def _load_live_payload() -> dict:
    cfg_p = RESULTS_DIR / "config.json"
    hist_p = RESULTS_DIR / "training_history.json"
    eval_p = RESULTS_DIR / "eval_results.json"
    if not (cfg_p.exists() and hist_p.exists() and eval_p.exists()):
        return {}
    source_files = {}
    for fname in ("train.py", "evaluate.py", "server.py", "requirements.txt"):
        fp = BASE_DIR / fname
        if fp.exists():
            source_files[fname] = fp.read_text(encoding="utf-8")
    return {
        "config": json.loads(cfg_p.read_text(encoding="utf-8")),
        "history": json.loads(hist_p.read_text(encoding="utf-8")),
        "evaluation": json.loads(eval_p.read_text(encoding="utf-8")),
        "source_files": source_files,
    }


def _run_pipeline(req: TrainRequest):
    _train_state.update({"running": True, "last_exit": None, "timesteps": req.timesteps, "env": req.env})
    try:
        cmd = [
            sys.executable,
            str(BASE_DIR / "train.py"),
            "--env", req.env,
            "--timesteps", str(req.timesteps),
            "--lr", str(req.lr),
            "--n-steps", str(req.n_steps),
            "--seed", str(req.seed),
            "--out", str(RESULTS_DIR),
        ]
        if req.resume and (RESULTS_DIR / "checkpoints" / "final" / "ppo_model.zip").exists():
            cmd.extend(["--resume", str(RESULTS_DIR / "checkpoints" / "final")])

        r1 = subprocess.run(cmd, cwd=str(BASE_DIR))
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
    if not STUDIO_HTML.exists():
        return "<h1>MyoSuite Walk Trainer</h1><p>Run train.py and evaluate.py to generate results.</p>"
    html = STUDIO_HTML.read_text(encoding="utf-8")
    live = _load_live_payload()
    if live:
        live_json = json.dumps(live, separators=(",", ":")).replace("</", "<\\/")
        inject = f"<script>window.__LIVE_STUDIO_DATA__ = {live_json};</script>\n</head>"
        html = html.replace("</head>", inject, 1)
    return html


@app.get("/api/status")
def status():
    return _train_state


@app.get("/api/results")
def results():
    live = _load_live_payload()
    if not live:
        raise HTTPException(status_code=404, detail="No training results found yet. Run train.py and evaluate.py first.")
    return live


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
