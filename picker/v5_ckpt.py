from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import torch


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def append_metric(out_dir: Path, row: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "metrics.jsonl"
    rec = {"ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **row}
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()


def write_run_manifest(out_dir: Path, manifest: dict[str, Any]) -> None:
    atomic_write_text(out_dir / "run_manifest.json", json.dumps(manifest, indent=2) + "\n")


def write_done_marker(out_dir: Path, summary: dict[str, Any]) -> None:
    atomic_write_text(out_dir / "DONE", json.dumps(summary, indent=2) + "\n")


def write_pid_file(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out_dir / "train.pid", f"{os.getpid()}\n")


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    try:
        import numpy as np

        state["numpy"] = np.random.get_state()
    except ImportError:
        pass
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if "torch_cuda" in state and torch.cuda.is_available():
        cuda_states = [s.cpu() for s in state["torch_cuda"]]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
    if "numpy" in state:
        try:
            import numpy as np

            np.random.set_state(state["numpy"])
        except ImportError:
            pass


def rotate_checkpoints(out_dir: Path, keep_last: int) -> None:
    if keep_last <= 0:
        return
    ckpts = []
    for p in out_dir.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-") and ".tmp." not in p.name:
            try:
                step = int(p.name.split("-", 1)[1])
                ckpts.append((step, p))
            except ValueError:
                continue
    ckpts.sort(key=lambda pair: pair[0])
    for _, old_dir in ckpts[:-keep_last]:
        shutil.rmtree(old_dir, ignore_errors=True)


def save_checkpoint(
    out_dir: Path,
    step: int,
    epoch: int,
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    sched: Any,
    scaler: Any | None,
    best_metric: float,
    extra_state: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
    save_last_n: int = 3,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"checkpoint-{step}"
    final_dir = out_dir / name
    tmp_dir = out_dir / f".{name}.tmp.{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "step": int(step),
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict() if sched is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": capture_rng_state(),
        "extra": extra_state or {},
    }
    state_path = tmp_dir / "state.pt"
    torch.save(payload, str(state_path))
    state_bytes = state_path.stat().st_size
    state_sha = file_sha256(state_path)
    meta: dict[str, Any] = {
        "checkpoint": name,
        "step": int(step),
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "state_bytes": int(state_bytes),
        "state_sha256": state_sha,
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **(extra_meta or {}),
    }
    (tmp_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    backup = None
    if final_dir.exists():
        backup = out_dir / f".{name}.old.{os.getpid()}"
        if backup.exists():
            shutil.rmtree(backup)
        final_dir.rename(backup)
    try:
        tmp_dir.rename(final_dir)
    except Exception:
        if backup is not None and backup.exists():
            backup.rename(final_dir)
        raise
    if backup is not None and backup.exists():
        shutil.rmtree(backup, ignore_errors=True)

    atomic_write_text(out_dir / "latest_checkpoint.txt", f"{name}\n")
    rotate_checkpoints(out_dir, save_last_n)
    return final_dir


def save_best_checkpoint(
    out_dir: Path,
    step: int,
    epoch: int,
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    sched: Any,
    scaler: Any | None,
    best_metric: float,
    extra_state: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Save immutable checkpoint-best/ that rotate_checkpoints never deletes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    final_dir = out_dir / "checkpoint-best"
    tmp_dir = out_dir / f".checkpoint-best.tmp.{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "step": int(step),
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict() if sched is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": capture_rng_state(),
        "extra": extra_state or {},
    }
    state_path = tmp_dir / "state.pt"
    torch.save(payload, str(state_path))
    meta: dict[str, Any] = {
        "checkpoint": "checkpoint-best",
        "step": int(step),
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "state_bytes": int(state_path.stat().st_size),
        "state_sha256": file_sha256(state_path),
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **(extra_meta or {}),
    }
    (tmp_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    backup = None
    if final_dir.exists():
        backup = out_dir / f".checkpoint-best.old.{os.getpid()}"
        if backup.exists():
            shutil.rmtree(backup)
        final_dir.rename(backup)
    try:
        tmp_dir.rename(final_dir)
    except Exception:
        if backup is not None and backup.exists():
            backup.rename(final_dir)
        raise
    if backup is not None and backup.exists():
        shutil.rmtree(backup, ignore_errors=True)
    return final_dir


def load_checkpoint(
    ckpt_dir: Path,
    model: torch.nn.Module,
    opt: torch.optim.Optimizer | None = None,
    sched: Any | None = None,
    scaler: Any | None = None,
    map_location: str | torch.device = "cpu",
    verify_sha: bool = True,
) -> dict[str, Any]:
    state_path = ckpt_dir / "state.pt"
    meta_path = ckpt_dir / "meta.json"
    if not state_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint state: {state_path}")
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    if verify_sha and meta.get("state_sha256"):
        actual = file_sha256(state_path)
        if actual != meta["state_sha256"]:
            raise RuntimeError(f"Checkpoint SHA mismatch on {state_path}: {actual} != {meta['state_sha256']}")

    payload = torch.load(str(state_path), map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    if opt is not None and payload.get("optimizer") is not None:
        opt.load_state_dict(payload["optimizer"])
    if sched is not None and payload.get("scheduler") is not None:
        sched.load_state_dict(payload["scheduler"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    if payload.get("rng") is not None:
        restore_rng_state(payload["rng"])
    return {
        "step": int(payload.get("step", 0)),
        "epoch": int(payload.get("epoch", 0)),
        "best_metric": float(payload.get("best_metric", -1.0)),
        "extra": payload.get("extra") or {},
        "meta": meta,
    }
