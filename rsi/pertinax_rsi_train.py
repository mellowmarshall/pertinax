"""L4 training stage wrapper around picker/train_v6_set.py."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from typing import Any

_MRP_RSI_ROOT = Path.home() / ".local" / "lib" / "mrp-rsi"
if _MRP_RSI_ROOT.is_dir() and str(_MRP_RSI_ROOT) not in sys.path:
    sys.path.insert(0, str(_MRP_RSI_ROOT))

from mrp_rsi.hashing import sha256_file  # noqa: E402
from mrp_rsi.locks_and_io import atomic_write_json, utc_now_iso  # noqa: E402

from rsi.pertinax_rsi_config import PertinaxRsiConfig, build_pinned_env

MERGE_STRATEGY = "best_val_checkpoint"
INTERFERENCE_CONTROL = "v6b_replay_mix_with_real_takeover_accumulation"


def run_training_stage(
    cfg: PertinaxRsiConfig,
    *,
    cycle_dir: Path,
    train_data: Path,
    dev_val: Path | None = None,
    base_model: Path | None = None,
    epochs: int = 1,
    seed: int = 42,
    dry_run: bool = True,
    timeout_sec: int = 3600,
) -> dict[str, Any]:
    """Validate dataset hashes and optionally invoke `picker/train_v6_set.py`."""
    script = cfg.repo_root / "picker" / "train_v6_set.py"
    eff_dev = dev_val or (cfg.norm_dir / "v6b_dev_val.jsonl")
    if not script.is_file():
        return {"ok": False, "status": "failed", "error": f"missing trainer script: {script}"}
    if not train_data.is_file():
        return {"ok": False, "status": "insufficient_data", "error": f"missing train_data: {train_data}"}

    train_sha = sha256_file(train_data)
    dev_sha = sha256_file(eff_dev) if eff_dev.is_file() else ""
    out_dir = cycle_dir / "train_run"
    cmd = [
        sys.executable,
        str(script),
        "--train-data",
        str(train_data),
        "--dev-val",
        str(eff_dev),
        "--out-dir",
        str(out_dir),
        "--epochs",
        str(epochs),
        "--seed",
        str(seed),
    ]
    if base_model is not None:
        cmd.extend(["--base-model", str(base_model)])

    plan = {
        "ok": True,
        "status": "dry_run" if dry_run else "running",
        "dry_run": dry_run,
        "merge_strategy": MERGE_STRATEGY,
        "interference_control": INTERFERENCE_CONTROL,
        "train_data": str(train_data),
        "train_sha256": train_sha,
        "dev_val": str(eff_dev),
        "dev_sha256": dev_sha,
        "out_dir": str(out_dir),
        "cmd": cmd,
        "created_at_utc": utc_now_iso(),
    }
    atomic_write_json(cycle_dir / "train_plan.json", plan)
    if dry_run:
        return plan

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
            env=build_pinned_env(cfg),
        )
    except subprocess.TimeoutExpired:
        return {**plan, "ok": False, "status": "failed", "error": f"training timed out after {timeout_sec}s"}
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[-600:] or f"train exited {proc.returncode}"
        return {**plan, "ok": False, "status": "failed", "error": detail}
    return {**plan, "ok": True, "status": "trained"}
