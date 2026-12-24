"""L0/L3 atomic promotion, calibration fast path, and rollback via mrp_rsi."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

_MRP_RSI_ROOT = Path.home() / ".local" / "lib" / "mrp-rsi"
if _MRP_RSI_ROOT.is_dir() and str(_MRP_RSI_ROOT) not in sys.path:
    sys.path.insert(0, str(_MRP_RSI_ROOT))

from mrp_rsi.calibration import (  # noqa: E402
    CALIBRATION_REPLAY_MIN,
    atomic_swap_with_rollback,
    check_replay_buffer_floor,
    refine_2d_continuous,
)
from mrp_rsi.freeze import freeze_promotions  # noqa: E402
from mrp_rsi.hashing import sha256_file  # noqa: E402
from mrp_rsi.holdout_ledger import reset_holdout_candidates_on_promotion  # noqa: E402
from mrp_rsi.locks_and_io import atomic_symlink, atomic_write_json, run_json_subprocess, utc_now_iso  # noqa: E402
from mrp_rsi.promote import atomic_promote_symlink_with_rollback  # noqa: E402

from rsi.pertinax_rsi_config import (
    PertinaxRsiConfig,
    HOLDOUT_LEDGER_SCHEMA,
    build_pinned_env,
)
from rsi.pertinax_rsi_stats import (
    clamp_thresholds_to_gen0,
    verify_thresholds_within_gen0_band,
)


def fit_continuous_thresholds(
    scored_rows: Sequence[Mapping[str, Any]],
    *,
    default_tau_abs: float = 0.62,
    default_tau_margin: float = 0.55,
    target_fp: int = 0,
) -> dict[str, Any]:
    """Run continuous O(N log N) 2D `(tau_abs, tau_margin)` threshold sweep."""
    correct_pairs: list[tuple[float, float]] = []
    wrong_pairs: list[tuple[float, float]] = []
    for row in scored_rows:
        pair = (float(row["p_top"]), float(row["margin"]))
        if bool(row.get("correct")):
            correct_pairs.append(pair)
        else:
            wrong_pairs.append(pair)
    swept = refine_2d_continuous(
        correct_pairs,
        wrong_pairs,
        target_fp=target_fp,
        default_p=default_tau_abs,
        default_m=default_tau_margin,
    )
    return {
        "tau_abs": swept["p"],
        "tau_margin": swept["m"],
        "tp": swept["tp"],
        "fp": swept["fp"],
        "continuous": bool(swept.get("continuous", True)),
    }


def promote_calibration_fastpath(
    cfg: PertinaxRsiConfig,
    *,
    cycle_id: str,
    model_path: Path,
    sidecar_path: Path,
    current_thresholds: Mapping[str, float],
    candidate_thresholds: Mapping[str, float],
    replay_counts: Mapping[str, int],
    smoke_fn: Callable[..., bool | dict[str, Any]],
    required_tasks: Sequence[str] = ("fit", "select"),
) -> dict[str, Any]:
    """Apply Δφ calibration-only threshold update with replay floor, gen-0 clamp, and rollback."""
    floor_min = max(CALIBRATION_REPLAY_MIN, cfg.calibration_replay_min)
    ok_floor, short = check_replay_buffer_floor(
        replay_counts,
        required_tasks=required_tasks,
        min_per_task=floor_min,
    )
    if not ok_floor:
        return {
            "promoted": False,
            "rolled_back": False,
            "status": "insufficient_data",
            "reason": f"replay buffer below {floor_min} for: {', '.join(short)}",
            "short_tasks": short,
        }

    clamped, clamped_flags = clamp_thresholds_to_gen0(
        current_thresholds,
        candidate_thresholds,
        anchor_thresholds=cfg.gen0_anchor_thresholds,
        max_bias_drift=cfg.max_bias_drift,
    )
    band_violations = verify_thresholds_within_gen0_band(
        clamped,
        ref_bias=cfg.gen0_anchor_thresholds,
        max_drift=cfg.max_bias_drift,
    )
    if band_violations:
        return {
            "promoted": False,
            "rolled_back": False,
            "status": "bias_drift",
            "reason": "; ".join(band_violations),
            "violations": band_violations,
        }

    if not model_path.is_file():
        return {
            "promoted": False,
            "rolled_back": False,
            "status": "failed",
            "reason": f"model file missing: {model_path}",
        }
    expected_sha = sha256_file(model_path)
    payload = {
        "schema": "pertinax-calibration/v1",
        "cycle_id": cycle_id,
        "model_sha256": expected_sha,
        "thresholds": clamped,
        "clamped_keys": clamped_flags,
        "gen0_anchor_thresholds": dict(cfg.gen0_anchor_thresholds),
        "updated_at_utc": utc_now_iso(),
    }
    swap_res = atomic_swap_with_rollback(
        model_path=model_path,
        sidecar_path=sidecar_path,
        expected_model_sha256=expected_sha,
        new_sidecar_text=json.dumps(payload, indent=2, sort_keys=True) + "\n",
        smoke_fn=smoke_fn,
    )
    if swap_res.get("promoted"):
        budget = reset_holdout_candidates_on_promotion(
            cfg.holdout_ledger_path,
            f"calib:{cycle_id}",
            max_holdout_candidates=cfg.max_holdout_candidates,
            schema=HOLDOUT_LEDGER_SCHEMA,
        )
        swap_res["holdout_budget"] = budget
        swap_res["thresholds"] = clamped
        swap_res["status"] = "promoted"
    else:
        swap_res["status"] = "smoke_fail" if swap_res.get("rolled_back") else "gate_reject"
    return swap_res


def promote_symlink_bundle(
    cfg: PertinaxRsiConfig,
    *,
    cycle_id: str,
    target_dir: Path,
    smoke_fn: Callable[..., bool | dict[str, Any]],
) -> dict[str, Any]:
    """Promote an already-adopted immutable bundle directory via `mrp_rsi` symlink rollback."""
    res = atomic_promote_symlink_with_rollback(
        target_dir=target_dir,
        current_link=cfg.bundle_dir / "current",
        previous_link=cfg.bundle_dir / "previous",
        smoke_fn=smoke_fn,
        lock_path=cfg.bundle_dir / ".current.lock",
    )
    if res.get("promoted"):
        res["holdout_budget"] = reset_holdout_candidates_on_promotion(
            cfg.holdout_ledger_path,
            f"bundle:{target_dir.name}",
            max_holdout_candidates=cfg.max_holdout_candidates,
            schema=HOLDOUT_LEDGER_SCHEMA,
        )
        res["status"] = "promoted"
    else:
        if res.get("rolled_back"):
            freeze_promotions(
                cfg.freeze_path,
                reason=f"smoke failed during symlink promote of {target_dir.name}",
                rolled_back_from=target_dir.name,
                restored=res.get("restored_target"),
                metadata={"cycle_id": cycle_id},
            )
        res["status"] = "smoke_fail" if res.get("rolled_back") else "gate_reject"
    return res


def promote_bundle_with_rollback(
    cfg: PertinaxRsiConfig,
    *,
    cycle_id: str,
    candidate_dir: Path,
    holdout_path: Path,
    smoke_fn: Callable[..., bool | dict[str, Any]],
    timeout_sec: int = 120,
) -> dict[str, Any]:
    """Verify bundle weights SHA-256, run `pertinax rsi promote`, and restore previous symlink on smoke failure."""
    manifest_path = candidate_dir / "manifest.json"
    if not manifest_path.is_file():
        return {"promoted": False, "rolled_back": False, "status": "failed", "reason": "missing candidate manifest.json"}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"promoted": False, "rolled_back": False, "status": "failed", "reason": f"invalid manifest: {exc}"}

    adapter_rel = manifest.get("adapter_file")
    if isinstance(adapter_rel, str) and adapter_rel.strip():
        adapter_path = candidate_dir / adapter_rel
        if not adapter_path.is_file():
            return {"promoted": False, "rolled_back": False, "status": "failed", "reason": f"missing adapter: {adapter_rel}"}
        actual_sha = sha256_file(adapter_path)
        expected_sha = str(manifest.get("weights_sha256") or "")
        if actual_sha != expected_sha:
            return {
                "promoted": False,
                "rolled_back": False,
                "status": "gate_reject",
                "reason": f"weights_sha256 mismatch: {actual_sha[:12]} != {expected_sha[:12]}",
            }

    current_link = cfg.bundle_dir / "current"
    prev_target: str | None = os.readlink(current_link) if current_link.is_symlink() else None
    cmd = [
        str(cfg.pertinax_bin),
        "rsi",
        "promote",
        "--from-dir",
        str(candidate_dir),
        "--holdout",
        str(holdout_path),
        "--bundles",
        str(cfg.bundle_dir),
        "--max-upper",
        str(cfg.max_wrong_upper_95),
    ]
    proc_res = run_json_subprocess(cmd, timeout_sec=timeout_sec, env=build_pinned_env(cfg))
    if not proc_res["ok"]:
        return {
            "promoted": False,
            "rolled_back": False,
            "status": "failed" if proc_res.get("timeout") else "gate_reject",
            "reason": str(proc_res.get("error") or "pertinax rsi promote failed"),
        }

    try:
        smoke_out = smoke_fn(bundle_dir=cfg.bundle_dir, bundle_id=manifest.get("id"))
        smoke_ok = bool(smoke_out.get("passed")) if isinstance(smoke_out, dict) else bool(smoke_out)
    except Exception as exc:
        smoke_out = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
        smoke_ok = False

    if not smoke_ok:
        restored: str | None = None
        if prev_target is not None:
            atomic_symlink(prev_target, current_link)
            restored = prev_target
        freeze_promotions(
            cfg.freeze_path,
            reason=f"smoke failed after promote of {manifest.get('id')}",
            rolled_back_from=str(manifest.get("id") or ""),
            restored=restored,
            metadata={"cycle_id": cycle_id, "smoke": smoke_out},
        )
        return {
            "promoted": False,
            "rolled_back": prev_target is not None,
            "restored": restored,
            "status": "smoke_fail",
            "smoke": smoke_out,
        }

    budget = reset_holdout_candidates_on_promotion(
        cfg.holdout_ledger_path,
        f"bundle:{manifest.get('id') or cycle_id}",
        max_holdout_candidates=cfg.max_holdout_candidates,
        schema=HOLDOUT_LEDGER_SCHEMA,
    )
    return {
        "promoted": True,
        "rolled_back": False,
        "status": "promoted",
        "bundle_id": manifest.get("id"),
        "smoke": smoke_out,
        "holdout_budget": budget,
    }
