"""L0/L3 atomic promotion, calibration fast path, and rollback via mrp_rsi."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
from pathlib import Path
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
from mrp_rsi.hashing import sha256_file  # noqa: E402
from mrp_rsi.holdout_ledger import reset_holdout_candidates_on_promotion  # noqa: E402
from mrp_rsi.locks_and_io import utc_now_iso  # noqa: E402

from rsi.pertinax_rsi_config import (
    PertinaxRsiConfig,
    HOLDOUT_LEDGER_SCHEMA,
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
