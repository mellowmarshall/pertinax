"""L2 statistical checks, gen-0 anchor floors, and bias clamping via mrp_rsi.stats."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import sys
from typing import Any

_MRP_RSI_ROOT = Path.home() / ".local" / "lib" / "mrp-rsi"
if _MRP_RSI_ROOT.is_dir() and str(_MRP_RSI_ROOT) not in sys.path:
    sys.path.insert(0, str(_MRP_RSI_ROOT))

from mrp_rsi.stats import (  # noqa: E402
    assess_slice_power,
    check_gen0_bias_band,
    check_gen0_metric_floors,
    clamp_gen0_bias,
    confidence_sequence_bounds,
    is_slice_underpowered,
    mcnemar_exact_p,
)

from rsi.pertinax_rsi_config import (
    DEFAULT_MAX_BIAS_DRIFT,
    DEFAULT_MIN_POSITIVES,
    GEN0_ANCHOR_METRICS,
    GEN0_ANCHOR_THRESHOLDS,
    THRESHOLD_KEYS,
)

ANCHOR_FLOORS: tuple[tuple[str, str, float, str], ...] = (
    ("top1", "top1", 0.01, "gen0_top1"),
    ("auto_accept_rate", "auto_accept_rate", 0.02, "gen0_auto_accept_rate"),
    ("confirm_recall", "confirm_recall", 0.0, "gen0_confirm_recall"),
    ("inv_wrong_accept_rate", "inv_wrong_accept_rate", 0.005, "gen0_wrong_accept_ceiling"),
)


def extract_eval_metrics(eval_summary: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a pertinax `EvalSummary` dict for gen-0 anchor and slice-power checks."""
    n = max(0, int(eval_summary.get("n", 0)))
    labeled = max(0, int(eval_summary.get("labeled", 0)))
    wrong_rate = float(eval_summary.get("wrong_accept_rate", 1.0))
    return {
        "top1": float(eval_summary.get("top1", 0.0)),
        "auto_accept_rate": float(eval_summary.get("auto_accept_rate", 0.0)),
        "escalation_rate": float(eval_summary.get("escalation_rate", 1.0)),
        "confirm_cases": int(eval_summary.get("confirm_cases", 0)),
        "confirm_misses": int(eval_summary.get("confirm_misses", 0)),
        "confirm_recall": float(eval_summary.get("confirm_recall", 0.0)),
        "wrong_accept_rate": wrong_rate,
        "inv_wrong_accept_rate": 1.0 - wrong_rate,
        "clopper_pearson_upper_95": float(eval_summary.get("clopper_pearson_upper_95", 1.0)),
        "auto_accepted": max(0, int(eval_summary.get("auto_accepted", 0))),
        "wrong_accepts": max(0, int(eval_summary.get("wrong_accepts", 0))),
        "positives": labeled,
        "samples": n,
        "negatives": max(0, n - labeled),
    }


def check_anchor_floors(
    candidate_metrics: Mapping[str, Any] | None,
    anchor_metrics: Mapping[str, Any] | None = None,
) -> list[str]:
    """Enforce cumulative gen-0 anchor floors via `mrp_rsi.stats.check_gen0_metric_floors`."""
    ref = GEN0_ANCHOR_METRICS if anchor_metrics is None else anchor_metrics
    return check_gen0_metric_floors(candidate_metrics, ref, ANCHOR_FLOORS)


def clamp_thresholds_to_gen0(
    current_thresholds: Mapping[str, float],
    candidate_thresholds: Mapping[str, float],
    *,
    anchor_thresholds: Mapping[str, float] | None = None,
    max_bias_drift: float = DEFAULT_MAX_BIAS_DRIFT,
) -> tuple[dict[str, float], dict[str, bool]]:
    """Clamp candidate thresholds to `[gen0 - max_bias_drift, gen0 + max_bias_drift]`."""
    ref = GEN0_ANCHOR_THRESHOLDS if anchor_thresholds is None else anchor_thresholds
    clamped: dict[str, float] = {}
    was_clamped: dict[str, bool] = {}
    for key in THRESHOLD_KEYS:
        val, flag, _, _ = clamp_gen0_bias(
            float(current_thresholds[key]),
            float(candidate_thresholds[key]),
            gen0_anchor_bias=float(ref[key]),
            max_band=float(max_bias_drift),
        )
        clamped[key] = max(0.0, min(1.0, val))
        was_clamped[key] = flag
    if clamped["tau_none"] >= clamped["tau_abs"]:
        clamped["tau_none"] = max(0.0, clamped["tau_abs"] - 0.01)
        was_clamped["tau_none"] = True
    return clamped, was_clamped


def verify_thresholds_within_gen0_band(
    fitted_thresholds: Mapping[str, Any] | None,
    *,
    ref_bias: Mapping[str, Any] | None = None,
    max_drift: float = DEFAULT_MAX_BIAS_DRIFT,
) -> list[str]:
    """Verify thresholds stay within the frozen gen-0 anchor drift band."""
    anchor = GEN0_ANCHOR_THRESHOLDS if ref_bias is None else ref_bias
    return check_gen0_bias_band(fitted_thresholds, anchor, keys=THRESHOLD_KEYS, max_drift=max_drift)


def evaluate_slice_power(
    slice_metrics: Mapping[str, Any] | None,
    *,
    min_positives: int = DEFAULT_MIN_POSITIVES,
) -> dict[str, Any]:
    """Quarantine slices with fewer than `min_positives` labeled items as underpowered."""
    power = assess_slice_power(slice_metrics, min_positives=min_positives)
    power["underpowered"] = is_slice_underpowered(
        int(power["positives"]), min_positives=int(power["min_positives"])
    )
    return power


def paired_mcnemar(wins: int, losses: int) -> dict[str, Any]:
    """Return exact two-sided McNemar p-value for paired win/loss outcomes."""
    p_val = mcnemar_exact_p(wins, losses)
    return {"wins": wins, "losses": losses, "p_value": p_val}


def canary_confidence_bounds(escalation_flags: list[float], *, alpha: float = 0.05) -> dict[str, float]:
    """Return anytime-valid confidence sequence bounds over `[0, 1]` escalation flags."""
    return confidence_sequence_bounds(escalation_flags, alpha=alpha)
