"""L5 SIM attempt memory adapter backed directly by mrp_rsi.sim_memory."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import sys
from typing import Any

_MRP_RSI_ROOT = Path.home() / ".local" / "lib" / "mrp-rsi"
if _MRP_RSI_ROOT.is_dir() and str(_MRP_RSI_ROOT) not in sys.path:
    sys.path.insert(0, str(_MRP_RSI_ROOT))

from mrp_rsi.sim_memory import (  # noqa: E402
    load_sim_memory,
    query_top_k,
    record_sim_attempt,
    summarize_problem_counts,
    summarize_sim_memory,
)

from rsi.pertinax_rsi_config import load_lineage_state, save_lineage_state

MAX_REASONS = 6
MAX_REASON_CHARS = 240
_PROMOTED_STATUSES = frozenset({"promoted", "gated_promote"})
_NON_MISS_STATUSES = frozenset({"dry_run", "calibrate_only", "eval_pass", "mine_ok", "status"})


def classify_failure_tag(status: str, reasons: Sequence[str], error: str = "") -> str:
    st = status.lower()
    if st in _PROMOTED_STATUSES or st == "eval_pass":
        return "none"
    if st in ("dry_run", "calibrate_only", "mine_ok"):
        return st
    blob = f"{error} {' '.join(str(r) for r in reasons)}".lower()
    if "holdout_cap" in st or ("holdout" in blob and "budget" in blob):
        return "holdout_budget"
    if "insufficient_data" in st:
        return "insufficient_data"
    if "confirm" in blob and ("miss" in blob or "recall" in blob):
        return "confirm_miss"
    if "clopper" in blob or "wrong_accept" in blob or "wrong accept" in blob:
        return "wrong_accept_bound"
    if "bias clamp" in blob or "bias drift" in blob or "bias_drift" in blob:
        return "bias_drift"
    if "gen0" in blob or "anchor" in blob:
        return "anchor_drift"
    if "eval_timeout" in blob or "timed out" in blob or "timeout" in blob:
        return "eval_timeout"
    if "smoke" in blob:
        return "smoke_fail"
    if st == "failed":
        return "runtime_error"
    return "gate_reject"


def _derive_problem_id(status: str, failure_tag: str, explicit: str | None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()[:96]
    if failure_tag == "none":
        return "cycle_promote:verified"
    if failure_tag in ("insufficient_data", "holdout_budget", "dry_run", "calibrate_only", "mine_ok"):
        return f"cycle_skip:{failure_tag}"
    stage = "exec" if status == "failed" else "gate"
    return f"{stage}:{failure_tag}"


def _sanitize_reasons(reasons: Sequence[str], error: str) -> list[str]:
    out: list[str] = []
    if error.strip():
        out.append(error.strip()[:MAX_REASON_CHARS])
    for item in reasons:
        text = str(item).strip()
        if text:
            out.append(text[:MAX_REASON_CHARS])
        if len(out) >= MAX_REASONS:
            break
    return out


def _derive_edit(status: str, failure_tag: str, pre_predicted: Any, explicit: Any) -> Any:
    if explicit is not None:
        return explicit
    if isinstance(pre_predicted, dict):
        target = pre_predicted.get("target")
        if isinstance(target, str) and target.strip():
            return f"promote:{target.strip()}"
        action = pre_predicted.get("action")
        if isinstance(action, str) and action.strip():
            return f"route:{action.strip()}"
    if failure_tag in ("none", "dry_run", "calibrate_only", "mine_ok"):
        return status
    return f"{status}:{failure_tag}"


def record_cycle_entry(
    mem_path: Path,
    *,
    cycle_id: str,
    status: str,
    reasons: Sequence[str] = (),
    error: str = "",
    pre_predicted: Any = None,
    metrics: dict[str, Any] | None = None,
    accepted: bool | None = None,
    problem_id: str | None = None,
    failure_tag: str | None = None,
    edit: Any = None,
) -> dict[str, Any]:
    """Record a cycle attempt (including rejects) with all required SIM keys."""
    clean_reasons = _sanitize_reasons(reasons, error)
    tag = failure_tag or classify_failure_tag(status, reasons, error)
    pid = _derive_problem_id(status, tag, problem_id)
    is_accepted = bool(accepted) if accepted is not None else status in (_PROMOTED_STATUSES | {"eval_pass"})
    is_missed = (not is_accepted) and (status.lower() not in _NON_MISS_STATUSES)
    pred = pre_predicted if pre_predicted is not None else {"status": "unknown"}
    forced = bool(pred.get("force", False)) if isinstance(pred, dict) else False
    return record_sim_attempt(
        mem_path,
        cycle_id=cycle_id,
        problem_id=pid,
        status=status,
        accepted=is_accepted,
        pre_predicted=pred,
        post_fixed=is_accepted,
        missed=is_missed,
        failure_tag=tag,
        edit=_derive_edit(status, tag, pred, edit),
        forced=forced,
        reasons=clean_reasons,
        metrics=metrics,
    )


def finalize_cycle_memory(
    mem_path: Path,
    lineage_state_path: Path,
    *,
    cycle_id: str,
    status: str,
    reasons: Sequence[str],
    error: str,
    pre_predicted: Any,
    finished_at: str,
    metrics: dict[str, Any] | None = None,
    accepted: bool | None = None,
) -> tuple[str | None, list[dict[str, Any]], str]:
    mem_errors: list[str] = []
    failure_tag: str | None = None
    entry_reasons = list(reasons)[:3]
    top_k: list[dict[str, Any]] = []
    try:
        entry = record_cycle_entry(
            mem_path,
            cycle_id=cycle_id,
            status=status,
            reasons=reasons,
            error=error,
            pre_predicted=pre_predicted,
            metrics=metrics,
            accepted=accepted,
        )
        failure_tag = str(entry["failure_tag"])
        entry_reasons = list(entry["reasons"])[:3]
    except Exception as exc:
        mem_errors.append(f"record_cycle_entry: {exc}")
    try:
        top_k = summarize_problem_counts(mem_path, k=5)
    except Exception as exc:
        mem_errors.append(f"summarize_problem_counts: {exc}")
    try:
        lineage = load_lineage_state(lineage_state_path)
        lineage["history"].append(
            {
                "action": "cycle",
                "cycle_id": cycle_id,
                "status": status,
                "failure_tag": failure_tag or "unknown",
                "reasons": entry_reasons,
                "at": finished_at,
            }
        )
        save_lineage_state(lineage_state_path, lineage)
    except Exception as exc:
        mem_errors.append(f"lineage_state: {exc}")
    return failure_tag, top_k, "; ".join(mem_errors)[:600]


__all__ = [
    "classify_failure_tag",
    "finalize_cycle_memory",
    "load_sim_memory",
    "query_top_k",
    "record_cycle_entry",
    "summarize_problem_counts",
    "summarize_sim_memory",
]
