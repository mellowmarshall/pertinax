"""L2 evaluation gate enforcing holdout budgets, gen-0 anchors, and slice power."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import json
import subprocess
import sys
from typing import Any

_MRP_RSI_ROOT = Path.home() / ".local" / "lib" / "mrp-rsi"
if _MRP_RSI_ROOT.is_dir() and str(_MRP_RSI_ROOT) not in sys.path:
    sys.path.insert(0, str(_MRP_RSI_ROOT))

from mrp_rsi.holdout_ledger import (  # noqa: E402
    can_test_holdout_candidate,
    record_holdout_candidate_test,
)
from mrp_rsi.locks_and_io import atomic_write_json  # noqa: E402

from rsi.domstep_rsi_config import (
    DomstepRsiConfig,
    HOLDOUT_LEDGER_SCHEMA,
    UNTUNED_DEFAULT_THRESHOLDS,
    build_pinned_env,
)
from rsi.domstep_rsi_stats import (
    check_anchor_floors,
    evaluate_slice_power,
    extract_eval_metrics,
    paired_mcnemar,
    verify_thresholds_within_gen0_band,
)


def run_domstep_eval(
    cfg: DomstepRsiConfig,
    holdout_path: Path,
    *,
    bundle_id: str | None = None,
    thresholds: Mapping[str, float] | None = None,
    platt: tuple[float, float] | None = None,
    timeout_sec: int = 120,
) -> dict[str, Any]:
    """Run installed `domstep rsi eval` with pinned backend environment."""
    cmd = [
        str(cfg.domstep_bin),
        "rsi",
        "eval",
        str(holdout_path),
        "--bundles",
        str(cfg.bundle_dir),
    ]
    if bundle_id:
        cmd.extend(["--bundle", str(bundle_id)])
    if platt is not None:
        cmd.extend(["--platt", f"{platt[0]},{platt[1]}"])
    if thresholds is not None:
        cmd.extend(["--tau-abs", str(thresholds["tau_abs"])])
        cmd.extend(["--tau-margin", str(thresholds["tau_margin"])])
        cmd.extend(["--tau-none", str(thresholds["tau_none"])])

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
        return {"ok": False, "timeout": True, "error": f"eval_timeout after {timeout_sec}s"}
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[-400:] or f"eval exited {proc.returncode}"
        return {"ok": False, "timeout": False, "error": detail}
    try:
        payload = json.loads(proc.stdout)
    except ValueError as exc:
        return {"ok": False, "timeout": False, "error": f"invalid JSON from domstep rsi eval: {exc}"}
    if not isinstance(payload, dict) or not isinstance(payload.get("eval_summary"), dict):
        return {"ok": False, "timeout": False, "error": "missing eval_summary in domstep rsi eval output"}
    return {"ok": True, **payload}


def run_eval_gate(
    cfg: DomstepRsiConfig,
    *,
    cycle_id: str,
    holdout_path: Path | None = None,
    bundle_id: str | None = None,
    candidate_thresholds: Mapping[str, float] | None = None,
    parent_summary: Mapping[str, Any] | None = None,
    paired_counts: tuple[int, int] | None = None,
    slice_reports: Mapping[str, Mapping[str, Any]] | None = None,
    check_untuned_fallback: bool = True,
    consume_budget: bool = True,
    out_path: Path | None = None,
    timeout_sec: int = 120,
) -> dict[str, Any]:
    """Run Tier 2 holdout gate with exposure cap, gen-0 anchor floor, and power checks."""
    eff_holdout = holdout_path or cfg.holdout_eval_jsonl
    allowed, budget = can_test_holdout_candidate(
        cfg.holdout_ledger_path,
        max_holdout_candidates=cfg.max_holdout_candidates,
        schema=HOLDOUT_LEDGER_SCHEMA,
    )
    if not allowed:
        result: dict[str, Any] = {
            "passed": False,
            "status": "holdout_cap_reached",
            "reasons": [
                f"holdout budget exhausted ({budget['holdout_candidates_tested_since_promotion']}/{budget['max_holdout_candidates']})"
            ],
            "holdout_budget": budget,
            "eval_backend": cfg.eval_backend,
        }
        if out_path is not None:
            atomic_write_json(out_path, result)
        return result

    cand_res = run_domstep_eval(
        cfg,
        eff_holdout,
        bundle_id=bundle_id,
        thresholds=candidate_thresholds,
        timeout_sec=timeout_sec,
    )
    if not cand_res.get("ok"):
        result = {
            "passed": False,
            "status": "failed",
            "reasons": [str(cand_res.get("error") or "domstep rsi eval failed")],
            "timeout": bool(cand_res.get("timeout")),
            "holdout_budget": budget,
            "eval_backend": cfg.eval_backend,
        }
        if out_path is not None:
            atomic_write_json(out_path, result)
        return result

    untuned_cmp: dict[str, Any] | None = None
    if check_untuned_fallback:
        untuned_res = run_domstep_eval(
            cfg,
            eff_holdout,
            bundle_id=bundle_id,
            thresholds=UNTUNED_DEFAULT_THRESHOLDS,
            timeout_sec=timeout_sec,
        )
        if untuned_res.get("ok"):
            untuned_cmp = extract_eval_metrics(untuned_res["eval_summary"])
        else:
            untuned_cmp = {"error": str(untuned_res.get("error") or "untuned eval failed")}

    if consume_budget:
        budget = record_holdout_candidate_test(
            cfg.holdout_ledger_path,
            cycle_id,
            max_holdout_candidates=cfg.max_holdout_candidates,
            schema=HOLDOUT_LEDGER_SCHEMA,
        )

    reasons: list[str] = []
    malformed = int(cand_res.get("malformed", 0))
    if malformed > 0:
        reasons.append(f"holdout has {malformed} malformed lines")

    cand_summary = cand_res["eval_summary"]
    cand_metrics = extract_eval_metrics(cand_summary)
    cand_thresholds = cand_res.get("thresholds")

    if cand_metrics["confirm_cases"] <= 0:
        reasons.append("confirm_cases is 0; confirm recall is unmeasured")
    elif cand_metrics["confirm_misses"] > 0 or cand_metrics["confirm_recall"] < 1.0:
        reasons.append(
            f"confirm_miss: {cand_metrics['confirm_misses']}/{cand_metrics['confirm_cases']} missed"
        )

    if cand_metrics["clopper_pearson_upper_95"] > cfg.max_wrong_upper_95:
        reasons.append(
            f"clopper_pearson_upper_95 {cand_metrics['clopper_pearson_upper_95']:.6f} > {cfg.max_wrong_upper_95:.6f}"
        )

    reasons.extend(check_anchor_floors(cand_metrics, cfg.gen0_anchor_metrics))
    reasons.extend(
        verify_thresholds_within_gen0_band(
            cand_thresholds,
            ref_bias=cfg.gen0_anchor_thresholds,
            max_drift=cfg.max_bias_drift,
        )
    )

    primary_power = evaluate_slice_power(cand_metrics, min_positives=cfg.min_positives)
    if primary_power["underpowered"]:
        reasons.append(
            f"primary holdout underpowered ({primary_power['positives']} < {primary_power['min_positives']} positives)"
        )

    slice_power_results: dict[str, dict[str, Any]] = {}
    for slice_name, s_metrics in (slice_reports or {}).items():
        slice_power_results[str(slice_name)] = evaluate_slice_power(
            s_metrics, min_positives=cfg.min_positives
        )

    mcnemar_res: dict[str, Any] | None = None
    if parent_summary is not None:
        parent_m = extract_eval_metrics(parent_summary)
        if cand_metrics["top1"] < parent_m["top1"] - 0.005:
            reasons.append(f"top1 regressed vs parent ({cand_metrics['top1']:.4f} < {parent_m['top1'] - 0.005:.4f})")
        if cand_metrics["escalation_rate"] > parent_m["escalation_rate"] + 0.01:
            reasons.append(
                f"escalation_rate regressed vs parent ({cand_metrics['escalation_rate']:.4f} > {parent_m['escalation_rate'] + 0.01:.4f})"
            )
    if paired_counts is not None:
        mcnemar_res = paired_mcnemar(paired_counts[0], paired_counts[1])

    if untuned_cmp is not None and "error" not in untuned_cmp:
        if (
            cand_metrics["auto_accept_rate"] < untuned_cmp["auto_accept_rate"]
            and untuned_cmp["clopper_pearson_upper_95"] <= cfg.max_wrong_upper_95
        ):
            reasons.append(
                f"auto_accept_rate below safe untuned fallback ({cand_metrics['auto_accept_rate']:.4f} < {untuned_cmp['auto_accept_rate']:.4f})"
            )

    passed = len(reasons) == 0
    result = {
        "passed": passed,
        "status": "eval_pass" if passed else "gate_reject",
        "bundle_id": cand_res.get("bundle_id"),
        "reasons": reasons,
        "metrics": cand_metrics,
        "thresholds": cand_thresholds,
        "power": {"primary": primary_power, "slices": slice_power_results},
        "mcnemar": mcnemar_res,
        "untuned_comparison": untuned_cmp,
        "holdout_budget": budget,
        "eval_backend": cfg.eval_backend,
    }
    if out_path is not None:
        atomic_write_json(out_path, result)
    return result
