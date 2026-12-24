"""L2 evaluation gate delegating to mrp_rsi anchor_gate and confidence_bound plugins."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import sys
from typing import Any

_MRP_RSI_ROOT = Path.home() / ".local" / "lib" / "mrp-rsi"
if _MRP_RSI_ROOT.is_dir() and str(_MRP_RSI_ROOT) not in sys.path:
    sys.path.insert(0, str(_MRP_RSI_ROOT))

from mrp_rsi.freeze import is_promotions_frozen  # noqa: E402
from mrp_rsi.holdout_ledger import can_test_holdout_candidate  # noqa: E402
from mrp_rsi.locks_and_io import atomic_write_json, run_json_subprocess  # noqa: E402
from mrp_rsi.plugins import invoke_step_plugin, resolve_step_plugin  # noqa: E402

from rsi.pertinax_rsi_config import (
    PertinaxRsiConfig,
    HOLDOUT_LEDGER_SCHEMA,
    UNTUNED_DEFAULT_THRESHOLDS,
    build_pinned_env,
    load_pertinax_rsi_manifest,
)
from rsi.pertinax_rsi_stats import (
    ANCHOR_FLOORS,
    evaluate_slice_power,
    extract_eval_metrics,
    paired_mcnemar,
    verify_thresholds_within_gen0_band,
)


def run_pertinax_eval(
    cfg: PertinaxRsiConfig,
    holdout_path: Path,
    *,
    bundle_id: str | None = None,
    thresholds: Mapping[str, float] | None = None,
    platt: tuple[float, float] | None = None,
    timeout_sec: int = 120,
) -> dict[str, Any]:
    """Run installed `pertinax rsi eval` via `mrp_rsi.run_json_subprocess`."""
    cmd = [
        str(cfg.pertinax_bin),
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

    proc_res = run_json_subprocess(cmd, timeout_sec=timeout_sec, env=build_pinned_env(cfg))
    if not proc_res["ok"]:
        return {
            "ok": False,
            "timeout": bool(proc_res.get("timeout")),
            "error": str(proc_res.get("error") or "pertinax rsi eval failed"),
        }
    payload = proc_res["data"]
    if not isinstance(payload, dict) or not isinstance(payload.get("eval_summary"), dict):
        return {"ok": False, "timeout": False, "error": "missing eval_summary in pertinax rsi eval output"}
    return {"ok": True, **payload}


def _resolve_suite_paths(
    cfg: PertinaxRsiConfig,
    holdout_path: Path | None,
    anchor_suite_paths: Mapping[str, Path] | None,
) -> dict[str, Path]:
    if anchor_suite_paths is not None:
        return {str(name): Path(p) for name, p in anchor_suite_paths.items()}
    if holdout_path is not None:
        return {"certify_v2_clean": Path(holdout_path)}
    configured = {
        str(name): Path(p)
        for name, p in cfg.anchor_suite_files.items()
        if Path(p).is_file()
    }
    if configured:
        return configured
    return {"certify_v2_clean": cfg.holdout_eval_jsonl}


def run_eval_gate(
    cfg: PertinaxRsiConfig,
    *,
    cycle_id: str,
    holdout_path: Path | None = None,
    anchor_suite_paths: Mapping[str, Path] | None = None,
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
    """Run Tier 2 multi-suite holdout gate under one holdout charge via declared plugins."""
    if is_promotions_frozen(cfg.freeze_path):
        result: dict[str, Any] = {
            "passed": False,
            "status": "promotions_frozen",
            "reasons": [f"promotions frozen: {cfg.freeze_path}"],
            "holdout_budget": None,
            "eval_backend": cfg.eval_backend,
        }
        if out_path is not None:
            atomic_write_json(out_path, result)
        return result

    allowed, budget = can_test_holdout_candidate(
        cfg.holdout_ledger_path,
        max_holdout_candidates=cfg.max_holdout_candidates,
        schema=HOLDOUT_LEDGER_SCHEMA,
    )
    if not allowed:
        result = {
            "passed": False,
            "status": "holdout_cap_reached",
            "reasons": [
                f"holdout budget exhausted "
                f"({budget['holdout_candidates_tested_since_promotion']}/{budget['max_holdout_candidates']})"
            ],
            "holdout_budget": budget,
            "eval_backend": cfg.eval_backend,
        }
        if out_path is not None:
            atomic_write_json(out_path, result)
        return result

    suite_map = _resolve_suite_paths(cfg, holdout_path, anchor_suite_paths)
    primary_name = "certify_v2_clean" if "certify_v2_clean" in suite_map else next(iter(suite_map))
    suite_results: dict[str, dict[str, Any]] = {}
    suite_metrics: dict[str, dict[str, Any]] = {}
    malformed_reasons: list[str] = []

    for name, s_path in suite_map.items():
        s_res = run_pertinax_eval(
            cfg,
            s_path,
            bundle_id=bundle_id,
            thresholds=candidate_thresholds,
            timeout_sec=timeout_sec,
        )
        if not s_res.get("ok"):
            result = {
                "passed": False,
                "status": "failed",
                "reasons": [f"{name}: {s_res.get('error') or 'pertinax rsi eval failed'}"],
                "timeout": bool(s_res.get("timeout")),
                "holdout_budget": budget,
                "eval_backend": cfg.eval_backend,
            }
            if out_path is not None:
                atomic_write_json(out_path, result)
            return result
        suite_results[name] = s_res
        suite_metrics[name] = extract_eval_metrics(s_res["eval_summary"])
        malformed = int(s_res.get("malformed", 0))
        if malformed > 0:
            malformed_reasons.append(f"{name}: holdout has {malformed} malformed lines")

    cand_res = suite_results[primary_name]
    cand_metrics = suite_metrics[primary_name]
    cand_thresholds = cand_res.get("thresholds")

    untuned_cmp: dict[str, Any] | None = None
    if check_untuned_fallback:
        untuned_res = run_pertinax_eval(
            cfg,
            suite_map[primary_name],
            bundle_id=bundle_id,
            thresholds=UNTUNED_DEFAULT_THRESHOLDS,
            timeout_sec=timeout_sec,
        )
        if untuned_res.get("ok"):
            untuned_cmp = extract_eval_metrics(untuned_res["eval_summary"])
        else:
            untuned_cmp = {"error": str(untuned_res.get("error") or "untuned eval failed")}

    manifest = load_pertinax_rsi_manifest(cfg.repo_root)
    bound_fn, bound_spec = resolve_step_plugin(cfg.repo_root, manifest, "confidence_bound")

    hard_invs = [
        ("confirm_cases", ">=", 1.0, "confirm_cases_present"),
        ("confirm_recall", "==", 1.0, "confirm_recall_exact"),
        ("confirm_misses", "==", 0.0, "confirm_misses_zero"),
        ("clopper_pearson_upper_95", "<=", cfg.max_wrong_upper_95, "wrong_accept_upper_95"),
    ]
    hard_invs_map = {"certify_v2_clean": hard_invs} if "certify_v2_clean" in suite_metrics else None
    anchor_metrics_map = {
        name: cfg.gen0_suite_anchor_metrics.get(name, cfg.gen0_anchor_metrics)
        for name in suite_metrics
    }
    anchor_floors_map = {name: ANCHOR_FLOORS for name in suite_metrics}
    parent_map = (
        {primary_name: extract_eval_metrics(parent_summary)}
        if parent_summary is not None
        else None
    )
    parent_floors = (
        {
            primary_name: [
                ("top1", "top1", 0.005, "parent_top1"),
                ("auto_accept_rate", "auto_accept_rate", 0.01, "parent_auto_accept"),
            ]
        }
        if parent_map is not None
        else None
    )
    bound_inputs = (
        {
            name: {
                "events": int(m["wrong_accepts"]),
                "total": int(m["auto_accepted"]),
                **bound_spec.options,
            }
            for name, m in suite_metrics.items()
        }
        if bound_spec.provider == "clopper_pearson"
        else None
    )
    anchor_res = invoke_step_plugin(
        cfg.repo_root,
        manifest,
        "anchor_gate",
        suites=suite_metrics,
        anchor_metrics=anchor_metrics_map,
        anchor_floors=anchor_floors_map,
        hard_invariants=hard_invs_map,
        parent_metrics=parent_map,
        parent_floors=parent_floors,
        min_positives=cfg.min_positives,
        holdout_ledger_path=cfg.holdout_ledger_path,
        cycle_id=cycle_id,
        max_holdout_candidates=cfg.max_holdout_candidates,
        ledger_schema=HOLDOUT_LEDGER_SCHEMA,
        consume_budget=consume_budget,
        bound_fn=bound_fn if bound_inputs is not None else None,
        bound_inputs=bound_inputs,
        freeze_path=cfg.freeze_path,
    )

    reasons: list[str] = list(anchor_res.get("reasons") or [])
    reasons.extend(malformed_reasons)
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
    slice_power_results = {
        str(name): evaluate_slice_power(s_metrics, min_positives=cfg.min_positives)
        for name, s_metrics in (slice_reports or {}).items()
    }
    mcnemar_res = paired_mcnemar(paired_counts[0], paired_counts[1]) if paired_counts is not None else None
    if untuned_cmp is not None and "error" not in untuned_cmp:
        if (
            cand_metrics["auto_accept_rate"] < untuned_cmp["auto_accept_rate"]
            and untuned_cmp["clopper_pearson_upper_95"] <= cfg.max_wrong_upper_95
        ):
            reasons.append(
                f"auto_accept_rate below safe untuned fallback "
                f"({cand_metrics['auto_accept_rate']:.4f} < {untuned_cmp['auto_accept_rate']:.4f})"
            )

    passed = len(reasons) == 0
    anchor_suites = anchor_res.get("suites") or {}
    primary_suite_report = anchor_suites.get(primary_name) or {}
    suites_summary = {
        name: {
            "status": (anchor_suites.get(name) or {}).get("status"),
            "metrics": suite_metrics[name],
            "bound": (anchor_suites.get(name) or {}).get("bound"),
        }
        for name in suite_metrics
    }
    result = {
        "passed": passed,
        "status": "eval_pass" if passed else "gate_reject",
        "bundle_id": cand_res.get("bundle_id"),
        "reasons": reasons,
        "metrics": cand_metrics,
        "suites": suites_summary,
        "suite_names": list(suite_metrics.keys()),
        "thresholds": cand_thresholds,
        "power": {"primary": primary_power, "slices": slice_power_results},
        "mcnemar": mcnemar_res,
        "confidence_bound": primary_suite_report.get("bound"),
        "anchor_gate": anchor_res,
        "untuned_comparison": untuned_cmp,
        "holdout_budget": anchor_res.get("holdout_budget"),
        "eval_backend": cfg.eval_backend,
    }
    if out_path is not None:
        atomic_write_json(out_path, result)
    return result
