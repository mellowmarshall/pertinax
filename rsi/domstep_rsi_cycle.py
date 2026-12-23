#!/usr/bin/env python3
"""L0 entrypoint orchestrating domstep RSI cycles using mrp_rsi primitives."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_MRP_RSI_ROOT = Path.home() / ".local" / "lib" / "mrp-rsi"
if _MRP_RSI_ROOT.is_dir() and str(_MRP_RSI_ROOT) not in sys.path:
    sys.path.insert(0, str(_MRP_RSI_ROOT))

from mrp_rsi.calibration import check_replay_buffer_floor  # noqa: E402
from mrp_rsi.freeze import is_promotions_frozen  # noqa: E402
from mrp_rsi.health import classify_fallback_events, is_empty_tier1_abstain  # noqa: E402
from mrp_rsi.holdout_ledger import can_test_holdout_candidate  # noqa: E402
from mrp_rsi.locks_and_io import atomic_write_json, rsi_cycle_guard, run_json_subprocess, utc_now_iso  # noqa: E402
from mrp_rsi.plugins import invoke_step_plugin  # noqa: E402

from rsi.domstep_rsi_config import (  # noqa: E402
    DomstepRsiConfig,
    HOLDOUT_LEDGER_SCHEMA,
    build_pinned_env,
    default_cycle_id,
    load_domstep_rsi_manifest,
    load_lineage_state,
)
from rsi.domstep_rsi_curate import curate_cycle_data  # noqa: E402
from rsi.domstep_rsi_gate import run_eval_gate  # noqa: E402
from rsi.domstep_rsi_memory import (  # noqa: E402
    finalize_cycle_memory,
    load_sim_memory,
    summarize_problem_counts,
    summarize_sim_memory,
)
from rsi.domstep_rsi_train import run_training_stage  # noqa: E402

_BUILD_HINT = (
    "CARGO_TARGET_DIR=/data/Dev/domstep/cargo-target cargo build --release && "
    "install -m 755 /data/Dev/domstep/cargo-target/release/domstep ~/.local/bin/domstep"
)


def classify_picker_fallbacks(events: Sequence[object]) -> dict[str, int]:
    """Classify runtime fallback events while excluding empty-candidate abstains."""
    counts = classify_fallback_events(events)
    if counts["empty_tier1_abstains"] != sum(1 for ev in events if is_empty_tier1_abstain(ev)):
        raise RuntimeError("fallback classifier empty-abstain mismatch")
    return counts


def check_canary_drift_plugin(
    cfg: DomstepRsiConfig,
    error_flags: Sequence[float],
    *,
    baseline_rate: float,
    current_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate live canary drift using the declared `canary_freeze` step plugin."""
    manifest = load_domstep_rsi_manifest(cfg.repo_root)
    return invoke_step_plugin(
        cfg.repo_root,
        manifest,
        "canary_freeze",
        error_flags,
        baseline_rate=baseline_rate,
        freeze_path=cfg.freeze_path,
        current_id=current_id,
    )


def collect_live_health(cfg: DomstepRsiConfig, *, timeout_sec: int = 60) -> dict[str, Any]:
    """Run `domstep rsi canary` via `run_json_subprocess` and return health summary."""
    cmd = [
        str(cfg.domstep_bin),
        "rsi",
        "canary",
        "--ledger",
        str(cfg.ledger_dir),
        "--bundles",
        str(cfg.bundle_dir),
    ]
    proc_res = run_json_subprocess(
        cmd, timeout_sec=timeout_sec, env=build_pinned_env(cfg), ok_returncodes=(0, 3)
    )
    if not proc_res["ok"]:
        return {
            "ok": False,
            "timeout": bool(proc_res.get("timeout")),
            "error": str(proc_res.get("error") or "canary failed"),
        }
    payload = proc_res["data"] if isinstance(proc_res["data"], dict) else {}
    return {
        "ok": True,
        "rc": proc_res["returncode"],
        "regressed": bool(payload.get("regressed", False)),
        "promotions_frozen": is_promotions_frozen(cfg.freeze_path),
        "canary": payload,
        "fallback_hygiene": classify_picker_fallbacks([]),
    }


def route_cycle_action(
    curation: dict[str, Any],
    replay_counts: dict[str, int],
    cfg: DomstepRsiConfig,
) -> str:
    """Dual-timescale L3 router: no-op vs Δφ calibration-only vs Δθ retrain."""
    if int(curation.get("new_real_rows", 0)) >= cfg.retrain_min_new_rows:
        return "retrain"
    ok_calib, _ = check_replay_buffer_floor(
        replay_counts,
        required_tasks=("fit", "select"),
        min_per_task=cfg.calibration_replay_min,
    )
    if ok_calib:
        return "calibrate_only"
    return "insufficient_data"


def _status_payload(cfg: DomstepRsiConfig) -> dict[str, Any]:
    allowed, budget = can_test_holdout_candidate(
        cfg.holdout_ledger_path,
        max_holdout_candidates=cfg.max_holdout_candidates,
        schema=HOLDOUT_LEDGER_SCHEMA,
    )
    return {
        "mode": "status",
        "ok": True,
        "eval_backend": cfg.eval_backend,
        "holdout_can_test": allowed,
        "promotions_frozen": is_promotions_frozen(cfg.freeze_path),
        "holdout_budget": budget,
        "sim_memory": summarize_sim_memory(cfg.sim_memory_path),
        "top_problems": summarize_problem_counts(cfg.sim_memory_path, k=5),
        "lineage": load_lineage_state(cfg.lineage_state_path),
        "sim_problem_groups": len(load_sim_memory(cfg.sim_memory_path).get("problems") or {}),
    }


def run_cycle(
    cfg: DomstepRsiConfig,
    *,
    mode: str = "auto",
    allow_volatile_bin: bool = False,
    cycle_id: str | None = None,
    candidate_thresholds: dict[str, float] | None = None,
    bundle_id: str | None = None,
    dry_run_train: bool = True,
) -> dict[str, Any]:
    """Execute one guarded domstep RSI cycle."""
    eff_cycle_id = cycle_id or default_cycle_id()
    is_status = mode == "status"

    with rsi_cycle_guard(
        cfg.lock_path,
        required_binaries={"domstep_bin": cfg.domstep_bin},
        skip_binary_check=is_status,
        allow_volatile_path=allow_volatile_bin,
        build_hints={"domstep_bin": _BUILD_HINT},
    ):
        if is_status:
            return _status_payload(cfg)

        cycle_dir = cfg.runs_root / eff_cycle_id
        cycle_dir.mkdir(parents=True, exist_ok=True)
        status = "failed"
        reasons: list[str] = []
        error = ""
        pre_predicted: dict[str, Any] = {"mode": mode, "eval_backend": cfg.eval_backend}
        metrics: dict[str, Any] | None = None
        summary: dict[str, Any] = {
            "cycle_id": eff_cycle_id,
            "mode": mode,
            "eval_backend": cfg.eval_backend,
            "started_at_utc": utc_now_iso(),
        }

        try:
            if mode == "mine":
                curation = curate_cycle_data(cfg, cycle_dir)
                summary["curation"] = curation
                if curation.get("ok"):
                    status = "mine_ok"
                else:
                    status = "failed"
                    error = str(curation.get("error") or "mine failed")
            elif mode == "eval":
                gate = run_eval_gate(
                    cfg,
                    cycle_id=eff_cycle_id,
                    bundle_id=bundle_id,
                    candidate_thresholds=candidate_thresholds,
                    out_path=cycle_dir / "gate_verdict.json",
                )
                summary["gate"] = gate
                summary["anchor_suites"] = list(gate.get("suite_names") or [])
                status = str(gate["status"])
                reasons = list(gate.get("reasons") or [])
                metrics = gate.get("metrics")
            elif mode in ("dry-run", "auto", "calibrate", "train"):
                summary["health"] = collect_live_health(cfg)
                curation = curate_cycle_data(cfg, cycle_dir)
                summary["curation"] = curation
                if not curation.get("ok"):
                    status = "failed"
                    error = str(curation.get("error") or "curation failed")
                else:
                    replay_counts = dict(curation.get("replay_counts") or {})
                    action = route_cycle_action(curation, replay_counts, cfg)
                    summary["routed_action"] = action
                    pre_predicted["action"] = action
                    if mode == "dry-run":
                        status = "dry_run"
                    elif mode == "calibrate" or action == "calibrate_only":
                        summary["anchor_suites"] = list(cfg.anchor_suite_files.keys())
                        summary["calibration_mode"] = "read_only_recommendation"
                        status = "calibrate_only"
                    elif mode == "train" or action == "retrain":
                        train_res = run_training_stage(
                            cfg,
                            cycle_dir=cycle_dir,
                            train_data=Path(curation["train_path"]),
                            dry_run=dry_run_train,
                        )
                        summary["train"] = train_res
                        status = str(train_res.get("status") or "failed")
                        if not train_res.get("ok"):
                            error = str(train_res.get("error") or "train failed")
                    else:
                        status = "insufficient_data"
            else:
                status = "failed"
                error = f"unknown mode: {mode}"
        except Exception as exc:
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"

        finished_at = utc_now_iso()
        failure_tag, top_k, mem_err = finalize_cycle_memory(
            cfg.sim_memory_path,
            cfg.lineage_state_path,
            cycle_id=eff_cycle_id,
            status=status,
            reasons=reasons,
            error=error,
            pre_predicted=pre_predicted,
            finished_at=finished_at,
            metrics=metrics,
        )
        summary.update(
            {
                "status": status,
                "failure_tag": failure_tag,
                "reasons": reasons,
                "error": error,
                "top_problems": top_k,
                "memory_error": mem_err,
                "finished_at_utc": finished_at,
                "ok": status in ("eval_pass", "dry_run", "mine_ok", "calibrate_only", "insufficient_data", "trained", "promoted"),
            }
        )
        atomic_write_json(cycle_dir / "summary.json", summary)
        return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="domstep RSI cycle orchestrator (mrp_rsi)")
    parser.add_argument(
        "--mode",
        choices=("auto", "dry-run", "mine", "calibrate", "eval", "train", "status"),
        default="auto",
    )
    parser.add_argument("--runs-root", type=Path, default=None)
    parser.add_argument("--ledger-dir", type=Path, default=None)
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--holdout-jsonl", type=Path, default=None)
    parser.add_argument("--domstep-bin", type=Path, default=None)
    parser.add_argument("--bundle-id", default=None)
    parser.add_argument("--cycle-id", default=None)
    parser.add_argument("--allow-volatile-bin", action="store_true")
    parser.add_argument("--run-train", action="store_true", help="actually execute trainer instead of dry-run plan")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = DomstepRsiConfig()
    if args.runs_root is not None:
        cfg.runs_root = args.runs_root
    if args.ledger_dir is not None:
        cfg.ledger_dir = args.ledger_dir
    if args.bundle_dir is not None:
        cfg.bundle_dir = args.bundle_dir
    if args.holdout_jsonl is not None:
        cfg.holdout_eval_jsonl = args.holdout_jsonl
        cfg.anchor_suite_files = {"certify_v2_clean": args.holdout_jsonl}
    if args.domstep_bin is not None:
        cfg.domstep_bin = args.domstep_bin
    try:
        out = run_cycle(
            cfg,
            mode=args.mode,
            allow_volatile_bin=args.allow_volatile_bin,
            cycle_id=args.cycle_id,
            bundle_id=args.bundle_id,
            dry_run_train=not args.run_train,
        )
    except Exception as exc:
        print(json.dumps({"ok": False, "status": "preflight_failed", "error": str(exc)}, indent=2))
        return 2
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
