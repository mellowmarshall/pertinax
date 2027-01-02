"""Unit and integration proof tests for pertinax mrp_rsi integration."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_MRP_RSI_ROOT = Path.home() / ".local" / "lib" / "mrp-rsi"
if _MRP_RSI_ROOT.is_dir() and str(_MRP_RSI_ROOT) not in sys.path:
    sys.path.insert(0, str(_MRP_RSI_ROOT))

from mrp_rsi import SIM_REQUIRED_KEYS  # noqa: E402
from mrp_rsi.holdout_ledger import (  # noqa: E402
    can_test_holdout_candidate,
    record_holdout_candidate_test,
    reset_holdout_candidates_on_promotion,
)
from mrp_rsi.locks_and_io import rsi_cycle_guard  # noqa: E402

from rsi.pertinax_rsi_config import (  # noqa: E402
    PertinaxRsiConfig,
    GEN0_ANCHOR_METRICS,
    GEN0_ANCHOR_THRESHOLDS,
    HOLDOUT_LEDGER_SCHEMA,
    load_pertinax_rsi_manifest,
)
from rsi.pertinax_rsi_curate import canonicalize_origin, curate_cycle_data  # noqa: E402
from rsi.pertinax_rsi_cycle import check_canary_drift_plugin, classify_picker_fallbacks, run_cycle  # noqa: E402
from rsi.pertinax_rsi_gate import run_eval_gate  # noqa: E402
from mrp_rsi.freeze import evaluate_canary_drift, is_promotions_frozen  # noqa: E402
from mrp_rsi.plugins import invoke_step_plugin, resolve_step_plugin  # noqa: E402
from mrp_rsi.promote import atomic_promote_symlink_with_rollback  # noqa: E402
from rsi.pertinax_rsi_memory import (  # noqa: E402
    load_sim_memory,
    record_cycle_entry,
    summarize_problem_counts,
)
from rsi.pertinax_rsi_promote import (  # noqa: E402
    fit_continuous_thresholds,
    promote_calibration_fastpath,
)
from rsi.pertinax_rsi_stats import (  # noqa: E402
    check_anchor_floors,
    clamp_thresholds_to_gen0,
    evaluate_slice_power,
    verify_thresholds_within_gen0_band,
)


def _resolve_pertinax_bin() -> Path:
    raw = os.environ.get("PERTINAX_BIN", "").strip()
    return Path(raw) if raw else (Path.home() / ".local" / "bin" / "pertinax")


def _make_cfg(tmp: Path, *, pertinax_bin: Path | None = None) -> PertinaxRsiConfig:
    runs_root = tmp / "runs"
    ledger_dir = tmp / "ledger"
    bundle_dir = tmp / "bundles"
    holdout_jsonl = tmp / "holdout.jsonl"
    fit_jsonl = tmp / "fit.jsonl"
    select_jsonl = tmp / "select.jsonl"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(ledger_dir, 0o700)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(bundle_dir, 0o700)
    return PertinaxRsiConfig(
        pertinax_bin=pertinax_bin if pertinax_bin is not None else _resolve_pertinax_bin(),
        ledger_dir=ledger_dir,
        bundle_dir=bundle_dir,
        runs_root=runs_root,
        holdout_eval_jsonl=holdout_jsonl,
        fit_replay_jsonl=fit_jsonl,
        select_replay_jsonl=select_jsonl,
    )


class TestPertinaxRsiHardening(unittest.TestCase):
    def test_missing_pertinax_bin_fails_before_any_cycle_work(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            missing_bin = tmp / "does-not-exist" / "pertinax"
            cfg_missing = _make_cfg(tmp / "m", pertinax_bin=missing_bin)
            with self.assertRaises((FileNotFoundError, RuntimeError, ValueError)):
                run_cycle(cfg_missing, mode="mine", cycle_id="cycle-missing")
            self.assertFalse((cfg_missing.runs_root / "cycle-missing").exists())
            self.assertFalse(cfg_missing.sim_memory_path.exists())

            volatile_bin = tmp / "v" / "target" / "release" / "pertinax"
            volatile_bin.parent.mkdir(parents=True, exist_ok=True)
            volatile_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(volatile_bin, 0o755)
            cfg_volatile = _make_cfg(tmp / "v", pertinax_bin=volatile_bin)
            with self.assertRaises((FileNotFoundError, RuntimeError, ValueError)):
                run_cycle(cfg_volatile, mode="mine", cycle_id="cycle-volatile")
            self.assertFalse((cfg_volatile.runs_root / "cycle-volatile").exists())
            self.assertFalse(cfg_volatile.sim_memory_path.exists())

    def test_missing_pertinax_bin_does_not_block_status_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_cfg(tmp, pertinax_bin=tmp / "missing" / "pertinax")
            out = run_cycle(cfg, mode="status")
            self.assertTrue(out["ok"])
            self.assertEqual(out["mode"], "status")
            self.assertTrue(out["holdout_can_test"])

    def test_rsi_lock_rejects_symlinks_and_does_not_truncate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            lock_path = tmp / ".rsi_cycle.lock"
            lock_path.write_bytes(b"sentinel-keep")
            with rsi_cycle_guard(lock_path, skip_binary_check=True):
                self.assertEqual(lock_path.read_bytes(), b"sentinel-keep")
            self.assertEqual(lock_path.read_bytes(), b"sentinel-keep")

            target = tmp / "victim.txt"
            target.write_bytes(b"untouched")
            sym_lock = tmp / ".symlink.lock"
            os.symlink(target, sym_lock)
            with self.assertRaises((OSError, ValueError)):
                with rsi_cycle_guard(sym_lock, skip_binary_check=True):
                    pass
            self.assertEqual(target.read_bytes(), b"untouched")

    def test_empty_candidate_abstains_do_not_raise_fallback_alert(self) -> None:
        events = [
            {"provider": "tier1-fallback", "abstained": True, "candidates_t1": 0},
            {"provider": "tier1-warming", "abstained": True, "candidates_t1": 0},
            {"provider": "tier1-fallback", "abstained": False, "candidates_t1": 0},
            {"provider": "CPU-ORT", "abstained": False, "candidates_t1": 4},
        ]
        counts = classify_picker_fallbacks(events)
        self.assertEqual(counts["empty_tier1_abstains"], 2)
        self.assertEqual(counts["fallbacks"], 2)
        self.assertEqual(counts["malformed"], 0)


class TestPertinaxRsiPipeline(unittest.TestCase):
    def test_holdout_budget_enforces_cap_and_resets_on_promotion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_cfg(tmp, pertinax_bin=tmp / "never-called-pertinax")
            ok0, _ = can_test_holdout_candidate(
                cfg.holdout_ledger_path,
                max_holdout_candidates=2,
                schema=HOLDOUT_LEDGER_SCHEMA,
            )
            self.assertTrue(ok0)
            record_holdout_candidate_test(
                cfg.holdout_ledger_path,
                "cycle-1",
                max_holdout_candidates=2,
                schema=HOLDOUT_LEDGER_SCHEMA,
            )
            record_holdout_candidate_test(
                cfg.holdout_ledger_path,
                "cycle-2",
                max_holdout_candidates=2,
                schema=HOLDOUT_LEDGER_SCHEMA,
            )
            gate = run_eval_gate(cfg, cycle_id="cycle-3")
            self.assertFalse(gate["passed"])
            self.assertEqual(gate["status"], "holdout_cap_reached")

            reset_holdout_candidates_on_promotion(
                cfg.holdout_ledger_path,
                "bundle:promoted-v2",
                max_holdout_candidates=2,
                schema=HOLDOUT_LEDGER_SCHEMA,
            )
            ok_after, budget = can_test_holdout_candidate(
                cfg.holdout_ledger_path,
                max_holdout_candidates=2,
                schema=HOLDOUT_LEDGER_SCHEMA,
            )
            self.assertTrue(ok_after)
            self.assertEqual(budget["holdout_candidates_tested_since_promotion"], 0)

    def test_curate_blocks_holdout_origin_leaks_and_keeps_human_takeover(self) -> None:
        pertinax_bin = _resolve_pertinax_bin()
        self.assertTrue(pertinax_bin.is_file(), f"missing installed binary: {pertinax_bin}")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_cfg(tmp, pertinax_bin=pertinax_bin)
            day = cfg.ledger_dir / "2026-12-23"
            day.mkdir(parents=True, exist_ok=True)
            os.chmod(day, 0o700)
            steps = day / "steps.jsonl"
            records = [
                {
                    "kind": "human_takeover",
                    "ts_ms": 1000,
                    "run_id": "r1",
                    "step_index": 0,
                    "planned_verb": "click",
                    "planned_query": "View profile",
                    "human_verb": "click",
                    "actions_count": 1,
                    "url": "https://holdout.example/page",
                    "target_ref": "e1",
                    "target_role": "button",
                    "target_name": "Profile",
                    "target_ancestor": "Nav",
                    "candidates": [
                        "e1 button | Profile | Nav | ",
                        "e2 button | Back | Nav | ",
                    ],
                    "bundle_id": "ettin400m-set-v6b-full-s42",
                },
                {
                    "kind": "human_takeover",
                    "ts_ms": 2000,
                    "run_id": "r2",
                    "step_index": 0,
                    "planned_verb": "click",
                    "planned_query": "Open settings",
                    "human_verb": "click",
                    "actions_count": 1,
                    "url": "https://clean.example/home",
                    "target_ref": "e1",
                    "target_role": "button",
                    "target_name": "Settings",
                    "target_ancestor": "Header",
                    "candidates": [
                        "e1 button | Settings | Header | ",
                        "e2 button | Help | Header | ",
                    ],
                    "bundle_id": "ettin400m-set-v6b-full-s42",
                },
            ]
            steps.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            os.chmod(steps, 0o600)
            cfg.holdout_eval_jsonl.write_text(
                json.dumps({"origin": "https://holdout.example", "query": "Unrelated query"}) + "\n",
                encoding="utf-8",
            )

            cycle_dir = cfg.runs_root / "cycle-curate"
            cycle_dir.mkdir(parents=True, exist_ok=True)
            res = curate_cycle_data(cfg, cycle_dir)
            self.assertTrue(res["ok"], res)
            self.assertGreaterEqual(res["holdout_leaks_blocked"], 1)
            self.assertEqual(res["human_takeover_rows"], 1)
            self.assertEqual(res["mine_report"].get("malformed_lines"), 0)

            acc_lines = cfg.accumulated_real_path.read_text(encoding="utf-8").splitlines()
            acc_rows = [json.loads(line) for line in acc_lines if line.strip()]
            origins = {r["origin"] for r in acc_rows}
            self.assertIn("https://clean.example", origins)
            self.assertNotIn("https://holdout.example", origins)

    def test_gen0_anchor_floor_and_bias_clamp_block_drift(self) -> None:
        self.assertEqual(check_anchor_floors(GEN0_ANCHOR_METRICS), [])
        bad_top1 = dict(GEN0_ANCHOR_METRICS, top1=GEN0_ANCHOR_METRICS["top1"] - 0.05)
        self.assertTrue(check_anchor_floors(bad_top1))
        bad_confirm = dict(GEN0_ANCHOR_METRICS, confirm_recall=0.98)
        self.assertTrue(check_anchor_floors(bad_confirm))

        clamped, flags = clamp_thresholds_to_gen0(
            GEN0_ANCHOR_THRESHOLDS,
            {"tau_abs": 0.99, "tau_margin": 0.55, "tau_none": 0.20},
            max_bias_drift=0.25,
        )
        self.assertAlmostEqual(clamped["tau_abs"], GEN0_ANCHOR_THRESHOLDS["tau_abs"] + 0.25, places=6)
        self.assertTrue(flags["tau_abs"])
        self.assertEqual(verify_thresholds_within_gen0_band(clamped, max_drift=0.25), [])
        self.assertTrue(
            verify_thresholds_within_gen0_band(
                {"tau_abs": 0.99, "tau_margin": 0.55, "tau_none": 0.20},
                max_drift=0.25,
            )
        )

        power = evaluate_slice_power({"positives": 5, "samples": 12, "negatives": 7}, min_positives=10)
        self.assertTrue(power["underpowered"])

    def test_calibration_fastpath_continuous_sweep_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_cfg(tmp)
            model_path = tmp / "model.safetensors"
            model_path.write_bytes(b"real-weight-bytes-v1")
            sidecar_path = tmp / "calibration.json"
            prev_bytes = b'{"thresholds": {"tau_abs": 0.62, "tau_margin": 0.55, "tau_none": 0.20}}\n'
            sidecar_path.write_bytes(prev_bytes)

            short = promote_calibration_fastpath(
                cfg,
                cycle_id="c-short",
                model_path=model_path,
                sidecar_path=sidecar_path,
                current_thresholds=GEN0_ANCHOR_THRESHOLDS,
                candidate_thresholds={"tau_abs": 0.70, "tau_margin": 0.50, "tau_none": 0.20},
                replay_counts={"fit": 50, "select": 250},
                smoke_fn=lambda **_: True,
            )
            self.assertFalse(short["promoted"])
            self.assertEqual(short["status"], "insufficient_data")

            swept = fit_continuous_thresholds(
                [
                    {"p_top": 0.92, "margin": 0.60, "correct": True},
                    {"p_top": 0.85, "margin": 0.50, "correct": True},
                    {"p_top": 0.70, "margin": 0.30, "correct": False},
                    {"p_top": 0.60, "margin": 0.20, "correct": False},
                ],
                target_fp=0,
            )
            self.assertTrue(swept["continuous"])
            self.assertEqual(swept["fp"], 0)
            self.assertGreaterEqual(swept["tp"], 2)

            cand = {"tau_abs": 0.70, "tau_margin": 0.50, "tau_none": 0.20}
            rolled = promote_calibration_fastpath(
                cfg,
                cycle_id="c-fail-smoke",
                model_path=model_path,
                sidecar_path=sidecar_path,
                current_thresholds=GEN0_ANCHOR_THRESHOLDS,
                candidate_thresholds=cand,
                replay_counts={"fit": 250, "select": 250},
                smoke_fn=lambda **_: {"passed": False, "error": "smoke failed"},
            )
            self.assertFalse(rolled["promoted"])
            self.assertTrue(rolled["rolled_back"])
            self.assertEqual(sidecar_path.read_bytes(), prev_bytes)

            record_holdout_candidate_test(
                cfg.holdout_ledger_path,
                "cycle-before-calib",
                max_holdout_candidates=2,
                schema=HOLDOUT_LEDGER_SCHEMA,
            )
            ok = promote_calibration_fastpath(
                cfg,
                cycle_id="c-pass-smoke",
                model_path=model_path,
                sidecar_path=sidecar_path,
                current_thresholds=GEN0_ANCHOR_THRESHOLDS,
                candidate_thresholds=cand,
                replay_counts={"fit": 250, "select": 250},
                smoke_fn=lambda **_: {"passed": True},
            )
            self.assertTrue(ok["promoted"])
            self.assertEqual(ok["holdout_budget"]["holdout_candidates_tested_since_promotion"], 0)
            written = json.loads(sidecar_path.read_text(encoding="utf-8"))
            self.assertEqual(written["thresholds"]["tau_abs"], 0.70)

    def test_sim_memory_records_rejects_with_required_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem_path = Path(td) / "sim_memory.json"
            record_cycle_entry(
                mem_path,
                cycle_id="c-rej-1",
                status="gate_reject",
                reasons=["confirm_miss: 1/80 missed"],
                pre_predicted={"target": "cand-1"},
            )
            record_cycle_entry(
                mem_path,
                cycle_id="c-ok-1",
                status="promoted",
                pre_predicted={"target": "cand-2"},
                accepted=True,
            )
            mem = load_sim_memory(mem_path)
            problems = mem["problems"]
            entries = [attempt for group in problems.values() for attempt in group]
            self.assertEqual(len(entries), 2)
            for entry in entries:
                for key in SIM_REQUIRED_KEYS:
                    self.assertIn(key, entry)
            rej = problems["gate:confirm_miss"][0]
            acc = problems["cycle_promote:verified"][0]
            self.assertFalse(rej["accepted"])
            self.assertTrue(rej["missed"])
            self.assertTrue(acc["accepted"])
            top_k = summarize_problem_counts(mem_path, k=5)
            self.assertTrue(any(item["problem_id"] == "gate:confirm_miss" for item in top_k))

    def test_declared_plugins_dispatch_builtin_and_custom(self) -> None:
        manifest = load_pertinax_rsi_manifest(_REPO_ROOT)
        cp = invoke_step_plugin(_REPO_ROOT, manifest, "confidence_bound", 19, 1569)
        self.assertAlmostEqual(cp["upper"], 0.01885, places=4)

        self.assertEqual(
            invoke_step_plugin(_REPO_ROOT, manifest, "group_filter", "https://www.imdb.com/title/tt1"),
            "imdb.com",
        )
        promo_fn, promo_spec = resolve_step_plugin(_REPO_ROOT, manifest, "promote")
        self.assertIs(promo_fn, atomic_promote_symlink_with_rollback)
        self.assertEqual(promo_spec.provider, "symlink_swap")

        with tempfile.TemporaryDirectory() as td:
            cfg = _make_cfg(Path(td))
            drift = check_canary_drift_plugin(cfg, [1.0] * 60, baseline_rate=0.01, current_id="b-bad")
            self.assertTrue(drift["regressed"])
            self.assertTrue(is_promotions_frozen(cfg.freeze_path))
            canary_fn, canary_spec = resolve_step_plugin(_REPO_ROOT, manifest, "canary_freeze")
            self.assertEqual(canary_spec.provider, "confidence_sequence")
            self.assertEqual(canary_fn.func, evaluate_canary_drift)  # type: ignore[attr-defined]

            day = cfg.ledger_dir / "2026-12-23"
            day.mkdir(parents=True, exist_ok=True)
            os.chmod(day, 0o700)
            steps = day / "steps.jsonl"
            steps.write_text(
                json.dumps(
                    {
                        "kind": "human_takeover",
                        "ts_ms": 3000,
                        "run_id": "r-imdb",
                        "step_index": 0,
                        "planned_verb": "click",
                        "planned_query": "Open cast",
                        "human_verb": "click",
                        "actions_count": 1,
                        "url": "https://www.imdb.com/title/tt123",
                        "target_ref": "e1",
                        "target_role": "link",
                        "target_name": "Cast",
                        "target_ancestor": "Nav",
                        "candidates": ["e1 link | Cast | Nav | ", "e2 link | Crew | Nav | "],
                        "bundle_id": "ettin400m-set-v6b-full-s42",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            os.chmod(steps, 0o600)
            cfg.holdout_eval_jsonl.write_text(
                json.dumps({"origin": "imdb", "query": "Unrelated query"}) + "\n",
                encoding="utf-8",
            )
            cdir = cfg.runs_root / "cycle-imdb-guard"
            cdir.mkdir(parents=True, exist_ok=True)
            cur = curate_cycle_data(cfg, cdir)
            self.assertTrue(cur["ok"], cur)
            self.assertGreaterEqual(cur["holdout_leaks_blocked"], 1)
            self.assertEqual(cur["human_takeover_rows"], 0)

    def test_multi_suite_web_and_desktop_gate_single_charge(self) -> None:
        pertinax_bin = _resolve_pertinax_bin()
        self.assertTrue(pertinax_bin.is_file(), f"missing installed binary: {pertinax_bin}")
        self.assertEqual(canonicalize_origin("app://gnome-calculator"), "app://gnome-calculator")
        self.assertEqual(canonicalize_origin("app://org.gnome.Calculator/win"), "app://org.gnome.calculator")

        def _row(query: str, names: list[str], logits: list[float], correct: str | None, *, confirm: bool = False, origin: str = "https://web.example") -> str:
            return json.dumps(
                {
                    "query": query,
                    "verb": "click",
                    "candidates": [
                        {"id": f"e{i}", "role": "button", "name": n, "ancestor": f"Sec {i}", "state": ""}
                        for i, n in enumerate(names)
                    ],
                    "response": {
                        "scores": [],
                        "logits": logits,
                        "model": "ettin400m-set-v6b-full-s42",
                        "latency_ms": 10.0,
                    },
                    "correct": correct,
                    "confirm": confirm,
                    "latency_ms": 10.0,
                    "origin": origin,
                }
            )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_cfg(tmp, pertinax_bin=pertinax_bin)
            cfg.gen0_anchor_thresholds = {"tau_abs": 0.80, "tau_margin": 0.35, "tau_none": 0.20}
            web_suite = tmp / "certify_v2_clean.jsonl"
            desk_suite = tmp / "ubuntu_atspi_test.jsonl"
            desk_bad_suite = tmp / "ubuntu_atspi_bad.jsonl"

            # 220 labeled rows passing accept + 1 confirm row (clopper-pearson upper 95% <= 0.02 when 0/220 wrong)
            web_rows = [_row(f"Open item {i}", [f"Open item {i}", "Cancel"], [6.0, -6.0], "e0") for i in range(220)]
            web_rows.append(_row("Delete account", ["Delete account", "Cancel"], [6.0, -6.0], "e0", confirm=True))
            web_suite.write_text("\n".join(web_rows) + "\n", encoding="utf-8")

            desk_rows = [
                _row(f"Press {i}", [f"Press {i}", "Close"], [6.0, -6.0], "e0", origin="app://gnome-calculator")
                for i in range(20)
            ]
            desk_suite.write_text("\n".join(desk_rows) + "\n", encoding="utf-8")

            desk_bad_rows = [
                _row(f"Press {i}", [f"Press {i}", "Close"], [6.0, -6.0], "e1" if i < 6 else "e0", origin="app://gnome-calculator")
                for i in range(20)
            ]
            desk_bad_suite.write_text("\n".join(desk_bad_rows) + "\n", encoding="utf-8")

            anchor_ok = {
                "top1": 1.0,
                "auto_accept_rate": 0.99,
                "confirm_recall": 1.0,
                "inv_wrong_accept_rate": 1.0,
                "clopper_pearson_upper_95": 0.017,
            }
            cfg.gen0_suite_anchor_metrics = {
                "certify_v2_clean": dict(anchor_ok),
                "ubuntu_atspi_test": dict(anchor_ok),
            }
            cfg.anchor_suite_files = {
                "certify_v2_clean": web_suite,
                "ubuntu_atspi_test": desk_suite,
            }

            # Passing both web + desktop suites charges holdout budget exactly ONCE.
            ok_gate = run_eval_gate(
                cfg,
                cycle_id="c-multi-ok",
                anchor_suite_paths=cfg.anchor_suite_files,
                check_untuned_fallback=False,
            )
            self.assertTrue(ok_gate["passed"], ok_gate)
            self.assertEqual(ok_gate["suite_names"], ["certify_v2_clean", "ubuntu_atspi_test"])
            self.assertEqual(ok_gate["holdout_budget"]["holdout_candidates_tested_since_promotion"], 1)

            # Desktop regression rejects the whole candidate even when web suite passes.
            bad_gate = run_eval_gate(
                cfg,
                cycle_id="c-multi-bad",
                anchor_suite_paths={"certify_v2_clean": web_suite, "ubuntu_atspi_test": desk_bad_suite},
                check_untuned_fallback=False,
            )
            self.assertFalse(bad_gate["passed"], bad_gate)
            self.assertEqual(bad_gate["status"], "gate_reject")
            self.assertTrue(any("ubuntu_atspi_test" in r for r in bad_gate["reasons"]), bad_gate["reasons"])
            self.assertEqual(bad_gate["holdout_budget"]["holdout_candidates_tested_since_promotion"], 2)


if __name__ == "__main__":
    unittest.main()
