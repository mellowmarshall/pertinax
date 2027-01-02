#!/usr/bin/env python3
"""Playbook check runner and `playbook-evidence/v1` emitter for Pertinax."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
SHIP_DIR = SCRIPT_DIR.parent / "ship"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(SHIP_DIR) not in sys.path:
    sys.path.insert(0, str(SHIP_DIR))

from ci_receipt import assemble_ci_receipt, write_ci_receipt, write_stage_cache
from ci_select import ALL_SUITES, RUST_TOOLS_INPUTS, SUITE_INPUTS
from evidence import collect_size_receipt, head_tree_sha, run_timed, write_receipt
from tools_receipt import cargo_env, collect_tools_receipt

E2E_PROOF_MAP: dict[str, str] = {
    "test_user_flows.TestPertinaxUserFlows.test_voice_launcher_real_binary_control_flow": "voice:launcher_real_binary",
    "test_user_flows.TestPertinaxUserFlows.test_voice_fallback_real_http_roundtrip": "voice:fallback_http_roundtrip",
    "test_user_flows.TestPertinaxUserFlows.test_voice_launcher_fail_fast_propagates_llm_error": "voice:launcher_fail_fast",
    "test_user_flows.TestPertinaxUserFlows.test_mcp_stdio_real_binary_protocol_and_ledger": "mcp:stdio_protocol_and_ledger",
    "test_user_flows.TestPertinaxUserFlows.test_panel_overlay_real_binary_ipc_and_stop_latch": "panel:overlay_cli_and_stop_latch",
    "test_user_flows.TestPertinaxUserFlows.test_panel_real_gtk3_xvfb_roundtrip": "panel:real_gtk3_xvfb_roundtrip",
    "test_user_flows.TestPertinaxUserFlows.test_native_servers_cli_fail_closed": "servers:cli_fail_closed",
}

E2E_RUNNER_CODE = """
import json, pathlib, sys, unittest

class ProofResult(unittest.TextTestResult):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.passed_ids = []
    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed_ids.append(test.id())

suite = unittest.TestLoader().discover(sys.argv[1], pattern="test_*.py")
res = unittest.TextTestRunner(verbosity=2, resultclass=ProofResult).run(suite)
pathlib.Path(sys.argv[2]).write_text(
    json.dumps({"passed": res.passed_ids, "testsRun": res.testsRun}),
    encoding="utf-8",
)
sys.exit(0 if (res.wasSuccessful() and res.testsRun > 0) else 1)
"""

MRP_RSI_RUNNER_CODE = """
import json, pathlib, sys

root = pathlib.Path(sys.argv[1])
base_ref = sys.argv[2] or None
tree = sys.argv[3]
job_id = sys.argv[4] or None
lib = pathlib.Path.home() / ".local" / "lib" / "mrp-rsi"
sys.path.insert(0, str(lib))
from mrp_rsi.auditor import collect_rsi_evidence

rcpt = collect_rsi_evidence(root, manifest_rel="rsi.json", base_ref=base_ref, tree=tree, job_id=job_id)
print(json.dumps(rcpt))
sys.exit(0 if rcpt.get("status") == "pass" else 1)
"""


def _select_from_git(root: Path, base_ref: str | None) -> dict[str, Any]:
    cmd = [sys.executable, "-B", "scripts/ship/ci_select.py"]
    if base_ref:
        cmd.extend(["--base", base_ref])
    proc = subprocess.run(
        cmd, cwd=str(root), capture_output=True, text=True, timeout=30, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"ci_select.py exited {proc.returncode}")
    return json.loads(proc.stdout)


def _emit_failure(out: str, err: str) -> None:
    if out.strip():
        print(out.strip(), file=sys.stderr)
    if err.strip():
        print(err.strip(), file=sys.stderr)


def _run_rust_tests(root: Path, data_root: str) -> tuple[dict[str, Any], int, int]:
    env = cargo_env(data_root, "ci")
    build_item, b_out, b_err = run_timed(
        "compile-tests", ["cargo", "test", "--no-run", "--locked"], root, env
    )
    if build_item["status"] != "pass":
        _emit_failure(b_out, b_err)
        return (
            {
                "name": "rust-tests",
                "status": "fail",
                "durationMs": build_item["durationMs"],
                "detail": build_item.get("detail", "cargo test --no-run failed"),
                "inputs": list(SUITE_INPUTS["rust-tests"]),
                "substeps": [build_item],
            },
            int(build_item["durationMs"]),
            0,
        )
    run_item, r_out, r_err = run_timed("exec-tests", ["cargo", "test", "--locked"], root, env)
    if run_item["status"] != "pass":
        _emit_failure(r_out, r_err)
    total_ms = int(build_item["durationMs"]) + int(run_item["durationMs"])
    check: dict[str, Any] = {
        "name": "rust-tests",
        "status": run_item["status"],
        "durationMs": total_ms,
        "inputs": list(SUITE_INPUTS["rust-tests"]),
        "substeps": [build_item, run_item],
    }
    if run_item["status"] != "pass" and "detail" in run_item:
        check["detail"] = run_item["detail"]
    return check, int(build_item["durationMs"]), int(run_item["durationMs"])


def _run_unittest_suite(
    name: str, cmd: list[str], root: Path
) -> tuple[dict[str, Any], int, int]:
    item, out, err = run_timed(name, cmd, root, timeout_s=120)
    if item["status"] != "pass":
        _emit_failure(out, err)
    item["inputs"] = list(SUITE_INPUTS[name])
    return item, 0, int(item["durationMs"])


def _build_pertinax_bin(
    root: Path, data_root: str
) -> tuple[dict[str, str], Path, dict[str, Any]]:
    env = cargo_env(data_root, "ci")
    build_item, b_out, b_err = run_timed(
        "build-pertinax", ["cargo", "build", "--locked"], root, env
    )
    if build_item["status"] != "pass":
        _emit_failure(b_out, b_err)
    return env, Path(env["CARGO_TARGET_DIR"]) / "debug" / "pertinax", build_item


def _run_rsi_suite(
    root: Path, data_root: str, tree: str, job_id: str | None, base_ref: str | None
) -> tuple[dict[str, Any], int, int]:
    py = sys.executable
    mrp_rsi_root = Path.home() / ".local" / "lib" / "mrp-rsi"
    has_mrp_rsi = (mrp_rsi_root / "mrp_rsi" / "auditor.py").is_file() or (
        importlib.util.find_spec("mrp_rsi") is not None
    )
    if not (root / "rsi.json").is_file() or not has_mrp_rsi:
        detail = "mrp-rsi is required to run rsi-tests (not found on PYTHONPATH or ~/.local/lib/mrp-rsi)"
        print(detail, file=sys.stderr)
        return (
            {
                "name": "rsi-tests",
                "status": "fail",
                "durationMs": 1,
                "detail": detail,
                "inputs": list(SUITE_INPUTS["rsi-tests"]),
            },
            0,
            1,
        )
    env, bin_path, build_item = _build_pertinax_bin(root, data_root)
    setup_ms = int(build_item["durationMs"])
    if build_item["status"] != "pass":
        return (
            {
                "name": "rsi-tests",
                "status": "fail",
                "durationMs": setup_ms,
                "detail": build_item.get("detail", "cargo build failed"),
                "inputs": list(SUITE_INPUTS["rsi-tests"]),
                "substeps": [build_item],
            },
            setup_ms,
            0,
        )
    item, out, err = run_timed(
        "rsi-tests",
        [py, "-B", "-c", MRP_RSI_RUNNER_CODE, str(root), base_ref or "", tree, job_id or ""],
        root,
        extra_env={**env, "PERTINAX_BIN": str(bin_path)},
        timeout_s=120,
    )
    if item["status"] != "pass":
        _emit_failure(out, err)
    test_ms = int(item["durationMs"])
    item["inputs"] = list(SUITE_INPUTS["rsi-tests"])
    item["durationMs"] = setup_ms + test_ms
    return item, setup_ms, test_ms


def _run_e2e_flows(root: Path, data_root: str) -> tuple[dict[str, Any], int, int]:
    env, bin_path, build_item = _build_pertinax_bin(root, data_root)
    if build_item["status"] != "pass":
        return (
            {
                "name": "e2e-flows",
                "status": "fail",
                "durationMs": build_item["durationMs"],
                "detail": build_item.get("detail", "cargo build failed"),
                "inputs": list(SUITE_INPUTS["e2e-flows"]),
                "substeps": [build_item],
            },
            int(build_item["durationMs"]),
            0,
        )
    with tempfile.TemporaryDirectory(prefix="pertinax-e2e-proofs-") as tmp_dir:
        proofs_file = Path(tmp_dir) / "proofs.json"
        walk_item, w_out, w_err = run_timed(
            "e2e-walks",
            [
                sys.executable,
                "-B",
                "-c",
                E2E_RUNNER_CODE,
                str(root / "tests" / "e2e"),
                str(proofs_file),
            ],
            root,
            extra_env={**env, "PERTINAX_BIN": str(bin_path)},
            timeout_s=120,
        )
        ok = walk_item["status"] == "pass"
        passed_ids: list[str] = []
        if not ok:
            _emit_failure(w_out, w_err)
        else:
            try:
                parsed = json.loads(proofs_file.read_text(encoding="utf-8"))
                raw_passed = parsed.get("passed")
                if not isinstance(raw_passed, list) or int(parsed.get("testsRun", 0)) <= 0:
                    raise ValueError("proof manifest empty or malformed")
                passed_ids = [str(m) for m in raw_passed]
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                ok = False
                walk_item["status"] = "fail"
                walk_item["detail"] = f"missing or invalid e2e proof manifest: {exc}"[:240]
                print(walk_item["detail"], file=sys.stderr)

    proofs = sorted({E2E_PROOF_MAP[tid] for tid in passed_ids if tid in E2E_PROOF_MAP})
    walk_ms = int(walk_item["durationMs"])
    total_ms = int(build_item["durationMs"]) + walk_ms
    check: dict[str, Any] = {
        "name": "e2e-flows",
        "status": "pass" if ok else "fail",
        "durationMs": total_ms,
        "inputs": list(SUITE_INPUTS["e2e-flows"]),
        "substeps": [build_item, walk_item],
        "proofs": proofs,
    }
    if not ok and "detail" in walk_item:
        check["detail"] = walk_item["detail"]
    return check, int(build_item["durationMs"]), walk_ms


def _run_suite(
    name: str,
    root: Path,
    data_root: str,
    tree: str,
    job_id: str | None,
    base_ref: str | None,
) -> tuple[dict[str, Any], int, int]:
    py = sys.executable
    if name == "rust-tests":
        return _run_rust_tests(root, data_root)
    if name == "voice-tests":
        return _run_unittest_suite(
            name, [py, "-B", "-m", "unittest", "voice/test_voice_stt.py"], root
        )
    if name == "panel-tests":
        return _run_unittest_suite(
            name, [py, "-B", "-m", "unittest", "discover", "-s", "panel", "-p", "test_*.py"], root
        )
    if name == "rsi-tests":
        return _run_rsi_suite(root, data_root, tree, job_id, base_ref)
    if name == "picker-tests":
        return _run_unittest_suite(
            name, [py, "-B", "-m", "unittest", "picker/test_picker_pure.py"], root
        )
    if name == "e2e-flows":
        return _run_e2e_flows(root, data_root)
    raise ValueError(f"unknown suite: {name}")


def _run_contracts_bundle(
    root: Path,
    decl: dict[str, Any],
    tree: str,
    job_id: str | None,
    evidence_dir: Path,
    pr_body_path: str | None,
    data_root: str,
    tool_checks: list[str],
    rust_tool_inputs: list[str] | None = None,
) -> tuple[bool, list[dict[str, Any]]]:
    size_rcpt = collect_size_receipt(root, decl, tree, job_id, pr_body_path)
    write_receipt(evidence_dir, "size", size_rcpt)

    tools_rcpt, always_tool_checks, rust_tool_checks = collect_tools_receipt(
        root, tree, job_id, data_root, tool_checks
    )
    write_receipt(evidence_dir, "tools", tools_rcpt)

    always_ms = max(1, sum(int(c["durationMs"]) for c in always_tool_checks))
    always_bad = [c for c in always_tool_checks if c["status"] != "pass"]
    always_item: dict[str, Any] = {
        "name": "playbook-tools",
        "status": "pass" if not always_bad else "fail",
        "durationMs": always_ms,
        "always": True,
    }
    if always_bad:
        always_item["detail"] = str(always_bad[0].get("detail") or always_bad[0]["name"])[:240]

    ci_checks: list[dict[str, Any]] = [
        {
            "name": "playbook-size",
            "status": size_rcpt["status"],
            "durationMs": int(size_rcpt["durationMs"]),
            "always": True,
        },
        always_item,
    ]
    if "rust-tools" in tool_checks and rust_tool_checks:
        rust_ms = max(1, sum(int(c["durationMs"]) for c in rust_tool_checks))
        rust_bad = [c for c in rust_tool_checks if c["status"] != "pass"]
        rust_item: dict[str, Any] = {
            "name": "rust-tools",
            "status": "pass" if not rust_bad else "fail",
            "durationMs": rust_ms,
            "inputs": list(rust_tool_inputs or RUST_TOOLS_INPUTS),
            "substeps": rust_tool_checks,
        }
        if rust_bad:
            rust_item["detail"] = str(rust_bad[0].get("detail") or rust_bad[0]["name"])[:240]
        ci_checks.append(rust_item)

    ok = size_rcpt["status"] == "pass" and tools_rcpt["status"] == "pass"
    return ok, ci_checks


def _install_signal_handlers() -> None:
    def _handle(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)


def main(argv: list[str] | None = None) -> int:
    _install_signal_handlers()
    parser = argparse.ArgumentParser(description="Run Pertinax Playbook checks and emit receipts.")
    parser.add_argument("--root", default=".", help="Repository root (default: .)")
    parser.add_argument("--pr-body", default=None, help="Optional PR body markdown file path")
    parser.add_argument(
        "--data-root",
        default=os.environ.get("SHIP_QUEUE_DATA_ROOT", "/tmp/pertinax-ci"),
        help="Cache/target root directory",
    )
    parser.add_argument("--base-ref", default=None, help="Base git ref passed to ci_select.py")
    parser.add_argument(
        "--contracts-only", action="store_true", help="Emit size and tools receipts only"
    )
    parser.add_argument(
        "--suite",
        choices=ALL_SUITES,
        default=None,
        help="Run one named CI suite and cache its receipt fragment",
    )
    parser.add_argument(
        "--assemble-ci",
        action="store_true",
        help="Assemble ci.json from cached suite and contract fragments",
    )
    parser.add_argument("--selected-json", default=None, help="Selection JSON from ci_select.py")
    parser.add_argument("--wall-ms", type=int, default=1, help="Measured wall duration in ms")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    decl = json.loads((root / "playbook.json").read_text(encoding="utf-8"))
    evidence_env = os.environ.get("PLAYBOOK_EVIDENCE_DIR", "").strip()
    evidence_dir = (
        Path(evidence_env)
        if evidence_env
        else root / str(decl.get("evidenceDir", ".playbook/evidence"))
    )
    job_id = os.environ.get("PLAYBOOK_EVIDENCE_JOB", "").strip() or None
    tree = head_tree_sha(root)
    effective_base = args.base_ref or os.environ.get("PLAYBOOK_BASE") or "origin/main"

    if args.suite:
        check, setup_ms, test_ms = _run_suite(
            args.suite, root, args.data_root, tree, job_id, effective_base
        )
        write_stage_cache(
            evidence_dir,
            f"suite-{args.suite}",
            tree,
            job_id,
            {"check": check, "setupMs": setup_ms, "testMs": test_ms},
        )
        return 0 if check["status"] == "pass" else 1

    if args.assemble_ci:
        if not args.selected_json:
            print("--assemble-ci requires --selected-json", file=sys.stderr)
            return 2
        return assemble_ci_receipt(
            root=root,
            decl=decl,
            tree=tree,
            job_id=job_id,
            evidence_dir=evidence_dir,
            selected_json=args.selected_json,
            wall_ms=int(args.wall_ms),
        )

    sel = _select_from_git(root, effective_base)
    tool_checks = (
        [str(x) for x in sel.get("toolChecks", [])]
        if isinstance(sel.get("toolChecks"), list)
        else []
    )
    tool_inputs = sel.get("toolInputs") if isinstance(sel.get("toolInputs"), dict) else {}
    raw_rust_inputs = tool_inputs.get("rust-tools")
    rust_tool_inputs = (
        [str(x) for x in raw_rust_inputs] if isinstance(raw_rust_inputs, list) else None
    )

    if args.contracts_only:
        ok, checks = _run_contracts_bundle(
            root,
            decl,
            tree,
            job_id,
            evidence_dir,
            args.pr_body,
            args.data_root,
            tool_checks,
            rust_tool_inputs,
        )
        write_stage_cache(evidence_dir, "contracts", tree, job_id, {"ok": ok, "checks": checks})
        return 0 if ok else 1

    t_all = time.monotonic()
    selected_suites = (
        [str(s) for s in sel.get("suites", [])] if isinstance(sel.get("suites"), list) else []
    )
    suite_inputs = sel.get("suiteInputs") if isinstance(sel.get("suiteInputs"), dict) else {}
    ci_checks: list[dict[str, Any]] = []
    setup_ms = 0
    test_ms = 0
    for suite in selected_suites:
        chk, s_ms, t_ms = _run_suite(suite, root, args.data_root, tree, job_id, effective_base)
        if isinstance(suite_inputs.get(suite), list):
            chk["inputs"] = [str(p) for p in suite_inputs[suite]]
        ci_checks.append(chk)
        setup_ms += s_ms
        test_ms += t_ms
    contracts_ok, contracts_checks = _run_contracts_bundle(
        root,
        decl,
        tree,
        job_id,
        evidence_dir,
        args.pr_body,
        args.data_root,
        tool_checks,
        rust_tool_inputs,
    )
    ci_checks.extend(contracts_checks)
    test_ms += sum(int(c["durationMs"]) for c in contracts_checks)
    wall_ms = max(1, round((time.monotonic() - t_all) * 1000))
    raw_changed = sel.get("changedFiles")
    changed_files = (
        [str(p) for p in raw_changed if isinstance(p, str)]
        if isinstance(raw_changed, list)
        else None
    )
    return write_ci_receipt(
        root,
        decl,
        tree,
        job_id,
        evidence_dir,
        selected_suites,
        contracts_ok,
        ci_checks,
        setup_ms,
        test_ms,
        wall_ms,
        changed_files=changed_files,
    )


if __name__ == "__main__":
    sys.exit(main())
