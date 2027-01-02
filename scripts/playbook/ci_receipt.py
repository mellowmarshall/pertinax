#!/usr/bin/env python3
"""Playbook CI receipt assembly and `playbook ci-probes` capture for Pertinax."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from evidence import build_receipt, write_receipt


def ci_tier_spec(
    selected_suites: list[str],
    ci_checks: list[dict[str, Any]],
    decl: dict[str, Any],
) -> tuple[str, int]:
    """Return `(metric_key, max_ms)` from the planned tier, never from measured duration."""
    ci_cfg = decl.get("ci", {})
    has_tier2 = bool(selected_suites) or any(not c.get("always") for c in ci_checks)
    if has_tier2:
        return "tier2Ms", int(ci_cfg.get("maxTier2Ms", 180_000))
    return "tier1Ms", int(ci_cfg.get("maxTier1Ms", 60_000))


def _run_tag(job_id: str | None) -> str:
    raw = os.environ.get("PERTINAX_CI_RUN_ID", "").strip() or (job_id or "local")
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in raw)
    return safe[:64] or "local"


def stage_cache_path(evidence_dir: Path, name: str, job_id: str | None) -> Path:
    return evidence_dir / f".{name}.{_run_tag(job_id)}.json"


def write_stage_cache(
    evidence_dir: Path,
    name: str,
    tree: str,
    job_id: str | None,
    payload: dict[str, Any],
) -> None:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    target = stage_cache_path(evidence_dir, name, job_id)
    tmp = evidence_dir / f".{name}.{_run_tag(job_id)}.tmp.{os.getpid()}"
    data = {"tree": tree, "jobId": job_id, "runTag": _run_tag(job_id), **payload}
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, target)


def _read_verified_stage_cache(path: Path, tree: str, job_id: str | None) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    expected_tag = _run_tag(job_id)
    if (
        data.get("tree") != tree
        or data.get("jobId") != job_id
        or data.get("runTag") != expected_tag
    ):
        raise ValueError(
            f"stale stage fragment {path.name}: expected tree={tree} job={job_id} run={expected_tag}, "
            f"found tree={data.get('tree')} job={data.get('jobId')} run={data.get('runTag')}"
        )
    return data


def _collect_probes(root: Path, decl: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    if not decl.get("ci", {}).get("probes"):
        return [], True
    try:
        proc = subprocess.run(
            ["playbook", "ci-probes", "--json"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"playbook ci-probes failed to run: {exc}", file=sys.stderr)
        return [], False
    if proc.returncode != 0:
        print(proc.stderr or proc.stdout, file=sys.stderr)
        return [], False
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        print(f"playbook ci-probes returned invalid JSON: {exc}", file=sys.stderr)
        return [], False
    probes = parsed.get("probes")
    if not isinstance(probes, list):
        return [], False
    return probes, bool(parsed.get("ok", True))


def write_ci_receipt(
    root: Path,
    decl: dict[str, Any],
    tree: str,
    job_id: str | None,
    evidence_dir: Path,
    selected_suites: list[str],
    contracts_ok: bool,
    ci_checks: list[dict[str, Any]],
    setup_ms: int,
    test_ms: int,
    wall_ms: int,
    changed_files: list[str] | None = None,
) -> int:
    ci_cfg = decl.get("ci", {})
    parallel = max(1, int(ci_cfg.get("parallel", 1)))
    tier_key, max_tier_ms = ci_tier_spec(selected_suites, ci_checks, decl)
    sum_ms = sum(int(c["durationMs"]) for c in ci_checks)
    max_ms = max((int(c["durationMs"]) for c in ci_checks), default=1)
    reported_ms = max(max(1, wall_ms), max_ms, math.ceil(sum_ms / parallel))
    tier_ok = reported_ms <= max_tier_ms
    if not tier_ok:
        print(
            f"ci wall duration {reported_ms}ms exceeded declared {tier_key} ceiling {max_tier_ms}ms",
            file=sys.stderr,
        )
    probes, probes_ok = _collect_probes(root, decl)
    extra: dict[str, Any] = {}
    if probes:
        extra["probes"] = probes
    if changed_files is not None:
        extra["changedFiles"] = changed_files
    ci_rcpt = build_receipt(
        section="ci",
        tree=tree,
        job_id=job_id,
        checks=ci_checks,
        duration_ms=reported_ms,
        summary=(
            f"suites={','.join(selected_suites) or 'none'} "
            f"contracts={'pass' if contracts_ok else 'fail'} "
            f"probes={len(probes)}"
        ),
        measurements={
            "setupMs": setup_ms,
            "testMs": test_ms,
            "selectedSuites": selected_suites,
            tier_key: reported_ms,
        },
        extra=extra,
        force_fail=(not probes_ok) or (not tier_ok),
    )
    write_receipt(evidence_dir, "ci", ci_rcpt)
    return 0 if (contracts_ok and ci_rcpt["status"] == "pass") else 1


def assemble_ci_receipt(
    root: Path,
    decl: dict[str, Any],
    tree: str,
    job_id: str | None,
    evidence_dir: Path,
    selected_json: str,
    wall_ms: int,
) -> int:
    sel = json.loads(selected_json)
    selected_suites: list[str] = [str(s) for s in sel.get("suites", [])]
    suite_inputs = sel.get("suiteInputs") if isinstance(sel.get("suiteInputs"), dict) else {}
    raw_changed = sel.get("changedFiles")
    changed_files = (
        [str(p) for p in raw_changed if isinstance(p, str)]
        if isinstance(raw_changed, list)
        else None
    )
    contracts_path = stage_cache_path(evidence_dir, "contracts", job_id)
    contracts_data = _read_verified_stage_cache(contracts_path, tree, job_id)
    contracts_ok = bool(contracts_data["ok"])
    contracts_checks: list[dict[str, Any]] = list(contracts_data["checks"])
    ci_checks: list[dict[str, Any]] = []
    setup_ms = 0
    test_ms = sum(int(c["durationMs"]) for c in contracts_checks)
    stage_files = [contracts_path]

    for suite in selected_suites:
        suite_path = stage_cache_path(evidence_dir, f"suite-{suite}", job_id)
        stage_files.append(suite_path)
        suite_data = _read_verified_stage_cache(suite_path, tree, job_id)
        chk = dict(suite_data["check"])
        if isinstance(suite_inputs.get(suite), list):
            chk["inputs"] = [str(p) for p in suite_inputs[suite]]
        ci_checks.append(chk)
        setup_ms += int(suite_data["setupMs"])
        test_ms += int(suite_data["testMs"])
    ci_checks.extend(contracts_checks)

    try:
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
    finally:
        for stage_file in stage_files:
            try:
                stage_file.unlink()
            except FileNotFoundError:
                pass
