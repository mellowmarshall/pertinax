#!/usr/bin/env python3
"""Tools receipt collector (shellcheck, deadcode, ruff, clippy, cargo-audit)."""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from evidence import build_receipt, run_timed


def cargo_env(data_root: str, bucket: str) -> dict[str, str]:
    override = os.environ.get("CARGO_TARGET_DIR", "").strip()
    target_dir = (
        f"{override}/pertinax/{bucket}"
        if override
        else f"{data_root}/pertinax/cargo-target/{bucket}"
    )
    return {"CARGO_TARGET_DIR": target_dir}


def _run_tool_steps(
    root: Path,
    steps: list[tuple[str, list[str], dict[str, str] | None]],
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for name, cmd, extra_env in steps:
        item, out, err = run_timed(name, cmd, root, extra_env)
        checks.append(item)
        if item["status"] != "pass":
            print(f"[tools:{name}] FAILED", file=sys.stderr)
            if out.strip():
                print(out.strip(), file=sys.stderr)
            if err.strip():
                print(err.strip(), file=sys.stderr)
    return checks


def _ruff_cmd() -> list[str]:
    if shutil.which("uv"):
        return [
            "uv",
            "--no-config",
            "tool",
            "run",
            "ruff@0.15.12",
            "check",
            "--no-cache",
            "--select",
            "F,E9",
            ".",
        ]
    return ["ruff", "check", "--no-cache", "--select", "F,E9", "."]


def collect_tools_receipt(
    root: Path,
    tree: str,
    job_id: str | None,
    data_root: str,
    tool_checks: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run always-on and diff-scoped static tools, returning receipt + check groups."""
    t0 = time.monotonic()
    py = sys.executable
    always_steps: list[tuple[str, list[str], dict[str, str] | None]] = [
        ("shellcheck", ["bash", "scripts/lint/shell.sh"], None),
        ("deadcode", [py, "-B", "scripts/lint/deadcode.py"], None),
        ("ruff", _ruff_cmd(), None),
    ]
    always_checks = _run_tool_steps(root, always_steps)

    rust_checks: list[dict[str, Any]] = []
    if "rust-tools" in tool_checks:
        env = cargo_env(data_root, "tools")
        rust_steps: list[tuple[str, list[str], dict[str, str] | None]] = [
            ("clippy", ["cargo", "clippy", "--all-targets", "--locked", "--", "-D", "warnings"], env),
            ("cargo-audit", ["cargo", "audit", "--deny", "warnings"], None),
        ]
        rust_checks = _run_tool_steps(root, rust_steps)

    checks = [*always_checks, *rust_checks]
    total_ms = max(1, round((time.monotonic() - t0) * 1000))
    passed = sum(1 for c in checks if c["status"] == "pass")
    receipt = build_receipt(
        section="tools",
        tree=tree,
        job_id=job_id,
        checks=checks,
        duration_ms=total_ms,
        summary=f"{passed}/{len(checks)} tool check(s) passed",
        measurements={
            "totalChecks": len(checks),
            "passedChecks": passed,
            "selectedToolGroups": list(tool_checks),
        },
    )
    return receipt, always_checks, rust_checks
