#!/usr/bin/env python3
"""Adaptive CI diff selector and Playbook ci-probes planner for Pertinax."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True

ALL_SUITES = (
    "rust-tests",
    "voice-tests",
    "panel-tests",
    "rsi-tests",
    "picker-tests",
    "e2e-flows",
)
FULL_INPUTS = (
    "Cargo.toml",
    "Cargo.lock",
    "build.rs",
    "rust-toolchain.toml",
    ".cargo/config.toml",
    ".ship-queue.conf",
    "scripts/ship/",
    "scripts/playbook/",
)
RUST_TESTS_INPUTS = ("src/", "native/", "tests/fixtures/") + FULL_INPUTS
VOICE_TESTS_INPUTS = ("voice/",) + FULL_INPUTS
PANEL_TESTS_INPUTS = ("panel/",) + FULL_INPUTS
RSI_TESTS_INPUTS = ("rsi/", "rsi.json") + FULL_INPUTS
PICKER_TESTS_INPUTS = ("picker/",) + FULL_INPUTS
E2E_FLOWS_INPUTS = (
    "src/",
    "voice/",
    "panel/",
    "native/",
    "tests/e2e/",
) + FULL_INPUTS
RUST_TOOLS_INPUTS = ("src/", "native/") + FULL_INPUTS

SUITE_INPUTS: dict[str, list[str]] = {
    "rust-tests": list(RUST_TESTS_INPUTS),
    "voice-tests": list(VOICE_TESTS_INPUTS),
    "panel-tests": list(PANEL_TESTS_INPUTS),
    "rsi-tests": list(RSI_TESTS_INPUTS),
    "picker-tests": list(PICKER_TESTS_INPUTS),
    "e2e-flows": list(E2E_FLOWS_INPUTS),
}

PROOF_PREFIXES = (
    "src/",
    "voice/",
    "panel/",
    "native/",
    "tests/e2e/",
)

LINT_ONLY_FILES = frozenset(
    (
        "playbook.json",
        ".gitignore",
        ".shellcheckrc",
        "LICENSE",
    )
)
LINT_ONLY_PREFIXES = (
    "scripts/lint/",
    "docs/",
)


def _matches_any(path: str, specs: tuple[str, ...]) -> bool:
    return any(path.startswith(spec) if spec.endswith("/") else path == spec for spec in specs)


def _is_doc_only(path: str) -> bool:
    if _matches_any(path, FULL_INPUTS) or _matches_any(path, PROOF_PREFIXES):
        return False
    return path.endswith(".md")


def _is_lint_or_doc_meta(path: str) -> bool:
    if _is_doc_only(path):
        return True
    if path in LINT_ONLY_FILES:
        return True
    return any(path.startswith(prefix) for prefix in LINT_ONLY_PREFIXES)


def select_tool_checks(changed: list[str]) -> list[str]:
    if not changed:
        return []
    if any(_matches_any(p, FULL_INPUTS) for p in changed):
        return ["rust-tools"]
    if any(_matches_any(p, RUST_TOOLS_INPUTS) and not _is_doc_only(p) for p in changed):
        return ["rust-tools"]
    return []


def select_paths(changed: list[str]) -> dict[str, object]:
    tool_checks = select_tool_checks(changed)
    if not changed:
        return {
            "suites": [],
            "full": False,
            "reason": "no committed changes",
            "toolChecks": [],
            "suiteInputs": {},
            "changedFiles": [],
        }

    if all(_is_doc_only(p) for p in changed):
        return {
            "suites": [],
            "full": False,
            "reason": "markdown-only changes",
            "toolChecks": [],
            "suiteInputs": {},
            "changedFiles": list(changed),
        }

    if all(_is_lint_or_doc_meta(p) for p in changed):
        return {
            "suites": [],
            "full": False,
            "reason": "playbook/lint/doc metadata only",
            "toolChecks": [],
            "suiteInputs": {},
            "changedFiles": list(changed),
        }

    full_hits = [p for p in changed if _matches_any(p, FULL_INPUTS)]
    if full_hits:
        return {
            "suites": list(ALL_SUITES),
            "full": True,
            "reason": f"ci.full path changed: {full_hits[0]}",
            "toolChecks": tool_checks,
            "suiteInputs": {s: list(SUITE_INPUTS[s]) for s in ALL_SUITES},
            "changedFiles": list(changed),
        }

    suites: list[str] = []
    covered: set[str] = set()
    for suite_name in ALL_SUITES:
        specs = tuple(SUITE_INPUTS[suite_name])
        matched = [p for p in changed if _matches_any(p, specs)]
        if matched:
            suites.append(suite_name)
            covered.update(matched)

    unknown = [p for p in changed if p not in covered and not _is_lint_or_doc_meta(p)]
    if unknown:
        return {
            "suites": list(ALL_SUITES),
            "full": True,
            "reason": f"unclassified path changed: {unknown[0]}",
            "toolChecks": ["rust-tools"],
            "toolInputs": {"rust-tools": [*RUST_TOOLS_INPUTS, *unknown]},
            "suiteInputs": {s: [*SUITE_INPUTS[s], *unknown] for s in ALL_SUITES},
            "changedFiles": list(changed),
        }

    return {
        "suites": suites,
        "full": False,
        "reason": f"scoped suites for {len(changed)} changed file(s)",
        "toolChecks": tool_checks,
        "suiteInputs": {s: list(SUITE_INPUTS[s]) for s in suites},
        "changedFiles": list(changed),
    }


def plan_paths(changed: list[str]) -> dict[str, object]:
    sel = select_paths(changed)
    checks: list[dict[str, object]] = [
        {"name": "playbook-contracts", "tier": 1, "always": True}
    ]
    tool_checks = sel["toolChecks"]
    if isinstance(tool_checks, list):
        for name in tool_checks:
            checks.append({"name": str(name), "tier": 2, "always": False})
    suites = sel["suites"]
    if isinstance(suites, list):
        for name in suites:
            checks.append({"name": str(name), "tier": 2, "always": False})
    return {"checks": checks}


def _git_changed_files(base: str) -> list[str]:
    proc = subprocess.run(
        ["git", "diff", "--name-status", "-z", f"{base}...HEAD"],
        capture_output=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git diff {base}...HEAD failed: {err}")
    tokens = [x.decode("utf-8", errors="replace") for x in proc.stdout.split(b"\0") if x]
    paths: list[str] = []
    i = 0
    while i < len(tokens):
        status = tokens[i]
        i += 1
        if status.startswith(("R", "C")):
            if i + 1 < len(tokens):
                paths.append(tokens[i])
                paths.append(tokens[i + 1])
                i += 2
        elif i < len(tokens):
            paths.append(tokens[i])
            i += 1
    return list(dict.fromkeys(paths))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pertinax adaptive CI selector and planner.")
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Read changed paths on stdin (one per line) and print Playbook planner JSON.",
    )
    parser.add_argument(
        "--base",
        default=os.environ.get("PLAYBOOK_BASE", "origin/main"),
        help="Git base ref for diff selection (default: PLAYBOOK_BASE or origin/main).",
    )
    args = parser.parse_args(argv)

    if args.plan:
        paths = [line.strip() for line in sys.stdin.read().splitlines() if line.strip()]
        print(json.dumps(plan_paths(paths)))
        return 0

    changed = _git_changed_files(args.base)
    print(json.dumps(select_paths(changed)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
