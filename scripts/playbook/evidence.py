#!/usr/bin/env python3
"""Playbook receipt helpers and `size` evidence collector for Pertinax."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EVIDENCE_SCHEMA = "playbook-evidence/v1"
EXEMPT_SIZE_RE = re.compile(
    r"(^|/)(?:tests?|__tests__|fixtures?|fuzz|vendor|third_party)/"
    r"|(?:^|/|_)tests?\.rs$|(^|/)test_[^/]+\.py$|_test\.py$"
)
SPLIT_SEAM_RE = re.compile(r"^\s*[-*]\s+`([^`]+)`\s*:\s*(.+?)\s*$")


def now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def head_tree_sha(root: Path) -> str:
    """Resolve `HEAD^{tree}` hash binding receipts to the committed tree."""
    out = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD^{tree}"],
        text=True,
        timeout=30,
    )
    return out.strip()


def _decode_stream(data: str | bytes | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def _kill_process_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except OSError:
        return
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return
        except OSError:
            break
        time.sleep(0.05)
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass


def run_timed(
    name: str,
    cmd: list[str],
    cwd: Path,
    extra_env: dict[str, str] | None = None,
    timeout_s: int = 300,
) -> tuple[dict[str, Any], str, str]:
    """Run one subprocess in its own process group with bounded timeout and pgid cleanup."""
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        raw_out, raw_err = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        _kill_process_group(proc.pid)
        try:
            tail_out, tail_err = proc.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            tail_out, tail_err = b"", b""
        elapsed_ms = max(1, round((time.monotonic() - t0) * 1000))
        out = _decode_stream(exc.stdout) + _decode_stream(tail_out)
        err = _decode_stream(exc.stderr) + _decode_stream(tail_err)
        return (
            {
                "name": name,
                "status": "fail",
                "durationMs": elapsed_ms,
                "detail": f"timed out after {timeout_s}s",
            },
            out,
            err,
        )
    except BaseException:
        _kill_process_group(proc.pid)
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        raise
    out = _decode_stream(raw_out)
    err = _decode_stream(raw_err)
    elapsed_ms = max(1, round((time.monotonic() - t0) * 1000))
    status = "pass" if proc.returncode == 0 else "fail"
    item: dict[str, Any] = {
        "name": name,
        "status": status,
        "durationMs": elapsed_ms,
    }
    if proc.returncode != 0:
        combined = (err or out or f"exit {proc.returncode}").strip()
        tail = combined.splitlines()[-1] if combined else f"exit {proc.returncode}"
        item["detail"] = tail[:240]
    return item, out, err


def build_receipt(
    *,
    section: str,
    tree: str,
    job_id: str | None,
    checks: list[dict[str, Any]],
    duration_ms: int,
    summary: str,
    measurements: dict[str, Any] | None = None,
    exceptions: list[dict[str, str]] | None = None,
    extra: dict[str, Any] | None = None,
    force_fail: bool = False,
) -> dict[str, Any]:
    """Build one `playbook-evidence/v1` receipt dictionary."""
    has_unproven = any(c["status"] == "unproven" for c in checks)
    has_fail = any(c["status"] == "fail" for c in checks)
    status = (
        "fail"
        if force_fail
        else ("unproven" if has_unproven else ("fail" if has_fail else "pass"))
    )
    max_check = max((int(c["durationMs"]) for c in checks), default=0)
    receipt: dict[str, Any] = {
        "schema": EVIDENCE_SCHEMA,
        "section": section,
        "status": status,
        "tree": tree,
        "generatedAt": now_iso(),
        "durationMs": max(duration_ms, max_check),
        "summary": summary,
        "checks": checks,
    }
    if job_id:
        receipt["jobId"] = job_id
    if measurements is not None:
        receipt["measurements"] = measurements
    if exceptions:
        receipt["exceptions"] = exceptions
    if extra:
        receipt.update(extra)
    return receipt


def write_receipt(evidence_dir: Path, section: str, receipt: dict[str, Any]) -> Path:
    """Atomically write `<evidence_dir>/<section>.json`."""
    evidence_dir.mkdir(parents=True, exist_ok=True)
    target = evidence_dir / f"{section}.json"
    tmp = evidence_dir / f".{section}.json.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return target


def parse_split_seams(pr_body_path: str | None) -> list[dict[str, str]]:
    """Extract `## Split Seams` entries (`{file, seam}`) from a PR body markdown file."""
    if not pr_body_path:
        return []
    path = Path(pr_body_path)
    if not path.is_file():
        return []
    in_section = False
    splits: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if re.match(r"^##\s+Split\s+Seams\s*$", stripped, re.IGNORECASE):
            in_section = True
            continue
        if in_section and stripped.startswith("## "):
            break
        if not in_section:
            continue
        match = SPLIT_SEAM_RE.match(line)
        if not match:
            continue
        file_path = match.group(1).strip()
        raw_seam = match.group(2).strip()
        seam = raw_seam.split("->", 1)[0].strip() if "->" in raw_seam else raw_seam
        if file_path and seam:
            splits.append({"file": file_path, "seam": seam})
    return splits


def collect_size_receipt(
    root: Path,
    decl: dict[str, Any],
    tree: str,
    job_id: str | None,
    pr_body_path: str | None,
) -> dict[str, Any]:
    """Run `scripts/lint/size.py` and build the `size` playbook-evidence/v1 receipt."""
    t0 = time.monotonic()
    size_cfg = decl.get("contracts", {}).get("size", {})
    max_lines = int(size_cfg.get("maxLines", 500))
    declared_exc: dict[str, dict[str, str]] = {}
    for entry in size_cfg.get("exceptions", []):
        subj = entry.get("subject")
        if isinstance(subj, str) and subj:
            declared_exc[subj] = {
                "subject": subj,
                "reason": str(entry.get("reason", "")),
                "issue": str(entry.get("issue", "")),
            }

    item, out, err = run_timed(
        "size-limit",
        [sys.executable, "-B", "scripts/lint/size.py"],
        root,
        timeout_s=60,
    )
    if item["status"] != "pass":
        print(err or out, file=sys.stderr)
        return build_receipt(
            section="size",
            tree=tree,
            job_id=job_id,
            checks=[item],
            duration_ms=item["durationMs"],
            summary="size-limit counter failed",
        )

    counts: dict[str, int] = json.loads(out)
    over_limit: list[tuple[str, int]] = []
    used_exceptions: list[dict[str, str]] = []
    checked_count = 0
    skipped_count = 0
    max_seen = 0
    max_file = ""

    for path, lines in sorted(counts.items()):
        if EXEMPT_SIZE_RE.search(path):
            skipped_count += 1
            continue
        checked_count += 1
        if lines > max_seen:
            max_seen = lines
            max_file = path
        if lines > max_lines:
            if path in declared_exc:
                used_exceptions.append(declared_exc[path])
            else:
                over_limit.append((path, lines))

    elapsed_ms = max(1, round((time.monotonic() - t0) * 1000))
    check_item: dict[str, Any] = {
        "name": "size-limit",
        "status": "pass" if not over_limit else "fail",
        "durationMs": elapsed_ms,
    }
    if over_limit:
        joined = ", ".join(f"{p} ({n})" for p, n in over_limit[:6])
        check_item["detail"] = f"{len(over_limit)} file(s) exceed {max_lines} code lines: {joined}"[
            :240
        ]
        print(check_item["detail"], file=sys.stderr)

    measurements: dict[str, Any] = {
        "maxLines": max_lines,
        "checkedFiles": checked_count,
        "exemptFiles": skipped_count,
        "exceptionFiles": len(used_exceptions),
        "largestLines": max_seen,
        "largestFile": max_file,
    }
    extra: dict[str, Any] = {}
    splits = parse_split_seams(pr_body_path)
    if splits:
        extra["splits"] = splits

    return build_receipt(
        section="size",
        tree=tree,
        job_id=job_id,
        checks=[check_item],
        duration_ms=elapsed_ms,
        summary=(
            f"{checked_count} source files checked <= {max_lines} code lines "
            f"(max {max_seen} in {max_file or 'none'}; {skipped_count} test/fixture exempt)"
        ),
        measurements=measurements,
        exceptions=used_exceptions,
        extra=extra,
    )
