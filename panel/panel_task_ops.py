"""Task record lifecycle helpers and subtask merge/dedup operations for TaskTree."""

from __future__ import annotations

import time
from typing import Any

ESCALATION_STATES = ("thinking", "paused", "takeover", "confirm", "failed", "stopped", "visual")
ACTIVE_STATES = ("active", "retrying", "planning", *ESCALATION_STATES)
TERMINAL_STATES = ("done", "failed")


def new_task(title: str, state: str = "pending", attempt: int = 1) -> dict[str, Any]:
    return {
        "title": title,
        "base_title": title,
        "state": state,
        "attempt": attempt,
        "inferred": False,
        "explicit_fail": False,
        "subtasks": [],
        "fail_reason": "",
        "started_ts": time.monotonic() if state in ACTIVE_STATES else None,
        "elapsed_s": None,
    }


def work_state(task: dict[str, Any]) -> str:
    return "retrying" if int(task.get("attempt", 1)) > 1 else "active"


def freeze_task(task: dict[str, Any], now: float) -> None:
    st_ts = task.get("started_ts")
    if st_ts is not None:
        task["elapsed_s"] = round(max(0.0, now - float(st_ts)), 1)
        task["started_ts"] = None
    state = task.get("state")
    if state in TERMINAL_STATES:
        kept: list[dict[str, Any]] = []
        for sub in task.get("subtasks") or []:
            st = sub.get("state")
            if st == "pending":
                continue
            if st in ACTIVE_STATES and st not in (*TERMINAL_STATES, "stopped"):
                sub["state"] = state
            kept.append(sub)
        task["subtasks"] = kept


def ensure_task_started(task: dict[str, Any], now: float) -> None:
    if task.get("started_ts") is None and task.get("elapsed_s") is None:
        task["started_ts"] = now


def upsert_subtasks(subs: list[dict[str, Any]], rid: str, rows: list[dict[str, Any]]) -> None:
    matches = [i for i, s in enumerate(subs) if s.get("run_id") == rid]
    if matches:
        new_l = {str(r.get("label") or "").strip().lower() for r in rows if str(r.get("label") or "").strip()}
        subs[:] = [
            s for s in subs[:matches[0]]
            if s.get("state") == "done" or str(s.get("label") or "").strip().lower() not in new_l
        ] + rows + subs[matches[-1] + 1:]
        return
    prev_rid = subs[-1].get("run_id") if subs else None
    prev_aborted = prev_rid is not None and any(
        s.get("run_id") == prev_rid and s.get("state") != "done" for s in subs
    )
    new_labels = {
        str(r.get("label") or "").strip().lower()
        for r in rows
        if str(r.get("label") or "").strip()
    }
    kept: list[dict[str, Any]] = []
    for sub in subs:
        st = sub.get("state")
        if st == "pending":
            continue
        norm = str(sub.get("label") or "").strip().lower()
        if norm in new_labels and (
            st != "done"
            or (prev_aborted and sub.get("run_id") == prev_rid)
            or norm.startswith(("fill ", "select "))
        ):
            continue
        if st in ACTIVE_STATES and st not in (*TERMINAL_STATES, "stopped"):
            continue
        kept.append(sub)
    subs[:] = kept + rows
