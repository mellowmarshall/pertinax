"""Pure state matrix, priority resolver, and plain-language formatters for pertinax-panel."""

from __future__ import annotations

import re
import time
from typing import Any

from panel_layout import format_elapsed

IDLE_AFTER_SEC = 90.0

ACTIVE_REPLACEABLE = ("planning", "working", "visual", "thinking", "retrying")
STOP_ALLOWED_STATES = (
    "planning",
    "working",
    "visual",
    "listening",
    "thinking",
    "retrying",
    "idle",
    "takeover",
    "paused",
    "approve",
    "needs_input",
    "step_failed",
)
PAUSE_HIDDEN_STATES = ("approve", "done", "failed", "offline", "stopped")
INK_CLASSES = ("ds-ink-blue", "ds-ink-yellow", "ds-ink-violet", "ds-ink-coral", "ds-ink-green", "ds-ink-grey")
PROG_CLASSES = ("ds-prog-done", "ds-prog-failed", "ds-prog-violet", "ds-prog-yellow", "ds-prog-grey")

STATE_SPEC: dict[str, dict[str, Any]] = {
    "planning":    {"header": "Planning",               "pill": "Planning",     "glyph": "work",    "motion": "ds-spin",  "ink": "blue",   "primary": None,           "ell": False},
    "working":     {"header": "Working",                "pill": "Working",      "glyph": "work",    "motion": "ds-spin",  "ink": "blue",   "primary": None,           "ell": False},
    "visual":      {"header": "Looking at the screen",  "pill": "Looking",      "glyph": "look",    "motion": "ds-pulse", "ink": "blue",   "primary": None,           "ell": False},
    "listening":   {"header": "Listening",              "pill": "Listening",    "glyph": "active",  "motion": "ds-pulse", "ink": "green",  "primary": None,           "ell": False},
    "thinking":    {"header": "Thinking",               "pill": "Thinking",     "glyph": "work",    "motion": "ds-spin",  "ink": "yellow", "primary": None,           "ell": True},
    "retrying":    {"header": "Retrying",               "pill": "Retrying",     "glyph": "retry",   "motion": "ds-spin",  "ink": "yellow", "primary": None,           "ell": False},
    "idle":        {"header": "Waiting for assistant",  "pill": "Waiting",      "glyph": "pending", "motion": "",         "ink": "grey",   "primary": None,           "ell": False},
    "takeover":    {"header": "You're in control",      "pill": "Your turn",    "glyph": "you",     "motion": "ds-pulse", "ink": "violet", "primary": "resume_now",   "ell": False},
    "paused":      {"header": "Paused",                 "pill": "Paused",       "glyph": "pause",   "motion": "",         "ink": "violet", "primary": "resume",       "ell": False},
    "approve":     {"header": "Approve this step?",     "pill": "Approve?",     "glyph": "ask",     "motion": "",         "ink": "coral",  "primary": "approve_once", "ell": False},
    "needs_input": {"header": "Needs your input",       "pill": "Input",        "glyph": "ask",     "motion": "",         "ink": "coral",  "primary": None,           "ell": False},
    "step_failed": {"header": "Step failed",            "pill": "Step failed",  "glyph": "fail",    "motion": "",         "ink": "coral",  "primary": None,           "ell": False},
    "failed":      {"header": "Couldn't finish",        "pill": "Failed",       "glyph": "fail",    "motion": "",         "ink": "coral",  "primary": "close",        "ell": False},
    "stopped":     {"header": "Stopped",                "pill": "Stopped",      "glyph": "stop",    "motion": "",         "ink": "coral",  "primary": None,           "ell": False},
    "done":        {"header": "Done",                   "pill": "Done",         "glyph": "done",    "motion": "ds-pop",   "ink": "green",  "primary": "close",        "ell": False},
    "offline":     {"header": "Assistant disconnected", "pill": "Disconnected", "glyph": "offline", "motion": "",         "ink": "grey",   "primary": "close",        "ell": False},
}


def normalize_tree_state(tree: Any) -> str:
    raw = str(getattr(tree, "status", "planning") or "planning").strip().lower()
    if raw in ("running", "active"):
        return "working"
    if raw == "confirm":
        return "needs_input"
    if raw == "failed":
        return "step_failed" if getattr(tree, "fail_source", "overlay") == "engine" else "failed"
    if raw in STATE_SPEC:
        return raw
    return "working"


def effective_state(panel: Any, now: float | None = None) -> str:
    if getattr(panel, "stopped", False):
        return "stopped"
    if getattr(panel, "confirm_pending", False):
        return "approve"
    tree = getattr(panel, "tree", None)
    tree_st = normalize_tree_state(tree) if tree is not None else "planning"
    if tree_st in ("done", "failed"):
        return tree_st
    if getattr(panel, "owner_offline", False):
        return "offline"
    if getattr(panel, "paused", False):
        return "takeover" if getattr(panel, "auto_paused", False) else "paused"
    cur_now = time.monotonic() if now is None else now
    last_ts = getattr(panel, "last_activity_ts", cur_now)
    if tree_st in ACTIVE_REPLACEABLE and (cur_now - float(last_ts)) >= IDLE_AFTER_SEC:
        return "idle"
    return tree_st


def state_spec(eff: str) -> dict[str, Any]:
    return STATE_SPEC.get(eff, STATE_SPEC["working"])


def primary_action_for(eff: str) -> str | None:
    return state_spec(eff)["primary"]


def format_confirm_reason(detail: str) -> str:
    clean = (detail or "").strip()
    if not clean:
        return "Sensitive action"
    m = re.search(r"matched\s+`([^`]+)`", clean)
    if m:
        return f"Flagged: contains “{m.group(1)}”"
    cleaned = re.sub(r"\s*\(re-run with confirmed:[^)]*\)", "", clean).strip()
    return cleaned or clean


def close_tooltip_for(eff: str) -> str:
    if eff in ("paused", "takeover"):
        return "Close and stop automation"
    if eff in ("done", "failed", "stopped", "offline"):
        return "Close panel"
    return "Hide panel. Automation continues"


def slot_page_and_text(panel: Any, eff: str, now: float | None = None) -> tuple[str, str, str]:
    """Return (stack_page, primary_line, secondary_caption)."""
    tree = panel.tree
    steer_queued = getattr(panel, "steer", None)
    if eff == "approve":
        return ("approve", "", "")
    if eff == "takeover":
        raw_acts = getattr(panel, "takeover_lines", "") or (tree.llm_text or "").strip() or "Waiting for your action"
        acts = raw_acts.removeprefix("You: ").strip() or "Waiting for your action"
        return ("takeover", acts, "Resumes 2.5 s after edit")
    if eff == "done":
        return ("done", tree.done_summary_text(), "")
    if steer_queued:
        return ("text", "Queued. The assistant reads it at its next step", (tree.llm_text or "").strip())
    if eff == "stopped":
        return ("text", "Automation stopped", "")
    if eff == "offline":
        return ("text", "The panel stays open until you close it", "")
    if eff == "idle":
        cur_now = time.monotonic() if now is None else now
        gap = max(0.0, cur_now - float(getattr(panel, "last_activity_ts", cur_now)))
        return ("text", f"No update for {format_elapsed(gap)}", "")
    if eff == "failed":
        reason = _latest_fail_reason(tree) or (tree.llm_text or "").strip() or "Task could not complete"
        done_u, total_u = tree.unique_counts() if hasattr(tree, "unique_counts") else (0, 0)
        cap = f"{done_u} of {total_u} tasks done" if total_u > 0 else ""
        return ("text", reason, cap)
    if eff == "step_failed":
        reason = _latest_fail_reason(tree) or (tree.llm_text or "").strip() or "Action failed"
        return ("text", reason, "The assistant is choosing another way")
    if eff == "retrying":
        reason = _prev_attempt_fail_reason(tree) or (tree.llm_text or "").strip() or "Retrying task"
        return ("text", reason, "")
    if eff == "needs_input":
        msg = (tree.llm_text or "").strip() or "Input needed"
        return ("text", msg, "Answer the assistant in the chat")
    if eff == "listening":
        msg = (tree.llm_text or "").strip() or "Say a command"
        return ("text", msg, "")
    if eff == "paused":
        msg = (tree.llm_text or "").strip() or "Paused"
        return ("text", msg, "Act on the page, steer, or resume")
    txt = (tree.llm_text or "").strip()
    if not txt:
        tasks = tree.display_tasks()
        if 0 <= tree.active_task_idx < len(tasks):
            txt = f"Working on {tasks[tree.active_task_idx].get('title', 'task')}"
        else:
            txt = "Inspecting page and preparing steps"
    return ("text", txt, "")


def _latest_fail_reason(tree: Any) -> str:
    tasks = tree.display_tasks()
    if 0 <= tree.active_task_idx < len(tasks):
        r = str(tasks[tree.active_task_idx].get("fail_reason") or "").strip()
        if r:
            return r
    for t in reversed(tasks):
        if t.get("state") == "failed" and str(t.get("fail_reason") or "").strip():
            return str(t["fail_reason"]).strip()
    return ""


def _prev_attempt_fail_reason(tree: Any) -> str:
    tasks = tree.display_tasks()
    if 0 <= tree.active_task_idx < len(tasks):
        cur = tasks[tree.active_task_idx]
        key = str(cur.get("base_title") or cur.get("title") or "").strip().lower()
        for i in range(tree.active_task_idx - 1, -1, -1):
            t = tasks[i]
            tkey = str(t.get("base_title") or t.get("title") or "").strip().lower()
            if tkey == key and str(t.get("fail_reason") or "").strip():
                return str(t["fail_reason"]).strip()
    return _latest_fail_reason(tree)
