"""Theme CSS loader, status badge helpers, and height math for pertinax-panel."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from panel_layout import (
    MAX_PRIOR_TRAIL, PANEL_INSET, PANEL_WIDTH,
    compute_workarea, default_socket_path, detect_fixed_left_dock_px,
    list_windows_dbus, overlay_bounds_for_window,
    parse_net_workarea, pid_alive, query_workarea, should_auto_quit,
)

__all__ = [
    "MAX_PRIOR_TRAIL",
    "PANEL_CSS",
    "PANEL_INSET",
    "PANEL_WIDTH",
    "STATE_META",
    "compute_workarea",
    "default_socket_path",
    "detect_fixed_left_dock_px",
    "list_windows_dbus",
    "overlay_bounds_for_window",
    "parse_net_workarea",
    "pid_alive",
    "query_workarea",
    "should_auto_quit",
]

STATE_META = {
    "planning":    ("#7DB8FF", "Planning",               False),
    "working":     ("#7DB8FF", "Working",                False),
    "running":     ("#7DB8FF", "Working",                False),
    "active":      ("#7DB8FF", "Working",                False),
    "visual":      ("#7DB8FF", "Looking at the screen",  False),
    "listening":   ("#6FD9A4", "Listening",              False),
    "thinking":    ("#F2C94C", "Thinking",               True),
    "retrying":    ("#F2C94C", "Retrying",               False),
    "idle":        ("#98A2B3", "Waiting for assistant",  False),
    "takeover":    ("#C0AEFF", "You're in control",      False),
    "paused":      ("#C0AEFF", "Paused",                 False),
    "approve":     ("#FF8F86", "Approve this step?",     False),
    "needs_input": ("#FF8F86", "Needs your input",       False),
    "confirm":     ("#FF8F86", "Approve this step?",     False),
    "step_failed": ("#FF8F86", "Step failed",            False),
    "failed":      ("#FF8F86", "Couldn't finish",        False),
    "stopped":     ("#FF8F86", "Stopped",                False),
    "done":        ("#6FD9A4", "Done",                   False),
    "offline":     ("#98A2B3", "Assistant disconnected", False),
}

_PANEL_DIR = Path(__file__).resolve().parent
_BRAND_LOGO_URI = (_PANEL_DIR / "icons" / "mars-software-horizontal-dark.png").as_uri()
PANEL_CSS = (
    (
        (_PANEL_DIR / "panel_chrome.css").read_text(encoding="utf-8")
        + "\n"
        + (_PANEL_DIR / "panel_rows.css").read_text(encoding="utf-8")
    )
    .replace("__BRAND_LOGO_URI__", _BRAND_LOGO_URI)
    .encode("utf-8")
)


def compute_panel_height(
    task_count: int,
    has_goal: bool,
    drawer_open: bool,
    max_h: int,
    has_detail: bool = True,
    active_sub_count: int = 0,
) -> int:
    pad_y = PANEL_INSET[0] + PANEL_INSET[3]
    base = pad_y + 48 + 46 + 92 + 96 + (52 if drawer_open else 0)
    steps_h = max(48, max(0, task_count) * 48 + max(0, active_sub_count) * 32 + 22) if task_count > 0 else 24
    cap = max(280, int(max_h * 0.84))
    return max(196, min(cap, base + steps_h))


def format_status_badge_from_progress(
    status: str,
    cur: int,
    total: int,
    dots: int,
) -> tuple[str, str, str]:
    st = status if status in STATE_META else "working"
    _color, label, has_ell = STATE_META[st]
    prog = f"{cur} / {total}" if total > 0 else ""
    ell = "." * ((dots % 3) + 1) if has_ell else ""
    return (st, f"{label}{ell}", prog)


def format_status_badge(
    status: str,
    steps: list[dict[str, Any]],
    dots: int,
    active_index: int | None = None,
) -> tuple[str, str, str]:
    st = status if status in STATE_META else "working"
    total = len(steps)
    done_cnt = sum(1 for s in steps if s.get("state") == "done")
    if total == 0:
        cur = 0
    elif st == "done" and done_cnt == total:
        cur = total
    else:
        active_states = ("active", "working", "thinking", "paused", "takeover", "confirm", "stopped")
        idx = next((i for i, s in enumerate(steps) if s.get("state") in active_states), None)
        if idx is not None:
            cur = idx + 1
        elif active_index is not None and 0 <= active_index < total:
            cur = active_index + 1
        else:
            cur = min(total, done_cnt + 1)
    return format_status_badge_from_progress(st, cur, total, dots)
