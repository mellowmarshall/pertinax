"""Theme CSS, status badges, and height math for domstep-panel."""

from __future__ import annotations

from typing import Any

from panel_layout import (
    MAX_PRIOR_TRAIL, PANEL_INSET, PANEL_WIDTH,
    compute_workarea, default_socket_path, detect_fixed_left_dock_px,
    draw_card_shadow, list_windows_dbus, overlay_bounds_for_window,
    parse_net_workarea, pid_alive, query_workarea, should_auto_quit,
)

STATE_META = {
    "planning": ("#38BDF8", "PLANNING", True),
    "running": ("#34D399", "RUNNING", False),
    "active": ("#34D399", "RUNNING", False),
    "retrying": ("#F59E0B", "RETRYING", False),
    "thinking": ("#FBBF24", "THINKING", True),
    "paused": ("#F59E0B", "PAUSED", False),
    "confirm": ("#F87171", "CONFIRM", False),
    "failed": ("#F87171", "FAILED", False),
    "stopped": ("#F87171", "STOPPED", False),
    "visual": ("#A78BFA", "VISUAL", True),
    "done": ("#34D399", "DONE", False),
}

PANEL_CSS = b"""
window, window.background {
    background-color: rgba(0, 0, 0, 0);
    border: none;
}
.ds-card {
    background-color: rgba(15, 17, 23, 0.94);
    color: #F1F5F9;
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 14px;
}
.ds-header {
    padding: 10px 9px 9px 10px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.09);
}
.ds-pill {
    padding: 3px 8px;
    border-radius: 999px;
    border: 1px solid rgba(255, 255, 255, 0.12);
    background-color: rgba(255, 255, 255, 0.06);
}
.ds-pill-planning { background-color: rgba(56, 189, 248, 0.14); border-color: rgba(56, 189, 248, 0.34); color: #38BDF8; }
.ds-pill-running, .ds-pill-active, .ds-pill-done { background-color: rgba(52, 211, 153, 0.14); border-color: rgba(52, 211, 153, 0.34); color: #34D399; }
.ds-pill-thinking { background-color: rgba(251, 191, 36, 0.14); border-color: rgba(251, 191, 36, 0.36); color: #FBBF24; }
.ds-pill-retrying { background-color: rgba(245, 158, 11, 0.16); border-color: rgba(245, 158, 11, 0.38); color: #FBBF24; }
.ds-pill-paused { background-color: rgba(245, 158, 11, 0.14); border-color: rgba(245, 158, 11, 0.36); color: #F59E0B; }
.ds-pill-confirm, .ds-pill-failed, .ds-pill-stopped { background-color: rgba(248, 113, 113, 0.16); border-color: rgba(248, 113, 113, 0.38); color: #F87171; }
.ds-pill-visual { background-color: rgba(167, 139, 250, 0.16); border-color: rgba(167, 139, 250, 0.36); color: #A78BFA; }
.ds-dot { font-size: 11px; }
.ds-status {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.06em;
}
.ds-prog {
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 14px;
    font-weight: 700;
    color: #E2E8F0;
    padding: 0 3px;
}
.ds-close {
    background-image: none;
    background-color: transparent;
    color: rgba(203, 213, 225, 0.65);
    border: 1px solid transparent;
    border-radius: 7px;
    padding: 0px 3px;
    min-width: 24px;
    min-height: 24px;
    font-size: 16px;
    font-weight: 600;
    box-shadow: none;
}
.ds-close:hover {
    background-color: rgba(248, 113, 113, 0.18);
    border-color: rgba(248, 113, 113, 0.35);
    color: #F87171;
}
.ds-goal-box {
    padding: 11px 16px 12px 14px;
    background-color: rgba(255, 255, 255, 0.035);
    border-left: 4px solid #38BDF8;
    border-bottom: 1px solid rgba(255, 255, 255, 0.09);
}
.ds-goal-kicker {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.10em;
    color: #7DD3FC;
}
.ds-goal-text {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 20px;
    font-weight: 700;
    color: #F8FAFC;
}
.ds-detail-wrap { padding: 8px 16px 9px 16px; border-bottom: 1px solid rgba(255, 255, 255, 0.08); }
.ds-detail {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 14.5px;
    font-weight: 400;
    color: #CBD5E1;
}
.ds-detail-thinking { color: #FCD34D; }
.ds-detail-confirm, .ds-detail-failed, .ds-detail-stopped { color: #FCA5A5; }
.ds-detail-muted { color: #94A3B8; }
.ds-detail-scroll, .ds-steps-scroll { background-color: transparent; }
.ds-steps-scroll scrollbar, .ds-detail-scroll scrollbar { background-color: transparent; border: none; }
.ds-steps-scroll scrollbar slider, .ds-detail-scroll scrollbar slider {
    min-width: 4px;
    min-height: 24px;
    background-color: rgba(255, 255, 255, 0.20);
    border-radius: 4px;
    border: none;
}
.ds-steps-box { padding: 9px 11px 11px 11px; }
.ds-row {
    padding: 8px 10px;
    border-radius: 9px;
    margin-bottom: 4px;
    border: 1px solid transparent;
}
.ds-row-done { background-color: rgba(52, 211, 153, 0.07); color: #86EFAC; }
.ds-row-active { background-color: rgba(255, 255, 255, 0.08); border-color: rgba(255, 255, 255, 0.14); color: #F8FAFC; }
.ds-row-retrying { background-color: rgba(245, 158, 11, 0.12); border-color: rgba(245, 158, 11, 0.32); color: #FDE68A; }
.ds-row-planning { background-color: rgba(56, 189, 248, 0.10); border-color: rgba(56, 189, 248, 0.24); color: #BAE6FD; }
.ds-row-thinking { background-color: rgba(251, 191, 36, 0.12); border-color: rgba(251, 191, 36, 0.28); color: #FDE68A; }
.ds-row-paused { background-color: rgba(245, 158, 11, 0.12); border-color: rgba(245, 158, 11, 0.28); color: #FCD34D; }
.ds-row-failed { background-color: rgba(248, 113, 113, 0.14); border-color: rgba(248, 113, 113, 0.34); color: #FCA5A5; }
.ds-row-confirm, .ds-row-stopped { background-color: rgba(248, 113, 113, 0.14); border-color: rgba(248, 113, 113, 0.30); color: #FCA5A5; }
.ds-row-pending { background-color: transparent; color: #CBD5E1; }
.ds-badge {
    min-width: 24px;
    min-height: 24px;
    border-radius: 999px;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 12px;
    font-weight: 700;
    padding: 0px 4px;
}
.ds-badge-done { background-color: rgba(52, 211, 153, 0.20); color: #34D399; }
.ds-badge-active { background-color: rgba(56, 189, 248, 0.22); color: #7DD3FC; }
.ds-badge-retrying { background-color: rgba(245, 158, 11, 0.24); color: #FBBF24; }
.ds-badge-planning { background-color: rgba(56, 189, 248, 0.22); color: #38BDF8; }
.ds-badge-thinking { background-color: rgba(251, 191, 36, 0.22); color: #FBBF24; }
.ds-badge-paused { background-color: rgba(245, 158, 11, 0.22); color: #F59E0B; }
.ds-badge-confirm, .ds-badge-failed, .ds-badge-stopped { background-color: rgba(248, 113, 113, 0.24); color: #F87171; }
.ds-badge-pending { background-color: rgba(255, 255, 255, 0.08); color: #94A3B8; }
.ds-row-text {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 15px;
    font-weight: 600;
}
.ds-task-meta {
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 11.5px;
    font-weight: 600;
    color: #94A3B8;
    padding: 2px 7px;
    border-radius: 999px;
    background-color: rgba(255, 255, 255, 0.07);
}
.ds-task-meta-failed { background-color: rgba(248, 113, 113, 0.20); color: #FCA5A5; }
.ds-task-meta-retrying { background-color: rgba(245, 158, 11, 0.20); color: #FDE68A; }
.ds-sub-box {
    margin-left: 16px;
    margin-bottom: 6px;
    padding-left: 10px;
    border-left: 2px solid rgba(56, 189, 248, 0.34);
}
.ds-sub-row { padding: 4px 8px; border-radius: 7px; margin-bottom: 2px; }
.ds-sub-done { color: #86EFAC; }
.ds-sub-active { background-color: rgba(255, 255, 255, 0.07); color: #F8FAFC; }
.ds-sub-retrying { background-color: rgba(245, 158, 11, 0.12); color: #FDE68A; }
.ds-sub-planning { background-color: rgba(56, 189, 248, 0.09); color: #BAE6FD; }
.ds-sub-thinking { background-color: rgba(251, 191, 36, 0.11); color: #FDE68A; }
.ds-sub-paused { background-color: rgba(245, 158, 11, 0.11); color: #FCD34D; }
.ds-sub-confirm, .ds-sub-failed, .ds-sub-stopped { background-color: rgba(248, 113, 113, 0.13); color: #FCA5A5; }
.ds-sub-pending { color: #94A3B8; }
.ds-sub-glyph {
    min-width: 14px;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 11.5px;
    font-weight: 700;
}
.ds-sub-text {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 13.5px;
    font-weight: 500;
}
.ds-drawer {
    padding: 10px 12px 8px 12px;
    background-color: rgba(11, 13, 18, 0.96);
    border-top: 1px solid rgba(255, 255, 255, 0.10);
}
.ds-drawer-title { font-size: 12.5px; font-weight: 600; color: #CBD5E1; }
.ds-entry {
    background-color: rgba(255, 255, 255, 0.06);
    color: #F8FAFC;
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 13.5px;
}
.ds-controls { padding: 10px 12px 11px 12px; border-top: 1px solid rgba(255, 255, 255, 0.09); }
.ds-btn {
    background-image: none;
    background-color: rgba(255, 255, 255, 0.06);
    color: #E2E8F0;
    border: 1px solid rgba(255, 255, 255, 0.11);
    border-radius: 8px;
    padding: 6px 10px;
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 13px;
    font-weight: 600;
    box-shadow: none;
}
.ds-btn:hover { background-color: rgba(255, 255, 255, 0.13); color: #F8FAFC; }
.ds-btn-paused {
    background-color: rgba(52, 211, 153, 0.16);
    border-color: rgba(52, 211, 153, 0.36);
    color: #34D399;
}
.ds-btn-stop:hover {
    background-color: rgba(248, 113, 113, 0.18);
    border-color: rgba(248, 113, 113, 0.38);
    color: #F87171;
}
.ds-btn-send {
    background-image: none;
    background-color: #38BDF8;
    color: #0B1120;
    border: none;
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 13px;
    font-weight: 700;
}
.ds-timer {
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 11.5px;
    font-weight: 600;
    color: #94A3B8;
    padding: 0 2px;
}
.ds-icon-btn {
    background-image: none;
    background-color: transparent;
    color: rgba(203, 213, 225, 0.72);
    border: 1px solid transparent;
    border-radius: 7px;
    padding: 0px 3px;
    min-width: 22px;
    min-height: 24px;
    font-size: 13.5px;
    font-weight: 600;
    box-shadow: none;
}
.ds-icon-btn:hover {
    background-color: rgba(255, 255, 255, 0.11);
    color: #F8FAFC;
}
.ds-collapsed-pill {
    padding: 8px 12px;
    background-color: rgba(15, 17, 23, 0.96);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 999px;
}
.ds-collapsed-status {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 12.5px;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: #F8FAFC;
}
.ds-collapsed-prog {
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 12px;
    font-weight: 700;
    color: #CBD5E1;
}
.ds-toggles {
    padding: 6px 12px 7px 12px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.07);
}
.ds-toggle-btn {
    background-image: none;
    background-color: rgba(255, 255, 255, 0.035);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 9px;
    padding: 4px 9px;
    min-height: 28px;
    box-shadow: none;
    outline: none;
    transition: background-color 140ms ease, border-color 140ms ease;
}
.ds-toggle-btn:hover {
    background-color: rgba(255, 255, 255, 0.08);
    border-color: rgba(255, 255, 255, 0.16);
}
.ds-toggle-auto.ds-toggle-on {
    background-color: rgba(52, 211, 153, 0.08);
    border-color: rgba(52, 211, 153, 0.24);
}
.ds-toggle-focus.ds-toggle-on {
    background-color: rgba(56, 189, 248, 0.08);
    border-color: rgba(56, 189, 248, 0.24);
}
.ds-toggle-lbl {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 12px;
    font-weight: 600;
    color: #94A3B8;
}
.ds-toggle-on .ds-toggle-lbl { color: #F1F5F9; }
.ds-sw-track {
    min-width: 30px;
    min-height: 14px;
    padding: 2px;
    border-radius: 999px;
    background-color: rgba(148, 163, 184, 0.26);
    border: 1px solid rgba(255, 255, 255, 0.14);
    transition: background-color 140ms ease, border-color 140ms ease;
}
.ds-toggle-auto.ds-toggle-on .ds-sw-track {
    background-color: #10B981;
    border-color: rgba(52, 211, 153, 0.65);
}
.ds-toggle-focus.ds-toggle-on .ds-sw-track {
    background-color: #0EA5E9;
    border-color: rgba(56, 189, 248, 0.65);
}
.ds-sw-thumb {
    min-width: 14px;
    min-height: 14px;
    margin-left: 0px;
    border-radius: 999px;
    background-color: #CBD5E1;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.45);
    transition: margin-left 140ms ease, background-color 140ms ease;
}
.ds-toggle-on .ds-sw-thumb {
    margin-left: 16px;
    background-color: #FFFFFF;
}
.ds-confirm-bar {
    padding: 8px 12px 9px 12px;
    background-color: rgba(248, 113, 113, 0.10);
    border-top: 1px solid rgba(248, 113, 113, 0.28);
}
.ds-confirm-lbl {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 12.5px;
    font-weight: 600;
    color: #FECACA;
}
.ds-btn-approve {
    background-image: none;
    background-color: #34D399;
    color: #06211A;
    border: none;
    border-radius: 7px;
    padding: 5px 10px;
    font-size: 12.5px;
    font-weight: 700;
    box-shadow: none;
}
.ds-btn-deny {
    background-image: none;
    background-color: rgba(248, 113, 113, 0.16);
    color: #FCA5A5;
    border: 1px solid rgba(248, 113, 113, 0.36);
    border-radius: 7px;
    padding: 5px 10px;
    font-size: 12.5px;
    font-weight: 700;
    box-shadow: none;
}
.ds-done-bar {
    padding: 7px 14px 8px 14px;
    background-color: rgba(52, 211, 153, 0.08);
    border-top: 1px solid rgba(52, 211, 153, 0.22);
}
.ds-done-lbl {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 12px;
    font-weight: 600;
    color: #6EE7B7;
}
.ds-done-prog trough {
    min-height: 4px;
    border-radius: 999px;
    background-color: rgba(255, 255, 255, 0.10);
    border: none;
}
.ds-done-prog progress {
    min-height: 4px;
    border-radius: 999px;
    background-color: #34D399;
    border: none;
}
.ds-row:hover {
    background-color: rgba(255, 255, 255, 0.075);
}
"""


def compute_panel_height(
    task_count: int,
    has_goal: bool,
    drawer_open: bool,
    max_h: int,
    has_detail: bool = True,
    active_sub_count: int = 0,
) -> int:
    pad_y = PANEL_INSET[0] + PANEL_INSET[3]
    base = pad_y + 66 + 56 + (96 if has_goal else 0) + 56 + (86 if drawer_open else 0)
    steps_h = max(48, max(0, task_count) * 48 + max(0, active_sub_count) * 32 + 22) if task_count > 0 else 24
    cap = max(280, int(max_h * 0.84))
    return max(196, min(cap, base + steps_h))


def format_status_badge_from_progress(
    status: str,
    cur: int,
    total: int,
    dots: int,
) -> tuple[str, str, str]:
    st = status if status in STATE_META else "running"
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
    st = status if status in STATE_META else "running"
    total = len(steps)
    done_cnt = sum(1 for s in steps if s.get("state") == "done")
    if total == 0:
        cur = 0
    elif st == "done" and done_cnt == total:
        cur = total
    else:
        active_states = ("active", "thinking", "paused", "confirm", "stopped")
        idx = next((i for i, s in enumerate(steps) if s.get("state") in active_states), None)
        if idx is not None:
            cur = idx + 1
        elif active_index is not None and 0 <= active_index < total:
            cur = active_index + 1
        else:
            cur = min(total, done_cnt + 1)
    return format_status_badge_from_progress(st, cur, total, dots)


def format_status_title(
    status: str,
    steps: list[dict[str, Any]],
    dots: int,
    active_index: int | None = None,
) -> tuple[str, str]:
    st, pill, prog = format_status_badge(status, steps, dots, active_index)
    return (st, f"{pill} · {prog}" if prog else pill)
