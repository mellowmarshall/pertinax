"""Display mode transitions (collapse/hover-expand, dock flip, prefs toggles, inline confirm, done hold)."""

from __future__ import annotations

import time
from typing import Any

from panel_chrome import apply_toggle_styles
from panel_ctrl import clear_glib_source
from panel_layout import (
    COLLAPSED_HEIGHT, COLLAPSED_WIDTH, DONE_HOLD_SEC,
    PANEL_WIDTH, overlay_bounds_for_window,
)
from panel_prefs import normalize_prefs, save_prefs


def is_collapsed_visual(panel: Any) -> bool:
    return bool(panel.prefs["collapsed"] and not panel.hover_expanded and not panel.steer_open and not panel.confirm_pending)


def compute_anchor(panel: Any, w: int) -> tuple[int, int, int]:
    side = panel.prefs["dock_side"]
    if panel.last_win_geom is not None:
        ox, oy, _ow, oh = overlay_bounds_for_window(panel.last_win_geom, panel.workarea, width=w, side=side)
        return (ox, oy, oh)
    wx, wy, ww, wh = panel.workarea
    ox = (wx + ww - w) if side == "right" else wx
    return (ox, wy, wh)


def sync_collapse_mode(panel: Any, glib: Any, force: bool = False) -> None:
    if is_collapsed_visual(panel):
        panel.card.hide()
        panel.pill["box"].show_all()
        ox, oy, _oh = compute_anchor(panel, COLLAPSED_WIDTH)
        panel.resize_anim_id = clear_glib_source(glib, panel.resize_anim_id)
        panel.apply_fixed_size(ox, oy, COLLAPSED_HEIGHT, w=COLLAPSED_WIDTH, force=force)
    else:
        panel.pill["box"].hide()
        panel.card.show()
        ox, oy, max_h = compute_anchor(panel, PANEL_WIDTH)
        panel.max_panel_h = max_h
        h = panel.measure_target_h()
        panel.target_h = h
        panel.apply_fixed_size(ox, oy, h, w=PANEL_WIDTH, force=force)


def handle_hover_enter(panel: Any, gdk: Any, glib: Any, ev: Any) -> bool:
    if ev.detail == gdk.NotifyType.INFERIOR or time.monotonic() < panel._resize_guard_until:
        return False
    panel._leave_timer_id = clear_glib_source(glib, panel._leave_timer_id)
    panel.hovering = True
    if panel.prefs["collapsed"] and not panel.hover_expanded:
        panel.hover_expanded = True
        sync_collapse_mode(panel, glib, force=True)
    return False


def handle_hover_leave(panel: Any, gdk: Any, glib: Any, ev: Any) -> bool:
    if ev.detail == gdk.NotifyType.INFERIOR or time.monotonic() < panel._resize_guard_until:
        return False
    panel._leave_timer_id = clear_glib_source(glib, panel._leave_timer_id)
    panel._leave_timer_id = glib.timeout_add(280, lambda: finish_hover_leave(panel, gdk, glib))
    return False


def finish_hover_leave(panel: Any, gdk: Any, glib: Any) -> bool:
    panel._leave_timer_id = 0
    gdk_win = panel.win.get_window()
    disp = gdk.Display.get_default()
    if gdk_win is not None and disp is not None:
        seat = disp.get_default_seat()
        ptr = seat.get_pointer() if seat else None
        if ptr is not None:
            _w, px, py, _m = gdk_win.get_device_position(ptr)
            lw, lh = panel.win.get_size()
            if 0 <= px <= lw and 0 <= py <= lh:
                return False
    panel.hovering = False
    if panel.prefs["collapsed"] and panel.hover_expanded and not panel.steer_open and not panel.confirm_pending:
        panel.hover_expanded = False
        sync_collapse_mode(panel, glib, force=True)
    return False


def apply_prefs_update(panel: Any, glib: Any, req: dict[str, Any]) -> None:
    merged = dict(panel.prefs)
    for k in ("full_auto", "focus_mode", "dock_side", "collapsed"):
        if k in req:
            merged[k] = req[k]
    was_collapsed = bool(panel.prefs.get("collapsed", False))
    panel.prefs = save_prefs(normalize_prefs(merged))
    if panel.prefs["collapsed"] and (not was_collapsed or req.get("collapsed") is True):
        panel.hover_expanded = False
    apply_toggle_styles(
        panel.toggles["auto_btn"], panel.toggles["focus_btn"],
        panel.prefs["full_auto"], panel.prefs["focus_mode"],
    )
    panel.hdr_acts["collapse_btn"].set_label("+" if panel.prefs["collapsed"] else "—")
    sync_collapse_mode(panel, glib, force=True)


def set_confirm_prompt(panel: Any, glib: Any, label: str, detail: str) -> None:
    panel.confirm_pending, panel.confirm_decision, panel.paused = True, None, True
    panel.confirm_bar["lbl"].set_text(f"Confirm: {label}\n{detail}" if detail else f"Confirm: {label}")
    panel.confirm_bar["box"].show_all()
    if panel.prefs["collapsed"]:
        panel.hover_expanded = True
        sync_collapse_mode(panel, glib, force=True)
    panel.apply_header()


def tick_done_countdown(panel: Any) -> bool:
    if panel.quitting or panel.stopped or panel.tree.status != "done":
        panel._done_timer_id = 0
        panel.done_bar["box"].hide()
        return False
    now = time.monotonic()
    if not panel.hovering and panel.done_last_tick_ts is not None:
        panel.done_active_elapsed += max(0.0, now - panel.done_last_tick_ts)
    panel.done_last_tick_ts = now
    rem = max(0.0, DONE_HOLD_SEC - panel.done_active_elapsed)
    panel.done_bar["prog"].set_fraction(rem / DONE_HOLD_SEC)
    panel.done_bar["lbl"].set_text(
        "Holding while hovered" if panel.hovering else f"Closing in {int(rem + 0.9)}s · hover to hold"
    )
    if rem <= 0.0 and not panel.hovering:
        panel.quit()
        return False
    return True
