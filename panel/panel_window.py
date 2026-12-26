"""Window geometry, atomic X11 resize/move, async D-Bus window tracking, and height measurement."""

from __future__ import annotations

import json
import time
from typing import Any

from panel_ctrl import clear_glib_source, measure_panel_height
from panel_layout import (
    COLLAPSED_WIDTH, DBUS_WINDOW_ENDPOINTS, PANEL_WIDTH, inset_for_side, overlay_bounds_for_window,
)

DEFAULT_TOP_OFFSET = 112


def top_offset_for_panel(panel: Any) -> int:
    if panel.last_win_geom is None:
        return 0
    win_h = int(panel.last_win_geom[3])
    vh = getattr(panel, "viewport_h", None)
    if isinstance(vh, (int, float)) and vh > 100:
        return max(0, min(200, int(round(win_h - vh))))
    return min(DEFAULT_TOP_OFFSET, max(0, win_h // 4))


def compute_anchor(panel: Any, w: int) -> tuple[int, int, int]:
    side = panel.prefs["dock_side"]
    if panel.last_win_geom is not None:
        top_off = top_offset_for_panel(panel)
        ox, oy, _ow, oh = overlay_bounds_for_window(
            panel.last_win_geom, panel.workarea, width=w, side=side, top_offset=top_off,
        )
        return (ox, oy, oh)
    wx, wy, ww, wh = panel.workarea
    ox = (wx + ww - w) if side == "right" else wx
    return (ox, wy, wh)


def apply_dock_margins(panel: Any) -> None:
    side = panel.prefs.get("dock_side", "left")
    top, start, end, bottom = inset_for_side(side)
    panel.outer.set_margin_top(top)
    panel.outer.set_margin_start(start)
    panel.outer.set_margin_end(end)
    panel.outer.set_margin_bottom(bottom)
    for target in (panel.card, panel.footer_box):
        sc = target.get_style_context()
        sc.remove_class("ds-dock-left")
        sc.remove_class("ds-dock-right")
        sc.add_class("ds-dock-right" if side == "right" else "ds-dock-left")
    hsc = panel.header_box.get_style_context()
    hsc.remove_class("ds-dock-left")
    hsc.remove_class("ds-dock-right")
    hsc.add_class("ds-dock-right" if side == "right" else "ds-dock-left")
    panel.pill["box"].set_halign(panel.gtk.Align.END if side == "right" else panel.gtk.Align.START)


def apply_fixed_size(panel: Any, gdk: Any, x: int, y: int, h: int, w: int = PANEL_WIDTH, force: bool = False) -> None:
    want = (x, y, w, h)
    if not force and want == panel.geom:
        return
    panel._resize_guard_until = time.monotonic() + 0.18
    panel._move_fix_tries = 0
    panel.geom, panel.cur_h, panel.anchor_xy = want, h, (x, y)
    if hasattr(panel.win, "set_gravity"):
        panel.win.set_gravity(gdk.Gravity.NORTH_WEST)
    g = gdk.Geometry()
    g.min_width = g.max_width = w
    g.min_height = g.max_height = h
    panel.win.set_geometry_hints(None, g, gdk.WindowHints.MIN_SIZE | gdk.WindowHints.MAX_SIZE)
    panel.win.resize(w, h)
    panel.win.move(x, y)


def handle_configure(panel: Any, ev: Any) -> bool:
    wx, wy, ww, wh = panel.geom
    if (
        ev.width == ww
        and ev.height == wh
        and (abs(ev.x - wx) > 1 or abs(ev.y - wy) > 1)
        and getattr(panel, "_move_fix_tries", 0) < 2
    ):
        panel._move_fix_tries = getattr(panel, "_move_fix_tries", 0) + 1
        panel.win.move(wx, wy)
    return False


def measure_target_h(panel: Any) -> int:
    top, start, end, bottom = inset_for_side(panel.prefs.get("dock_side", "left"))
    chrome = [
        panel.header_box,
        panel.top_prog,
        panel.goal_box,
        panel.meta_row,
        panel.slot_wrap,
        panel.footer_box,
    ]
    return measure_panel_height(
        chrome,
        panel.step_view.task_blocks,
        top + bottom,
        PANEL_WIDTH - start - end,
        panel.max_panel_h,
    )


def animate_height_to(panel: Any, gdk: Any, glib: Any, target_h: int) -> None:
    """Single atomic move_resize per transition: grow immediately, shrink after revealer settles."""
    if panel.quitting or panel.stopped or panel.is_collapsed_visual():
        panel.resize_anim_id = clear_glib_source(glib, panel.resize_anim_id)
        return
    ox, oy, _oh = compute_anchor(panel, PANEL_WIDTH)
    if target_h == panel.target_h and target_h == panel.cur_h and (ox, oy) == panel.anchor_xy:
        return
    panel.target_h = target_h
    panel.resize_anim_id = clear_glib_source(glib, panel.resize_anim_id)
    if target_h >= panel.cur_h or (ox, oy) != panel.anchor_xy:
        apply_fixed_size(panel, gdk, ox, oy, target_h)
        return

    def finish_shrink() -> bool:
        panel.resize_anim_id = 0
        if panel.quitting or panel.stopped or panel.is_collapsed_visual():
            return False
        nx, ny, _nh = compute_anchor(panel, PANEL_WIDTH)
        apply_fixed_size(panel, gdk, nx, ny, panel.target_h)
        return False

    panel.resize_anim_id = glib.timeout_add(230, finish_shrink)


def refresh_height(panel: Any, gdk: Any, glib: Any) -> None:
    if not panel.is_collapsed_visual():
        animate_height_to(panel, gdk, glib, measure_target_h(panel))


def schedule_height_refresh(panel: Any, gdk: Any, glib: Any) -> None:
    if not panel._height_idle_id and not panel.quitting and not panel.stopped:
        panel._height_idle_id = glib.idle_add(
            lambda: (setattr(panel, "_height_idle_id", 0), refresh_height(panel, gdk, glib), False)[2]
        )


def _handle_windows_list(panel: Any, glib: Any, pm: Any, wins: list[dict[str, Any]]) -> None:
    if panel.quitting or panel.stopped or panel.target_window_id is None:
        return
    match = next((w for w in wins if w.get("id") == panel.target_window_id), None)
    if match is None:
        misses = int(getattr(panel, "_win_miss_streak", 0)) + 1
        panel._win_miss_streak = misses
        if misses >= 3:
            panel.quit()
        return
    panel._win_miss_streak = 0
    panel.last_win_geom = (
        int(match.get("x", 0)),
        int(match.get("y", 0)),
        int(match.get("w", 2560)),
        int(match.get("h", 1392)),
    )
    pid = match.get("pid")
    focused = bool(match.get("focused") or (pid and any(w.get("pid") == pid and w.get("focused") for w in wins)))
    if focused or panel.steer_open or panel.confirm_pending:
        nx, ny, max_h = compute_anchor(panel, COLLAPSED_WIDTH if panel.is_collapsed_visual() else PANEL_WIDTH)
        moved = (nx, ny) != panel.anchor_xy or max_h != panel.max_panel_h
        was_hidden = not panel.win.get_visible()
        panel.max_panel_h = max_h
        if was_hidden:
            panel.win.show()
        if moved or was_hidden:
            pm.sync_collapse_mode(panel, glib, force=was_hidden) if panel.is_collapsed_visual() else panel.schedule_height_refresh()
    elif panel.win.get_visible():
        panel.win.hide()


def track_target_window(panel: Any, glib: Any, pm: Any) -> bool:
    if panel.quitting or panel.stopped:
        return False
    if panel.target_window_id is None or getattr(panel, "_dbus_inflight", False):
        return True
    from gi.repository import Gio

    idx = int(getattr(panel, "_dbus_endpoint_idx", 0)) % len(DBUS_WINDOW_ENDPOINTS)
    if panel.dbus_proxy is None:
        obj_path, iface = DBUS_WINDOW_ENDPOINTS[idx]
        try:
            panel.dbus_proxy = Gio.DBusProxy.new_for_bus_sync(
                Gio.BusType.SESSION,
                Gio.DBusProxyFlags.NONE,
                None,
                "org.gnome.Shell",
                obj_path,
                iface,
                None,
            )
        except Exception:
            panel.dbus_proxy = None
            panel._dbus_endpoint_idx = (idx + 1) % len(DBUS_WINDOW_ENDPOINTS)
            return True

    def on_done(proxy: Any, res: Any, _user: Any) -> None:
        panel._dbus_inflight = False
        try:
            raw = proxy.call_finish(res).unpack()[0]
            data = json.loads(raw) if isinstance(raw, str) else raw
            wins = data.get("windows", data) if isinstance(data, dict) else data
            if isinstance(wins, list):
                _handle_windows_list(panel, glib, pm, wins)
        except Exception:
            panel.dbus_proxy = None
            panel._dbus_endpoint_idx = (idx + 1) % len(DBUS_WINDOW_ENDPOINTS)

    panel._dbus_inflight = True
    try:
        panel.dbus_proxy.call("ListWindows", None, Gio.DBusCallFlags.NONE, 500, None, on_done, None)
    except Exception:
        panel._dbus_inflight = False
        panel.dbus_proxy = None
        panel._dbus_endpoint_idx = (idx + 1) % len(DBUS_WINDOW_ENDPOINTS)
    return True
