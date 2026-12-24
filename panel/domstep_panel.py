#!/usr/bin/env python3
"""Browser-scoped left/right edge GTK3 overlay panel for domstep (no desktop struts)."""

from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    os.environ.setdefault("GDK_BACKEND", "x11")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panel_chrome import apply_toggle_styles
from panel_ctrl import (
    apply_state_cmd, check_all_tasks_visible, clear_glib_source,
    handle_query_cmd, measure_panel_height, present_and_focus_entry, write_dismiss, write_stop,
)
from panel_ipc import PanelServer
from panel_layout import (
    COLLAPSED_WIDTH, DONE_HOLD_SEC, detail_display_text, ease_out_cubic, format_elapsed,
)
import panel_modes as pm
from panel_prefs import load_prefs, save_prefs
from panel_theme import (
    MAX_PRIOR_TRAIL, PANEL_CSS, PANEL_INSET, PANEL_WIDTH, STATE_META,
    compute_panel_height, default_socket_path, draw_card_shadow,
    format_status_badge_from_progress, list_windows_dbus, pid_alive, query_workarea, should_auto_quit,
)
from panel_tree import TaskTree
from panel_view import build_panel_ui


def run_panel(sock_path: Path) -> None:
    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    from gi.repository import Gdk, GLib, Gtk, Pango
    try:
        gi.require_foreign("cairo")
        import cairo
    except Exception:
        cairo = None

    class DomstepPanel:
        def __init__(self) -> None:
            self.sock_path = sock_path
            self.session_id = os.environ.get("DOMSTEP_PANEL_SESSION_ID", "").strip()
            self.prefs = load_prefs()
            self.tree = TaskTree()
            self.prior_trail: list[str] = []
            self.paused = self.auto_paused = self.prev_paused = self.stopped = False
            self.confirm_pending = False
            self.confirm_decision: bool | None = None
            self.hovering = self.hover_expanded = False
            self.stop_quit_id = self.ell_id = self.track_id = self.watch_id = 0
            self._leave_timer_id = self._done_timer_id = self.resize_anim_id = self._height_idle_id = 0
            self._resize_guard_until = 0.0
            self.done_active_elapsed = 0.0
            self.done_last_tick_ts: float | None = None
            self.steer: str | None = None
            self.steer_open = False
            self.ell_step = 0
            self._last_timer_txt = ""
            self.owner_pid = int(os.environ.get("DOMSTEP_PANEL_OWNER_PID") or 0)
            self.target_window_id: int | None = None
            self.last_win_geom: tuple[int, int, int, int] | None = None
            self.dbus_proxy: Any = None
            self.last_activity_ts = time.monotonic()
            self.last_poll_ts = 0.0
            self.quitting = False

            display = Gdk.Display.get_default()
            monitor = (display.get_primary_monitor() or display.get_monitor(0)) if display else None
            if monitor is not None:
                mg = monitor.get_geometry()
                self.scale = max(1, int(monitor.get_scale_factor()))
                geom = (mg.x, mg.y, mg.width, mg.height)
            else:
                self.scale, geom = 1, (0, 0, 2560, 1440)
            self.workarea = query_workarea(geom, self.scale)
            wx, wy, _ww, wh = self.workarea
            init_h = compute_panel_height(0, False, False, wh)
            self.geom = (wx, wy, PANEL_WIDTH, init_h)
            self.cur_w, self.cur_h, self.target_h = PANEL_WIDTH, init_h, init_h
            self.anchor_xy, self.max_panel_h = (wx, wy), wh

            provider = Gtk.CssProvider()
            provider.load_from_data(PANEL_CSS)
            Gtk.StyleContext.add_provider_for_screen(Gdk.Screen.get_default(), provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)

            self.win = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
            self.win.set_title("domstep-panel")
            self.win.set_decorated(False)
            self.win.set_resizable(True)
            self.win.set_keep_above(True)
            self.win.set_skip_taskbar_hint(True)
            self.win.set_skip_pager_hint(True)
            self.win.set_accept_focus(False)
            self.win.set_type_hint(Gdk.WindowTypeHint.UTILITY)
            self.win.set_app_paintable(True)
            self.win.add_events(Gdk.EventMask.ENTER_NOTIFY_MASK | Gdk.EventMask.LEAVE_NOTIFY_MASK)
            screen = self.win.get_screen()
            visual = screen.get_rgba_visual()
            if visual and screen.is_composited():
                self.win.set_visual(visual)
            if cairo is not None:
                self.win.connect("draw", self.on_draw)
            self.win.connect("enter-notify-event", lambda _w, ev: pm.handle_hover_enter(self, Gdk, GLib, ev))
            self.win.connect("leave-notify-event", lambda _w, ev: pm.handle_hover_leave(self, Gdk, GLib, ev))
            self.win.connect("delete-event", lambda *_: (self.close_now(), True)[1])

            build_panel_ui(self, Gtk, Gdk, Pango, GLib)
            self.win.realize()
            self.win.show_all()
            for w in (self.drawer, self.goal_box, self.confirm_bar["box"], self.done_bar["box"]):
                w.hide()
            pm.sync_collapse_mode(self, GLib, force=True)
            self.apply_header()
            self.server = PanelServer(sock_path, GLib, self.handle_msg)
            self.server.start()
            self.ell_id = GLib.timeout_add(350, self.tick_ellipsis)
            self.track_id = GLib.timeout_add(400, self.track_target_window)
            self.watch_id = GLib.timeout_add(1000, self.check_watchdog)

        def is_collapsed_visual(self) -> bool:
            return pm.is_collapsed_visual(self)

        def on_draw(self, _widget: Any, cr: Any) -> bool:
            target = self.pill["row"] if self.is_collapsed_visual() else self.card
            draw_card_shadow(cr, target.get_allocation(), cairo)
            return False

        def apply_fixed_size(self, x: int, y: int, h: int, w: int = PANEL_WIDTH, force: bool = False) -> None:
            want = (x, y, w, h)
            if not force and want == self.geom:
                return
            self._resize_guard_until = time.monotonic() + 0.18
            self.geom, self.cur_w, self.cur_h, self.anchor_xy = want, w, h, (x, y)
            g = Gdk.Geometry()
            g.min_width = g.max_width = w
            g.min_height = g.max_height = h
            self.win.set_geometry_hints(None, g, Gdk.WindowHints.MIN_SIZE | Gdk.WindowHints.MAX_SIZE)
            self.win.move(x, y)
            self.win.resize(w, h)

        def force_expand(self) -> None:
            self.hover_expanded = True
            pm.sync_collapse_mode(self, GLib, force=True)

        def measure_target_h(self) -> int:
            return measure_panel_height(
                [self.header_box, self.toggles["box"], self.goal_box, self.detail_wrap,
                 self.confirm_bar["box"], self.done_bar["box"], self.drawer, self.ctrls_box],
                self.step_view.task_blocks, PANEL_INSET[0] + PANEL_INSET[3],
                PANEL_WIDTH - PANEL_INSET[1] - PANEL_INSET[2], self.max_panel_h,
            )

        def animate_height_to(self, target_h: int) -> None:
            if self.quitting or self.stopped or self.is_collapsed_visual():
                self.resize_anim_id = clear_glib_source(GLib, self.resize_anim_id)
                return
            ox, oy, _oh = pm.compute_anchor(self, PANEL_WIDTH)
            if abs(target_h - self.target_h) <= 1 and (self.resize_anim_id or target_h == self.cur_h) and (ox, oy) == self.anchor_xy:
                return
            self.target_h = target_h
            self.resize_anim_id = clear_glib_source(GLib, self.resize_anim_id)
            if abs(target_h - self.cur_h) <= 2:
                self.apply_fixed_size(ox, oy, target_h)
                return
            start_h, t0 = self.cur_h, time.monotonic()

            def tick() -> bool:
                if self.quitting or self.stopped or self.is_collapsed_visual():
                    self.resize_anim_id = self._height_idle_id = 0
                    return False
                u = (time.monotonic() - t0) / 0.22
                self.apply_fixed_size(ox, oy, ease_out_cubic(start_h, self.target_h, u))
                if u >= 1.0:
                    self.resize_anim_id = self._height_idle_id = 0
                    return False
                return True

            self.resize_anim_id = GLib.timeout_add(16, tick)

        def refresh_height(self) -> None:
            if not self.is_collapsed_visual():
                self.animate_height_to(self.measure_target_h())

        def schedule_height_refresh(self) -> None:
            if not self._height_idle_id and not self.quitting and not self.stopped:
                self._height_idle_id = GLib.idle_add(lambda: (setattr(self, "_height_idle_id", 0), self.refresh_height(), False)[2])

        def all_tasks_visible(self) -> bool:
            return True if self.is_collapsed_visual() else check_all_tasks_visible(self.step_view.task_blocks, self.step_view.scroll, self.target_h, self.max_panel_h)

        def flip_side(self) -> None:
            pm.apply_prefs_update(self, GLib, {"dock_side": "right" if self.prefs["dock_side"] == "left" else "left"})

        def toggle_collapse(self) -> None:
            self.hover_expanded = False
            pm.apply_prefs_update(self, GLib, {"collapsed": not self.prefs["collapsed"]})

        def toggle_auto(self) -> None:
            self.prefs = save_prefs({**self.prefs, "full_auto": not self.prefs["full_auto"]})
            apply_toggle_styles(self.toggles["auto_btn"], self.toggles["focus_btn"], self.prefs["full_auto"], self.prefs["focus_mode"])

        def toggle_focus(self) -> None:
            self.prefs = save_prefs({**self.prefs, "focus_mode": "background" if self.prefs["focus_mode"] == "focus" else "focus"})
            apply_toggle_styles(self.toggles["auto_btn"], self.toggles["focus_btn"], self.prefs["full_auto"], self.prefs["focus_mode"])

        def apply_prefs_update(self, req: dict[str, Any]) -> None:
            pm.apply_prefs_update(self, GLib, req)

        def set_confirm_prompt(self, label: str, detail: str) -> None:
            pm.set_confirm_prompt(self, GLib, label, detail)

        def clear_confirm_prompt(self) -> None:
            self.confirm_pending = False
            self.confirm_bar["box"].hide()

        def decide_confirm(self, allow: bool) -> None:
            self.confirm_decision = bool(allow)
            self.clear_confirm_prompt()
            self.paused = self.auto_paused = False
            self.tree.clear_paused("Approved once — continuing…" if allow else "Cancelled by user")
            self.apply_header()

        def done_remaining_s(self) -> float:
            if self.target_window_id is not None:
                return 0.0
            return max(0.0, DONE_HOLD_SEC - self.done_active_elapsed) if self.tree.status == "done" else 0.0

        def sync_goal_ui(self) -> None:
            if self.tree.goal:
                self.goal_lbl.set_text(self.tree.goal)
                self.goal_box.show_all()
            else:
                self.goal_box.hide()

        def update_timer_labels(self) -> None:
            txt = format_elapsed(self.tree.elapsed_seconds())
            if txt != self._last_timer_txt:
                self._last_timer_txt = txt
                self.hdr_acts["timer"].set_text(txt)
                self.pill["timer"].set_text(txt)

        def apply_header(self) -> None:
            eff = "stopped" if self.stopped else ("confirm" if self.confirm_pending else ("paused" if self.paused else self.tree.status))
            st_cls, pill, prog = format_status_badge_from_progress(eff, *self.tree.progress(), self.ell_step)
            psc, dsc = self.pill_box.get_style_context(), self.detail_lbl.get_style_context()
            for name in STATE_META:
                psc.remove_class(f"ds-pill-{name}")
                dsc.remove_class(f"ds-detail-{name}")
            psc.add_class(f"ds-pill-{st_cls}")
            dsc.add_class(f"ds-detail-{st_cls}")
            self.status_lbl.set_text(pill)
            self.prog_lbl.set_text(prog)
            self.pill["lbl"].set_text(pill.rstrip("."))
            self.pill["prog"].set_text(prog)
            self.update_timer_labels()
            detail_txt, muted = detail_display_text(self.tree)
            if eff == "done" and (not detail_txt or detail_txt in ("Completed", "Preparing…")):
                detail_txt, muted = self.tree.done_summary_text(), False
            self.detail_lbl.set_text(detail_txt)
            dsc.add_class("ds-detail-muted") if muted else dsc.remove_class("ds-detail-muted")
            self.pause_btn.set_label("Resume" if self.paused else "Pause")
            bsc = self.pause_btn.get_style_context()
            bsc.add_class("ds-btn-paused") if self.paused else bsc.remove_class("ds-btn-paused")
            self.hdr_acts["collapse_btn"].set_label("+" if self.prefs["collapsed"] else "—")
            if eff == "done" and not self.stopped:
                if not self._done_timer_id:
                    self.done_active_elapsed, self.done_last_tick_ts = 0.0, time.monotonic()
                    self.done_bar["box"].show_all()
                    self._done_timer_id = GLib.timeout_add(100, lambda: pm.tick_done_countdown(self))
            else:
                self._done_timer_id = clear_glib_source(GLib, self._done_timer_id)
                self.done_bar["box"].hide()
            self.sync_goal_ui()
            self.schedule_height_refresh()

        def tick_ellipsis(self) -> bool:
            if self.quitting or self.stopped:
                return False
            self.update_timer_labels()
            if self.tree.status in ("planning", "thinking", "visual") and not self.paused:
                self.ell_step = (self.ell_step + 1) % 3
                _st, pill, _prog = format_status_badge_from_progress(self.tree.status, *self.tree.progress(), self.ell_step)
                self.status_lbl.set_text(pill)
            return True

        def track_target_window(self) -> bool:
            if self.quitting or self.stopped:
                return False
            if self.target_window_id is None:
                return True
            self.dbus_proxy, wins = list_windows_dbus(self.dbus_proxy)
            if wins is None:
                return True
            match = next((w for w in wins if w.get("id") == self.target_window_id), None)
            if match is None:
                self.quit()
                return False
            pid = match.get("pid")
            focused = bool(match.get("focused") or (pid and any(w.get("pid") == pid and w.get("focused") for w in wins)))
            if focused or self.steer_open or self.confirm_pending:
                self.last_win_geom = (int(match.get("x", 0)), int(match.get("y", 0)), int(match.get("w", 2560)), int(match.get("h", 1392)))
                nx, ny, max_h = pm.compute_anchor(self, COLLAPSED_WIDTH if self.is_collapsed_visual() else PANEL_WIDTH)
                moved = (nx, ny) != self.anchor_xy or max_h != self.max_panel_h
                was_hidden = not self.win.get_visible()
                self.max_panel_h = max_h
                if was_hidden:
                    self.win.show()
                if moved or was_hidden:
                    pm.sync_collapse_mode(self, GLib, force=was_hidden) if self.is_collapsed_visual() else self.schedule_height_refresh()
            elif self.win.get_visible():
                self.win.hide()
            return True

        def check_watchdog(self) -> bool:
            if self.quitting:
                return False
            if should_auto_quit(
                self.tree.status, time.monotonic() - self.last_activity_ts, pid_alive(self.owner_pid),
                self.paused, self.stopped, done_elapsed=self.done_active_elapsed, hovering=self.hovering,
                has_target_window=(self.target_window_id is not None),
            ):
                self.quit()
                return False
            return True

        def render_steps(self) -> None:
            self.step_view.render(self.tree.display_tasks(), self.tree.active_task_idx)
            self.sync_goal_ui()
            self.schedule_height_refresh()

        def toggle_steer(self, ev_time: int = 0) -> None:
            if self.steer_open:
                self.close_drawer(True)
                return
            self.prev_paused, self.paused, self.auto_paused, self.steer_open = self.paused, True, False, True
            if self.prefs["collapsed"]:
                self.hover_expanded = True
                pm.sync_collapse_mode(self, GLib, force=True)
            self.drawer.show_all()
            present_and_focus_entry(self.win, self.steer_entry, Gdk, GLib, ev_time)
            self.schedule_height_refresh()
            self.apply_header()

        def close_drawer(self, restore_pause: bool) -> None:
            self.steer_open = False
            self.drawer.hide()
            self.win.set_accept_focus(False)
            if restore_pause:
                self.paused = self.prev_paused
            self.schedule_height_refresh()
            self.apply_header()

        def submit_steer(self) -> None:
            text = self.steer_entry.get_text().strip()
            if not text:
                return
            self.steer, self.last_activity_ts = text, time.monotonic()
            self.steer_entry.set_text("")
            self.paused = self.auto_paused = False
            self.tree.clear_paused(f"Steering: {text[:120]}")
            self.close_drawer(False)
            self.render_steps()
            self.apply_header()

        def toggle_pause(self) -> None:
            self.paused, self.auto_paused, self.last_activity_ts = not self.paused, False, time.monotonic()
            if not self.paused:
                if self.steer_open:
                    self.close_drawer(False)
                self.clear_confirm_prompt()
                self.tree.clear_paused("Resuming…")
                self.render_steps()
            else:
                self.tree.llm_text = "Paused — act on the page, steer, or click Resume"
            self.apply_header()

        def schedule_quit(self, delay_ms: int) -> None:
            self.stop_quit_id = clear_glib_source(GLib, self.stop_quit_id)
            self.stop_quit_id = GLib.timeout_add(delay_ms, self.quit)

        def do_stop(self) -> None:
            if self.stopped or self.quitting:
                return
            self.resize_anim_id = clear_glib_source(GLib, self.resize_anim_id)
            self.stopped, self.paused, self.auto_paused, self.last_activity_ts = True, False, False, time.monotonic()
            self.clear_confirm_prompt()
            write_stop(self.sock_path, self.session_id, self.owner_pid, self.target_window_id)
            write_dismiss(self.sock_path, self.session_id, self.owner_pid, self.target_window_id)
            if self.steer_open:
                self.close_drawer(False)
            for b in (self.stop_btn, self.pause_btn, self.steer_btn):
                b.set_sensitive(False)
            self.tree.llm_text = "Stopped by user — halting automation"
            self.apply_header()
            self.schedule_quit(450)

        def close_now(self) -> None:
            if self.quitting:
                return
            for attr in ("resize_anim_id", "_height_idle_id", "stop_quit_id", "_leave_timer_id", "_done_timer_id"):
                setattr(self, attr, clear_glib_source(GLib, getattr(self, attr)))
            write_dismiss(self.sock_path, self.session_id, self.owner_pid, self.target_window_id)
            if self.paused and (time.monotonic() - self.last_poll_ts) < 5.0:
                self.stopped = True
                write_stop(self.sock_path, self.session_id, self.owner_pid, self.target_window_id)
            self.quit()

        def handle_msg(self, req: dict[str, Any]) -> dict[str, Any]:
            cmd = req.get("cmd")
            if cmd != "poll":
                self.last_activity_ts = time.monotonic()
            early = handle_query_cmd(self, cmd, req, GLib, MAX_PRIOR_TRAIL)
            if early is not None:
                return early
            err = apply_state_cmd(self, cmd, req)
            if err is not None:
                return err
            self.render_steps()
            self.apply_header()
            return {"ok": True}

        def quit(self) -> bool:
            if self.quitting:
                return False
            self.quitting = True
            for attr in ("resize_anim_id", "_height_idle_id", "stop_quit_id", "ell_id", "track_id", "watch_id", "_leave_timer_id", "_done_timer_id"):
                setattr(self, attr, clear_glib_source(GLib, getattr(self, attr)))
            self.win.hide()
            self.win.destroy()
            self.server.close()
            Gtk.main_quit()
            return False

    panel = DomstepPanel()
    signal.signal(signal.SIGTERM, lambda *_: GLib.idle_add(panel.quit))
    signal.signal(signal.SIGINT, lambda *_: GLib.idle_add(panel.quit))
    Gtk.main()


if __name__ == "__main__":
    run_panel(default_socket_path())
