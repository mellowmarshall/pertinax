#!/usr/bin/env python3
"""Browser-scoped left/right edge GTK3 overlay panel for pertinax (no desktop struts, zero Cairo)."""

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
from panel_chrome import apply_panel_header, apply_toggle_styles, set_label_if_changed
from panel_ctrl import (
    apply_state_cmd, check_all_tasks_visible, clear_glib_source,
    handle_query_cmd, present_and_focus_entry, write_dismiss, write_stop,
)
from panel_ipc import PanelServer
from panel_layout import DONE_HOLD_SEC, format_elapsed
import panel_modes as pm
from panel_prefs import load_prefs, save_prefs
from panel_state import effective_state
from panel_theme import (
    MAX_PRIOR_TRAIL, PANEL_CSS, PANEL_WIDTH, compute_panel_height,
    default_socket_path, pid_alive, query_workarea, should_auto_quit,
)
from panel_tree import TaskTree
from panel_view import build_panel_ui
import panel_window as pw


def run_panel(sock_path: Path) -> None:
    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    from gi.repository import Gdk, GLib, Gtk, Pango

    class PertinaxPanel:
        def __init__(self) -> None:
            self.gtk = Gtk
            self.sock_path = sock_path
            self.session_id = os.environ.get("PERTINAX_PANEL_SESSION_ID", "").strip()
            self.prefs = load_prefs()
            self.tree = TaskTree()
            self.paused = self.auto_paused = self.prev_paused = self.stopped = False
            self.confirm_pending = False
            self.confirm_decision: bool | None = None
            self.takeover_lines = ""
            self.owner_offline = False
            self.owner_dead_streak = 0
            self.stop_hold_until = 0.0
            self.viewport_h: float | None = None
            self.prior_trail: list[str] = []
            self.hovering = self.hover_expanded = False
            self.stop_quit_id = self.ell_id = self.track_id = self.watch_id = 0
            self._leave_timer_id = self._done_timer_id = self.resize_anim_id = self._height_idle_id = 0
            self._resize_guard_until = 0.0
            self._move_fix_tries = 0
            self._dbus_inflight = False
            self.done_active_elapsed = 0.0
            self.done_last_tick_ts: float | None = None
            self.steer: str | None = None
            self.steer_open = False
            self._last_timer_txt = ""
            self.owner_pid = int(os.environ.get("PERTINAX_PANEL_OWNER_PID") or 0)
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
            self.cur_h, self.target_h = init_h, init_h
            self.anchor_xy, self.max_panel_h = (wx, wy), wh

            provider = Gtk.CssProvider()
            provider.load_from_data(PANEL_CSS)
            Gtk.StyleContext.add_provider_for_screen(
                Gdk.Screen.get_default(), provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
            )

            self.win = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
            self.win.set_title("pertinax-panel")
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
            self.win.connect("enter-notify-event", lambda _w, ev: pm.handle_hover_enter(self, Gdk, GLib, ev))
            self.win.connect("leave-notify-event", lambda _w, ev: pm.handle_hover_leave(self, Gdk, GLib, ev))
            self.win.connect("configure-event", lambda _w, ev: pw.handle_configure(self, ev))
            self.win.connect("delete-event", lambda *_: (self.close_now(), True)[1])

            build_panel_ui(self, Gtk, Gdk, Pango, GLib)
            self.win.realize()
            self.win.show_all()
            self.drawer.hide()
            self.ell_box.hide()
            self.close_footer_btn.hide()
            self.slot_cap_lbl.hide()
            self.apply_dock_margins()
            pm.sync_collapse_mode(self, GLib, force=True)
            self.apply_header()

            self.server = PanelServer(sock_path, GLib, self.handle_msg)
            self.server.start()
            self.ell_id = GLib.timeout_add(500, self.tick_clock)
            self.track_id = GLib.timeout_add(400, self.track_target_window)
            self.watch_id = GLib.timeout_add(1000, self.check_watchdog)

        def is_collapsed_visual(self) -> bool:
            return pm.is_collapsed_visual(self)

        def apply_dock_margins(self) -> None:
            pw.apply_dock_margins(self)

        def apply_fixed_size(self, x: int, y: int, h: int, w: int = PANEL_WIDTH, force: bool = False) -> None:
            pw.apply_fixed_size(self, Gdk, x, y, h, w=w, force=force)

        def measure_target_h(self) -> int:
            return pw.measure_target_h(self)

        def refresh_height(self) -> None:
            pw.refresh_height(self, Gdk, GLib)

        def schedule_height_refresh(self) -> None:
            pw.schedule_height_refresh(self, Gdk, GLib)

        def force_expand(self) -> None:
            self.hover_expanded = True
            pm.sync_collapse_mode(self, GLib, force=True)

        def all_tasks_visible(self) -> bool:
            return True if self.is_collapsed_visual() else check_all_tasks_visible(
                self.step_view.task_blocks, self.step_view.scroll, self.target_h, self.max_panel_h
            )

        def flip_side(self) -> None:
            pm.apply_prefs_update(self, GLib, {"dock_side": "right" if self.prefs["dock_side"] == "left" else "left"})

        def toggle_collapse(self) -> None:
            self.hover_expanded = False
            pm.apply_prefs_update(self, GLib, {"collapsed": not self.prefs["collapsed"]})

        def toggle_auto(self) -> None:
            self.prefs = save_prefs({**self.prefs, "full_auto": not self.prefs["full_auto"]})
            if self.prefs["full_auto"] and self.confirm_pending:
                self.decide_confirm(True)
                return
            apply_toggle_styles(
                self.toggles["auto_btn"], self.toggles["focus_btn"],
                self.prefs["full_auto"], self.prefs["focus_mode"],
                confirm_pending=self.confirm_pending,
                input_mode=self.prefs.get("input_mode", "natural"),
                natural_btn=self.toggles.get("natural_btn"),
                dom_btn=self.toggles.get("dom_btn"),
            )

        def toggle_focus(self) -> None:
            self.prefs = save_prefs({**self.prefs, "focus_mode": "background" if self.prefs["focus_mode"] == "focus" else "focus"})
            apply_toggle_styles(
                self.toggles["auto_btn"], self.toggles["focus_btn"],
                self.prefs["full_auto"], self.prefs["focus_mode"],
                confirm_pending=self.confirm_pending,
                input_mode=self.prefs.get("input_mode", "natural"),
                natural_btn=self.toggles.get("natural_btn"),
                dom_btn=self.toggles.get("dom_btn"),
            )

        def set_input_mode(self, mode: str) -> None:
            norm = "dom" if mode == "dom" else "natural"
            self.prefs = save_prefs({**self.prefs, "input_mode": norm})
            apply_toggle_styles(
                self.toggles["auto_btn"], self.toggles["focus_btn"],
                self.prefs["full_auto"], self.prefs["focus_mode"],
                confirm_pending=self.confirm_pending,
                input_mode=self.prefs["input_mode"],
                natural_btn=self.toggles.get("natural_btn"),
                dom_btn=self.toggles.get("dom_btn"),
            )

        def apply_prefs_update(self, req: dict[str, Any]) -> None:
            pm.apply_prefs_update(self, GLib, req)

        def set_confirm_prompt(self, label: str, detail: str) -> None:
            pm.set_confirm_prompt(self, GLib, label, detail)

        def clear_confirm_prompt(self) -> None:
            self.confirm_pending = False

        def decide_confirm(self, allow: bool) -> None:
            self.confirm_decision = bool(allow)
            self.clear_confirm_prompt()
            self.paused = self.auto_paused = False
            if allow:
                self.tree.clear_paused("Approved once — continuing")
            else:
                self.tree.status = "thinking"
                self.tree.clear_paused("Declined. The assistant is choosing another way.")
            self.render_steps()
            self.apply_header()

        def keep_control(self) -> None:
            self.auto_paused = False
            self.paused = True
            self.last_activity_ts = time.monotonic()
            self.tree.llm_text = "Paused — you have control"
            self.render_steps()
            self.apply_header()

        def done_remaining_s(self) -> float:
            if self.target_window_id is not None:
                return 0.0
            return max(0.0, DONE_HOLD_SEC - self.done_active_elapsed) if self.tree.status == "done" else 0.0

        def sync_goal_ui(self) -> None:
            gsc = self.goal_lbl.get_style_context()
            if self.tree.goal:
                set_label_if_changed(self.goal_lbl, self.tree.goal)
                gsc.remove_class("ds-goal-placeholder")
            else:
                set_label_if_changed(self.goal_lbl, "Waiting for task")
                gsc.add_class("ds-goal-placeholder")

        def update_timer_labels(self) -> None:
            txt = format_elapsed(self.tree.elapsed_seconds())
            if txt != self._last_timer_txt:
                self._last_timer_txt = txt
                self.hdr_acts["timer"].set_text(txt)

        def apply_header(self) -> None:
            apply_panel_header(self, GLib, pm)

        def tick_clock(self) -> bool:
            if self.quitting or self.stopped:
                return False
            self.update_timer_labels()
            if effective_state(self) == "idle":
                self.apply_header()
            return True

        def track_target_window(self) -> bool:
            return pw.track_target_window(self, GLib, pm)

        def check_watchdog(self) -> bool:
            if self.quitting:
                return False
            alive = pid_alive(self.owner_pid)
            if self.target_window_id is not None and self.owner_pid > 0:
                if alive:
                    if self.owner_dead_streak or self.owner_offline:
                        self.owner_dead_streak = 0
                        self.owner_offline = False
                        self.apply_header()
                else:
                    self.owner_dead_streak += 1
                    if self.owner_dead_streak >= 3 and not self.owner_offline:
                        self.owner_offline = True
                        if self.tree.run_ended_ts is None:
                            self.tree.run_ended_ts = time.monotonic()
                        self.render_steps()
                        self.apply_header()
            if should_auto_quit(
                self.tree.status, time.monotonic() - self.last_activity_ts, alive,
                self.paused, self.stopped, done_elapsed=self.done_active_elapsed, hovering=self.hovering,
                has_target_window=(self.target_window_id is not None),
            ):
                self.quit()
                return False
            if effective_state(self) == "idle":
                self.apply_header()
            return True

        def render_steps(self) -> None:
            eff = effective_state(self)
            self.step_view.render(self.tree.display_tasks(), self.tree.active_task_idx, ui_state=eff)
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
            self.render_steps()
            self.apply_header()

        def close_drawer(self, restore_pause: bool) -> None:
            self.steer_open = False
            self.drawer.hide()
            self.win.set_accept_focus(False)
            if restore_pause:
                self.paused = self.prev_paused
            self.render_steps()
            self.apply_header()

        def submit_steer(self) -> None:
            text = self.steer_entry.get_text().strip()
            if not text:
                return
            self.steer, self.last_activity_ts = text, time.monotonic()
            self.steer_entry.set_text("")
            self.clear_confirm_prompt()
            self.paused = self.auto_paused = False
            self.tree.clear_paused(f"Steering: {text[:120]}")
            self.close_drawer(False)
            self.render_steps()
            self.apply_header()

        def toggle_pause(self) -> None:
            if self.confirm_pending:
                return
            self.paused, self.auto_paused, self.last_activity_ts = not self.paused, False, time.monotonic()
            if not self.paused:
                if self.steer_open:
                    self.close_drawer(False)
                self.tree.clear_paused("Resuming")
            else:
                self.tree.llm_text = "Paused"
            self.render_steps()
            self.apply_header()

        def schedule_quit(self, delay_ms: int) -> None:
            self.stop_quit_id = clear_glib_source(GLib, self.stop_quit_id)
            self.stop_quit_id = GLib.timeout_add(delay_ms, self.quit)

        def do_stop(self) -> None:
            if self.stopped or self.quitting:
                return
            self.resize_anim_id = clear_glib_source(GLib, self.resize_anim_id)
            self.stopped, self.paused, self.auto_paused, self.last_activity_ts = True, False, False, time.monotonic()
            self.stop_hold_until = time.monotonic() + 1.2
            self.clear_confirm_prompt()
            write_stop(self.sock_path, self.session_id, self.owner_pid, self.target_window_id)
            write_dismiss(self.sock_path, self.session_id, self.owner_pid, self.target_window_id)
            if self.steer_open:
                self.close_drawer(False)
            for b in (self.stop_btn, self.pause_btn, self.steer_btn):
                b.set_sensitive(False)
            self.tree.llm_text = "Automation stopped"
            self.render_steps()
            self.apply_header()
            self.schedule_quit(1200)

        def close_now(self) -> None:
            if self.quitting:
                return
            eff = effective_state(self)
            for attr in ("resize_anim_id", "_height_idle_id", "stop_quit_id", "_leave_timer_id", "_done_timer_id"):
                setattr(self, attr, clear_glib_source(GLib, getattr(self, attr)))
            if eff not in ("done", "failed", "stopped", "offline"):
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
            self.step_view.cancel_scroll()
            for attr in ("resize_anim_id", "_height_idle_id", "stop_quit_id", "ell_id", "track_id", "watch_id", "_leave_timer_id", "_done_timer_id"):
                setattr(self, attr, clear_glib_source(GLib, getattr(self, attr)))
            self.win.hide()
            self.win.destroy()
            self.server.close()
            Gtk.main_quit()
            return False

    panel = PertinaxPanel()
    signal.signal(signal.SIGTERM, lambda *_: GLib.idle_add(panel.quit))
    signal.signal(signal.SIGINT, lambda *_: GLib.idle_add(panel.quit))
    Gtk.main()


if __name__ == "__main__":
    run_panel(default_socket_path())
