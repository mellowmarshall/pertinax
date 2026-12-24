#!/usr/bin/env python3
"""Browser-scoped flush left-edge GTK3 overlay panel for domstep (no desktop struts)."""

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
from panel_ctrl import (
    apply_state_cmd, bind_instant_button, check_all_tasks_visible, clear_glib_source,
    handle_query_cmd, measure_panel_height, present_and_focus_entry, write_dismiss, write_stop,
)
from panel_ipc import PanelServer
from panel_steps import StepListView
from panel_layout import detail_display_text, ease_out_cubic
from panel_theme import (
    MAX_PRIOR_TRAIL, PANEL_CSS, PANEL_INSET, PANEL_WIDTH, STATE_META,
    compute_panel_height, default_socket_path, draw_card_shadow,
    format_status_badge_from_progress, list_windows_dbus,
    overlay_bounds_for_window, pid_alive, query_workarea, should_auto_quit,
)
from panel_tree import TaskTree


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
            self.tree = TaskTree()
            self.prior_trail: list[str] = []
            self.paused = self.auto_paused = self.prev_paused = self.stopped = False
            self.stop_quit_id = self.ell_id = self.track_id = self.watch_id = 0
            self.steer: str | None = None
            self.steer_open = False
            self.ell_step = 0
            self.owner_pid = int(os.environ.get("DOMSTEP_PANEL_OWNER_PID") or 0)
            self.target_window_id: int | None = None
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
                self.scale = 1
                geom = (0, 0, 2560, 1440)
            self.workarea = query_workarea(geom, self.scale)
            wx, wy, _ww, wh = self.workarea
            init_h = compute_panel_height(0, False, False, wh)
            self.geom = (wx, wy, PANEL_WIDTH, init_h)
            self.cur_h = init_h
            self.target_h = init_h
            self.resize_anim_id = self._height_idle_id = 0
            self.anchor_xy = (wx, wy)
            self.max_panel_h = wh

            provider = Gtk.CssProvider()
            provider.load_from_data(PANEL_CSS)
            Gtk.StyleContext.add_provider_for_screen(
                Gdk.Screen.get_default(), provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
            )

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
            screen = self.win.get_screen()
            visual = screen.get_rgba_visual()
            if visual and screen.is_composited():
                self.win.set_visual(visual)
            if cairo is not None:
                self.win.connect("draw", self.on_draw)
            self.win.set_default_size(PANEL_WIDTH, init_h)
            self.win.connect("delete-event", lambda *_: (self.close_now(), True)[1])

            self.build_ui()
            self.win.realize()
            self.win.show_all()
            self.drawer.hide()
            self.goal_box.hide()
            self.apply_fixed_size(wx, wy, init_h, force=True)
            self.apply_header()
            self.server = PanelServer(sock_path, GLib, self.handle_msg)
            self.server.start()
            self.ell_id = GLib.timeout_add(350, self.tick_ellipsis)
            self.track_id = GLib.timeout_add(400, self.track_target_window)
            self.watch_id = GLib.timeout_add(1000, self.check_watchdog)

        def build_ui(self) -> None:
            outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
            outer.set_margin_top(PANEL_INSET[0])
            outer.set_margin_start(PANEL_INSET[1])
            outer.set_margin_end(PANEL_INSET[2])
            outer.set_margin_bottom(PANEL_INSET[3])
            self.win.add(outer)

            self.card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
            self.card.get_style_context().add_class("ds-card")
            outer.pack_start(self.card, True, True, 0)
            root = self.card

            header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            self.header_box = header
            header.get_style_context().add_class("ds-header")
            self.pill_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=5)
            self.pill_box.get_style_context().add_class("ds-pill")
            self.dot_lbl = Gtk.Label(label="●")
            self.dot_lbl.get_style_context().add_class("ds-dot")
            self.status_lbl = Gtk.Label(label="PLANNING")
            self.status_lbl.get_style_context().add_class("ds-status")
            self.pill_box.pack_start(self.dot_lbl, False, False, 0)
            self.pill_box.pack_start(self.status_lbl, False, False, 0)
            self.prog_lbl = Gtk.Label(label="")
            self.prog_lbl.get_style_context().add_class("ds-prog")
            close_btn = Gtk.Button(label="×")
            close_btn.set_tooltip_text("Close overlay")
            close_btn.get_style_context().add_class("ds-close")
            bind_instant_button(close_btn, Gdk, lambda _t: self.close_now())
            header.pack_start(self.pill_box, False, False, 0)
            header.pack_end(close_btn, False, False, 0)
            header.pack_end(self.prog_lbl, False, False, 0)
            root.pack_start(header, False, False, 0)

            self.goal_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=3)
            self.goal_box.get_style_context().add_class("ds-goal-box")
            gk = Gtk.Label(label="OBJECTIVE")
            gk.set_xalign(0.0)
            gk.get_style_context().add_class("ds-goal-kicker")
            self.goal_lbl = Gtk.Label(label="")
            self.goal_lbl.set_xalign(0.0)
            self.goal_lbl.set_line_wrap(True)
            self.goal_lbl.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
            self.goal_lbl.set_width_chars(18)
            self.goal_lbl.set_max_width_chars(24)
            self.goal_lbl.get_style_context().add_class("ds-goal-text")
            self.goal_box.pack_start(gk, False, False, 0)
            self.goal_box.pack_start(self.goal_lbl, False, False, 0)
            root.pack_start(self.goal_box, False, False, 0)

            self.detail_wrap = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
            self.detail_wrap.get_style_context().add_class("ds-detail-wrap")
            detail_scroll = Gtk.ScrolledWindow()
            detail_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
            detail_scroll.set_min_content_height(68)
            detail_scroll.set_max_content_height(68)
            detail_scroll.set_propagate_natural_height(False)
            detail_scroll.get_style_context().add_class("ds-detail-scroll")
            self.detail_lbl = Gtk.Label(label=self.tree.llm_text)
            self.detail_lbl.set_xalign(0.0)
            self.detail_lbl.set_yalign(0.0)
            self.detail_lbl.set_line_wrap(True)
            self.detail_lbl.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
            self.detail_lbl.set_width_chars(24)
            self.detail_lbl.set_max_width_chars(34)
            self.detail_lbl.get_style_context().add_class("ds-detail")
            detail_scroll.add(self.detail_lbl)
            self.detail_wrap.pack_start(detail_scroll, False, False, 0)
            root.pack_start(self.detail_wrap, False, False, 0)

            self.step_view = StepListView(Gtk, Pango, GLib)
            root.pack_start(self.step_view.scroll, True, True, 0)

            self.drawer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
            self.drawer.get_style_context().add_class("ds-drawer")
            dt = Gtk.Label(label="Steer model")
            dt.set_xalign(0.0)
            dt.get_style_context().add_class("ds-drawer-title")
            self.drawer.pack_start(dt, False, False, 0)
            erow = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            self.steer_entry = Gtk.Entry()
            self.steer_entry.set_placeholder_text("Tell the model what to do…")
            self.steer_entry.get_style_context().add_class("ds-entry")
            self.steer_entry.connect("activate", lambda *_: self.submit_steer())
            self.steer_entry.connect(
                "key-press-event",
                lambda _w, ev: (self.close_drawer(True), True)[1] if ev.keyval == Gdk.KEY_Escape else False,
            )
            send_btn = Gtk.Button(label="Send")
            send_btn.get_style_context().add_class("ds-btn-send")
            bind_instant_button(send_btn, Gdk, lambda _t: self.submit_steer())
            cancel_btn = Gtk.Button(label="Cancel")
            cancel_btn.get_style_context().add_class("ds-btn")
            bind_instant_button(cancel_btn, Gdk, lambda _t: self.close_drawer(True))
            erow.pack_start(self.steer_entry, True, True, 0)
            erow.pack_start(send_btn, False, False, 0)
            erow.pack_start(cancel_btn, False, False, 0)
            self.drawer.pack_start(erow, False, False, 0)
            root.pack_start(self.drawer, False, False, 0)

            ctrls = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            self.ctrls_box = ctrls
            ctrls.get_style_context().add_class("ds-controls")
            self.steer_btn = Gtk.Button(label="Steer")
            self.steer_btn.get_style_context().add_class("ds-btn")
            bind_instant_button(self.steer_btn, Gdk, self.toggle_steer)
            self.pause_btn = Gtk.Button(label="Pause")
            self.pause_btn.get_style_context().add_class("ds-btn")
            bind_instant_button(self.pause_btn, Gdk, lambda _t: self.toggle_pause())
            self.stop_btn = Gtk.Button(label="Stop")
            self.stop_btn.get_style_context().add_class("ds-btn")
            self.stop_btn.get_style_context().add_class("ds-btn-stop")
            bind_instant_button(self.stop_btn, Gdk, lambda _t: self.do_stop())
            ctrls.pack_start(self.steer_btn, True, True, 0)
            ctrls.pack_start(self.pause_btn, True, True, 0)
            ctrls.pack_start(self.stop_btn, True, True, 0)
            root.pack_start(ctrls, False, False, 0)

        def on_draw(self, _widget: Any, cr: Any) -> bool:
            draw_card_shadow(cr, self.card.get_allocation(), cairo)
            return False

        def apply_fixed_size(self, x: int, y: int, h: int, force: bool = False) -> None:
            want = (x, y, PANEL_WIDTH, h)
            if not force and want == self.geom:
                return
            self.geom = want
            self.cur_h = h
            g = Gdk.Geometry()
            g.min_width = PANEL_WIDTH
            g.max_width = PANEL_WIDTH
            g.min_height = h
            g.max_height = h
            mask = Gdk.WindowHints.MIN_SIZE | Gdk.WindowHints.MAX_SIZE
            self.win.set_geometry_hints(None, g, mask)
            self.win.move(x, y)
            self.win.resize(PANEL_WIDTH, h)

        def animate_height_to(self, target_h: int) -> None:
            if self.quitting or self.stopped:
                self.resize_anim_id = clear_glib_source(GLib, self.resize_anim_id)
                return
            if abs(target_h - self.target_h) <= 1 and (self.resize_anim_id or target_h == self.cur_h):
                return
            self.target_h = target_h
            self.resize_anim_id = clear_glib_source(GLib, self.resize_anim_id)
            if abs(target_h - self.cur_h) <= 2:
                self.apply_fixed_size(self.anchor_xy[0], self.anchor_xy[1], target_h)
                return
            start_h, t0 = self.cur_h, time.monotonic()

            def tick() -> bool:
                if self.quitting or self.stopped:
                    self.resize_anim_id = self._height_idle_id = 0
                    return False
                u = (time.monotonic() - t0) / 0.22
                h = ease_out_cubic(start_h, self.target_h, u)
                self.apply_fixed_size(self.anchor_xy[0], self.anchor_xy[1], h)
                if u >= 1.0:
                    self.resize_anim_id = self._height_idle_id = 0
                    return False
                return True

            self.resize_anim_id = GLib.timeout_add(16, tick)

        def refresh_height(self) -> None:
            h = measure_panel_height(
                [self.header_box, self.goal_box, self.detail_wrap, self.drawer, self.ctrls_box],
                self.step_view.task_blocks,
                PANEL_INSET[0] + PANEL_INSET[3],
                PANEL_WIDTH - PANEL_INSET[1] - PANEL_INSET[2],
                self.max_panel_h,
            )
            self.animate_height_to(h)

        def schedule_height_refresh(self) -> None:
            if self._height_idle_id or self.quitting or self.stopped:
                return
            self._height_idle_id = GLib.idle_add(lambda: (setattr(self, "_height_idle_id", 0), self.refresh_height(), False)[2])

        def all_tasks_visible(self) -> bool:
            return check_all_tasks_visible(self.step_view.task_blocks, self.step_view.scroll, self.target_h, self.max_panel_h)

        def sync_goal_ui(self) -> None:
            if self.tree.goal:
                self.goal_lbl.set_text(self.tree.goal)
                self.goal_box.show_all()
            else:
                self.goal_box.hide()

        def apply_header(self) -> None:
            eff = "stopped" if self.stopped else ("paused" if self.paused else self.tree.status)
            st_cls, pill, prog = format_status_badge_from_progress(eff, *self.tree.progress(), self.ell_step)
            psc, dsc = self.pill_box.get_style_context(), self.detail_lbl.get_style_context()
            for name in STATE_META:
                psc.remove_class(f"ds-pill-{name}")
                dsc.remove_class(f"ds-detail-{name}")
            psc.add_class(f"ds-pill-{st_cls}")
            dsc.add_class(f"ds-detail-{st_cls}")
            self.status_lbl.set_text(pill)
            self.prog_lbl.set_text(prog)
            detail_txt, muted = detail_display_text(self.tree)
            self.detail_lbl.set_text(detail_txt)
            dsc.add_class("ds-detail-muted") if muted else dsc.remove_class("ds-detail-muted")
            self.pause_btn.set_label("Resume" if self.paused else "Pause")
            bsc = self.pause_btn.get_style_context()
            bsc.add_class("ds-btn-paused") if self.paused else bsc.remove_class("ds-btn-paused")
            self.sync_goal_ui()
            self.schedule_height_refresh()

        def tick_ellipsis(self) -> bool:
            if self.quitting or self.stopped:
                return False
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
            if focused or self.steer_open:
                nx, ny, _nw, max_h = overlay_bounds_for_window(
                    (int(match.get("x", 0)), int(match.get("y", 0)), int(match.get("w", 2560)), int(match.get("h", 1392))),
                    self.workarea,
                )
                moved = (nx, ny) != self.anchor_xy or max_h != self.max_panel_h
                was_hidden = not self.win.get_visible()
                self.anchor_xy, self.max_panel_h = (nx, ny), max_h
                if was_hidden:
                    self.win.show()
                if moved or was_hidden:
                    self.schedule_height_refresh()
            elif self.win.get_visible():
                self.win.hide()
            return True

        def check_watchdog(self) -> bool:
            if self.quitting:
                return False
            if should_auto_quit(self.tree.status, time.monotonic() - self.last_activity_ts, pid_alive(self.owner_pid), self.paused, self.stopped):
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
            self.resize_anim_id = clear_glib_source(GLib, self.resize_anim_id)
            self._height_idle_id = clear_glib_source(GLib, self._height_idle_id)
            self.stop_quit_id = clear_glib_source(GLib, self.stop_quit_id)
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
            self.resize_anim_id = clear_glib_source(GLib, self.resize_anim_id)
            self._height_idle_id = clear_glib_source(GLib, self._height_idle_id)
            self.stop_quit_id = clear_glib_source(GLib, self.stop_quit_id)
            self.ell_id = clear_glib_source(GLib, self.ell_id)
            self.track_id = clear_glib_source(GLib, self.track_id)
            self.watch_id = clear_glib_source(GLib, self.watch_id)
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
