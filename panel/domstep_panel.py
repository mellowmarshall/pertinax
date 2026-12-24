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
from panel_ipc import PanelServer
from panel_steps import StepListView
from panel_theme import (
    MAX_PRIOR_TRAIL, PANEL_CSS, PANEL_INSET, PANEL_WIDTH, STATE_META,
    compute_panel_height, default_socket_path, draw_card_shadow, format_status_badge,
    list_windows_dbus, merge_live_and_upcoming, overlay_bounds_for_window,
    pid_alive, query_workarea, reconcile_panel_state, should_auto_quit,
)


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
            self.status = "planning"
            self.goal = ""
            self.llm_text = "Preparing panel…"
            self.steps: list[dict[str, Any]] = []
            self.upcoming: list[str] = []
            self.rendered_steps: list[dict[str, Any]] = []
            self.prior_trail: list[str] = []
            self.active_index = 0
            self.paused = False
            self.auto_paused = False
            self.prev_paused = False
            self.stopped = False
            self.stop_quit_id = 0
            self.steer: str | None = None
            self.steer_open = False
            self.ell_step = 0
            self.owner_pid = int(os.environ.get("DOMSTEP_PANEL_OWNER_PID") or 0)
            self.target_window_id: int | None = None
            self.dbus_proxy: Any = None
            self.last_activity_ts = time.monotonic()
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
            self.win.connect("delete-event", lambda *_: (self.quit(), True)[1])

            self.build_ui()
            self.win.realize()
            self.win.show_all()
            self.drawer.hide()
            self.goal_box.hide()
            self.apply_fixed_size(wx, wy, init_h, force=True)
            self.apply_header()
            self.server = PanelServer(sock_path, GLib, self.handle_msg)
            self.server.start()
            GLib.timeout_add(350, self.tick_ellipsis)
            GLib.timeout_add(400, self.track_target_window)
            GLib.timeout_add(1000, self.check_watchdog)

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
            close_btn.connect("clicked", lambda *_: self.close_now())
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
            self.goal_lbl.set_width_chars(20)
            self.goal_lbl.set_max_width_chars(28)
            self.goal_lbl.get_style_context().add_class("ds-goal-text")
            self.goal_box.pack_start(gk, False, False, 0)
            self.goal_box.pack_start(self.goal_lbl, False, False, 0)
            root.pack_start(self.goal_box, False, False, 0)

            self.detail_wrap = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
            self.detail_wrap.get_style_context().add_class("ds-detail-wrap")
            detail_scroll = Gtk.ScrolledWindow()
            detail_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
            detail_scroll.set_max_content_height(78)
            detail_scroll.set_propagate_natural_height(True)
            detail_scroll.get_style_context().add_class("ds-detail-scroll")
            self.detail_lbl = Gtk.Label(label=self.llm_text)
            self.detail_lbl.set_xalign(0.0)
            self.detail_lbl.set_yalign(0.0)
            self.detail_lbl.set_line_wrap(True)
            self.detail_lbl.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
            self.detail_lbl.set_width_chars(20)
            self.detail_lbl.set_max_width_chars(28)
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
            send_btn.connect("clicked", lambda *_: self.submit_steer())
            cancel_btn = Gtk.Button(label="Cancel")
            cancel_btn.get_style_context().add_class("ds-btn")
            cancel_btn.connect("clicked", lambda *_: self.close_drawer(True))
            erow.pack_start(self.steer_entry, True, True, 0)
            erow.pack_start(send_btn, False, False, 0)
            erow.pack_start(cancel_btn, False, False, 0)
            self.drawer.pack_start(erow, False, False, 0)
            root.pack_start(self.drawer, False, False, 0)

            ctrls = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            ctrls.get_style_context().add_class("ds-controls")
            self.steer_btn = Gtk.Button(label="Steer")
            self.steer_btn.get_style_context().add_class("ds-btn")
            self.steer_btn.connect("clicked", lambda *_: self.toggle_steer())
            self.pause_btn = Gtk.Button(label="Pause")
            self.pause_btn.get_style_context().add_class("ds-btn")
            self.pause_btn.connect("clicked", lambda *_: self.toggle_pause())
            self.stop_btn = Gtk.Button(label="Stop")
            self.stop_btn.get_style_context().add_class("ds-btn")
            self.stop_btn.get_style_context().add_class("ds-btn-stop")
            self.stop_btn.connect("clicked", lambda *_: self.do_stop())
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
            g = Gdk.Geometry()
            g.min_width = PANEL_WIDTH
            g.max_width = PANEL_WIDTH
            g.min_height = h
            g.max_height = h
            mask = Gdk.WindowHints.MIN_SIZE | Gdk.WindowHints.MAX_SIZE
            self.win.set_geometry_hints(None, g, mask)
            self.win.move(x, y)
            self.win.resize(PANEL_WIDTH, h)

        def has_visible_detail(self) -> bool:
            txt = (self.llm_text or "").strip()
            if not txt:
                return False
            active = self.rendered_steps[self.active_index].get("label", "") if 0 <= self.active_index < len(self.rendered_steps) else ""
            return txt.lower() != str(active).strip().lower()

        def refresh_height(self) -> None:
            h = compute_panel_height(len(self.rendered_steps), bool(self.goal), self.steer_open, self.max_panel_h, self.has_visible_detail())
            self.apply_fixed_size(self.anchor_xy[0], self.anchor_xy[1], h)

        def set_goal(self, goal: str) -> None:
            self.goal = goal.strip()
            if self.goal:
                self.goal_lbl.set_text(self.goal)
                self.goal_box.show_all()
            else:
                self.goal_box.hide()
            self.refresh_height()

        def apply_header(self) -> None:
            eff = "stopped" if self.stopped else ("paused" if self.paused else self.status)
            st_cls, pill, prog = format_status_badge(eff, self.rendered_steps, self.ell_step, self.active_index)
            psc = self.pill_box.get_style_context()
            dsc = self.detail_lbl.get_style_context()
            for name in STATE_META:
                psc.remove_class(f"ds-pill-{name}")
                dsc.remove_class(f"ds-detail-{name}")
            psc.add_class(f"ds-pill-{st_cls}")
            dsc.add_class(f"ds-detail-{st_cls}")
            self.status_lbl.set_text(pill)
            self.prog_lbl.set_text(prog)
            show_detail = self.has_visible_detail()
            if show_detail:
                self.detail_lbl.set_text(self.llm_text.strip())
                self.detail_wrap.show_all()
            else:
                self.detail_wrap.hide()
            self.pause_btn.set_label("Resume" if self.paused else "Pause")
            bsc = self.pause_btn.get_style_context()
            bsc.add_class("ds-btn-paused") if self.paused else bsc.remove_class("ds-btn-paused")
            self.refresh_height()

        def tick_ellipsis(self) -> bool:
            if not self.stopped and not self.paused and self.status in ("planning", "thinking", "visual"):
                self.ell_step = (self.ell_step + 1) % 3
                self.apply_header()
            return not self.quitting

        def track_target_window(self) -> bool:
            if self.quitting:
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
            if match.get("focused") or self.steer_open:
                nx, ny, _nw, max_h = overlay_bounds_for_window(
                    (int(match.get("x", 0)), int(match.get("y", 0)), int(match.get("w", 2560)), int(match.get("h", 1392))),
                    self.workarea,
                )
                self.anchor_xy = (nx, ny)
                self.max_panel_h = max_h
                if not self.win.get_visible():
                    self.win.show()
                self.refresh_height()
            elif self.win.get_visible():
                self.win.hide()
            return True

        def check_watchdog(self) -> bool:
            if self.quitting:
                return False
            if should_auto_quit(self.status, time.monotonic() - self.last_activity_ts, pid_alive(self.owner_pid), self.paused, self.stopped):
                self.quit()
                return False
            return True

        def render_steps(self) -> None:
            self.rendered_steps = merge_live_and_upcoming(self.steps, self.upcoming)
            self.status, self.llm_text, self.active_index = reconcile_panel_state(
                self.status, self.llm_text, self.rendered_steps, self.active_index
            )
            self.step_view.render(self.rendered_steps, self.active_index)
            self.refresh_height()

        def toggle_steer(self) -> None:
            if self.steer_open:
                self.close_drawer(True)
                return
            self.prev_paused, self.paused, self.auto_paused, self.steer_open = self.paused, True, False, True
            self.drawer.show_all()
            self.win.set_accept_focus(True)
            self.win.present()
            self.steer_entry.grab_focus()
            self.refresh_height()
            self.apply_header()

        def close_drawer(self, restore_pause: bool) -> None:
            self.steer_open = False
            self.drawer.hide()
            self.win.set_accept_focus(False)
            if restore_pause:
                self.paused = self.prev_paused
            self.refresh_height()
            self.apply_header()

        def submit_steer(self) -> None:
            text = self.steer_entry.get_text().strip()
            if not text:
                return
            self.steer, self.last_activity_ts = text, time.monotonic()
            self.steer_entry.set_text("")
            self.paused = self.auto_paused = False
            self.close_drawer(False)

        def toggle_pause(self) -> None:
            self.paused, self.auto_paused, self.last_activity_ts = not self.paused, False, time.monotonic()
            if not self.paused and self.steer_open:
                self.close_drawer(False)
            if self.paused:
                self.llm_text = "Paused — act on the page, steer, or click Resume"
            self.apply_header()

        def schedule_quit(self, delay_ms: int) -> None:
            if self.stop_quit_id:
                GLib.source_remove(self.stop_quit_id)
            self.stop_quit_id = GLib.timeout_add(delay_ms, self.quit)

        def do_stop(self) -> None:
            self.stopped, self.paused, self.last_activity_ts = True, False, time.monotonic()
            if self.steer_open:
                self.close_drawer(False)
            self.llm_text = "Stopping…"
            self.apply_header()
            self.schedule_quit(1000)

        def close_now(self) -> None:
            self.stopped = True
            self.quit()

        def handle_msg(self, req: dict[str, Any]) -> dict[str, Any]:
            cmd = req.get("cmd")
            if cmd != "poll":
                self.last_activity_ts = time.monotonic()
            if cmd == "owner":
                if isinstance(req.get("pid"), int):
                    self.owner_pid = req["pid"]
                return {"ok": True}
            if cmd == "target_window":
                wid = req.get("window_id")
                self.target_window_id = int(wid) if isinstance(wid, int) else None
                GLib.idle_add(self.track_target_window)
                return {"ok": True}
            if cmd == "goal":
                self.set_goal(str(req.get("goal") or ""))
                if isinstance(req.get("upcoming"), list):
                    self.upcoming = [str(x).strip() for x in req["upcoming"] if str(x).strip()]
                    self.render_steps()
                    self.apply_header()
                return {"ok": True}
            if cmd == "upcoming":
                if isinstance(req.get("labels"), list):
                    self.upcoming = [str(x).strip() for x in req["labels"] if str(x).strip()]
                self.render_steps()
                self.apply_header()
                return {"ok": True}
            if cmd == "snapshot":
                return {
                    "ok": True, "pid": os.getpid(), "status": self.status,
                    "goal": self.goal, "goal_visible": bool(self.goal_box.get_visible()),
                    "steps": list(self.rendered_steps), "active_index": self.active_index,
                }
            if cmd in ("state", "status"):
                st = (req.get("state") or {}) if cmd == "state" else req
                if st.get("status"):
                    self.status = str(st["status"])
                if st.get("llm_text") is not None:
                    self.llm_text = str(st["llm_text"])
                if isinstance(st.get("steps"), list):
                    self.steps = st["steps"]
                elif cmd == "status" and st.get("active_step"):
                    lbl = str(st["active_step"])
                    rst = self.status if self.status in ("planning", "thinking", "paused", "done", "confirm", "stopped") else "active"
                    if self.steps and 0 <= self.active_index < len(self.steps):
                        self.steps[self.active_index] = {"label": lbl, "state": rst}
                    elif not self.upcoming:
                        self.steps, self.active_index = [{"label": lbl, "state": rst}], 0
                if isinstance(st.get("active_index"), int):
                    self.active_index = st["active_index"]
                self.render_steps()
                self.apply_header()
                return {"ok": True}
            if cmd == "poll":
                steer, self.steer = self.steer, None
                if self.stopped:
                    self.schedule_quit(200)
                return {"ok": True, "paused": self.paused, "auto_paused": self.auto_paused, "stopped": self.stopped, "steer": steer}
            if cmd == "prior_trail":
                return {"ok": True, "labels": list(self.prior_trail)}
            if cmd == "set_prior_trail":
                if isinstance(req.get("labels"), list):
                    self.prior_trail = [str(x) for x in req["labels"] if str(x).strip()][-MAX_PRIOR_TRAIL:]
                return {"ok": True}
            if cmd == "clear_ctrl":
                self.paused = self.auto_paused = self.stopped = False
                self.steer = None
                if req.get("reset_trail"):
                    self.prior_trail, self.upcoming, self.steps, self.rendered_steps = [], [], [], []
                    self.active_index = 0
                    self.step_view.reset_scroll_marker()
                self.render_steps()
                self.apply_header()
                return {"ok": True}
            if cmd == "geometry":
                wx, wy = self.anchor_xy
                live_w, live_h = self.win.get_size()
                return {"ok": True, "pid": os.getpid(), "x": wx, "y": wy, "w": live_w, "h": live_h, "workarea": list(self.workarea), "scale": self.scale}
            if cmd == "close":
                GLib.idle_add(self.quit)
                return {"ok": True}
            return {"ok": False, "error": f"unknown cmd: {cmd}"}

        def quit(self) -> bool:
            if self.quitting:
                return False
            self.quitting = True
            self.server.close()
            Gtk.main_quit()
            return False

    panel = DomstepPanel()
    signal.signal(signal.SIGTERM, lambda *_: GLib.idle_add(panel.quit))
    signal.signal(signal.SIGINT, lambda *_: GLib.idle_add(panel.quit))
    Gtk.main()


if __name__ == "__main__":
    run_panel(default_socket_path())
