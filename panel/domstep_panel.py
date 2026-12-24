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
from panel_theme import (
    MAX_PRIOR_TRAIL,
    PANEL_CSS,
    PANEL_WIDTH,
    STATE_META,
    default_socket_path,
    format_status_title,
    list_windows_dbus,
    overlay_bounds_for_window,
    pid_alive,
    query_workarea,
    should_auto_quit,
)


def run_panel(sock_path: Path) -> None:
    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    from gi.repository import Gdk, GLib, Gtk, Pango

    class DomstepPanel:
        def __init__(self) -> None:
            self.status = "planning"
            self.goal = ""
            self.llm_text = "Preparing panel…"
            self.steps: list[dict[str, Any]] = []
            self.prior_trail: list[str] = []
            self.roadmap_locked = False
            self.active_index = 0
            self.last_scrolled_idx = -1
            self.paused = False
            self.auto_paused = False
            self.prev_paused = False
            self.stopped = False
            self.stop_quit_id = 0
            self.steer: str | None = None
            self.steer_open = False
            self.ell_step = 0
            self.anim_id = 0
            self.owner_pid = int(os.environ.get("DOMSTEP_PANEL_OWNER_PID") or 0)
            self.target_window_id: int | None = None
            self.dbus_proxy: Any = None
            self.last_activity_ts = time.monotonic()
            self.row_widgets: list[tuple[Gtk.Box, Gtk.Label, Gtk.Label]] = []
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
            self.geom = (wx, wy, PANEL_WIDTH, wh)

            provider = Gtk.CssProvider()
            provider.load_from_data(PANEL_CSS)
            Gtk.StyleContext.add_provider_for_screen(
                Gdk.Screen.get_default(), provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
            )

            self.win = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
            self.win.set_title("domstep-panel")
            self.win.set_decorated(False)
            self.win.set_resizable(False)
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
            self.win.set_size_request(PANEL_WIDTH, wh)
            self.win.set_default_size(PANEL_WIDTH, wh)
            self.win.connect("delete-event", lambda *_: (self.quit(), True)[1])

            self.build_ui()
            self.win.realize()
            self.win.show_all()
            self.drawer.hide()
            self.goal_box.hide()
            self.win.move(wx, wy)
            self.win.resize(PANEL_WIDTH, wh)
            self.apply_header()
            self.server = PanelServer(sock_path, GLib, self.handle_msg)
            self.server.start()
            GLib.timeout_add(350, self.tick_ellipsis)
            GLib.timeout_add(400, self.track_target_window)
            GLib.timeout_add(1000, self.check_watchdog)

        def build_ui(self) -> None:
            root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
            root.get_style_context().add_class("ds-root")
            self.win.add(root)

            header = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
            header.get_style_context().add_class("ds-header")
            status_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            self.dot_lbl = Gtk.Label(label="●")
            self.dot_lbl.get_style_context().add_class("ds-dot")
            self.status_lbl = Gtk.Label(label="Planning…")
            self.status_lbl.set_xalign(0.0)
            self.status_lbl.set_line_wrap(True)
            self.status_lbl.get_style_context().add_class("ds-status")
            close_btn = Gtk.Button(label="×")
            close_btn.set_tooltip_text("Close overlay")
            close_btn.set_valign(Gtk.Align.START)
            close_btn.get_style_context().add_class("ds-close")
            close_btn.connect("clicked", lambda *_: self.close_now())
            status_row.pack_start(self.dot_lbl, False, False, 0)
            status_row.pack_start(self.status_lbl, True, True, 0)
            status_row.pack_end(close_btn, False, False, 0)
            header.pack_start(status_row, False, False, 0)

            detail_scroll = Gtk.ScrolledWindow()
            detail_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
            detail_scroll.set_min_content_height(52)
            detail_scroll.set_max_content_height(130)
            detail_scroll.set_propagate_natural_height(True)
            detail_scroll.get_style_context().add_class("ds-detail-scroll")
            self.detail_lbl = Gtk.Label(label=self.llm_text)
            self.detail_lbl.set_xalign(0.0)
            self.detail_lbl.set_yalign(0.0)
            self.detail_lbl.set_line_wrap(True)
            self.detail_lbl.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
            self.detail_lbl.get_style_context().add_class("ds-detail")
            detail_scroll.add(self.detail_lbl)
            header.pack_start(detail_scroll, False, False, 0)
            root.pack_start(header, False, False, 0)

            self.goal_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
            self.goal_box.get_style_context().add_class("ds-goal-box")
            gk = Gtk.Label(label="OBJECTIVE")
            gk.set_xalign(0.0)
            gk.get_style_context().add_class("ds-goal-kicker")
            self.goal_lbl = Gtk.Label(label="")
            self.goal_lbl.set_xalign(0.0)
            self.goal_lbl.set_line_wrap(True)
            self.goal_lbl.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
            self.goal_lbl.get_style_context().add_class("ds-goal-text")
            self.goal_box.pack_start(gk, False, False, 0)
            self.goal_box.pack_start(self.goal_lbl, False, False, 0)
            self.goal_box.set_no_show_all(True)
            root.pack_start(self.goal_box, False, False, 0)

            self.steps_scroll = Gtk.ScrolledWindow()
            self.steps_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
            self.steps_scroll.get_style_context().add_class("ds-steps-scroll")
            self.steps_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
            self.steps_box.get_style_context().add_class("ds-steps-box")
            self.steps_scroll.add(self.steps_box)
            root.pack_start(self.steps_scroll, True, True, 0)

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
            self.drawer.set_no_show_all(True)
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

        def set_goal(self, goal: str) -> None:
            self.goal = goal.strip()
            if self.goal:
                self.goal_lbl.set_text(self.goal)
                self.goal_box.show_all()
            else:
                self.goal_box.hide()

        def set_status_classes(self, widget: Gtk.Widget, cls: str) -> None:
            sc = widget.get_style_context()
            for name in STATE_META:
                sc.remove_class(f"st-{name}")
            sc.add_class(f"st-{cls}")

        def apply_header(self) -> None:
            eff = "stopped" if self.stopped else ("paused" if self.paused else self.status)
            st_cls, title = format_status_title(eff, self.steps, self.ell_step)
            self.set_status_classes(self.dot_lbl, st_cls)
            self.set_status_classes(self.status_lbl, st_cls)
            self.status_lbl.set_text(title)
            self.detail_lbl.set_text(self.llm_text or ("Reading page and preparing steps…" if st_cls == "planning" else ""))
            self.pause_btn.set_label("Resume" if self.paused else "Pause")
            psc = self.pause_btn.get_style_context()
            psc.add_class("ds-btn-paused") if self.paused else psc.remove_class("ds-btn-paused")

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
                nx, ny, nw, nh = overlay_bounds_for_window(
                    (int(match.get("x", 0)), int(match.get("y", 0)), int(match.get("w", 2560)), int(match.get("h", 1392))),
                    self.workarea,
                )
                if not self.win.get_visible():
                    self.win.show()
                if (nx, ny, nw, nh) != self.geom:
                    self.geom = (nx, ny, nw, nh)
                    self.win.set_size_request(nw, nh)
                    self.win.move(nx, ny)
                    self.win.resize(nw, nh)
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

        def update_row(self, row: Gtk.Box, icon: Gtk.Label, txt: Gtk.Label, item: dict[str, Any], idx: int) -> None:
            st = str(item.get("state") or "pending")
            if st not in ("done", "active", "planning", "thinking", "paused", "confirm", "stopped"):
                st = "pending"
            sc = row.get_style_context()
            for c in ("done", "active", "planning", "thinking", "paused", "confirm", "stopped", "pending"):
                sc.remove_class(f"ds-row-{c}")
            sc.add_class(f"ds-row-{st}")
            icon.set_text("✓" if st == "done" else ("●" if st != "pending" else str(idx + 1)))
            txt.set_text(str(item.get("label") or ""))

        def render_steps(self) -> None:
            if len(self.row_widgets) != len(self.steps):
                for child in self.steps_box.get_children():
                    self.steps_box.remove(child)
                self.row_widgets = []
                for i, item in enumerate(self.steps):
                    row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
                    row.get_style_context().add_class("ds-row")
                    ic = Gtk.Label()
                    ic.set_valign(Gtk.Align.START)
                    ic.get_style_context().add_class("ds-row-icon")
                    lbl = Gtk.Label()
                    lbl.set_xalign(0.0)
                    lbl.set_line_wrap(True)
                    lbl.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
                    lbl.get_style_context().add_class("ds-row-text")
                    row.pack_start(ic, False, False, 0)
                    row.pack_start(lbl, True, True, 0)
                    self.update_row(row, ic, lbl, item, i)
                    self.steps_box.pack_start(row, False, False, 0)
                    self.row_widgets.append((row, ic, lbl))
                self.steps_box.show_all()
            else:
                for i, item in enumerate(self.steps):
                    self.update_row(*self.row_widgets[i], item, i)
            if 0 <= self.active_index < len(self.row_widgets) and self.active_index != self.last_scrolled_idx:
                self.last_scrolled_idx = self.active_index
                GLib.idle_add(self.scroll_to_active)

        def scroll_to_active(self) -> bool:
            if not (0 <= self.active_index < len(self.row_widgets)):
                return False
            row = self.row_widgets[self.active_index][0]
            alloc = row.get_allocation()
            adj = self.steps_scroll.get_vadjustment()
            view_h = adj.get_page_size()
            if view_h <= 0 or alloc.height <= 0:
                return False
            cur, top, bot = adj.get_value(), float(alloc.y), float(alloc.y + alloc.height)
            if cur + 20 <= top and bot <= cur + view_h - 36:
                return False
            target = max(0.0, min(max(0.0, adj.get_upper() - view_h), top - max(24.0, (view_h - alloc.height) / 3.0)))
            if self.anim_id:
                GLib.source_remove(self.anim_id)
            start, t0 = cur, time.monotonic()

            def step_anim() -> bool:
                u = min(1.0, (time.monotonic() - t0) / 0.18)
                adj.set_value(start + (target - start) * (1.0 - (1.0 - u) ** 3))
                if u >= 1.0:
                    self.anim_id = 0
                    return False
                return True

            self.anim_id = GLib.timeout_add(16, step_anim)
            return False

        def toggle_steer(self) -> None:
            if self.steer_open:
                self.close_drawer(True)
                return
            self.prev_paused, self.paused, self.auto_paused, self.steer_open = self.paused, True, False, True
            self.drawer.show_all()
            self.win.set_accept_focus(True)
            self.win.present()
            self.steer_entry.grab_focus()
            self.apply_header()

        def close_drawer(self, restore_pause: bool) -> None:
            self.steer_open = False
            self.drawer.hide()
            self.win.set_accept_focus(False)
            if restore_pause:
                self.paused = self.prev_paused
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
                return {"ok": True}
            if cmd == "roadmap":
                self.roadmap_locked = True
                if "goal" in req:
                    self.set_goal(str(req.get("goal") or ""))
                if req.get("status"):
                    self.status = str(req["status"])
                if req.get("llm_text") is not None:
                    self.llm_text = str(req["llm_text"])
                if isinstance(req.get("steps"), list):
                    self.steps = req["steps"]
                if isinstance(req.get("active_index"), int):
                    self.active_index = req["active_index"]
                self.apply_header()
                self.render_steps()
                return {"ok": True}
            if cmd in ("state", "status"):
                st = (req.get("state") or {}) if cmd == "state" else req
                if st.get("status"):
                    self.status = str(st["status"])
                if st.get("llm_text") is not None:
                    self.llm_text = str(st["llm_text"])
                if not self.roadmap_locked:
                    if isinstance(st.get("steps"), list):
                        self.steps = st["steps"]
                    elif cmd == "status" and st.get("active_step"):
                        lbl = str(st["active_step"])
                        rst = self.status if self.status in ("planning", "thinking", "paused", "done", "confirm", "stopped") else "active"
                        if self.steps and 0 <= self.active_index < len(self.steps):
                            self.steps[self.active_index] = {"label": lbl, "state": rst}
                        else:
                            self.steps, self.active_index = [{"label": lbl, "state": rst}], 0
                    if isinstance(st.get("active_index"), int):
                        self.active_index = st["active_index"]
                self.apply_header()
                self.render_steps()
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
                    self.prior_trail, self.last_scrolled_idx, self.roadmap_locked = [], -1, False
                self.apply_header()
                return {"ok": True}
            if cmd == "geometry":
                wx, wy, w, h = self.geom
                return {"ok": True, "pid": os.getpid(), "x": wx, "y": wy, "w": w, "h": h, "workarea": list(self.workarea), "scale": self.scale}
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
