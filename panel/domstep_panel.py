#!/usr/bin/env python3
"""Persistent flush left-docked GTK3 status and control panel for domstep."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    os.environ.setdefault("GDK_BACKEND", "x11")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panel_theme import (
    MAX_PRIOR_TRAIL,
    PANEL_CSS,
    PANEL_WIDTH,
    STATE_META,
    default_socket_path,
    format_status_title,
    query_workarea,
)


def run_panel(sock_path: Path, hint_mode: str = "dock") -> None:
    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    from gi.repository import Gdk, GLib, Gtk, Pango

    class DomstepPanel:
        def __init__(self) -> None:
            self.status = "planning"
            self.llm_text = "Preparing panel…"
            self.steps: list[dict[str, Any]] = []
            self.prior_trail: list[str] = []
            self.active_index = 0
            self.last_scrolled_idx = -1
            self.paused = False
            self.auto_paused = False
            self.prev_paused = False
            self.stopped = False
            self.steer: str | None = None
            self.steer_open = False
            self.ell_step = 0
            self.anim_id = 0
            self.row_widgets: list[tuple[Gtk.Box, Gtk.Label, Gtk.Label]] = []
            self.clients: dict[int, tuple[socket.socket, bytes, int]] = {}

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
            self.win.stick()
            self.win.set_skip_taskbar_hint(True)
            self.win.set_skip_pager_hint(True)
            self.win.set_accept_focus(False)
            self.win.set_app_paintable(True)
            screen = self.win.get_screen()
            visual = screen.get_rgba_visual()
            if visual and screen.is_composited():
                self.win.set_visual(visual)
            if hint_mode == "utility":
                self.win.set_type_hint(Gdk.WindowTypeHint.UTILITY)
            elif hint_mode == "dock":
                self.win.set_type_hint(Gdk.WindowTypeHint.DOCK)
            self.win.set_size_request(PANEL_WIDTH, wh)
            self.win.set_default_size(PANEL_WIDTH, wh)
            self.win.connect("delete-event", lambda *_: (self.quit(), True)[1])

            self.build_ui(Gtk, Gdk, Pango)
            self.win.realize()
            self.win.show_all()
            self.drawer.hide()
            self.win.move(wx, wy)
            self.win.resize(PANEL_WIDTH, wh)
            if hint_mode == "dock":
                self.apply_strut()
            self.apply_header()
            self.start_server()
            GLib.timeout_add(350, self.tick_ellipsis)

        def build_ui(self, Gtk: Any, Gdk: Any, Pango: Any) -> None:
            root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
            root.get_style_context().add_class("ds-root")
            self.win.add(root)

            header = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
            header.get_style_context().add_class("ds-header")
            status_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            self.dot_lbl = Gtk.Label(label="●")
            self.dot_lbl.get_style_context().add_class("ds-dot")
            self.status_lbl = Gtk.Label(label="Planning…")
            self.status_lbl.set_xalign(0.0)
            self.status_lbl.set_line_wrap(True)
            self.status_lbl.get_style_context().add_class("ds-status")
            status_row.pack_start(self.dot_lbl, False, False, 0)
            status_row.pack_start(self.status_lbl, True, True, 0)
            header.pack_start(status_row, False, False, 0)

            detail_scroll = Gtk.ScrolledWindow()
            detail_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
            detail_scroll.set_max_content_height(115)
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
            self.steer_entry.connect("key-press-event", lambda _w, ev: (self.close_drawer(True), True)[1] if ev.keyval == Gdk.KEY_Escape else False)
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

        def apply_strut(self) -> None:
            gdk_win = self.win.get_window()
            if gdk_win is None or not hasattr(gdk_win, "get_xid"):
                return
            xid = gdk_win.get_xid()
            wx, wy, _w, wh = self.geom
            left = (wx + PANEL_WIDTH) * self.scale
            sy = wy * self.scale
            ey = (wy + wh - 1) * self.scale
            strut = f"{left},0,0,0,{sy},{ey},0,0,0,0,0,0"
            try:
                subprocess.run(
                    ["xprop", "-id", hex(xid), "-f", "_NET_WM_STRUT_PARTIAL", "32c", "-set", "_NET_WM_STRUT_PARTIAL", strut],
                    capture_output=True, timeout=2, check=False,
                )
            except Exception:
                pass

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
            self.detail_lbl.set_text(self.llm_text or ("Inspecting page and preparing steps…" if st_cls == "planning" else ""))
            self.pause_btn.set_label("Resume" if self.paused else "Pause")
            psc = self.pause_btn.get_style_context()
            psc.add_class("ds-btn-paused") if self.paused else psc.remove_class("ds-btn-paused")

        def tick_ellipsis(self) -> bool:
            if not self.stopped and not self.paused and self.status in ("planning", "thinking", "visual"):
                self.ell_step = (self.ell_step + 1) % 3
                self.apply_header()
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
            self.steer = text
            self.steer_entry.set_text("")
            self.paused = self.auto_paused = False
            self.close_drawer(False)

        def toggle_pause(self) -> None:
            self.paused = not self.paused
            self.auto_paused = False
            if not self.paused and self.steer_open:
                self.close_drawer(False)
            if self.paused:
                self.llm_text = "Paused — act on the page, steer, or click Resume"
            self.apply_header()

        def do_stop(self) -> None:
            self.stopped, self.paused = True, False
            if self.steer_open:
                self.close_drawer(False)
            self.llm_text = "Stopping after current check…"
            self.apply_header()

        def handle_msg(self, req: dict[str, Any]) -> dict[str, Any]:
            cmd = req.get("cmd")
            if cmd == "state":
                st = req.get("state") or {}
                self.status = str(st.get("status") or "running")
                if st.get("llm_text") is not None:
                    self.llm_text = str(st["llm_text"])
                if isinstance(st.get("steps"), list):
                    self.steps = st["steps"]
                if isinstance(st.get("active_index"), int):
                    self.active_index = st["active_index"]
                self.apply_header()
                self.render_steps()
                return {"ok": True}
            if cmd == "status":
                if req.get("status"):
                    self.status = str(req["status"])
                if req.get("llm_text") is not None:
                    self.llm_text = str(req["llm_text"])
                if isinstance(req.get("steps"), list):
                    self.steps = req["steps"]
                elif req.get("active_step"):
                    lbl = str(req["active_step"])
                    rst = self.status if self.status in ("planning", "thinking", "paused", "done", "confirm", "stopped") else "active"
                    if self.steps and 0 <= self.active_index < len(self.steps):
                        self.steps[self.active_index] = {"label": lbl, "state": rst}
                    else:
                        self.steps, self.active_index = [{"label": lbl, "state": rst}], 0
                self.apply_header()
                self.render_steps()
                return {"ok": True}
            if cmd == "poll":
                steer, self.steer = self.steer, None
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
                    self.prior_trail, self.last_scrolled_idx = [], -1
                self.apply_header()
                return {"ok": True}
            if cmd == "geometry":
                wx, wy, w, h = self.geom
                return {"ok": True, "x": wx, "y": wy, "w": w, "h": h, "workarea": list(self.workarea), "scale": self.scale}
            if cmd == "close":
                GLib.idle_add(self.quit)
                return {"ok": True}
            return {"ok": False, "error": f"unknown cmd: {cmd}"}

        def start_server(self) -> None:
            sock_path.parent.mkdir(parents=True, exist_ok=True)
            os.chmod(sock_path.parent, 0o700)
            sock_path.unlink(missing_ok=True)
            self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.srv.bind(str(sock_path))
            os.chmod(sock_path, 0o600)
            self.srv.listen(16)
            self.srv.setblocking(False)
            GLib.io_add_watch(self.srv.fileno(), GLib.IO_IN, self.on_accept)

        def on_accept(self, _fd: int, _cond: int) -> bool:
            try:
                conn, _ = self.srv.accept()
                conn.setblocking(False)
                wid = GLib.io_add_watch(conn.fileno(), GLib.IO_IN | GLib.IO_HUP | GLib.IO_ERR, self.on_client)
                self.clients[conn.fileno()] = (conn, b"", wid)
            except OSError:
                pass
            return True

        def close_client(self, fd: int) -> None:
            entry = self.clients.pop(fd, None)
            if entry:
                conn, _buf, wid = entry
                GLib.source_remove(wid)
                try:
                    conn.close()
                except OSError:
                    pass

        def on_client(self, fd: int, cond: int) -> bool:
            entry = self.clients.get(fd)
            if not entry:
                return False
            conn, buf, wid = entry
            if cond & GLib.IO_IN:
                try:
                    chunk = conn.recv(65536)
                except BlockingIOError:
                    return True
                except OSError:
                    self.close_client(fd)
                    return False
                if not chunk:
                    self.close_client(fd)
                    return False
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    try:
                        resp = self.handle_msg(json.loads(line.decode("utf-8")))
                    except Exception as exc:
                        resp = {"ok": False, "error": str(exc)}
                    try:
                        conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                    except OSError:
                        self.close_client(fd)
                        return False
                self.clients[fd] = (conn, buf, wid)
            if cond & (GLib.IO_HUP | GLib.IO_ERR):
                self.close_client(fd)
                return False
            return True

        def quit(self) -> bool:
            for fd in list(self.clients):
                self.close_client(fd)
            try:
                self.srv.close()
            except Exception:
                pass
            sock_path.unlink(missing_ok=True)
            Gtk.main_quit()
            return False

    panel = DomstepPanel()
    signal.signal(signal.SIGTERM, lambda *_: GLib.idle_add(panel.quit))
    signal.signal(signal.SIGINT, lambda *_: GLib.idle_add(panel.quit))
    Gtk.main()


if __name__ == "__main__":
    run_panel(default_socket_path(), hint_mode=os.environ.get("DOMSTEP_PANEL_HINT", "dock"))
