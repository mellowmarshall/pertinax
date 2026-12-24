"""Atomic durable stop/dismiss latches and control helpers for domstep-panel."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


def stop_path(sock_path: Path) -> Path:
    return sock_path.parent / "stop.json"


def dismiss_path(sock_path: Path) -> Path:
    return sock_path.parent / "dismiss.json"


def write_latch(
    path: Path,
    session_id: str,
    owner_pid: int,
    window_id: int | None,
    reason: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    payload = {
        "session_id": (session_id or "").strip(),
        "owner_pid": int(owner_pid or 0),
        "window_id": int(window_id) if window_id is not None else None,
        "reason": reason,
        "ts_ms": int(time.time() * 1000),
    }
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
        fh.flush()
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def write_stop(
    sock_path: Path,
    session_id: str,
    owner_pid: int,
    window_id: int | None,
) -> None:
    write_latch(stop_path(sock_path), session_id, owner_pid, window_id, "user_stopped")


def write_dismiss(
    sock_path: Path,
    session_id: str,
    owner_pid: int,
    window_id: int | None,
) -> None:
    write_latch(dismiss_path(sock_path), session_id, owner_pid, window_id, "user_closed")


def clear_glib_source(glib: Any, source_id: int) -> int:
    if source_id:
        glib.source_remove(source_id)
    return 0


def apply_owner_update(
    req: dict[str, Any],
    owner_pid: int,
    session_id: str,
) -> tuple[int, str]:
    new_pid = req["pid"] if isinstance(req.get("pid"), int) else owner_pid
    raw_sid = req.get("session_id")
    new_sid = raw_sid.strip() if isinstance(raw_sid, str) and raw_sid.strip() else session_id
    return (new_pid, new_sid)


def present_and_focus_entry(
    win: Any,
    entry: Any,
    gdk_mod: Any,
    glib_mod: Any,
    ev_time: int = 0,
) -> None:
    ts = int(ev_time) if ev_time else gdk_mod.CURRENT_TIME
    gdk_win = win.get_window()
    if ts == gdk_mod.CURRENT_TIME and gdk_win is not None:
        try:
            import gi

            gi.require_version("GdkX11", "3.0")
            from gi.repository import GdkX11

            ts = int(GdkX11.x11_get_server_time(gdk_win))
        except Exception:
            ts = gdk_mod.CURRENT_TIME
    win.set_accept_focus(True)
    win.present_with_time(ts)
    if gdk_win is not None:
        try:
            gdk_win.focus(ts)
        except Exception:
            pass
    glib_mod.idle_add(lambda: (entry.grab_focus(), False)[1])


def handle_query_cmd(
    panel: Any,
    cmd: Any,
    req: dict[str, Any],
    glib: Any,
    max_prior_trail: int,
) -> dict[str, Any] | None:
    if cmd == "owner":
        panel.owner_pid, panel.session_id = apply_owner_update(req, panel.owner_pid, panel.session_id)
        return {"ok": True}
    if cmd == "target_window":
        wid = req.get("window_id")
        panel.target_window_id = int(wid) if isinstance(wid, int) else None
        glib.idle_add(panel.track_target_window)
        return {"ok": True}
    if cmd == "snapshot":
        return {
            "ok": True,
            "pid": os.getpid(),
            "owner_pid": panel.owner_pid,
            "session_id": panel.session_id,
            "paused": bool(panel.paused),
            "pause_label": panel.pause_btn.get_label(),
            "steer_open": bool(panel.steer_open),
            "steer_pending": panel.steer,
            "steer_focused": bool(panel.steer_entry.has_focus()),
            "goal_visible": bool(panel.goal_box.get_visible()),
            **panel.tree.snapshot(),
        }
    if cmd == "poll":
        panel.last_poll_ts = time.monotonic()
        if req.get("peek"):
            steer = panel.steer
        else:
            steer, panel.steer = panel.steer, None
        if panel.stopped and not panel.stop_quit_id:
            panel.schedule_quit(250)
        return {"ok": True, "paused": panel.paused, "auto_paused": panel.auto_paused, "stopped": panel.stopped, "steer": steer}
    if cmd == "prior_trail":
        return {"ok": True, "labels": list(panel.prior_trail)}
    if cmd == "set_prior_trail":
        if isinstance(req.get("labels"), list):
            panel.prior_trail = [str(x) for x in req["labels"] if str(x).strip()][-max_prior_trail:]
        return {"ok": True}
    if cmd == "geometry":
        wx, wy = panel.anchor_xy
        live_w, live_h = panel.win.get_size()
        return {"ok": True, "pid": os.getpid(), "x": wx, "y": wy, "w": live_w, "h": live_h, "workarea": list(panel.workarea), "scale": panel.scale}
    if cmd == "close":
        glib.idle_add(panel.quit)
        return {"ok": True}
    if panel.stopped and cmd in ("plan", "goal", "upcoming", "state", "status"):
        return {"ok": False, "stopped": True, "error": "stopped by user"}
    return None


def apply_state_cmd(panel: Any, cmd: Any, req: dict[str, Any]) -> dict[str, Any] | None:
    if cmd in ("plan", "goal"):
        raw_tasks = req.get("tasks") if isinstance(req.get("tasks"), list) else req.get("upcoming")
        raw_done = req.get("done_tasks") if isinstance(req.get("done_tasks"), list) else None
        raw_failed = req.get("failed_tasks") if isinstance(req.get("failed_tasks"), list) else None
        panel.tree.apply_plan(
            req.get("goal"),
            [str(x) for x in raw_tasks] if isinstance(raw_tasks, list) else None,
            str(req["active_task"]) if req.get("active_task") else None,
            [str(x) for x in raw_done] if raw_done is not None else None,
            [str(x) for x in raw_failed] if raw_failed is not None else None,
        )
    elif cmd == "upcoming" and isinstance(req.get("labels"), list):
        panel.tree.apply_plan(None, [str(x) for x in req["labels"]])
    elif cmd == "state":
        st = req.get("state") or {}
        steps = st.get("steps") if isinstance(st.get("steps"), list) else []
        st_name = str(st.get("status") or "running")
        panel.tree.apply_run_state(
            st.get("run_id"),
            steps,
            int(st.get("active_index") or 0),
            st_name,
            st.get("llm_text"),
            st.get("task"),
        )
    elif cmd == "status":
        st_name = str(req.get("status") or "thinking")
        panel.tree.apply_status(st_name, req.get("llm_text"), req.get("active_step"))
        if st_name == "paused" and not panel.stopped:
            panel.paused = True
    elif cmd == "clear_ctrl":
        req_sid = str(req.get("session_id") or "").strip()
        if panel.stopped and (not req_sid or req_sid == panel.session_id):
            return {"ok": False, "stopped": True, "error": "stopped by user"}
        if req_sid:
            panel.session_id = req_sid
        panel.paused = panel.auto_paused = panel.stopped = False
        panel.steer = None
        for b in (panel.stop_btn, panel.pause_btn, panel.steer_btn):
            b.set_sensitive(True)
        if req.get("reset_trail"):
            panel.prior_trail = []
            panel.tree.reset()
            panel.step_view.reset_scroll_marker()
    else:
        return {"ok": False, "error": f"unknown cmd: {cmd}"}
    return None
