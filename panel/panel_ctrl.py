"""Atomic durable stop/dismiss latches and control helpers for pertinax-panel."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from panel_state import effective_state, primary_action_for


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


def measure_panel_height(
    chrome_widgets: list[Any],
    task_blocks: list[dict[str, Any]],
    inset_y: int,
    content_w: int,
    max_h: int,
) -> int:
    chrome_h = 0
    for w in chrome_widgets:
        if w is not None and w.get_visible():
            chrome_h += max(0, int(w.get_preferred_height_for_width(content_w)[1]))
    row_w = max(160, content_w - 24)
    sub_w = max(120, content_w - 32)
    steps_h = 16
    for blk in task_blocks:
        steps_h += max(36, int(blk["row"].get_preferred_height_for_width(row_w)[1])) + 4
        rev = blk.get("revealer")
        sub_rows = blk.get("sub_rows") or []
        if rev is not None and rev.get_reveal_child() and sub_rows:
            sub_nat = int(blk["sub_box"].get_preferred_height_for_width(sub_w)[1])
            steps_h += max(len(sub_rows) * 28, sub_nat) + 8
    cap = max(300, int(max_h * 0.88))
    return max(260, min(cap, inset_y + chrome_h + steps_h + 4))


def check_all_tasks_visible(
    task_blocks: list[dict[str, Any]],
    scroll: Any,
    target_h: int,
    max_h: int,
) -> bool:
    if not task_blocks:
        return True
    if target_h >= int(max_h * 0.88):
        return True
    last_alloc = task_blocks[-1]["container"].get_allocation()
    page_h = scroll.get_vadjustment().get_page_size()
    return page_h > 0 and (last_alloc.y + last_alloc.height) <= page_h + 4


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


def bind_instant_button(btn: Any, gdk_mod: Any, handler: Any, glib_mod: Any = None) -> None:
    btn.add_events(gdk_mod.EventMask.BUTTON_PRESS_MASK)

    def flash_press() -> None:
        if not hasattr(btn, "get_style_context"):
            return
        sc = btn.get_style_context()
        sc.add_class("ds-press")
        glib = glib_mod
        if glib is None:
            try:
                from gi.repository import GLib as glib  # type: ignore[no-redef]
            except Exception:
                return
        prev = getattr(btn, "_ds_press_id", 0)
        if prev:
            try:
                glib.source_remove(prev)
            except Exception:
                pass
        btn._ds_press_id = glib.timeout_add(
            90,
            lambda: (sc.remove_class("ds-press"), setattr(btn, "_ds_press_id", 0), False)[2],
        )

    def on_press(_w: Any, ev: Any) -> bool:
        if ev.button == 1:
            flash_press()
            handler(int(ev.time))
            return True
        return False

    btn.connect("button-press-event", on_press)
    btn.connect("clicked", lambda *_: handler(0))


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
        panel.owner_offline = False
        panel.owner_dead_streak = 0
        return {"ok": True}
    if cmd == "target_window":
        wid = req.get("window_id")
        panel.target_window_id = int(wid) if isinstance(wid, int) else None
        geom = req.get("geom")
        if (
            isinstance(geom, (list, tuple))
            and len(geom) == 4
            and all(isinstance(v, (int, float)) for v in geom)
            and geom[2] > 100
            and geom[3] > 100
        ):
            panel.last_win_geom = (int(geom[0]), int(geom[1]), int(geom[2]), int(geom[3]))
            panel.schedule_height_refresh()
        glib.idle_add(lambda: (panel.track_target_window(), False)[1])
        return {"ok": True}
    if cmd == "snapshot":
        eff = effective_state(panel)
        return {
            "ok": True,
            "pid": os.getpid(),
            "owner_pid": panel.owner_pid,
            "session_id": panel.session_id,
            "ui_state": eff,
            "primary_action": primary_action_for(eff),
            "paused": bool(panel.paused),
            "auto_paused": bool(panel.auto_paused),
            "pause_label": panel.pause_btn.get_label(),
            "steer_open": bool(panel.steer_open),
            "steer_pending": panel.steer,
            "steer_focused": bool(panel.steer_entry.has_focus()),
            "goal_visible": bool(panel.goal_box.get_visible()),
            "panel_w": int(panel.win.get_size()[0]),
            "panel_h": int(panel.win.get_size()[1]),
            "panel_x": int(panel.anchor_xy[0]),
            "target_h": int(panel.target_h),
            "all_tasks_fit": bool(panel.all_tasks_visible()),
            "collapsed": bool(panel.prefs.get("collapsed", False)),
            "hover_expanded": bool(panel.hover_expanded),
            "dock_side": str(panel.prefs.get("dock_side", "left")),
            "full_auto": bool(panel.prefs.get("full_auto", True)),
            "focus_mode": str(panel.prefs.get("focus_mode", "background")),
            "input_mode": str(panel.prefs.get("input_mode", "dom")),
            "confirm_pending": bool(panel.confirm_pending),
            "hovering": bool(panel.hovering),
            "done_remaining_s": round(panel.done_remaining_s(), 2),
            "expanded_tasks": [i for i, b in enumerate(panel.step_view.task_blocks) if b["revealer"].get_reveal_child()],
            **panel.tree.snapshot(),
        }
    if cmd == "poll":
        panel.last_poll_ts = time.monotonic()
        if req.get("peek"):
            steer = panel.steer
            cd = panel.confirm_decision
        elif req.get("consume_confirm"):
            steer = panel.steer
            cd, panel.confirm_decision = panel.confirm_decision, None
        else:
            steer, panel.steer = panel.steer, None
            cd, panel.confirm_decision = panel.confirm_decision, None
        if panel.stopped and not panel.stop_quit_id:
            panel.schedule_quit(250)
        return {
            "ok": True,
            "paused": panel.paused,
            "auto_paused": panel.auto_paused,
            "stopped": panel.stopped,
            "steer": steer,
            "full_auto": bool(panel.prefs.get("full_auto", True)),
            "focus_mode": str(panel.prefs.get("focus_mode", "background")),
            "input_mode": str(panel.prefs.get("input_mode", "dom")),
            "confirm_decision": cd,
        }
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
        if getattr(panel, "stop_hold_until", 0.0) > time.monotonic():
            return {"ok": True, "deferred": True}
        glib.idle_add(panel.quit)
        return {"ok": True}
    if panel.stopped and cmd in ("plan", "goal", "upcoming", "state", "status"):
        return {"ok": False, "stopped": True, "error": "stopped by user"}
    return None


def _apply_takeover_flag(panel: Any, st_name: str, llm_text: Any) -> None:
    if st_name == "takeover" and not panel.stopped:
        if not (panel.paused and not panel.auto_paused):
            panel.paused = True
            panel.auto_paused = True
        if llm_text:
            panel.takeover_lines = str(llm_text).strip()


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
        vh = st.get("viewport_h")
        if isinstance(vh, (int, float)) and vh > 100:
            panel.viewport_h = float(vh)
        panel.tree.apply_run_state(
            st.get("run_id"),
            steps,
            int(st.get("active_index") or 0),
            st_name,
            st.get("llm_text"),
            st.get("task"),
        )
        _apply_takeover_flag(panel, st_name, st.get("llm_text"))
    elif cmd == "status":
        st_name = str(req.get("status") or "thinking")
        panel.tree.apply_status(st_name, req.get("llm_text"), req.get("active_step"))
        if st_name == "paused" and not panel.stopped:
            panel.paused = True
        _apply_takeover_flag(panel, st_name, req.get("llm_text"))
    elif cmd == "confirm_prompt":
        panel.set_confirm_prompt(str(req.get("label") or ""), str(req.get("detail") or ""))
    elif cmd == "set_prefs":
        panel.apply_prefs_update(req)
    elif cmd == "unpause":
        if not panel.stopped and not panel.steer_open:
            panel.paused = panel.auto_paused = False
            panel.clear_confirm_prompt()
            panel.tree.clear_paused(req.get("llm_text"))
    elif cmd == "pause":
        if not panel.stopped:
            panel.paused = True
            panel.auto_paused = False
            if req.get("llm_text"):
                panel.tree.llm_text = str(req.get("llm_text"))
    elif cmd == "stop":
        panel.do_stop()
        return {"ok": True}
    elif cmd == "steer":
        text = str(req.get("text") or "").strip()
        if not text:
            return {"ok": False, "error": "steer text required"}
        if not panel.stopped:
            panel.steer = text
            panel.clear_confirm_prompt()
            panel.paused = panel.auto_paused = False
            panel.tree.clear_paused(f"Steering: {text[:120]}")
    elif cmd == "confirm_decision":
        if panel.confirm_pending:
            panel.decide_confirm(req.get("allow") is True)
    elif cmd == "clear_ctrl":
        req_sid = str(req.get("session_id") or "").strip()
        if panel.stopped and (not req_sid or req_sid == panel.session_id):
            return {"ok": False, "stopped": True, "error": "stopped by user"}
        if req_sid:
            panel.session_id = req_sid
        panel.stopped = False
        for b in (panel.stop_btn, panel.pause_btn, panel.steer_btn):
            b.set_sensitive(True)
        if req.get("reset_trail"):
            panel.paused = panel.auto_paused = False
            panel.steer = None
            panel.prior_trail = []
            panel.owner_offline = False
            panel.owner_dead_streak = 0
            panel.tree.reset()
            panel.step_view.reset_scroll_marker()
        elif panel.auto_paused:
            panel.paused = panel.auto_paused = False
    else:
        return {"ok": False, "error": f"unknown cmd: {cmd}"}
    return None
