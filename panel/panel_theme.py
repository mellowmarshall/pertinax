"""Theme CSS, status metadata, dock-aware workarea math, and window helpers for domstep-panel."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

PANEL_WIDTH = 288
MAX_PRIOR_TRAIL = 30
STATE_META = {
    "planning": ("#7DD3FC", "Planning", True),
    "running": ("#6EE7B7", "Running", False),
    "active": ("#6EE7B7", "Running", False),
    "thinking": ("#F2C94C", "Thinking", True),
    "paused": ("#E5C07B", "Paused", False),
    "confirm": ("#F28B82", "Confirm needed", False),
    "stopped": ("#F28B82", "Stopped", False),
    "visual": ("#C4B5FD", "Visual", True),
    "done": ("#6EE7B7", "Done", False),
}

PANEL_CSS = b"""
window, window.background {
    background-color: rgba(0, 0, 0, 0);
    border: none;
}
.ds-root {
    background-color: rgba(14, 16, 20, 0.66);
    color: #F4F4F5;
    border-right: 1px solid rgba(255, 255, 255, 0.18);
    border-bottom: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 0px 0px 12px 0px;
}
.ds-header {
    padding: 12px 12px 10px 14px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.12);
}
.ds-dot { font-size: 16px; text-shadow: 0 1px 2px rgba(0, 0, 0, 0.85); }
.ds-status {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 24px;
    font-weight: 700;
    letter-spacing: -0.02em;
    text-shadow: 0 1px 2px rgba(0, 0, 0, 0.90);
}
.ds-close {
    background-image: none;
    background-color: transparent;
    color: rgba(244, 244, 245, 0.68);
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 0px 8px;
    min-width: 28px;
    min-height: 28px;
    font-size: 18px;
    font-weight: 600;
    box-shadow: none;
}
.ds-close:hover {
    background-color: rgba(242, 139, 130, 0.22);
    border-color: rgba(242, 139, 130, 0.40);
    color: #F28B82;
}
.ds-goal-box {
    padding: 8px 14px;
    background-color: rgba(255, 255, 255, 0.06);
    border-bottom: 1px solid rgba(255, 255, 255, 0.12);
}
.ds-goal-kicker {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: rgba(125, 211, 252, 0.95);
    text-shadow: 0 1px 2px rgba(0, 0, 0, 0.85);
}
.ds-goal-text {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 13.5px;
    font-weight: 500;
    color: rgba(244, 244, 245, 0.95);
    text-shadow: 0 1px 2px rgba(0, 0, 0, 0.90);
}
.ds-detail {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 15px;
    font-weight: 400;
    color: rgba(244, 244, 245, 0.95);
    text-shadow: 0 1px 2px rgba(0, 0, 0, 0.90);
}
.ds-detail-scroll, .ds-steps-scroll { background-color: transparent; }
.ds-steps-box { padding: 10px 10px 12px 10px; }
.ds-row { padding: 8px 10px; border-radius: 8px; margin-bottom: 4px; }
.ds-row-done { background-color: rgba(110, 231, 183, 0.12); color: #6EE7B7; }
.ds-row-active { background-color: rgba(255, 255, 255, 0.14); color: #FAFAFA; }
.ds-row-planning { background-color: rgba(125, 211, 252, 0.16); color: #7DD3FC; }
.ds-row-thinking { background-color: rgba(242, 201, 76, 0.16); color: #F2C94C; }
.ds-row-paused { background-color: rgba(229, 192, 123, 0.16); color: #E5C07B; }
.ds-row-confirm, .ds-row-stopped { background-color: rgba(242, 139, 130, 0.18); color: #F28B82; }
.ds-row-pending { background-color: transparent; color: rgba(244, 244, 245, 0.72); }
.ds-row-icon {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 13px;
    font-weight: 700;
    min-width: 20px;
    text-shadow: 0 1px 2px rgba(0, 0, 0, 0.90);
}
.ds-row-text {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 14px;
    font-weight: 500;
    text-shadow: 0 1px 2px rgba(0, 0, 0, 0.90);
}
.ds-drawer {
    padding: 10px 12px 8px 12px;
    background-color: rgba(14, 16, 20, 0.84);
    border-top: 1px solid rgba(255, 255, 255, 0.14);
}
.ds-drawer-title { font-size: 13px; font-weight: 600; color: rgba(244, 244, 245, 0.85); }
.ds-entry {
    background-color: rgba(255, 255, 255, 0.08);
    color: #FAFAFA;
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 7px;
    padding: 6px 10px;
    font-size: 14px;
}
.ds-controls { padding: 10px 10px 12px 10px; border-top: 1px solid rgba(255, 255, 255, 0.10); }
.ds-btn {
    background-image: none;
    background-color: rgba(255, 255, 255, 0.07);
    color: #F4F4F5;
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 8px;
    padding: 8px 10px;
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 13px;
    font-weight: 600;
    box-shadow: none;
}
.ds-btn:hover { background-color: rgba(255, 255, 255, 0.14); }
.ds-btn-paused {
    background-color: rgba(110, 231, 183, 0.16);
    border-color: rgba(110, 231, 183, 0.36);
    color: #6EE7B7;
}
.ds-btn-stop:hover {
    background-color: rgba(242, 139, 130, 0.18);
    border-color: rgba(242, 139, 130, 0.36);
    color: #F28B82;
}
.ds-btn-send {
    background-image: none;
    background-color: #F4F4F5;
    color: #101114;
    border: none;
    border-radius: 7px;
    padding: 6px 12px;
    font-weight: 700;
}
.st-planning { color: #7DD3FC; }
.st-running, .st-active, .st-done { color: #6EE7B7; }
.st-thinking { color: #F2C94C; }
.st-paused { color: #E5C07B; }
.st-confirm, .st-stopped { color: #F28B82; }
.st-visual { color: #C4B5FD; }
"""


def default_socket_path() -> Path:
    env = os.environ.get("DOMSTEP_PANEL_SOCK")
    if env:
        return Path(env)
    base = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    return Path(base) / "domstep" / "panel.sock"


def parse_net_workarea(text: str) -> tuple[int, int, int, int] | None:
    m = re.search(r"=\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)", text)
    if not m:
        return None
    x, y, w, h = (int(m.group(i)) for i in range(1, 5))
    return (x, y, w, h) if w > 0 and h > 0 else None


def compute_workarea(
    net_workarea: tuple[int, int, int, int] | None,
    geom: tuple[int, int, int, int],
    scale: int,
    left_dock_px: int = 0,
) -> tuple[int, int, int, int]:
    gx, gy, gw, gh = geom
    sc = max(1, int(scale))
    if net_workarea is not None:
        nx, ny, nw, nh = net_workarea
        if nw > gw * 1.15 or nh > gh * 1.15:
            wx, wy, ww, wh = nx // sc, ny // sc, nw // sc, nh // sc
        else:
            wx, wy, ww, wh = nx, ny, nw, nh
    else:
        wx, wy, ww, wh = gx, gy, gw, gh
    wx = max(wx, gx)
    wy = max(wy, gy)
    ww = min(ww, gx + gw - wx)
    wh = min(wh, gy + gh - wy)
    if wx == gx and left_dock_px > 0:
        wx += left_dock_px
        ww = max(PANEL_WIDTH + 200, ww - left_dock_px)
    return (wx, wy, ww, wh)


def detect_fixed_left_dock_px() -> int:
    try:
        pos = subprocess.run(
            ["gsettings", "get", "org.gnome.shell.extensions.dash-to-dock", "dock-position"],
            capture_output=True, text=True, timeout=2, check=False,
        ).stdout.strip().strip("'")
        if pos.upper() == "LEFT":
            ih = subprocess.run(
                ["gsettings", "get", "org.gnome.shell.extensions.dash-to-dock", "intellihide"],
                capture_output=True, text=True, timeout=2, check=False,
            ).stdout.strip().lower()
            if ih != "true":
                sz = subprocess.run(
                    ["gsettings", "get", "org.gnome.shell.extensions.dash-to-dock", "dash-max-icon-size"],
                    capture_output=True, text=True, timeout=2, check=False,
                ).stdout.strip()
                icon = int(sz) if sz.isdigit() else 48
                return icon + 20
    except Exception:
        pass
    try:
        dump = subprocess.run(
            ["dconf", "dump", "/org/gnome/shell/extensions/dash-to-panel/"],
            capture_output=True, text=True, timeout=2, check=False,
        ).stdout
        if "'LEFT'" in dump and "intellihide=true" not in dump:
            return 48
    except Exception:
        pass
    return 0


def query_workarea(geom: tuple[int, int, int, int], scale: int) -> tuple[int, int, int, int]:
    nw = None
    try:
        out = subprocess.run(
            ["xprop", "-root", "_NET_WORKAREA"],
            capture_output=True, text=True, timeout=2, check=False,
        ).stdout
        nw = parse_net_workarea(out)
    except Exception:
        pass
    left_dock = detect_fixed_left_dock_px() if nw is None or nw[0] == 0 else 0
    return compute_workarea(nw, geom, scale, left_dock)


def compute_panel_height(step_count: int, has_goal: bool, drawer_open: bool, max_h: int) -> int:
    base = 112 + (58 if has_goal else 0) + 52 + (88 if drawer_open else 0)
    steps_h = max(44, max(0, step_count) * 44 + 22)
    cap = max(260, int(max_h * 0.74))
    return max(200, min(cap, base + steps_h))


def format_status_title(
    status: str,
    steps: list[dict[str, Any]],
    dots: int,
    active_index: int | None = None,
) -> tuple[str, str]:
    st = status if status in STATE_META else "running"
    _color, label, has_ell = STATE_META[st]
    total = len(steps)
    done_cnt = sum(1 for s in steps if s.get("state") == "done")
    if total == 0 or st == "planning":
        prog = ""
    elif st == "done":
        prog = f" · {done_cnt}/{total}"
    else:
        active_states = ("active", "thinking", "paused", "confirm", "stopped")
        idx = next((i for i, s in enumerate(steps) if s.get("state") in active_states), None)
        if idx is not None:
            cur = idx + 1
        elif active_index is not None and 0 <= active_index < total:
            cur = active_index + 1
        else:
            cur = min(total, done_cnt + 1)
        prog = f" · {cur}/{total}"
    ell = "." * ((dots % 3) + 1) if has_ell else ""
    return (st, f"{label}{prog}{ell}")


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def overlay_bounds_for_window(
    win_geom: tuple[int, int, int, int],
    workarea: tuple[int, int, int, int],
    width: int = PANEL_WIDTH,
) -> tuple[int, int, int, int]:
    x, y, _w, h = win_geom
    wx, wy, _ww, wh = workarea
    ox = max(x, wx)
    oy = max(y, wy)
    oh = max(240, min(h, wy + wh - oy))
    return (ox, oy, width, oh)


def should_auto_quit(
    status: str,
    idle_sec: float,
    owner_alive: bool,
    paused: bool,
    stopped: bool,
) -> bool:
    if not owner_alive:
        return True
    if stopped and idle_sec >= 1.0:
        return True
    if status in ("stopped", "done") and idle_sec >= 10.0:
        return True
    if not paused and idle_sec >= 60.0:
        return True
    return False


def merge_live_and_upcoming(
    live_steps: list[dict[str, Any]],
    upcoming: list[str],
) -> list[dict[str, Any]]:
    merged = [dict(s) for s in live_steps]
    seen = {str(s.get("label") or "").strip().lower() for s in merged}
    for lbl in upcoming:
        clean = str(lbl).strip()
        if clean and clean.lower() not in seen:
            merged.append({"label": clean, "state": "pending"})
            seen.add(clean.lower())
    return merged


def list_windows_dbus(proxy: Any = None) -> tuple[Any, list[dict[str, Any]] | None]:
    try:
        if proxy is None:
            from gi.repository import Gio

            proxy = Gio.DBusProxy.new_for_bus_sync(
                Gio.BusType.SESSION,
                Gio.DBusProxyFlags.NONE,
                None,
                "org.gnome.Shell",
                "/org/devtools/Greenshot",
                "org.devtools.Greenshot",
                None,
            )
        res = proxy.call_sync("ListWindows", None, 0, 500, None)
        raw = res.unpack()[0]
        data = json.loads(raw) if isinstance(raw, str) else raw
        wins = data.get("windows", data) if isinstance(data, dict) else data
        return (proxy, wins if isinstance(wins, list) else None)
    except Exception:
        return (proxy, None)
