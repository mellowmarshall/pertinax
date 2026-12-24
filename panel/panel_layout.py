"""Dock-aware workarea math, window lookup, shadow drawing, and panel sizing helpers."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

PANEL_WIDTH = 372
COLLAPSED_WIDTH = 204
COLLAPSED_HEIGHT = 56
DONE_HOLD_SEC = 8.0
PANEL_INSET = (8, 8, 12, 14)  # top, left, right, bottom transparent shadow gutter
MAX_PRIOR_TRAIL = 30


def format_elapsed(seconds: float) -> str:
    sec = max(0, int(seconds))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m}:{s:02d}"


def format_short_dur(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    m, s = divmod(sec, 60)
    return f"{m}m {s:02d}s"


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
    side: str = "left",
) -> tuple[int, int, int, int]:
    x, y, w, h = win_geom
    wx, wy, ww, wh = workarea
    if side == "right":
        ox = max(wx, min(x + w, wx + ww) - width)
    else:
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
    done_elapsed: float = 0.0,
    hovering: bool = False,
    has_target_window: bool = False,
) -> bool:
    if stopped and idle_sec >= 1.0:
        return True
    if has_target_window:
        return False
    if status == "done":
        return done_elapsed >= DONE_HOLD_SEC and not hovering
    if not owner_alive:
        return True
    if not paused and idle_sec >= 600.0:
        return True
    return False


def ease_out_cubic(start: float, target: float, t: float) -> int:
    u = max(0.0, min(1.0, t))
    return int(round(start + (target - start) * (1.0 - (1.0 - u) ** 3)))


def detail_display_text(tree: Any) -> tuple[str, bool]:
    txt = (tree.llm_text or "").strip()
    if txt:
        return (txt, False)
    tasks = tree.display_tasks()
    if 0 <= tree.active_task_idx < len(tasks):
        return (f"Working on {tasks[tree.active_task_idx].get('title', 'task')}…", True)
    return (("Completed" if tree.status == "done" else "Preparing…"), True)


def draw_card_shadow(cr: Any, alloc: Any, cairo_mod: Any) -> None:
    import math

    cr.set_operator(cairo_mod.OPERATOR_SOURCE)
    cr.set_source_rgba(0.0, 0.0, 0.0, 0.0)
    cr.paint()
    cr.set_operator(cairo_mod.OPERATOR_OVER)
    if alloc.width <= 10 or alloc.height <= 10:
        return
    for pad, dy, alpha in ((5, 4, 0.10), (3, 2, 0.14), (1, 1, 0.18)):
        x, y = alloc.x - pad, alloc.y - pad + dy
        w, h, r = alloc.width + pad * 2, alloc.height + pad * 2, 14 + pad
        cr.new_sub_path()
        cr.arc(x + w - r, y + r, r, -math.pi / 2, 0)
        cr.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
        cr.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
        cr.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
        cr.close_path()
        cr.set_source_rgba(0.0, 0.0, 0.0, alpha)
        cr.fill()


def list_windows_dbus(proxy: Any = None) -> tuple[Any, list[dict[str, Any]] | None]:
    if proxy is not None:
        try:
            res = proxy.call_sync("ListWindows", None, 0, 500, None)
            raw = res.unpack()[0]
            data = json.loads(raw) if isinstance(raw, str) else raw
            wins = data.get("windows", data) if isinstance(data, dict) else data
            if isinstance(wins, list):
                return (proxy, wins)
        except Exception:
            pass
    from gi.repository import Gio

    try:
        p = Gio.DBusProxy.new_for_bus_sync(
            Gio.BusType.SESSION,
            Gio.DBusProxyFlags.NONE,
            None,
            "org.gnome.Shell",
            "/org/devtools/DesktopBridge",
            "org.devtools.DesktopBridge",
            None,
        )
        res = p.call_sync("ListWindows", None, 0, 500, None)
        raw = res.unpack()[0]
        data = json.loads(raw) if isinstance(raw, str) else raw
        wins = data.get("windows", data) if isinstance(data, dict) else data
        if isinstance(wins, list):
            return (p, wins)
    except Exception:
        pass
    return (None, None)
