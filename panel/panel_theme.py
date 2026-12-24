"""Theme CSS, status metadata, dock-aware workarea math, and window helpers for domstep-panel."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

PANEL_WIDTH = 304
PANEL_INSET = (8, 8, 12, 14)  # top, left, right, bottom transparent shadow gutter
MAX_PRIOR_TRAIL = 30
STATE_META = {
    "planning": ("#38BDF8", "PLANNING", True),
    "running": ("#34D399", "RUNNING", False),
    "active": ("#34D399", "RUNNING", False),
    "thinking": ("#FBBF24", "THINKING", True),
    "paused": ("#F59E0B", "PAUSED", False),
    "confirm": ("#F87171", "CONFIRM", False),
    "stopped": ("#F87171", "STOPPED", False),
    "visual": ("#A78BFA", "VISUAL", True),
    "done": ("#34D399", "DONE", False),
}

PANEL_CSS = b"""
window, window.background {
    background-color: rgba(0, 0, 0, 0);
    border: none;
}
.ds-card {
    background-color: rgba(15, 17, 23, 0.94);
    color: #F1F5F9;
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 14px;
}
.ds-header {
    padding: 12px 10px 10px 12px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}
.ds-pill {
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid rgba(255, 255, 255, 0.12);
    background-color: rgba(255, 255, 255, 0.06);
}
.ds-pill-planning { background-color: rgba(56, 189, 248, 0.14); border-color: rgba(56, 189, 248, 0.34); color: #38BDF8; }
.ds-pill-running, .ds-pill-active, .ds-pill-done { background-color: rgba(52, 211, 153, 0.14); border-color: rgba(52, 211, 153, 0.34); color: #34D399; }
.ds-pill-thinking { background-color: rgba(251, 191, 36, 0.14); border-color: rgba(251, 191, 36, 0.36); color: #FBBF24; }
.ds-pill-paused { background-color: rgba(245, 158, 11, 0.14); border-color: rgba(245, 158, 11, 0.36); color: #F59E0B; }
.ds-pill-confirm, .ds-pill-stopped { background-color: rgba(248, 113, 113, 0.16); border-color: rgba(248, 113, 113, 0.38); color: #F87171; }
.ds-pill-visual { background-color: rgba(167, 139, 250, 0.16); border-color: rgba(167, 139, 250, 0.36); color: #A78BFA; }
.ds-dot { font-size: 9px; }
.ds-status {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
}
.ds-prog {
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 12px;
    font-weight: 600;
    color: #CBD5E1;
    padding: 0 4px;
}
.ds-close {
    background-image: none;
    background-color: transparent;
    color: rgba(203, 213, 225, 0.65);
    border: 1px solid transparent;
    border-radius: 7px;
    padding: 0px 6px;
    min-width: 26px;
    min-height: 26px;
    font-size: 16px;
    font-weight: 600;
    box-shadow: none;
}
.ds-close:hover {
    background-color: rgba(248, 113, 113, 0.18);
    border-color: rgba(248, 113, 113, 0.35);
    color: #F87171;
}
.ds-goal-box {
    padding: 9px 14px 10px 12px;
    background-color: rgba(255, 255, 255, 0.03);
    border-left: 3px solid #38BDF8;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}
.ds-goal-kicker {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.10em;
    color: #7DD3FC;
}
.ds-goal-text {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 13.5px;
    font-weight: 600;
    color: #F8FAFC;
}
.ds-detail-wrap { padding: 7px 14px 8px 14px; border-bottom: 1px solid rgba(255, 255, 255, 0.07); }
.ds-detail {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 12.5px;
    font-weight: 400;
    color: #B4BCCB;
}
.ds-detail-thinking { color: #FCD34D; }
.ds-detail-confirm, .ds-detail-stopped { color: #FCA5A5; }
.ds-detail-scroll, .ds-steps-scroll { background-color: transparent; }
.ds-steps-scroll scrollbar, .ds-detail-scroll scrollbar { background-color: transparent; border: none; }
.ds-steps-scroll scrollbar slider, .ds-detail-scroll scrollbar slider {
    min-width: 4px;
    min-height: 24px;
    background-color: rgba(255, 255, 255, 0.20);
    border-radius: 4px;
    border: none;
}
.ds-steps-box { padding: 8px 10px 10px 10px; }
.ds-row {
    padding: 7px 9px;
    border-radius: 9px;
    margin-bottom: 4px;
    border: 1px solid transparent;
}
.ds-row-done { background-color: rgba(52, 211, 153, 0.07); color: #86EFAC; }
.ds-row-active { background-color: rgba(255, 255, 255, 0.08); border-color: rgba(255, 255, 255, 0.14); color: #F8FAFC; }
.ds-row-planning { background-color: rgba(56, 189, 248, 0.10); border-color: rgba(56, 189, 248, 0.24); color: #BAE6FD; }
.ds-row-thinking { background-color: rgba(251, 191, 36, 0.12); border-color: rgba(251, 191, 36, 0.28); color: #FDE68A; }
.ds-row-paused { background-color: rgba(245, 158, 11, 0.12); border-color: rgba(245, 158, 11, 0.28); color: #FCD34D; }
.ds-row-confirm, .ds-row-stopped { background-color: rgba(248, 113, 113, 0.14); border-color: rgba(248, 113, 113, 0.30); color: #FCA5A5; }
.ds-row-pending { background-color: transparent; color: #CBD5E1; }
.ds-badge {
    min-width: 22px;
    min-height: 22px;
    border-radius: 999px;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 11px;
    font-weight: 700;
    padding: 0px 4px;
}
.ds-badge-done { background-color: rgba(52, 211, 153, 0.20); color: #34D399; }
.ds-badge-active { background-color: rgba(56, 189, 248, 0.22); color: #7DD3FC; }
.ds-badge-planning { background-color: rgba(56, 189, 248, 0.22); color: #38BDF8; }
.ds-badge-thinking { background-color: rgba(251, 191, 36, 0.22); color: #FBBF24; }
.ds-badge-paused { background-color: rgba(245, 158, 11, 0.22); color: #F59E0B; }
.ds-badge-confirm, .ds-badge-stopped { background-color: rgba(248, 113, 113, 0.24); color: #F87171; }
.ds-badge-pending { background-color: rgba(255, 255, 255, 0.08); color: #94A3B8; }
.ds-row-text {
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 13px;
    font-weight: 500;
}
.ds-drawer {
    padding: 10px 12px 8px 12px;
    background-color: rgba(11, 13, 18, 0.96);
    border-top: 1px solid rgba(255, 255, 255, 0.10);
}
.ds-drawer-title { font-size: 12px; font-weight: 600; color: #CBD5E1; }
.ds-entry {
    background-color: rgba(255, 255, 255, 0.06);
    color: #F8FAFC;
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 13px;
}
.ds-controls { padding: 9px 10px 10px 10px; border-top: 1px solid rgba(255, 255, 255, 0.08); }
.ds-btn {
    background-image: none;
    background-color: rgba(255, 255, 255, 0.06);
    color: #E2E8F0;
    border: 1px solid rgba(255, 255, 255, 0.11);
    border-radius: 8px;
    padding: 6px 10px;
    font-family: "Inter", "Ubuntu", sans-serif;
    font-size: 12.5px;
    font-weight: 600;
    box-shadow: none;
}
.ds-btn:hover { background-color: rgba(255, 255, 255, 0.13); color: #F8FAFC; }
.ds-btn-paused {
    background-color: rgba(52, 211, 153, 0.16);
    border-color: rgba(52, 211, 153, 0.36);
    color: #34D399;
}
.ds-btn-stop:hover {
    background-color: rgba(248, 113, 113, 0.18);
    border-color: rgba(248, 113, 113, 0.38);
    color: #F87171;
}
.ds-btn-send {
    background-image: none;
    background-color: #38BDF8;
    color: #0B1120;
    border: none;
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 12.5px;
    font-weight: 700;
}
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


def compute_panel_height(step_count: int, has_goal: bool, drawer_open: bool, max_h: int, has_detail: bool = False) -> int:
    pad_y = PANEL_INSET[0] + PANEL_INSET[3]
    base = pad_y + 58 + (44 if has_detail else 0) + (68 if has_goal else 0) + 52 + (84 if drawer_open else 0)
    steps_h = max(44, max(0, step_count) * 44 + 18) if step_count > 0 else 20
    cap = max(240, int(max_h * 0.78))
    return max(172, min(cap, base + steps_h))


def reconcile_panel_state(
    status: str,
    llm_text: str,
    rendered_steps: list[dict[str, Any]],
    active_index: int,
) -> tuple[str, str, int]:
    if status == "done" and rendered_steps:
        pending_idx = next((i for i, s in enumerate(rendered_steps) if s.get("state") == "pending"), None)
        if pending_idx is not None:
            next_text = llm_text.strip() or "Planning next step…"
            return ("thinking", next_text, pending_idx)
    return (status, llm_text, active_index)


def format_status_badge(
    status: str,
    steps: list[dict[str, Any]],
    dots: int,
    active_index: int | None = None,
) -> tuple[str, str, str]:
    st = status if status in STATE_META else "running"
    _color, label, has_ell = STATE_META[st]
    total = len(steps)
    done_cnt = sum(1 for s in steps if s.get("state") == "done")
    if total == 0:
        prog = ""
    elif st == "done" and done_cnt == total:
        prog = f"{total} / {total}"
    else:
        active_states = ("active", "thinking", "paused", "confirm", "stopped")
        idx = next((i for i, s in enumerate(steps) if s.get("state") in active_states), None)
        if idx is not None:
            cur = idx + 1
        elif active_index is not None and 0 <= active_index < total:
            cur = active_index + 1
        else:
            cur = min(total, done_cnt + 1)
        prog = f"{cur} / {total}"
    ell = "." * ((dots % 3) + 1) if has_ell else ""
    return (st, f"{label}{ell}", prog)


def format_status_title(
    status: str,
    steps: list[dict[str, Any]],
    dots: int,
    active_index: int | None = None,
) -> tuple[str, str]:
    st, pill, prog = format_status_badge(status, steps, dots, active_index)
    return (st, f"{pill} · {prog}" if prog else pill)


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
    from gi.repository import Gio

    endpoints = (
        ("/org/devtools/DesktopBridge", "org.devtools.DesktopBridge"),
        ("/org/devtools/Greenshot", "org.devtools.Greenshot"),
    )
    candidates = [proxy] if proxy is not None else []
    for path, iface in endpoints:
        try:
            p = Gio.DBusProxy.new_for_bus_sync(
                Gio.BusType.SESSION, Gio.DBusProxyFlags.NONE, None, "org.gnome.Shell", path, iface, None
            )
            candidates.append(p)
        except Exception:
            continue
    for p in candidates:
        try:
            res = p.call_sync("ListWindows", None, 0, 500, None)
            raw = res.unpack()[0]
            data = json.loads(raw) if isinstance(raw, str) else raw
            wins = data.get("windows", data) if isinstance(data, dict) else data
            if isinstance(wins, list):
                return (p, wins)
        except Exception:
            continue
    return (None, None)
