"""Atomic persistent preferences for pertinax-panel (shared with Rust pertinax)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

DEFAULT_PREFS: dict[str, Any] = {
    "full_auto": True,
    "focus_mode": "focus",
    "input_mode": "natural",
    "dock_side": "left",
    "collapsed": False,
}


def prefs_path() -> Path:
    env = os.environ.get("PERTINAX_PREFS_PATH", "").strip()
    if env:
        return Path(env)
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return Path(xdg) / "pertinax" / "prefs.json"
    return Path.home() / ".config" / "pertinax" / "prefs.json"


def normalize_prefs(raw: Any) -> dict[str, Any]:
    data = raw if isinstance(raw, dict) else {}
    focus = data.get("focus_mode")
    side = data.get("dock_side")
    mode = data.get("input_mode")
    return {
        "full_auto": bool(data.get("full_auto", DEFAULT_PREFS["full_auto"])),
        "focus_mode": "background" if focus == "background" else "focus",
        "input_mode": "dom" if mode == "dom" else "natural",
        "dock_side": "right" if side == "right" else "left",
        "collapsed": bool(data.get("collapsed", DEFAULT_PREFS["collapsed"])),
    }


def load_prefs(path: Path | None = None) -> dict[str, Any]:
    target = path or prefs_path()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return dict(DEFAULT_PREFS)
    return normalize_prefs(raw)


def save_prefs(prefs: dict[str, Any], path: Path | None = None) -> dict[str, Any]:
    target = path or prefs_path()
    norm = normalize_prefs(prefs)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(norm, fh, indent=2)
        fh.flush()
    os.chmod(tmp, 0o600)
    os.replace(tmp, target)
    return norm
