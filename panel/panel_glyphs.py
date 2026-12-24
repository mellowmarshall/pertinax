"""Symbolic SVG glyph loader for domstep-panel (GTK3 Gio.FileIcon, zero Cairo)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

ICONS_DIR = Path(__file__).resolve().parent / "icons"

ALL_GLYPHS = (
    "active",
    "work",
    "done",
    "fail",
    "retry",
    "pause",
    "play",
    "stop",
    "you",
    "ask",
    "pending",
    "offline",
    "look",
    "steer",
    "chevron",
    "flip",
    "dock",
    "send",
)

MOTION_CLASSES = ("ds-spin", "ds-pulse", "ds-pop")

_ICON_CACHE: dict[str, Any] = {}


def icon_path(name: str) -> Path:
    return ICONS_DIR / f"{name}-symbolic.svg"


def load_gicon(name: str) -> Any:
    cached = _ICON_CACHE.get(name)
    if cached is not None:
        return cached
    from gi.repository import Gio

    path = icon_path(name)
    icon = Gio.FileIcon.new(Gio.File.new_for_path(str(path)))
    _ICON_CACHE[name] = icon
    return icon


def make_glyph(gtk: Any, name: str, size: int = 18, extra_cls: str = "") -> Any:
    img = gtk.Image()
    img.get_style_context().add_class("ds-glyph")
    if extra_cls:
        img.get_style_context().add_class(extra_cls)
    img.set_halign(gtk.Align.CENTER)
    img.set_valign(gtk.Align.CENTER)
    set_glyph(img, name, size)
    return img


def set_glyph(img: Any, name: str, size: int = 18, motion_cls: str = "") -> None:
    if name not in ALL_GLYPHS:
        name = "pending"
    prev = getattr(img, "_ds_glyph", None)
    if prev != (name, size):
        img.set_from_gicon(load_gicon(name), 1)
        img.set_pixel_size(size)
        img._ds_glyph = (name, size)
    prev_motion = getattr(img, "_ds_motion", None)
    if prev_motion != motion_cls:
        sc = img.get_style_context()
        for cls in MOTION_CLASSES:
            if cls != motion_cls:
                sc.remove_class(cls)
        if motion_cls:
            sc.add_class(motion_cls)
        img._ds_motion = motion_cls


def make_brand_logo(gtk: Any, height: int = 20) -> Any:
    import gi

    gi.require_version("GdkPixbuf", "2.0")
    from gi.repository import GdkPixbuf

    path = ICONS_DIR / "mars-software-horizontal-dark.png"
    pb = GdkPixbuf.Pixbuf.new_from_file_at_scale(str(path), -1, height, True)
    img = gtk.Image.new_from_pixbuf(pb)
    img.set_halign(gtk.Align.END)
    img.set_valign(gtk.Align.CENTER)
    img.get_style_context().add_class("ds-brand-logo")
    return img
