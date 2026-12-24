"""Step-list row rendering and smooth non-bouncing auto-scroll for domstep-panel."""

from __future__ import annotations

import time
from typing import Any

ROW_STATES = ("done", "active", "planning", "thinking", "paused", "confirm", "stopped", "pending")


class StepListView:
    def __init__(self, gtk: Any, pango: Any, glib: Any) -> None:
        self.gtk = gtk
        self.pango = pango
        self.glib = glib
        self.scroll = gtk.ScrolledWindow()
        self.scroll.set_policy(gtk.PolicyType.NEVER, gtk.PolicyType.AUTOMATIC)
        self.scroll.get_style_context().add_class("ds-steps-scroll")
        self.box = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=0)
        self.box.get_style_context().add_class("ds-steps-box")
        self.scroll.add(self.box)
        self.widgets: list[tuple[Any, Any, Any]] = []
        self.last_scrolled_idx = -1
        self.anim_id = 0

    def reset_scroll_marker(self) -> None:
        self.last_scrolled_idx = -1

    def _update_row(self, row: Any, icon: Any, txt: Any, item: dict[str, Any], idx: int) -> None:
        st = str(item.get("state") or "pending")
        if st not in ROW_STATES:
            st = "pending"
        sc = row.get_style_context()
        isc = icon.get_style_context()
        for c in ROW_STATES:
            sc.remove_class(f"ds-row-{c}")
            isc.remove_class(f"ds-badge-{c}")
        sc.add_class(f"ds-row-{st}")
        isc.add_class(f"ds-badge-{st}")
        glyph = {"done": "✓", "thinking": "…", "confirm": "!", "stopped": "!", "pending": str(idx + 1)}.get(st, "●")
        icon.set_text(glyph)
        txt.set_text(str(item.get("label") or ""))

    def render(self, steps: list[dict[str, Any]], active_index: int) -> None:
        if len(self.widgets) != len(steps):
            for child in self.box.get_children():
                self.box.remove(child)
            self.widgets = []
            for i, item in enumerate(steps):
                row = self.gtk.Box(orientation=self.gtk.Orientation.HORIZONTAL, spacing=8)
                row.get_style_context().add_class("ds-row")
                ic = self.gtk.Label()
                ic.set_halign(self.gtk.Align.CENTER)
                ic.set_valign(self.gtk.Align.CENTER)
                ic.set_xalign(0.5)
                ic.get_style_context().add_class("ds-badge")
                lbl = self.gtk.Label()
                lbl.set_xalign(0.0)
                lbl.set_line_wrap(True)
                lbl.set_line_wrap_mode(self.pango.WrapMode.WORD_CHAR)
                lbl.set_width_chars(20)
                lbl.set_max_width_chars(26)
                lbl.get_style_context().add_class("ds-row-text")
                row.pack_start(ic, False, False, 0)
                row.pack_start(lbl, True, True, 0)
                self._update_row(row, ic, lbl, item, i)
                self.box.pack_start(row, False, False, 0)
                self.widgets.append((row, ic, lbl))
            self.box.show_all()
        else:
            for i, item in enumerate(steps):
                self._update_row(*self.widgets[i], item, i)
        if 0 <= active_index < len(self.widgets) and active_index != self.last_scrolled_idx:
            self.last_scrolled_idx = active_index
            self.glib.idle_add(self._scroll_to, active_index)

    def _scroll_to(self, idx: int) -> bool:
        if not (0 <= idx < len(self.widgets)):
            return False
        row = self.widgets[idx][0]
        alloc = row.get_allocation()
        adj = self.scroll.get_vadjustment()
        view_h = adj.get_page_size()
        if view_h <= 0 or alloc.height <= 0:
            return False
        cur, top, bot = adj.get_value(), float(alloc.y), float(alloc.y + alloc.height)
        if cur + 20 <= top and bot <= cur + view_h - 36:
            return False
        target = max(0.0, min(max(0.0, adj.get_upper() - view_h), top - max(24.0, (view_h - alloc.height) / 3.0)))
        if self.anim_id:
            self.glib.source_remove(self.anim_id)
        start, t0 = cur, time.monotonic()

        def step_anim() -> bool:
            u = min(1.0, (time.monotonic() - t0) / 0.18)
            adj.set_value(start + (target - start) * (1.0 - (1.0 - u) ** 3))
            if u >= 1.0:
                self.anim_id = 0
                return False
            return True

        self.anim_id = self.glib.timeout_add(16, step_anim)
        return False
