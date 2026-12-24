"""Two-level Task -> Subtask rendering and smooth non-bouncing auto-scroll for domstep-panel."""

from __future__ import annotations

import time
from typing import Any

ROW_STATES = ("done", "active", "planning", "thinking", "paused", "confirm", "stopped", "pending")
EXPAND_STATES = ("active", "planning", "thinking", "paused", "confirm", "stopped")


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
        self.last_scroll_key: tuple[int, int] = (-1, -1)
        self.last_signature: Any = None
        self.anim_id = 0
        self.target_widget: Any = None

    def reset_scroll_marker(self) -> None:
        self.last_scroll_key = (-1, -1)
        self.last_signature = None

    def _task_meta(self, st: str, subs: list[dict[str, Any]]) -> str:
        if not subs:
            return ""
        done_cnt = sum(1 for s in subs if s.get("state") == "done")
        if st == "done":
            return f"{len(subs)} step" if len(subs) == 1 else f"{len(subs)} steps"
        return f"{done_cnt}/{len(subs)}"

    def _build_task_row(self, item: dict[str, Any], idx: int) -> Any:
        st = str(item.get("state") or "pending")
        if st not in ROW_STATES:
            st = "pending"
        subs = item.get("subtasks") or []
        row = self.gtk.Box(orientation=self.gtk.Orientation.HORIZONTAL, spacing=8)
        row.get_style_context().add_class("ds-row")
        row.get_style_context().add_class(f"ds-row-{st}")

        ic = self.gtk.Label()
        ic.set_halign(self.gtk.Align.CENTER)
        ic.set_valign(self.gtk.Align.CENTER)
        ic.set_xalign(0.5)
        ic.get_style_context().add_class("ds-badge")
        ic.get_style_context().add_class(f"ds-badge-{st}")
        ic.set_text({"done": "✓", "thinking": "…", "confirm": "!", "stopped": "!", "pending": str(idx + 1)}.get(st, "●"))

        lbl = self.gtk.Label(label=str(item.get("title") or item.get("label") or ""))
        lbl.set_xalign(0.0)
        lbl.set_line_wrap(True)
        lbl.set_line_wrap_mode(self.pango.WrapMode.WORD_CHAR)
        lbl.set_width_chars(18)
        lbl.set_max_width_chars(28)
        lbl.get_style_context().add_class("ds-row-text")

        row.pack_start(ic, False, False, 0)
        row.pack_start(lbl, True, True, 0)

        meta_txt = self._task_meta(st, subs)
        if meta_txt:
            meta = self.gtk.Label(label=meta_txt)
            meta.set_valign(self.gtk.Align.CENTER)
            meta.get_style_context().add_class("ds-task-meta")
            row.pack_end(meta, False, False, 0)
        return row

    def _build_sub_row(self, sub: dict[str, Any]) -> Any:
        st = str(sub.get("state") or "pending")
        if st not in ROW_STATES:
            st = "pending"
        srow = self.gtk.Box(orientation=self.gtk.Orientation.HORIZONTAL, spacing=6)
        srow.get_style_context().add_class("ds-sub-row")
        srow.get_style_context().add_class(f"ds-sub-{st}")

        glyph = self.gtk.Label()
        glyph.set_halign(self.gtk.Align.CENTER)
        glyph.set_valign(self.gtk.Align.CENTER)
        glyph.set_xalign(0.5)
        glyph.get_style_context().add_class("ds-sub-glyph")
        glyph.set_text({"done": "✓", "thinking": "…", "confirm": "!", "stopped": "!", "pending": "·"}.get(st, "●"))

        slbl = self.gtk.Label(label=str(sub.get("label") or ""))
        slbl.set_xalign(0.0)
        slbl.set_line_wrap(True)
        slbl.set_line_wrap_mode(self.pango.WrapMode.WORD_CHAR)
        slbl.set_width_chars(20)
        slbl.set_max_width_chars(30)
        slbl.get_style_context().add_class("ds-sub-text")

        srow.pack_start(glyph, False, False, 0)
        srow.pack_start(slbl, True, True, 0)
        return srow

    def render(self, tasks: list[dict[str, Any]], active_task_idx: int) -> None:
        sig = tuple(
            (
                str(t.get("title") or t.get("label") or ""),
                str(t.get("state") or "pending"),
                tuple((str(s.get("label") or ""), str(s.get("state") or "pending")) for s in (t.get("subtasks") or [])),
            )
            for t in tasks
        )
        active_sub_idx = -1
        if 0 <= active_task_idx < len(tasks):
            subs = tasks[active_task_idx].get("subtasks") or []
            active_sub_idx = next(
                (j for j, s in enumerate(subs) if s.get("state") in EXPAND_STATES),
                len(subs) - 1 if subs else -1,
            )
        if sig != self.last_signature:
            self.last_signature = sig
            for child in self.box.get_children():
                self.box.remove(child)
            self.target_widget = None
            for i, item in enumerate(tasks):
                st = str(item.get("state") or "pending")
                trow = self._build_task_row(item, i)
                self.box.pack_start(trow, False, False, 0)
                if i == active_task_idx:
                    self.target_widget = trow
                subs = item.get("subtasks") or []
                if subs and (i == active_task_idx or st in EXPAND_STATES) and st != "done":
                    sub_box = self.gtk.Box(orientation=self.gtk.Orientation.VERTICAL, spacing=0)
                    sub_box.get_style_context().add_class("ds-sub-box")
                    for j, sub in enumerate(subs):
                        srow = self._build_sub_row(sub)
                        sub_box.pack_start(srow, False, False, 0)
                        if i == active_task_idx and j == active_sub_idx:
                            self.target_widget = srow
                    self.box.pack_start(sub_box, False, False, 0)
            self.box.show_all()

        scroll_key = (active_task_idx, active_sub_idx)
        if self.target_widget is not None and scroll_key != self.last_scroll_key:
            self.last_scroll_key = scroll_key
            self.glib.idle_add(self._scroll_to, self.target_widget)

    def _scroll_to(self, widget: Any) -> bool:
        if widget is None:
            return False
        alloc = widget.get_allocation()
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
