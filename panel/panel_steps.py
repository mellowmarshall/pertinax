"""Two-level Task -> Subtask accordion rendering (Gtk.Revealer) and smooth auto-scroll for domstep-panel."""

from __future__ import annotations

import time
from typing import Any

from panel_layout import format_short_dur

ROW_STATES = ("done", "active", "retrying", "planning", "thinking", "paused", "confirm", "failed", "stopped", "pending")
EXPAND_STATES = ("active", "retrying", "planning", "thinking", "paused", "confirm", "stopped")
ACCORDION_MS = 220


class StepListView:
    def __init__(self, gtk: Any, pango: Any, glib: Any, on_toggle: Any = None, gdk: Any = None) -> None:
        self.gtk = gtk
        self.pango = pango
        self.glib = glib
        self.gdk = gdk
        self.on_toggle = on_toggle
        self.scroll = gtk.ScrolledWindow()
        self.scroll.set_policy(gtk.PolicyType.NEVER, gtk.PolicyType.AUTOMATIC)
        self.scroll.get_style_context().add_class("ds-steps-scroll")
        self.box = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=0)
        self.box.get_style_context().add_class("ds-steps-box")
        self.scroll.add(self.box)
        self.task_blocks: list[dict[str, Any]] = []
        self.user_expanded: dict[int, bool] = {}
        self.last_scroll_key: tuple[int, int] = (-1, -1)
        self.anim_id = 0

    def reset_scroll_marker(self) -> None:
        self.last_scroll_key = (-1, -1)
        self.user_expanded.clear()

    def _task_meta(
        self,
        st: str,
        subs: list[dict[str, Any]],
        attempt: int = 1,
        elapsed_s: float | None = None,
    ) -> str:
        done_cnt = sum(1 for s in subs if s.get("state") == "done")
        dur = f" · {format_short_dur(elapsed_s)}" if elapsed_s is not None and elapsed_s >= 0.5 else ""
        if st == "failed":
            if attempt > 1:
                return f"retry {attempt} · failed{dur}"
            return (f"failed · {done_cnt}/{len(subs)}{dur}" if subs else f"failed{dur}")
        if st == "retrying":
            return f"retry {attempt} · {done_cnt}/{len(subs)}" if subs else f"retry {attempt}"
        if st == "done" and attempt > 1:
            return (f"retry {attempt} · {len(subs)} steps{dur}" if subs else f"retry {attempt}{dur}")
        if not subs:
            return format_short_dur(elapsed_s) if elapsed_s is not None and elapsed_s >= 0.5 else ""
        if st == "done":
            base = f"{len(subs)} step" if len(subs) == 1 else f"{len(subs)} steps"
            return f"{base}{dur}"
        return f"{done_cnt}/{len(subs)}"

    def toggle_task(self, idx: int) -> bool:
        if not (0 <= idx < len(self.task_blocks)):
            return False
        blk = self.task_blocks[idx]
        if not blk.get("sub_rows"):
            return False
        cur = bool(blk["revealer"].get_reveal_child())
        self.user_expanded[idx] = not cur
        blk["revealer"].set_reveal_child(not cur)
        if callable(self.on_toggle):
            self.on_toggle()
        return not cur

    def _set_state_classes(self, widget: Any, prefix: str, state: str) -> str:
        st = state if state in ROW_STATES else "pending"
        sc = widget.get_style_context()
        for c in ROW_STATES:
            sc.remove_class(f"{prefix}{c}")
        sc.add_class(f"{prefix}{st}")
        return st

    def _create_task_block(self) -> dict[str, Any]:
        container = self.gtk.Box(orientation=self.gtk.Orientation.VERTICAL, spacing=0)
        row_ev = self.gtk.EventBox()
        row_ev.set_visible_window(False)
        row_ev.set_above_child(True)
        if self.gdk is not None:
            row_ev.add_events(self.gdk.EventMask.BUTTON_PRESS_MASK)
        row = self.gtk.Box(orientation=self.gtk.Orientation.HORIZONTAL, spacing=8)
        row.get_style_context().add_class("ds-row")
        row_ev.add(row)

        ic = self.gtk.Label()
        ic.set_halign(self.gtk.Align.CENTER)
        ic.set_valign(self.gtk.Align.CENTER)
        ic.set_xalign(0.5)
        ic.get_style_context().add_class("ds-badge")

        lbl = self.gtk.Label()
        lbl.set_xalign(0.0)
        lbl.set_line_wrap(True)
        lbl.set_line_wrap_mode(self.pango.WrapMode.WORD_CHAR)
        lbl.set_width_chars(18)
        lbl.set_max_width_chars(28)
        lbl.get_style_context().add_class("ds-row-text")

        meta = self.gtk.Label()
        meta.set_valign(self.gtk.Align.CENTER)
        meta.get_style_context().add_class("ds-task-meta")

        row.pack_start(ic, False, False, 0)
        row.pack_start(lbl, True, True, 0)
        row.pack_end(meta, False, False, 0)

        revealer = self.gtk.Revealer()
        revealer.set_transition_type(self.gtk.RevealerTransitionType.SLIDE_DOWN)
        revealer.set_transition_duration(ACCORDION_MS)
        revealer.set_reveal_child(False)

        sub_box = self.gtk.Box(orientation=self.gtk.Orientation.VERTICAL, spacing=0)
        sub_box.get_style_context().add_class("ds-sub-box")
        revealer.add(sub_box)

        container.pack_start(row_ev, False, False, 0)
        container.pack_start(revealer, False, False, 0)
        container.show_all()
        meta.hide()
        blk: dict[str, Any] = {
            "idx": 0,
            "container": container,
            "row_ev": row_ev,
            "row": row,
            "ic": ic,
            "lbl": lbl,
            "meta": meta,
            "revealer": revealer,
            "sub_box": sub_box,
            "sub_rows": [],
        }
        row_ev.connect(
            "button-press-event",
            lambda _w, ev, b=blk: (self.toggle_task(int(b["idx"])), True)[1] if ev.button == 1 else False,
        )
        return blk

    def _create_sub_row(self) -> tuple[Any, Any, Any]:
        srow = self.gtk.Box(orientation=self.gtk.Orientation.HORIZONTAL, spacing=6)
        srow.get_style_context().add_class("ds-sub-row")

        glyph = self.gtk.Label()
        glyph.set_halign(self.gtk.Align.CENTER)
        glyph.set_valign(self.gtk.Align.CENTER)
        glyph.set_xalign(0.5)
        glyph.get_style_context().add_class("ds-sub-glyph")

        slbl = self.gtk.Label()
        slbl.set_xalign(0.0)
        slbl.set_line_wrap(True)
        slbl.set_line_wrap_mode(self.pango.WrapMode.WORD_CHAR)
        slbl.set_width_chars(20)
        slbl.set_max_width_chars(30)
        slbl.get_style_context().add_class("ds-sub-text")

        srow.pack_start(glyph, False, False, 0)
        srow.pack_start(slbl, True, True, 0)
        srow.show_all()
        return (srow, glyph, slbl)

    def _sync_sub_rows(self, block: dict[str, Any], subs: list[dict[str, Any]]) -> None:
        sub_box = block["sub_box"]
        sub_rows = block["sub_rows"]
        if len(subs) < len(sub_rows):
            for child in sub_box.get_children():
                sub_box.remove(child)
            sub_rows.clear()
        while len(sub_rows) < len(subs):
            sr = self._create_sub_row()
            sub_box.pack_start(sr[0], False, False, 0)
            sub_rows.append(sr)
        for sub, (srow, glyph, slbl) in zip(subs, sub_rows):
            sst = self._set_state_classes(srow, "ds-sub-", str(sub.get("state") or "pending"))
            glyph.set_text({"done": "✓", "failed": "✗", "thinking": "…", "confirm": "!", "stopped": "!", "pending": "·"}.get(sst, "●"))
            slbl.set_text(str(sub.get("label") or ""))

    def render(self, tasks: list[dict[str, Any]], active_task_idx: int) -> None:
        if len(tasks) < len(self.task_blocks):
            for child in self.box.get_children():
                self.box.remove(child)
            self.task_blocks.clear()
            self.user_expanded.clear()
            self.last_scroll_key = (-1, -1)
        while len(self.task_blocks) < len(tasks):
            blk = self._create_task_block()
            self.box.pack_start(blk["container"], False, False, 0)
            self.task_blocks.append(blk)

        target_widget: Any = None
        active_sub_idx = -1
        for i, (item, blk) in enumerate(zip(tasks, self.task_blocks)):
            blk["idx"] = i
            st = self._set_state_classes(blk["row"], "ds-row-", str(item.get("state") or "pending"))
            self._set_state_classes(blk["ic"], "ds-badge-", st)
            blk["ic"].set_text({"done": "✓", "failed": "✗", "retrying": "↻", "thinking": "…", "confirm": "!", "stopped": "!", "pending": str(i + 1)}.get(st, "●"))
            blk["lbl"].set_text(str(item.get("title") or item.get("label") or ""))

            subs = item.get("subtasks") or []
            attempt = int(item.get("attempt", item.get("attempts", 1)))
            elapsed_s = item.get("elapsed_s")
            meta_txt = self._task_meta(st, subs, attempt, elapsed_s if isinstance(elapsed_s, (int, float)) else None)
            msc = blk["meta"].get_style_context()
            msc.remove_class("ds-task-meta-failed")
            msc.remove_class("ds-task-meta-retrying")
            if st == "failed":
                msc.add_class("ds-task-meta-failed")
            elif st == "retrying":
                msc.add_class("ds-task-meta-retrying")
            if meta_txt:
                blk["meta"].set_text(meta_txt)
                blk["meta"].show()
            else:
                blk["meta"].hide()

            self._sync_sub_rows(blk, subs)
            auto_reveal = (i == active_task_idx) and st != "done"
            want_reveal = bool(subs) and self.user_expanded.get(i, auto_reveal)
            if blk["revealer"].get_reveal_child() != want_reveal:
                blk["revealer"].set_reveal_child(want_reveal)

            if i == active_task_idx:
                if want_reveal and subs:
                    active_sub_idx = next(
                        (j for j, s in enumerate(subs) if s.get("state") in (*EXPAND_STATES, "failed")),
                        len(subs) - 1,
                    )
                    target_widget = blk["sub_rows"][active_sub_idx][0]
                else:
                    target_widget = blk["row"]

        scroll_key = (active_task_idx, active_sub_idx)
        if target_widget is not None and scroll_key != self.last_scroll_key:
            self.last_scroll_key = scroll_key
            self.glib.idle_add(self._scroll_to, target_widget)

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
