"""Two-level Task -> Subtask accordion rendering (Gtk.Revealer) and smooth auto-scroll for pertinax-panel."""

from __future__ import annotations

import time
from typing import Any

from panel_glyphs import make_glyph, set_glyph
from panel_layout import format_short_dur

ROW_STATES = (
    "done", "active", "working", "retrying", "planning", "thinking",
    "visual", "paused", "takeover", "confirm", "approve", "needs_input",
    "failed", "stopped", "pending",
)
EXPAND_STATES = ("active", "working", "retrying", "planning", "thinking", "visual", "paused", "takeover", "confirm", "stopped")
STILL_UI_STATES = ("paused", "takeover", "approve", "idle", "offline", "stopped")
ACCORDION_MS = 220
USER_SCROLL_GRACE_SEC = 4.0

STATE_GLYPHS = {
    "done": "done",
    "failed": "fail",
    "retrying": "retry",
    "planning": "active",
    "working": "active",
    "active": "active",
    "visual": "look",
    "thinking": "active",
    "paused": "pause",
    "takeover": "you",
    "confirm": "ask",
    "approve": "ask",
    "needs_input": "ask",
    "stopped": "stop",
    "pending": "pending",
}


def t_state(item: dict[str, Any]) -> str:
    return str(item.get("state") or "pending")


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
        self.last_scroll_key: tuple[int, ...] = (-1,)
        self.last_user_scroll_ts = 0.0
        self._prog_scroll = False
        self._scrollbar_dragging = False
        self._scroll_target: Any = None
        self._scroll_idle_id = 0
        self._scroll_retry_id = 0
        self._scroll_settle_id = 0
        self.anim_id = 0
        if self.gdk is not None:
            self.scroll.add_events(self.gdk.EventMask.SCROLL_MASK | self.gdk.EventMask.SMOOTH_SCROLL_MASK)
        self.scroll.connect("scroll-event", self._on_user_scroll)
        vbar = self.scroll.get_vscrollbar() if hasattr(self.scroll, "get_vscrollbar") else None
        if vbar is not None:
            if self.gdk is not None:
                vbar.add_events(self.gdk.EventMask.BUTTON_PRESS_MASK | self.gdk.EventMask.BUTTON_RELEASE_MASK)
            vbar.connect("button-press-event", self._on_vbar_press)
            vbar.connect("button-release-event", self._on_vbar_release)
        adj = self.scroll.get_vadjustment()
        adj.connect("value-changed", self._on_vadj_changed)

    def _clear_source(self, attr: str) -> None:
        sid = int(getattr(self, attr, 0) or 0)
        if sid:
            setattr(self, attr, 0)
            self.glib.source_remove(sid)

    def cancel_scroll(self) -> None:
        for attr in ("_scroll_idle_id", "_scroll_retry_id", "_scroll_settle_id", "anim_id"):
            self._clear_source(attr)
        self._scroll_target = None

    def _on_user_scroll(self, *_args: Any) -> bool:
        self.last_user_scroll_ts = time.monotonic()
        self.cancel_scroll()
        return False

    def _on_vbar_press(self, *_args: Any) -> bool:
        self._scrollbar_dragging = True
        self.last_user_scroll_ts = time.monotonic()
        self.cancel_scroll()
        return False

    def _on_vbar_release(self, *_args: Any) -> bool:
        self._scrollbar_dragging = False
        return False

    def _on_vadj_changed(self, *_args: Any) -> None:
        if self._scrollbar_dragging and not self._prog_scroll:
            self.last_user_scroll_ts = time.monotonic()

    def reset_scroll_marker(self) -> None:
        self.cancel_scroll()
        self.last_scroll_key = (-1,)
        self.user_expanded.clear()
        self.last_user_scroll_ts = 0.0

    def _task_meta(
        self,
        st: str,
        subs: list[dict[str, Any]],
        attempt: int = 1,
        elapsed_s: float | None = None,
    ) -> str:
        dur = format_short_dur(elapsed_s) if elapsed_s is not None and elapsed_s >= 0.5 else ""
        if dur:
            return dur
        return ""

    def _task_caption(self, item: dict[str, Any], st: str, subs: list[dict[str, Any]], attempt: int) -> tuple[str, bool]:
        """Return (caption_text, is_error_reason)."""
        reason = str(item.get("fail_reason") or "").strip()
        done_cnt = sum(1 for s in subs if s.get("state") == "done")
        if st == "failed" and reason:
            prefix = f"Attempt {attempt} · " if attempt > 1 else ""
            return (f"{prefix}{reason}", True)
        if st == "done" and item.get("inferred"):
            return ("Not run here", False)
        parts: list[str] = []
        if attempt > 1:
            parts.append(f"Attempt {attempt}")
        if subs and st != "pending" and (st != "done" or attempt > 1):
            step_word = "step" if len(subs) == 1 else "steps"
            parts.append(f"{done_cnt} of {len(subs)} {step_word}" if st != "done" else f"{len(subs)} {step_word}")
        return (" · ".join(parts), False)

    def toggle_task(self, idx: int) -> bool:
        if not (0 <= idx < len(self.task_blocks)):
            return False
        blk = self.task_blocks[idx]
        if not blk.get("sub_rows"):
            return False
        cur = bool(blk["revealer"].get_reveal_child())
        self.user_expanded[idx] = not cur
        blk["revealer"].set_reveal_child(not cur)
        chev = blk.get("chevron")
        if chev is not None and hasattr(chev, "get_style_context"):
            csc = chev.get_style_context()
            csc.remove_class("ds-chevron-open") if cur else csc.add_class("ds-chevron-open")
        if callable(self.on_toggle):
            self.on_toggle()
        return not cur

    def _set_state_classes(self, widget: Any, prefix: str, state: str) -> str:
        st = state if state in ROW_STATES else "pending"
        sc = widget.get_style_context()
        for c in ROW_STATES:
            if c != st:
                sc.remove_class(f"{prefix}{c}")
        sc.add_class(f"{prefix}{st}")
        return st

    def _create_task_block(self) -> dict[str, Any]:
        container = self.gtk.Box(orientation=self.gtk.Orientation.VERTICAL, spacing=0)
        row_ev = self.gtk.EventBox()
        row_ev.set_visible_window(False)
        row_ev.set_above_child(True)
        if self.gdk is not None:
            row_ev.add_events(
                self.gdk.EventMask.BUTTON_PRESS_MASK
                | self.gdk.EventMask.ENTER_NOTIFY_MASK
                | self.gdk.EventMask.LEAVE_NOTIFY_MASK
            )
        row = self.gtk.Box(orientation=self.gtk.Orientation.HORIZONTAL, spacing=8)
        row.get_style_context().add_class("ds-row")
        row_ev.add(row)

        ic = make_glyph(self.gtk, "pending", 18, "ds-badge")
        ic.set_valign(self.gtk.Align.START)
        ic.set_margin_top(2)

        text_col = self.gtk.Box(orientation=self.gtk.Orientation.VERTICAL, spacing=2)
        lbl = self.gtk.Label()
        lbl.set_xalign(0.0)
        lbl.set_line_wrap(True)
        lbl.set_line_wrap_mode(self.pango.WrapMode.WORD_CHAR)
        lbl.set_width_chars(8)
        lbl.set_max_width_chars(24)
        lbl.get_style_context().add_class("ds-row-text")

        caption = self.gtk.Label()
        caption.set_xalign(0.0)
        caption.set_line_wrap(True)
        caption.set_line_wrap_mode(self.pango.WrapMode.WORD_CHAR)
        caption.set_width_chars(8)
        caption.set_max_width_chars(28)
        caption.get_style_context().add_class("ds-task-caption")

        text_col.pack_start(lbl, False, False, 0)
        text_col.pack_start(caption, False, False, 0)

        right_col = self.gtk.Box(orientation=self.gtk.Orientation.HORIZONTAL, spacing=4)
        right_col.set_valign(self.gtk.Align.START)
        right_col.set_margin_top(2)

        meta = self.gtk.Label()
        meta.set_valign(self.gtk.Align.CENTER)
        meta.get_style_context().add_class("ds-task-meta")

        chevron = make_glyph(self.gtk, "chevron", 16, "ds-chevron")

        right_col.pack_start(meta, False, False, 0)
        right_col.pack_start(chevron, False, False, 0)

        row.pack_start(ic, False, False, 0)
        row.pack_start(text_col, True, True, 0)
        row.pack_end(right_col, False, False, 0)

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
        caption.hide()
        meta.hide()
        chevron.hide()
        blk: dict[str, Any] = {
            "idx": 0,
            "prev_state": "",
            "container": container,
            "row_ev": row_ev,
            "row": row,
            "ic": ic,
            "lbl": lbl,
            "caption": caption,
            "meta": meta,
            "chevron": chevron,
            "revealer": revealer,
            "sub_box": sub_box,
            "sub_rows": [],
        }
        row_ev.connect(
            "button-press-event",
            lambda _w, ev, b=blk: (self.toggle_task(int(b["idx"])), True)[1] if ev.button == 1 else False,
        )
        row_ev.connect(
            "enter-notify-event",
            lambda _w, _ev, b=blk: (b["row"].get_style_context().add_class("ds-row-hover"), False)[1],
        )
        row_ev.connect(
            "leave-notify-event",
            lambda _w, _ev, b=blk: (b["row"].get_style_context().remove_class("ds-row-hover"), False)[1],
        )
        return blk

    def _create_sub_row(self) -> tuple[Any, Any, Any]:
        srow = self.gtk.Box(orientation=self.gtk.Orientation.HORIZONTAL, spacing=8)
        srow.get_style_context().add_class("ds-sub-row")

        glyph = make_glyph(self.gtk, "pending", 14, "ds-sub-glyph")
        glyph.set_valign(self.gtk.Align.START)
        glyph.set_margin_top(2)

        slbl = self.gtk.Label()
        slbl.set_xalign(0.0)
        slbl.set_line_wrap(True)
        slbl.set_line_wrap_mode(self.pango.WrapMode.WORD_CHAR)
        slbl.set_width_chars(10)
        slbl.set_max_width_chars(28)
        slbl.get_style_context().add_class("ds-sub-text")

        srow.pack_start(glyph, False, False, 0)
        srow.pack_start(slbl, True, True, 0)
        srow.show_all()
        return (srow, glyph, slbl)

    def _sync_sub_rows(self, block: dict[str, Any], subs: list[dict[str, Any]], allow_motion: bool) -> None:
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
            raw_label = str(sub.get("label") or "")
            is_you = raw_label.startswith("You: ")
            disp_label = raw_label[5:] if is_you else raw_label
            sst = self._set_state_classes(srow, "ds-sub-", str(sub.get("state") or "pending"))
            ssc = srow.get_style_context()
            gsc = glyph.get_style_context()
            if is_you:
                ssc.add_class("ds-sub-you")
                gsc.add_class("ds-sub-glyph-you")
                set_glyph(glyph, "you", 14, "")
            else:
                ssc.remove_class("ds-sub-you")
                gsc.remove_class("ds-sub-glyph-you")
                self._set_state_classes(glyph, "ds-sub-glyph-", sst)
                set_glyph(glyph, STATE_GLYPHS.get(sst, "pending"), 14, "")
            if slbl.get_text() != disp_label:
                slbl.set_text(disp_label)

    def render(self, tasks: list[dict[str, Any]], active_task_idx: int, ui_state: str = "working") -> None:
        allow_motion = False
        if len(tasks) < len(self.task_blocks):
            self.cancel_scroll()
            for child in self.box.get_children():
                self.box.remove(child)
            self.task_blocks.clear()
            self.user_expanded.clear()
            self.last_scroll_key = (-1,)
        prev_block_cnt = len(self.task_blocks)
        while len(self.task_blocks) < len(tasks):
            blk = self._create_task_block()
            self.box.pack_start(blk["container"], False, False, 0)
            self.task_blocks.append(blk)

        if 0 <= active_task_idx < len(tasks):
            eff_idx = active_task_idx
        elif tasks:
            eff_idx = next(
                (i for i, t in enumerate(tasks) if t.get("state") in (*EXPAND_STATES, "failed")),
                next((i for i in range(len(tasks) - 1, -1, -1) if t_state(tasks[i]) != "pending"), len(tasks) - 1),
            )
        else:
            eff_idx = -1

        target_widget: Any = None
        active_sub_idx = -1
        eff_sub_cnt = 0
        eff_reveal = False
        any_reveal_changed = len(tasks) > prev_block_cnt
        for i, (item, blk) in enumerate(zip(tasks, self.task_blocks)):
            blk["idx"] = i
            prev_st = blk["prev_state"]
            st = self._set_state_classes(blk["row"], "ds-row-", str(item.get("state") or "pending"))
            inferred = bool(item.get("inferred", False)) and st == "done"
            self._set_state_classes(blk["ic"], "ds-badge-", st)
            isc = blk["ic"].get_style_context()
            isc.add_class("ds-badge-inferred") if inferred else isc.remove_class("ds-badge-inferred")
            set_glyph(blk["ic"], STATE_GLYPHS.get(st, "pending"), 18, "")
            if prev_st and prev_st != "done" and st == "done" and not inferred:
                rsc = blk["row"].get_style_context()
                rsc.add_class("ds-row-just-done")
                self.glib.timeout_add(620, lambda sc=rsc: (sc.remove_class("ds-row-just-done"), False)[1])
            blk["prev_state"] = st

            title = str(item.get("title") or item.get("label") or "")
            if blk["lbl"].get_text() != title:
                blk["lbl"].set_text(title)

            subs = item.get("subtasks") or []
            attempt = int(item.get("attempt", item.get("attempts", 1)))
            elapsed_s = item.get("elapsed_s")
            cap_txt, is_err = self._task_caption(item, st, subs, attempt)
            csc = blk["caption"].get_style_context()
            csc.add_class("ds-task-reason") if is_err else csc.remove_class("ds-task-reason")
            if cap_txt:
                if blk["caption"].get_text() != cap_txt:
                    blk["caption"].set_text(cap_txt)
                blk["caption"].show()
            else:
                blk["caption"].hide()

            meta_txt = self._task_meta(st, subs, attempt, elapsed_s if isinstance(elapsed_s, (int, float)) else None)
            if meta_txt:
                if blk["meta"].get_text() != meta_txt:
                    blk["meta"].set_text(meta_txt)
                blk["meta"].show()
            else:
                blk["meta"].hide()

            self._sync_sub_rows(blk, subs, allow_motion)
            auto_reveal = (i == active_task_idx) and st != "done"
            want_reveal = bool(subs) and self.user_expanded.get(i, auto_reveal)
            if blk["revealer"].get_reveal_child() != want_reveal:
                blk["revealer"].set_reveal_child(want_reveal)
                any_reveal_changed = True
            if subs:
                blk["chevron"].show()
                chsc = blk["chevron"].get_style_context()
                chsc.add_class("ds-chevron-open") if want_reveal else chsc.remove_class("ds-chevron-open")
            else:
                blk["chevron"].hide()

            if i == eff_idx:
                eff_sub_cnt = len(subs)
                eff_reveal = want_reveal
                if want_reveal and subs:
                    active_sub_idx = next(
                        (j for j, s in enumerate(subs) if s.get("state") in (*EXPAND_STATES, "failed")),
                        len(subs) - 1,
                    )
                    target_widget = blk["sub_rows"][active_sub_idx][0]
                else:
                    target_widget = blk["row"]

        scroll_key = (eff_idx, active_sub_idx, len(tasks), eff_sub_cnt, int(eff_reveal))
        if target_widget is not None and scroll_key != self.last_scroll_key:
            self.last_scroll_key = scroll_key
            self._schedule_scroll(target_widget, settle=any_reveal_changed or eff_reveal)

    def _schedule_scroll(self, widget: Any, settle: bool = False) -> None:
        self._clear_source("_scroll_idle_id")
        self._clear_source("_scroll_retry_id")
        self._clear_source("_scroll_settle_id")
        self._scroll_target = widget

        def run_idle() -> bool:
            self._scroll_idle_id = 0
            if widget is not self._scroll_target:
                return False
            if not self._scroll_to(widget):
                self._queue_scroll_retry(widget, 0)
            return False

        self._scroll_idle_id = self.glib.idle_add(run_idle)
        if settle:
            def run_settle() -> bool:
                self._scroll_settle_id = 0
                if widget is self._scroll_target:
                    self._scroll_to(widget)
                return False

            self._scroll_settle_id = self.glib.timeout_add(ACCORDION_MS + 40, run_settle)

    def _queue_scroll_retry(self, widget: Any, attempt: int) -> None:
        if attempt >= 10 or widget is not self._scroll_target:
            return
        self._clear_source("_scroll_retry_id")

        def run_retry() -> bool:
            self._scroll_retry_id = 0
            if widget is not self._scroll_target:
                return False
            if not self._scroll_to(widget):
                self._queue_scroll_retry(widget, attempt + 1)
            return False

        self._scroll_retry_id = self.glib.timeout_add(40, run_retry)

    def _scroll_to(self, widget: Any) -> bool:
        if widget is None:
            return True
        if (time.monotonic() - self.last_user_scroll_ts) < USER_SCROLL_GRACE_SEC:
            return True
        alloc = widget.get_allocation()
        adj = self.scroll.get_vadjustment()
        view_h = adj.get_page_size()
        if view_h <= 0 or alloc.height <= 0:
            return False
        coords = widget.translate_coordinates(self.box, 0, 0) if hasattr(widget, "translate_coordinates") else None
        top = float(coords[1]) if coords is not None else float(alloc.y)
        cur, bot = adj.get_value(), top + float(alloc.height)
        if cur + 16 <= top and bot <= cur + view_h - 24:
            return True
        target = max(0.0, min(max(0.0, adj.get_upper() - view_h), top - max(24.0, (view_h - alloc.height) / 3.0)))
        self._clear_source("anim_id")
        start, t0 = cur, time.monotonic()

        def step_anim() -> bool:
            u = min(1.0, (time.monotonic() - t0) / 0.18)
            self._prog_scroll = True
            try:
                adj.set_value(start + (target - start) * (1.0 - (1.0 - u) ** 3))
            finally:
                self._prog_scroll = False
            if u >= 1.0:
                self.anim_id = 0
                return False
            return True

        self.anim_id = self.glib.timeout_add(16, step_anim)
        return True
