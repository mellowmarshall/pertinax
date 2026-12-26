"""Row widgets, state styling, and caption formatting for pertinax-panel step lists."""

from __future__ import annotations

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


def set_state_classes(widget: Any, prefix: str, state: str) -> str:
    st = state if state in ROW_STATES else "pending"
    sc = widget.get_style_context()
    for c in ROW_STATES:
        if c != st:
            sc.remove_class(f"{prefix}{c}")
    sc.add_class(f"{prefix}{st}")
    return st


def format_task_meta(elapsed_s: float | None = None) -> str:
    return format_short_dur(elapsed_s) if elapsed_s is not None and elapsed_s >= 0.5 else ""


def format_task_caption(item: dict[str, Any], st: str, subs: list[dict[str, Any]], attempt: int) -> tuple[str, bool]:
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


def create_task_block(gtk: Any, pango: Any, gdk: Any, on_toggle: Any) -> dict[str, Any]:
    container = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=0)
    row_ev = gtk.EventBox()
    row_ev.set_visible_window(False)
    row_ev.set_above_child(True)
    if gdk is not None:
        row_ev.add_events(
            gdk.EventMask.BUTTON_PRESS_MASK
            | gdk.EventMask.ENTER_NOTIFY_MASK
            | gdk.EventMask.LEAVE_NOTIFY_MASK
        )
    row = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=8)
    row.get_style_context().add_class("ds-row")
    row_ev.add(row)

    ic = make_glyph(gtk, "pending", 18, "ds-badge")
    ic.set_valign(gtk.Align.START)
    ic.set_margin_top(2)

    text_col = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=2)
    lbl = gtk.Label()
    lbl.set_xalign(0.0)
    lbl.set_line_wrap(True)
    lbl.set_line_wrap_mode(pango.WrapMode.WORD_CHAR)
    lbl.set_width_chars(8)
    lbl.set_max_width_chars(24)
    lbl.get_style_context().add_class("ds-row-text")

    caption = gtk.Label()
    caption.set_xalign(0.0)
    caption.set_line_wrap(True)
    caption.set_line_wrap_mode(pango.WrapMode.WORD_CHAR)
    caption.set_width_chars(8)
    caption.set_max_width_chars(28)
    caption.get_style_context().add_class("ds-task-caption")

    text_col.pack_start(lbl, False, False, 0)
    text_col.pack_start(caption, False, False, 0)

    right_col = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=4)
    right_col.set_valign(gtk.Align.START)
    right_col.set_margin_top(2)

    meta = gtk.Label()
    meta.set_valign(gtk.Align.CENTER)
    meta.get_style_context().add_class("ds-task-meta")

    chevron = make_glyph(gtk, "chevron", 16, "ds-chevron")

    right_col.pack_start(meta, False, False, 0)
    right_col.pack_start(chevron, False, False, 0)

    row.pack_start(ic, False, False, 0)
    row.pack_start(text_col, True, True, 0)
    row.pack_end(right_col, False, False, 0)

    revealer = gtk.Revealer()
    revealer.set_transition_type(gtk.RevealerTransitionType.SLIDE_DOWN)
    revealer.set_transition_duration(ACCORDION_MS)
    revealer.set_reveal_child(False)

    sub_box = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=0)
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
        lambda _w, ev, b=blk: (on_toggle(int(b["idx"])), True)[1] if ev.button == 1 else False,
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


def create_sub_row(gtk: Any, pango: Any) -> tuple[Any, Any, Any]:
    srow = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=8)
    srow.get_style_context().add_class("ds-sub-row")

    glyph = make_glyph(gtk, "pending", 14, "ds-sub-glyph")
    glyph.set_valign(gtk.Align.START)
    glyph.set_margin_top(2)

    slbl = gtk.Label()
    slbl.set_xalign(0.0)
    slbl.set_line_wrap(True)
    slbl.set_line_wrap_mode(pango.WrapMode.WORD_CHAR)
    slbl.set_width_chars(10)
    slbl.set_max_width_chars(28)
    slbl.get_style_context().add_class("ds-sub-text")

    srow.pack_start(glyph, False, False, 0)
    srow.pack_start(slbl, True, True, 0)
    srow.show_all()
    return (srow, glyph, slbl)


def sync_sub_rows(block: dict[str, Any], subs: list[dict[str, Any]], gtk: Any, pango: Any) -> None:
    sub_box = block["sub_box"]
    sub_rows = block["sub_rows"]
    if len(subs) < len(sub_rows):
        for child in sub_box.get_children():
            sub_box.remove(child)
        sub_rows.clear()
    while len(sub_rows) < len(subs):
        sr = create_sub_row(gtk, pango)
        sub_box.pack_start(sr[0], False, False, 0)
        sub_rows.append(sr)
    for sub, (srow, glyph, slbl) in zip(subs, sub_rows):
        raw_label = str(sub.get("label") or "")
        is_you = raw_label.startswith("You: ")
        disp_label = raw_label[5:] if is_you else raw_label
        sst = set_state_classes(srow, "ds-sub-", str(sub.get("state") or "pending"))
        ssc = srow.get_style_context()
        gsc = glyph.get_style_context()
        if is_you:
            ssc.add_class("ds-sub-you")
            gsc.add_class("ds-sub-glyph-you")
            set_glyph(glyph, "you", 14, "")
        else:
            ssc.remove_class("ds-sub-you")
            gsc.remove_class("ds-sub-glyph-you")
            set_glyph(glyph, STATE_GLYPHS.get(sst, "pending"), 14, "")
            set_state_classes(glyph, "ds-sub-glyph-", sst)
        if slbl.get_text() != disp_label:
            slbl.set_text(disp_label)
