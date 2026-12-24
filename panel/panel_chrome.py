"""GTK3 chrome builders for domstep-panel header actions, edge pill, toggles, confirm bar, and done bar."""

from __future__ import annotations

from typing import Any

from panel_ctrl import bind_instant_button


def build_collapsed_pill(gtk: Any, gdk: Any, on_expand: Any) -> dict[str, Any]:
    box = gtk.EventBox()
    box.set_visible_window(False)
    box.add_events(gdk.EventMask.BUTTON_PRESS_MASK)
    box.connect("button-press-event", lambda _w, ev: (on_expand(), True)[1] if ev.button == 1 else False)
    row = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=6)
    row.get_style_context().add_class("ds-collapsed-pill")
    dot = gtk.Label(label="●")
    dot.get_style_context().add_class("ds-dot")
    lbl = gtk.Label(label="RUNNING")
    lbl.get_style_context().add_class("ds-collapsed-status")
    prog = gtk.Label(label="")
    prog.get_style_context().add_class("ds-collapsed-prog")
    timer = gtk.Label(label="0:00")
    timer.get_style_context().add_class("ds-timer")
    row.pack_start(dot, False, False, 0)
    row.pack_start(lbl, True, True, 0)
    row.pack_end(timer, False, False, 0)
    row.pack_end(prog, False, False, 0)
    box.add(row)
    return {"box": box, "row": row, "dot": dot, "lbl": lbl, "prog": prog, "timer": timer}


def build_header_actions(
    gtk: Any,
    gdk: Any,
    on_flip: Any,
    on_collapse: Any,
    on_close: Any,
) -> dict[str, Any]:
    timer = gtk.Label(label="0:00")
    timer.get_style_context().add_class("ds-timer")

    flip_btn = gtk.Button(label="⇄")
    flip_btn.set_tooltip_text("Dock left or right")
    flip_btn.get_style_context().add_class("ds-icon-btn")
    bind_instant_button(flip_btn, gdk, lambda _t: on_flip())

    collapse_btn = gtk.Button(label="—")
    collapse_btn.set_tooltip_text("Collapse to edge pill (expands on hover)")
    collapse_btn.get_style_context().add_class("ds-icon-btn")
    bind_instant_button(collapse_btn, gdk, lambda _t: on_collapse())

    close_btn = gtk.Button(label="×")
    close_btn.set_tooltip_text("Close overlay")
    close_btn.get_style_context().add_class("ds-close")
    bind_instant_button(close_btn, gdk, lambda _t: on_close())

    return {"timer": timer, "flip_btn": flip_btn, "collapse_btn": collapse_btn, "close_btn": close_btn}


def build_toggle_bar(
    gtk: Any,
    gdk: Any,
    on_toggle_auto: Any,
    on_toggle_focus: Any,
) -> dict[str, Any]:
    box = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=6)
    box.get_style_context().add_class("ds-toggles")
    auto_btn = gtk.Button(label="Full Auto")
    auto_btn.set_tooltip_text("Toggle Full Auto vs Ask Confirm (CAPTCHA always pauses)")
    auto_btn.get_style_context().add_class("ds-chip")
    bind_instant_button(auto_btn, gdk, lambda _t: on_toggle_auto())

    focus_btn = gtk.Button(label="Focus")
    focus_btn.set_tooltip_text("Toggle Focus window vs run in Background")
    focus_btn.get_style_context().add_class("ds-chip")
    bind_instant_button(focus_btn, gdk, lambda _t: on_toggle_focus())

    box.pack_start(auto_btn, True, True, 0)
    box.pack_start(focus_btn, True, True, 0)
    return {"box": box, "auto_btn": auto_btn, "focus_btn": focus_btn}


def apply_toggle_styles(auto_btn: Any, focus_btn: Any, full_auto: bool, focus_mode: str) -> None:
    asc = auto_btn.get_style_context()
    for c in ("ds-chip-auto", "ds-chip-ask"):
        asc.remove_class(c)
    if full_auto:
        auto_btn.set_label("Full Auto")
        asc.add_class("ds-chip-auto")
    else:
        auto_btn.set_label("Ask Confirm")
        asc.add_class("ds-chip-ask")

    fsc = focus_btn.get_style_context()
    for c in ("ds-chip-focus", "ds-chip-bg"):
        fsc.remove_class(c)
    if focus_mode == "background":
        focus_btn.set_label("Background")
        fsc.add_class("ds-chip-bg")
    else:
        focus_btn.set_label("Focus")
        fsc.add_class("ds-chip-focus")


def build_confirm_bar(gtk: Any, gdk: Any, pango: Any, on_approve: Any, on_deny: Any) -> dict[str, Any]:
    box = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=6)
    box.get_style_context().add_class("ds-confirm-bar")
    lbl = gtk.Label(label="")
    lbl.set_xalign(0.0)
    lbl.set_line_wrap(True)
    lbl.set_line_wrap_mode(pango.WrapMode.WORD_CHAR)
    lbl.set_max_width_chars(34)
    lbl.get_style_context().add_class("ds-confirm-lbl")
    row = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=6)
    approve_btn = gtk.Button(label="Approve once")
    approve_btn.get_style_context().add_class("ds-btn-approve")
    bind_instant_button(approve_btn, gdk, lambda _t: on_approve())
    deny_btn = gtk.Button(label="Cancel")
    deny_btn.get_style_context().add_class("ds-btn-deny")
    bind_instant_button(deny_btn, gdk, lambda _t: on_deny())
    row.pack_start(approve_btn, True, True, 0)
    row.pack_start(deny_btn, True, True, 0)
    box.pack_start(lbl, False, False, 0)
    box.pack_start(row, False, False, 0)
    return {"box": box, "lbl": lbl, "approve_btn": approve_btn, "deny_btn": deny_btn}


def build_done_bar(gtk: Any) -> dict[str, Any]:
    box = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=4)
    box.get_style_context().add_class("ds-done-bar")
    lbl = gtk.Label(label="")
    lbl.set_xalign(0.0)
    lbl.get_style_context().add_class("ds-done-lbl")
    prog = gtk.ProgressBar()
    prog.set_fraction(1.0)
    prog.get_style_context().add_class("ds-done-prog")
    box.pack_start(lbl, False, False, 0)
    box.pack_start(prog, False, False, 0)
    return {"box": box, "lbl": lbl, "prog": prog}
