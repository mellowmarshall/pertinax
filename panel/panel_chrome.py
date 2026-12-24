"""GTK3 chrome builders for pertinax-panel header actions, edge pill, toggles, takeover, confirm, and done slots."""

from __future__ import annotations

from typing import Any

from panel_ctrl import bind_instant_button
from panel_glyphs import make_glyph


def _set_a11y_name(widget: Any, name: str) -> None:
    if hasattr(widget, "get_accessible"):
        acc = widget.get_accessible()
        if acc is not None and hasattr(acc, "set_name"):
            acc.set_name(name)


def build_collapsed_pill(gtk: Any, gdk: Any, on_expand: Any) -> dict[str, Any]:
    box = gtk.EventBox()
    box.set_visible_window(False)
    box.add_events(gdk.EventMask.BUTTON_PRESS_MASK)
    box.connect("button-press-event", lambda _w, ev: (on_expand(), True)[1] if ev.button == 1 else False)
    row = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=8)
    row.get_style_context().add_class("ds-collapsed-pill")
    glyph = make_glyph(gtk, "work", 18)
    lbl = gtk.Label(label="Working")
    lbl.get_style_context().add_class("ds-collapsed-status")
    prog = gtk.Label(label="")
    prog.get_style_context().add_class("ds-collapsed-prog")
    row.pack_start(glyph, False, False, 0)
    row.pack_start(lbl, True, True, 0)
    row.pack_end(prog, False, False, 0)
    box.add(row)
    return {"box": box, "row": row, "glyph": glyph, "lbl": lbl, "prog": prog}


def build_header_actions(
    gtk: Any,
    gdk: Any,
    on_flip: Any,
    on_collapse: Any,
    on_close: Any,
) -> dict[str, Any]:
    timer = gtk.Label(label="0:00")
    timer.get_style_context().add_class("ds-timer")

    flip_btn = gtk.Button()
    flip_btn.add(make_glyph(gtk, "flip", 16))
    flip_btn.set_tooltip_text("Dock left or right")
    flip_btn.get_style_context().add_class("ds-icon-btn")
    _set_a11y_name(flip_btn, "Dock left or right")
    bind_instant_button(flip_btn, gdk, lambda _t: on_flip())

    collapse_btn = gtk.Button()
    collapse_btn.add(make_glyph(gtk, "dock", 16, "ds-dock-icon"))
    collapse_btn.set_tooltip_text("Collapse to edge pill (expands on hover)")
    collapse_btn.get_style_context().add_class("ds-icon-btn")
    _set_a11y_name(collapse_btn, "Collapse panel")
    bind_instant_button(collapse_btn, gdk, lambda _t: on_collapse())

    close_btn = gtk.Button()
    close_btn.add(make_glyph(gtk, "fail", 16))
    close_btn.set_tooltip_text("Hide panel. Automation continues")
    close_btn.get_style_context().add_class("ds-close")
    _set_a11y_name(close_btn, "Close panel")
    bind_instant_button(close_btn, gdk, lambda _t: on_close())

    return {"timer": timer, "flip_btn": flip_btn, "collapse_btn": collapse_btn, "close_btn": close_btn}


def _build_switch_tile(gtk: Any, label_text: str, accent_cls: str) -> Any:
    btn = gtk.Button()
    if hasattr(btn, "set_relief"):
        btn.set_relief(gtk.ReliefStyle.NONE)
    if hasattr(btn, "set_can_focus"):
        btn.set_can_focus(False)
    bsc = btn.get_style_context()
    bsc.add_class("ds-toggle-btn")
    bsc.add_class(accent_cls)

    inner = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=8)
    lbl = gtk.Label(label=label_text)
    lbl.set_xalign(0.0)
    lbl.get_style_context().add_class("ds-toggle-lbl")

    track = gtk.Box(orientation=gtk.Orientation.HORIZONTAL)
    track.set_valign(gtk.Align.CENTER)
    track.get_style_context().add_class("ds-sw-track")
    thumb = gtk.Box()
    thumb.set_halign(gtk.Align.START)
    thumb.set_valign(gtk.Align.CENTER)
    thumb.get_style_context().add_class("ds-sw-thumb")
    track.pack_start(thumb, False, False, 0)

    inner.pack_start(lbl, True, True, 0)
    inner.pack_end(track, False, False, 0)
    btn.add(inner)
    return btn


def build_toggle_bar(
    gtk: Any,
    gdk: Any,
    on_toggle_auto: Any,
    on_toggle_focus: Any,
    on_set_input: Any = None,
) -> dict[str, Any]:
    box = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=4)
    box.get_style_context().add_class("ds-toggles")

    sw_row = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=8)
    sw_row.set_homogeneous(True)
    sw_row.get_style_context().add_class("ds-toggles-row")

    auto_btn = _build_switch_tile(gtk, "Full Auto", "ds-toggle-auto")
    bind_instant_button(auto_btn, gdk, lambda _t: on_toggle_auto())

    focus_btn = _build_switch_tile(gtk, "Keep Focus", "ds-toggle-focus")
    bind_instant_button(focus_btn, gdk, lambda _t: on_toggle_focus())

    sw_row.pack_start(auto_btn, True, True, 0)
    sw_row.pack_start(focus_btn, True, True, 0)
    box.pack_start(sw_row, False, False, 0)

    mode_row = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=8)
    mode_row.get_style_context().add_class("ds-mode-row")
    mode_lbl = gtk.Label(label="Motion")
    mode_lbl.set_xalign(0.0)
    mode_lbl.get_style_context().add_class("ds-toggle-lbl")
    seg_group = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=2)
    seg_group.get_style_context().add_class("ds-seg-group")

    natural_btn = gtk.Button(label="Natural")
    dom_btn = gtk.Button(label="DOM")
    for btn, cls in ((natural_btn, "ds-seg-natural"), (dom_btn, "ds-seg-dom")):
        if hasattr(btn, "set_relief"):
            btn.set_relief(gtk.ReliefStyle.NONE)
        if hasattr(btn, "set_can_focus"):
            btn.set_can_focus(False)
        bsc = btn.get_style_context()
        bsc.add_class("ds-seg-btn")
        bsc.add_class(cls)
    if callable(on_set_input):
        bind_instant_button(natural_btn, gdk, lambda _t: on_set_input("natural"))
        bind_instant_button(dom_btn, gdk, lambda _t: on_set_input("dom"))
    seg_group.pack_start(natural_btn, True, True, 0)
    seg_group.pack_start(dom_btn, True, True, 0)
    mode_row.pack_start(mode_lbl, True, True, 0)
    mode_row.pack_end(seg_group, False, False, 0)
    box.pack_start(mode_row, False, False, 0)

    return {
        "box": box,
        "auto_btn": auto_btn,
        "focus_btn": focus_btn,
        "natural_btn": natural_btn,
        "dom_btn": dom_btn,
    }


def apply_toggle_styles(
    auto_btn: Any,
    focus_btn: Any,
    full_auto: bool,
    focus_mode: str,
    confirm_pending: bool = False,
    input_mode: str = "natural",
    natural_btn: Any = None,
    dom_btn: Any = None,
) -> None:
    asc = auto_btn.get_style_context()
    if full_auto:
        asc.add_class("ds-toggle-on")
        auto_btn.set_tooltip_text("Full Auto ON — skip confirmations (CAPTCHA still pauses)")
        _set_a11y_name(auto_btn, "Full Auto: On")
    else:
        asc.remove_class("ds-toggle-on")
        tip = "Full Auto OFF — ask before sensitive actions. Also approves this step" if confirm_pending else "Full Auto OFF — ask before sensitive actions"
        auto_btn.set_tooltip_text(tip)
        _set_a11y_name(auto_btn, "Full Auto: Off")

    fsc = focus_btn.get_style_context()
    if focus_mode != "background":
        fsc.add_class("ds-toggle-on")
        focus_btn.set_tooltip_text("Keep Focus ON — keep browser in foreground")
        _set_a11y_name(focus_btn, "Keep Focus: On")
    else:
        fsc.remove_class("ds-toggle-on")
        focus_btn.set_tooltip_text("Keep Focus OFF — run browser in background")
        _set_a11y_name(focus_btn, "Keep Focus: Off")

    if natural_btn is not None and dom_btn is not None:
        nsc = natural_btn.get_style_context()
        dsc = dom_btn.get_style_context()
        if input_mode == "dom":
            nsc.remove_class("ds-seg-active")
            dsc.add_class("ds-seg-active")
            _set_a11y_name(natural_btn, "Natural motion: Off")
            _set_a11y_name(dom_btn, "DOM direct: On")
        else:
            nsc.add_class("ds-seg-active")
            dsc.remove_class("ds-seg-active")
            _set_a11y_name(natural_btn, "Natural motion: On")
            _set_a11y_name(dom_btn, "DOM direct: Off")
        natural_btn.set_tooltip_text("Natural motion — smooth cursor glide, key-by-key typing, green pings")
        dom_btn.set_tooltip_text("DOM direct — instant DOM clicks and fills")


def build_brand_bar(gtk: Any) -> Any:
    from panel_glyphs import make_brand_logo

    bar = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=8)
    bar.get_style_context().add_class("ds-brand-bar")
    left = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=8)
    left.set_valign(gtk.Align.CENTER)
    dot = gtk.Box()
    dot.set_valign(gtk.Align.CENTER)
    dot.get_style_context().add_class("ds-brand-dot")
    app = gtk.Label(label="Pertinax")
    app.set_xalign(0.0)
    app.get_style_context().add_class("ds-brand-app")
    left.pack_start(dot, False, False, 0)
    left.pack_start(app, False, False, 0)
    logo = make_brand_logo(gtk, height=34)
    bar.pack_start(left, False, False, 0)
    bar.pack_end(logo, False, False, 0)
    return bar


def build_confirm_bar(gtk: Any, gdk: Any, pango: Any, on_approve: Any, on_deny: Any) -> dict[str, Any]:
    box = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=4)
    box.set_valign(gtk.Align.CENTER)
    box.get_style_context().add_class("ds-confirm-bar")
    lbl = gtk.Label(label="")
    lbl.set_xalign(0.0)
    lbl.set_ellipsize(pango.EllipsizeMode.END)
    lbl.get_style_context().add_class("ds-confirm-lbl")
    detail_lbl = gtk.Label(label="")
    detail_lbl.set_xalign(0.0)
    detail_lbl.set_ellipsize(pango.EllipsizeMode.END)
    detail_lbl.get_style_context().add_class("ds-confirm-detail")
    row = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=8)
    approve_btn = gtk.Button(label="Approve once")
    approve_btn.get_style_context().add_class("ds-btn-approve")
    bind_instant_button(approve_btn, gdk, lambda _t: on_approve())
    deny_btn = gtk.Button(label="Decline")
    deny_btn.get_style_context().add_class("ds-btn-deny")
    bind_instant_button(deny_btn, gdk, lambda _t: on_deny())
    row.pack_start(approve_btn, True, True, 0)
    row.pack_start(deny_btn, True, True, 0)
    box.pack_start(lbl, False, False, 0)
    box.pack_start(detail_lbl, False, False, 0)
    box.pack_start(row, False, False, 0)
    return {"box": box, "lbl": lbl, "detail_lbl": detail_lbl, "approve_btn": approve_btn, "deny_btn": deny_btn}


def build_takeover_bar(gtk: Any, gdk: Any, pango: Any, on_keep_control: Any) -> dict[str, Any]:
    box = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=4)
    box.set_valign(gtk.Align.CENTER)
    box.get_style_context().add_class("ds-takeover-bar")
    lbl = gtk.Label(label="")
    lbl.set_xalign(0.0)
    lbl.set_ellipsize(pango.EllipsizeMode.END)
    lbl.get_style_context().add_class("ds-detail")
    row = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=8)
    cap_lbl = gtk.Label(label="Resumes 2.5 s after edit")
    cap_lbl.set_xalign(0.0)
    cap_lbl.set_ellipsize(pango.EllipsizeMode.END)
    cap_lbl.get_style_context().add_class("ds-slot-caption")
    keep_btn = gtk.Button(label="Keep control")
    keep_btn.get_style_context().add_class("ds-slot-link-btn")
    bind_instant_button(keep_btn, gdk, lambda _t: on_keep_control())
    row.pack_start(cap_lbl, True, True, 0)
    row.pack_end(keep_btn, False, False, 0)
    box.pack_start(lbl, False, False, 0)
    box.pack_start(row, False, False, 0)
    return {"box": box, "lbl": lbl, "cap_lbl": cap_lbl, "keep_btn": keep_btn}


def build_done_bar(gtk: Any) -> dict[str, Any]:
    box = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=8)
    box.set_valign(gtk.Align.CENTER)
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


def set_label_if_changed(widget: Any, text: str) -> None:
    if widget.get_text() != text:
        widget.set_text(text)


def set_btn_label_if_changed(btn: Any, text: str) -> None:
    if btn.get_label() != text:
        btn.set_label(text)


def sync_footer_buttons(panel: Any, eff: str, primary: str | None) -> None:
    from panel_state import PAUSE_HIDDEN_STATES, STOP_ALLOWED_STATES

    for cls in ("ds-btn-primary-violet", "ds-btn-primary-green", "ds-btn-primary-coral", "ds-btn-primary-grey"):
        panel.pause_btn.get_style_context().remove_class(cls)
        panel.close_footer_btn.get_style_context().remove_class(cls)

    show_pause = eff not in PAUSE_HIDDEN_STATES
    show_stop = eff in STOP_ALLOWED_STATES
    show_close_footer = primary == "close"
    show_steer = eff in STOP_ALLOWED_STATES

    panel.steer_btn.show() if show_steer else panel.steer_btn.hide()
    panel.pause_btn.show() if show_pause else panel.pause_btn.hide()
    panel.stop_btn.show() if show_stop else panel.stop_btn.hide()
    panel.close_footer_btn.show() if show_close_footer else panel.close_footer_btn.hide()

    if eff == "takeover":
        set_btn_label_if_changed(panel.pause_btn, "Resume now")
        panel.pause_btn.get_style_context().add_class("ds-btn-primary-violet")
    elif eff == "paused":
        set_btn_label_if_changed(panel.pause_btn, "Resume")
        panel.pause_btn.get_style_context().add_class("ds-btn-primary-violet")
    else:
        set_btn_label_if_changed(panel.pause_btn, "Pause")

    if show_close_footer:
        cls_map = {"done": "ds-btn-primary-green", "failed": "ds-btn-primary-coral", "offline": "ds-btn-primary-grey"}
        panel.close_footer_btn.get_style_context().add_class(cls_map.get(eff, "ds-btn-primary-grey"))


def apply_panel_header(panel: Any, glib: Any, pm: Any) -> None:
    import time
    from panel_ctrl import clear_glib_source
    from panel_glyphs import set_glyph
    from panel_state import (
        INK_CLASSES, PROG_CLASSES, close_tooltip_for,
        effective_state, slot_page_and_text, state_spec,
    )

    eff = effective_state(panel)
    spec = state_spec(eff)
    ink_cls = f"ds-ink-{spec['ink']}"
    for container in (panel.pill_box, panel.pill["row"]):
        sc = container.get_style_context()
        for c in INK_CLASSES:
            sc.remove_class(c)
        sc.add_class(ink_cls)

    set_glyph(panel.status_glyph, spec["glyph"], 18, spec["motion"])
    set_label_if_changed(panel.status_lbl, spec["header"])
    panel.ell_box.show_all() if spec["ell"] else panel.ell_box.hide()

    done_u, total_u = panel.tree.unique_counts()
    prog_frac = (done_u / total_u) if total_u > 0 else (1.0 if eff == "done" else 0.0)
    panel.top_prog.set_fraction(prog_frac)
    tpsc = panel.top_prog.get_style_context()
    for c in PROG_CLASSES:
        tpsc.remove_class(c)
    prog_tone = {"green": "ds-prog-done", "coral": "ds-prog-failed", "violet": "ds-prog-violet", "yellow": "ds-prog-yellow", "grey": "ds-prog-grey"}.get(spec["ink"])
    if prog_tone:
        tpsc.add_class(prog_tone)

    set_label_if_changed(panel.prog_lbl, panel.tree.summary())
    panel.update_timer_labels()

    set_glyph(panel.pill["glyph"], spec["glyph"], 18, spec["motion"])
    set_label_if_changed(panel.pill["lbl"], spec["pill"])
    set_label_if_changed(panel.pill["prog"], f"{done_u}/{total_u}" if total_u > 0 else "")

    page, line1, cap = slot_page_and_text(panel, eff)
    if panel.slot_stack.get_visible_child_name() != page:
        panel.slot_stack.set_visible_child_name(page)
    if page == "text":
        set_label_if_changed(panel.detail_lbl, line1)
        dsc = panel.detail_lbl.get_style_context()
        for c in ("ds-slot-reason", "ds-detail-muted"):
            dsc.remove_class(c)
        if eff in ("failed", "step_failed", "retrying"):
            dsc.add_class("ds-slot-reason")
        if cap:
            set_label_if_changed(panel.slot_cap_lbl, cap)
            panel.slot_cap_lbl.show()
        else:
            panel.slot_cap_lbl.hide()
    elif page == "takeover":
        set_label_if_changed(panel.takeover_bar["lbl"], line1)
        set_label_if_changed(panel.takeover_bar["cap_lbl"], cap)
    elif page == "done":
        set_label_if_changed(panel.done_bar["lbl"], line1)

    panel.hdr_acts["close_btn"].set_tooltip_text(close_tooltip_for(eff))
    apply_toggle_styles(
        panel.toggles["auto_btn"], panel.toggles["focus_btn"],
        panel.prefs["full_auto"], panel.prefs["focus_mode"],
        confirm_pending=panel.confirm_pending,
        input_mode=panel.prefs.get("input_mode", "natural"),
        natural_btn=panel.toggles.get("natural_btn"),
        dom_btn=panel.toggles.get("dom_btn"),
    )
    sync_footer_buttons(panel, eff, spec["primary"])

    if eff == "done" and not panel.stopped:
        if not panel._done_timer_id:
            panel.done_active_elapsed, panel.done_last_tick_ts = 0.0, time.monotonic()
            panel._done_timer_id = glib.timeout_add(100, lambda: pm.tick_done_countdown(panel))
    else:
        panel._done_timer_id = clear_glib_source(glib, panel._done_timer_id)
    panel.sync_goal_ui()
    panel.schedule_height_refresh()
