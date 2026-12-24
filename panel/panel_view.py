"""Widget tree assembly for the pertinax-panel GTK3 window (372px layout, reserved 76px slot)."""

from __future__ import annotations

from typing import Any

from panel_chrome import (
    apply_toggle_styles, build_brand_bar, build_collapsed_pill, build_confirm_bar,
    build_done_bar, build_header_actions, build_takeover_bar, build_toggle_bar,
)
from panel_ctrl import bind_instant_button
from panel_glyphs import make_glyph
from panel_steps import StepListView


def build_panel_ui(panel: Any, gtk: Any, gdk: Any, pango: Any, glib: Any) -> None:
    panel.win.get_style_context().add_class("ds-root")
    outer = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=0)
    outer.get_style_context().add_class("ds-root")
    panel.outer = outer
    panel.win.add(outer)

    panel.root_stack = gtk.Stack()
    panel.root_stack.set_vhomogeneous(False)
    panel.root_stack.set_hhomogeneous(False)
    panel.root_stack.set_transition_type(gtk.StackTransitionType.CROSSFADE)
    panel.root_stack.set_transition_duration(160)
    outer.pack_start(panel.root_stack, True, True, 0)

    panel.pill = build_collapsed_pill(gtk, gdk, panel.force_expand)
    panel.root_stack.add_named(panel.pill["box"], "pill")

    panel.card = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=0)
    panel.card.get_style_context().add_class("ds-card")
    panel.root_stack.add_named(panel.card, "card")
    root = panel.card

    # Header (46px): glyph 18 + status + blinking dots + flip/dock/close
    header = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=8)
    panel.header_box = header
    header.get_style_context().add_class("ds-header")
    panel.pill_box = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=8)
    panel.pill_box.get_style_context().add_class("ds-pill")
    panel.status_glyph = make_glyph(gtk, "work", 18)
    panel.status_lbl = gtk.Label(label="Planning")
    panel.status_lbl.set_xalign(0.0)
    panel.status_lbl.set_ellipsize(pango.EllipsizeMode.END)
    panel.status_lbl.get_style_context().add_class("ds-status")
    panel.ell_box = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=0)
    for cls in ("ds-ell-1", "ds-ell-2", "ds-ell-3"):
        dot = gtk.Label(label=".")
        dot.get_style_context().add_class("ds-ell-dot")
        dot.get_style_context().add_class(cls)
        panel.ell_box.pack_start(dot, False, False, 0)
    panel.pill_box.pack_start(panel.status_glyph, False, False, 0)
    panel.pill_box.pack_start(panel.status_lbl, False, False, 0)
    panel.pill_box.pack_start(panel.ell_box, False, False, 0)
    panel.hdr_acts = build_header_actions(gtk, gdk, panel.flip_side, panel.toggle_collapse, panel.close_now)
    header.pack_start(panel.pill_box, True, True, 0)
    header.pack_end(panel.hdr_acts["close_btn"], False, False, 0)
    header.pack_end(panel.hdr_acts["collapse_btn"], False, False, 0)
    header.pack_end(panel.hdr_acts["flip_btn"], False, False, 0)
    root.pack_start(header, False, False, 0)

    # 2px progress line
    panel.top_prog = gtk.ProgressBar()
    panel.top_prog.set_fraction(0.0)
    panel.top_prog.get_style_context().add_class("ds-top-prog")
    root.pack_start(panel.top_prog, False, False, 0)

    # Objective (always reserved, 1-3 lines, 20/700)
    panel.goal_box = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=0)
    panel.goal_box.get_style_context().add_class("ds-goal-box")
    panel.goal_lbl = gtk.Label(label="Waiting for task")
    panel.goal_lbl.set_xalign(0.0)
    panel.goal_lbl.set_line_wrap(True)
    panel.goal_lbl.set_line_wrap_mode(pango.WrapMode.WORD_CHAR)
    panel.goal_lbl.set_width_chars(12)
    panel.goal_lbl.set_max_width_chars(24)
    panel.goal_lbl.set_lines(3)
    panel.goal_lbl.set_ellipsize(pango.EllipsizeMode.END)
    panel.goal_lbl.get_style_context().add_class("ds-goal-text")
    panel.goal_lbl.get_style_context().add_class("ds-goal-placeholder")
    panel.goal_box.pack_start(panel.goal_lbl, False, False, 0)
    root.pack_start(panel.goal_box, False, False, 0)

    # Task X of Y + elapsed timer
    panel.meta_row = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=8)
    panel.meta_row.get_style_context().add_class("ds-meta-row")
    panel.prog_lbl = gtk.Label(label="")
    panel.prog_lbl.set_xalign(0.0)
    panel.prog_lbl.get_style_context().add_class("ds-prog")
    panel.meta_row.pack_start(panel.prog_lbl, True, True, 0)
    panel.meta_row.pack_end(panel.hdr_acts["timer"], False, False, 0)
    root.pack_start(panel.meta_row, False, False, 0)

    # Fixed 76px Message Slot (Gtk.Stack, crossfade 140ms)
    panel.slot_wrap = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=0)
    panel.slot_wrap.get_style_context().add_class("ds-slot-wrap")
    panel.slot_stack = gtk.Stack()
    panel.slot_stack.set_vhomogeneous(True)
    panel.slot_stack.set_transition_type(gtk.StackTransitionType.CROSSFADE)
    panel.slot_stack.set_transition_duration(140)
    panel.slot_stack.get_style_context().add_class("ds-slot-stack")

    text_page = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=4)
    text_page.set_valign(gtk.Align.CENTER)
    detail_scroll = gtk.ScrolledWindow()
    detail_scroll.set_policy(gtk.PolicyType.NEVER, gtk.PolicyType.AUTOMATIC)
    detail_scroll.set_min_content_height(44)
    detail_scroll.set_max_content_height(60)
    detail_scroll.set_propagate_natural_height(False)
    detail_scroll.get_style_context().add_class("ds-detail-scroll")
    panel.detail_lbl = gtk.Label(label=panel.tree.llm_text)
    panel.detail_lbl.set_xalign(0.0)
    panel.detail_lbl.set_yalign(0.5)
    panel.detail_lbl.set_line_wrap(True)
    panel.detail_lbl.set_line_wrap_mode(pango.WrapMode.WORD_CHAR)
    panel.detail_lbl.set_width_chars(14)
    panel.detail_lbl.set_max_width_chars(32)
    panel.detail_lbl.get_style_context().add_class("ds-detail")
    detail_scroll.add(panel.detail_lbl)
    panel.slot_cap_lbl = gtk.Label(label="")
    panel.slot_cap_lbl.set_xalign(0.0)
    panel.slot_cap_lbl.set_ellipsize(pango.EllipsizeMode.END)
    panel.slot_cap_lbl.get_style_context().add_class("ds-slot-caption")
    text_page.pack_start(detail_scroll, True, True, 0)
    text_page.pack_start(panel.slot_cap_lbl, False, False, 0)
    panel.slot_stack.add_named(text_page, "text")

    panel.takeover_bar = build_takeover_bar(gtk, gdk, pango, panel.keep_control)
    panel.slot_stack.add_named(panel.takeover_bar["box"], "takeover")

    panel.confirm_bar = build_confirm_bar(
        gtk, gdk, pango,
        lambda: panel.decide_confirm(True),
        lambda: panel.decide_confirm(False),
    )
    panel.slot_stack.add_named(panel.confirm_bar["box"], "approve")

    panel.done_bar = build_done_bar(gtk)
    panel.slot_stack.add_named(panel.done_bar["box"], "done")

    panel.slot_wrap.pack_start(panel.slot_stack, True, True, 0)
    root.pack_start(panel.slot_wrap, False, False, 0)

    # Task accordion list
    panel.step_view = StepListView(gtk, pango, glib, on_toggle=panel.schedule_height_refresh, gdk=gdk)
    root.pack_start(panel.step_view.scroll, True, True, 0)

    # Footer: switches + collapsible steer drawer + action buttons
    panel.footer_box = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=0)
    panel.footer_box.get_style_context().add_class("ds-footer")

    panel.toggles = build_toggle_bar(gtk, gdk, panel.toggle_auto, panel.toggle_focus, panel.set_input_mode)
    apply_toggle_styles(
        panel.toggles["auto_btn"], panel.toggles["focus_btn"],
        panel.prefs["full_auto"], panel.prefs["focus_mode"],
        input_mode=panel.prefs.get("input_mode", "natural"),
        natural_btn=panel.toggles.get("natural_btn"),
        dom_btn=panel.toggles.get("dom_btn"),
    )
    panel.footer_box.pack_start(panel.toggles["box"], False, False, 0)

    panel.drawer = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=4)
    panel.drawer.get_style_context().add_class("ds-drawer")
    erow = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=8)
    panel.steer_entry = gtk.Entry()
    panel.steer_entry.set_placeholder_text("Tell the assistant what to do")
    panel.steer_entry.get_style_context().add_class("ds-entry")
    panel.steer_entry.connect("activate", lambda *_: panel.submit_steer())
    panel.steer_entry.connect(
        "key-press-event",
        lambda _w, ev: (panel.close_drawer(True), True)[1] if ev.keyval == gdk.KEY_Escape else False,
    )
    send_btn = gtk.Button()
    send_btn.add(make_glyph(gtk, "send", 16))
    send_btn.set_tooltip_text("Send steering instruction")
    send_btn.get_style_context().add_class("ds-btn-send")
    if hasattr(send_btn, "get_accessible"):
        send_btn.get_accessible().set_name("Send instruction")
    bind_instant_button(send_btn, gdk, lambda _t: panel.submit_steer())
    cancel_btn = gtk.Button(label="Cancel")
    cancel_btn.get_style_context().add_class("ds-btn")
    bind_instant_button(cancel_btn, gdk, lambda _t: panel.close_drawer(True))
    erow.pack_start(panel.steer_entry, True, True, 0)
    erow.pack_start(send_btn, False, False, 0)
    erow.pack_start(cancel_btn, False, False, 0)
    panel.drawer.pack_start(erow, False, False, 0)
    panel.footer_box.pack_start(panel.drawer, False, False, 0)

    ctrls = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=8)
    panel.ctrls_box = ctrls
    ctrls.get_style_context().add_class("ds-controls")
    panel.steer_btn = gtk.Button(label="Steer")
    panel.steer_btn.get_style_context().add_class("ds-btn")
    bind_instant_button(panel.steer_btn, gdk, panel.toggle_steer)
    panel.pause_btn = gtk.Button(label="Pause")
    panel.pause_btn.get_style_context().add_class("ds-btn")
    bind_instant_button(panel.pause_btn, gdk, lambda _t: panel.toggle_pause())
    panel.stop_btn = gtk.Button(label="Stop")
    panel.stop_btn.get_style_context().add_class("ds-btn")
    panel.stop_btn.get_style_context().add_class("ds-btn-stop")
    bind_instant_button(panel.stop_btn, gdk, lambda _t: panel.do_stop())
    panel.close_footer_btn = gtk.Button(label="Close")
    panel.close_footer_btn.get_style_context().add_class("ds-btn")
    bind_instant_button(panel.close_footer_btn, gdk, lambda _t: panel.close_now())
    ctrls.pack_start(panel.steer_btn, True, True, 0)
    ctrls.pack_start(panel.pause_btn, True, True, 0)
    ctrls.pack_start(panel.stop_btn, True, True, 0)
    ctrls.pack_start(panel.close_footer_btn, True, True, 0)
    panel.footer_box.pack_start(ctrls, False, False, 0)
    panel.brand_bar = build_brand_bar(gtk)
    panel.footer_box.pack_start(panel.brand_bar, False, False, 0)
    root.pack_start(panel.footer_box, False, False, 0)
