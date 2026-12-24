"""Widget tree assembly for the domstep-panel GTK3 window."""

from __future__ import annotations

from typing import Any

from panel_chrome import (
    apply_toggle_styles, build_collapsed_pill, build_confirm_bar,
    build_done_bar, build_header_actions, build_toggle_bar,
)
from panel_ctrl import bind_instant_button
from panel_layout import PANEL_INSET
from panel_steps import StepListView


def build_panel_ui(panel: Any, gtk: Any, gdk: Any, pango: Any, glib: Any) -> None:
    outer = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=0)
    outer.set_margin_top(PANEL_INSET[0])
    outer.set_margin_start(PANEL_INSET[1])
    outer.set_margin_end(PANEL_INSET[2])
    outer.set_margin_bottom(PANEL_INSET[3])
    panel.win.add(outer)

    panel.pill = build_collapsed_pill(gtk, gdk, panel.force_expand)
    outer.pack_start(panel.pill["box"], False, False, 0)

    panel.card = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=0)
    panel.card.get_style_context().add_class("ds-card")
    outer.pack_start(panel.card, True, True, 0)
    root = panel.card

    header = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=4)
    panel.header_box = header
    header.get_style_context().add_class("ds-header")
    panel.pill_box = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=5)
    panel.pill_box.get_style_context().add_class("ds-pill")
    panel.dot_lbl = gtk.Label(label="●")
    panel.dot_lbl.get_style_context().add_class("ds-dot")
    panel.status_lbl = gtk.Label(label="PLANNING")
    panel.status_lbl.get_style_context().add_class("ds-status")
    panel.pill_box.pack_start(panel.dot_lbl, False, False, 0)
    panel.pill_box.pack_start(panel.status_lbl, False, False, 0)
    panel.prog_lbl = gtk.Label(label="")
    panel.prog_lbl.get_style_context().add_class("ds-prog")
    panel.hdr_acts = build_header_actions(gtk, gdk, panel.flip_side, panel.toggle_collapse, panel.close_now)
    header.pack_start(panel.pill_box, False, False, 0)
    header.pack_end(panel.hdr_acts["close_btn"], False, False, 0)
    header.pack_end(panel.hdr_acts["collapse_btn"], False, False, 0)
    header.pack_end(panel.hdr_acts["flip_btn"], False, False, 0)
    header.pack_end(panel.hdr_acts["timer"], False, False, 0)
    header.pack_end(panel.prog_lbl, False, False, 0)
    root.pack_start(header, False, False, 0)

    panel.toggles = build_toggle_bar(gtk, gdk, panel.toggle_auto, panel.toggle_focus)
    apply_toggle_styles(
        panel.toggles["auto_btn"], panel.toggles["focus_btn"],
        panel.prefs["full_auto"], panel.prefs["focus_mode"],
    )
    root.pack_start(panel.toggles["box"], False, False, 0)

    panel.goal_box = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=3)
    panel.goal_box.get_style_context().add_class("ds-goal-box")
    gk = gtk.Label(label="OBJECTIVE")
    gk.set_xalign(0.0)
    gk.get_style_context().add_class("ds-goal-kicker")
    panel.goal_lbl = gtk.Label(label="")
    panel.goal_lbl.set_xalign(0.0)
    panel.goal_lbl.set_line_wrap(True)
    panel.goal_lbl.set_line_wrap_mode(pango.WrapMode.WORD_CHAR)
    panel.goal_lbl.set_width_chars(12)
    panel.goal_lbl.set_max_width_chars(22)
    panel.goal_lbl.get_style_context().add_class("ds-goal-text")
    panel.goal_box.pack_start(gk, False, False, 0)
    panel.goal_box.pack_start(panel.goal_lbl, False, False, 0)
    root.pack_start(panel.goal_box, False, False, 0)

    panel.detail_wrap = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=0)
    panel.detail_wrap.get_style_context().add_class("ds-detail-wrap")
    detail_scroll = gtk.ScrolledWindow()
    detail_scroll.set_policy(gtk.PolicyType.NEVER, gtk.PolicyType.AUTOMATIC)
    detail_scroll.set_min_content_height(68)
    detail_scroll.set_max_content_height(68)
    detail_scroll.set_propagate_natural_height(False)
    detail_scroll.get_style_context().add_class("ds-detail-scroll")
    panel.detail_lbl = gtk.Label(label=panel.tree.llm_text)
    panel.detail_lbl.set_xalign(0.0)
    panel.detail_lbl.set_yalign(0.0)
    panel.detail_lbl.set_line_wrap(True)
    panel.detail_lbl.set_line_wrap_mode(pango.WrapMode.WORD_CHAR)
    panel.detail_lbl.set_width_chars(14)
    panel.detail_lbl.set_max_width_chars(28)
    panel.detail_lbl.get_style_context().add_class("ds-detail")
    detail_scroll.add(panel.detail_lbl)
    panel.detail_wrap.pack_start(detail_scroll, False, False, 0)
    root.pack_start(panel.detail_wrap, False, False, 0)

    panel.step_view = StepListView(gtk, pango, glib, on_toggle=panel.schedule_height_refresh, gdk=gdk)
    root.pack_start(panel.step_view.scroll, True, True, 0)

    panel.confirm_bar = build_confirm_bar(
        gtk, gdk, pango,
        lambda: panel.decide_confirm(True),
        lambda: panel.decide_confirm(False),
    )
    root.pack_start(panel.confirm_bar["box"], False, False, 0)

    panel.done_bar = build_done_bar(gtk)
    root.pack_start(panel.done_bar["box"], False, False, 0)

    panel.drawer = gtk.Box(orientation=gtk.Orientation.VERTICAL, spacing=6)
    panel.drawer.get_style_context().add_class("ds-drawer")
    erow = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=6)
    panel.steer_entry = gtk.Entry()
    panel.steer_entry.set_placeholder_text("Tell the model what to do…")
    panel.steer_entry.get_style_context().add_class("ds-entry")
    panel.steer_entry.connect("activate", lambda *_: panel.submit_steer())
    panel.steer_entry.connect(
        "key-press-event",
        lambda _w, ev: (panel.close_drawer(True), True)[1] if ev.keyval == gdk.KEY_Escape else False,
    )
    send_btn = gtk.Button(label="Send")
    send_btn.get_style_context().add_class("ds-btn-send")
    bind_instant_button(send_btn, gdk, lambda _t: panel.submit_steer())
    cancel_btn = gtk.Button(label="Cancel")
    cancel_btn.get_style_context().add_class("ds-btn")
    bind_instant_button(cancel_btn, gdk, lambda _t: panel.close_drawer(True))
    erow.pack_start(panel.steer_entry, True, True, 0)
    erow.pack_start(send_btn, False, False, 0)
    erow.pack_start(cancel_btn, False, False, 0)
    panel.drawer.pack_start(erow, False, False, 0)
    root.pack_start(panel.drawer, False, False, 0)

    ctrls = gtk.Box(orientation=gtk.Orientation.HORIZONTAL, spacing=6)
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
    ctrls.pack_start(panel.steer_btn, True, True, 0)
    ctrls.pack_start(panel.pause_btn, True, True, 0)
    ctrls.pack_start(panel.stop_btn, True, True, 0)
    root.pack_start(ctrls, False, False, 0)
