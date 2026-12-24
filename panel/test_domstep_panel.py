import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panel_theme as pt


class TestDomstepPanel(unittest.TestCase):
    def test_parse_net_workarea_handles_xprop_output(self):
        raw = "_NET_WORKAREA(CARDINAL) = 0, 0, 5120, 2784, 0, 0, 5120, 2784\n"
        self.assertEqual(pt.parse_net_workarea(raw), (0, 0, 5120, 2784))
        self.assertIsNone(pt.parse_net_workarea("_NET_WORKAREA:  not found."))

    def test_compute_workarea_scales_and_respects_bottom_and_left_docks(self):
        wa = pt.compute_workarea((0, 0, 5120, 2784), (0, 0, 2560, 1440), scale=2)
        self.assertEqual(wa, (0, 0, 2560, 1392))

        wa_left = pt.compute_workarea((128, 54, 4992, 2826), (0, 0, 2560, 1440), scale=2)
        self.assertEqual(wa_left, (64, 27, 2496, 1413))

        wa_fb = pt.compute_workarea((0, 0, 5120, 2784), (0, 0, 2560, 1440), scale=2, left_dock_px=68)
        self.assertEqual(wa_fb, (68, 0, 2492, 1392))

    def test_overlay_bounds_respects_left_dock_without_resizing_screen(self):
        self.assertEqual(pt.overlay_bounds_for_window((0, 0, 2560, 1392), (0, 0, 2560, 1392)), (0, 0, 304, 1392))
        self.assertEqual(pt.overlay_bounds_for_window((0, 0, 2560, 1392), (64, 27, 2496, 1365)), (64, 27, 304, 1365))

    def test_merge_live_and_upcoming_preserves_done_and_deduplicates(self):
        live = [{"label": "Click Docs", "state": "done"}, {"label": "Fill Search", "state": "active"}]
        merged = pt.merge_live_and_upcoming(live, ["Fill Search", "Open result", "Check Issues"])
        self.assertEqual(merged, [
            {"label": "Click Docs", "state": "done"},
            {"label": "Fill Search", "state": "active"},
            {"label": "Open result", "state": "pending"},
            {"label": "Check Issues", "state": "pending"},
        ])

    def test_watchdog_auto_quit_rules(self):
        self.assertTrue(pt.should_auto_quit("running", 0.1, False, False, False))
        self.assertTrue(pt.should_auto_quit("stopped", 1.2, True, False, True))
        self.assertTrue(pt.should_auto_quit("done", 11.0, True, False, False))
        self.assertFalse(pt.should_auto_quit("running", 5.0, True, False, False))
        self.assertFalse(pt.should_auto_quit("paused", 120.0, True, True, False))

    def test_compute_panel_height_grows_with_steps_and_caps(self):
        h0 = pt.compute_panel_height(0, False, False, 1392)
        h2 = pt.compute_panel_height(2, True, False, 1392)
        h7 = pt.compute_panel_height(7, True, False, 1392)
        h40 = pt.compute_panel_height(40, True, True, 1392)
        self.assertLessEqual(h0, 270)
        self.assertGreater(h2, h0)
        self.assertGreater(h7, h2)
        self.assertEqual(h40, int(1392 * 0.78))

    def test_format_status_title_progress_and_ellipsis(self):
        steps = [{"label": "a", "state": "done"}, {"label": "b", "state": "active"}, {"label": "c", "state": "pending"}]
        self.assertEqual(pt.format_status_title("planning", steps, 0), ("planning", "PLANNING. · 2 / 3"))
        self.assertEqual(pt.format_status_title("planning", [], 0), ("planning", "PLANNING."))
        self.assertEqual(pt.format_status_title("thinking", steps, 2), ("thinking", "THINKING... · 2 / 3"))
        self.assertEqual(pt.format_status_title("running", steps, 1), ("running", "RUNNING · 2 / 3"))
        self.assertEqual(pt.format_status_title("running", [{"label": "a", "state": "active"}, {"label": "b", "state": "pending"}], 0), ("running", "RUNNING · 1 / 2"))
        self.assertEqual(pt.format_status_title("running", [{"label": "a", "state": "done"}, {"label": "b", "state": "done"}, {"label": "c", "state": "active"}], 0), ("running", "RUNNING · 3 / 3"))
        self.assertEqual(pt.format_status_title("done", [{"label": "a", "state": "done"}, {"label": "b", "state": "done"}], 0), ("done", "DONE · 2 / 2"))
        self.assertEqual(pt.format_status_badge("running", steps, 0), ("running", "RUNNING", "2 / 3"))

    def test_multiturn_purposebot_sequence_counter_and_done_reconcile(self):
        upcoming = [
            "Add Stripe test card",
            "Connect Test buyer & seller",
            "Set Test buyer limits",
            "Connect Test seller payout bank",
            "Pay $5.00 via pay.py",
            "Verify payment & close",
        ]
        # Turn 1: 1 live step + 6 upcoming = 7 rendered
        live1 = [{"label": 'Click "Add a card"', "state": "active"}]
        m1 = pt.merge_live_and_upcoming(live1, upcoming)
        self.assertEqual(len(m1), 7)
        self.assertEqual(pt.format_status_badge("running", m1, 0, 0), ("running", "RUNNING", "1 / 7"))
        live1[0]["state"] = "done"
        m1_done = pt.merge_live_and_upcoming(live1, upcoming)
        st, txt, idx = pt.reconcile_panel_state("done", "", m1_done, 0)
        self.assertEqual((st, idx), ("thinking", 1))
        self.assertEqual(txt, "Planning next step…")
        self.assertEqual(pt.format_status_badge(st, m1_done, 0, idx), ("thinking", "THINKING.", "2 / 7"))
        self.assertFalse(pt.should_auto_quit(st, 11.0, True, False, False))

        # Turn 2: 2 live + 6 upcoming = 8 rendered
        live2 = [
            {"label": 'Click "Add a card"', "state": "done"},
            {"label": 'Click "Card"', "state": "active"},
        ]
        m2 = pt.merge_live_and_upcoming(live2, upcoming)
        self.assertEqual(len(m2), 8)
        self.assertEqual(pt.format_status_badge("running", m2, 0, 1), ("running", "RUNNING", "2 / 8"))
        live2[1]["state"] = "done"
        m2_done = pt.merge_live_and_upcoming(live2, upcoming)
        st2, _txt2, idx2 = pt.reconcile_panel_state("done", "Checking form", m2_done, 1)
        self.assertEqual((st2, idx2), ("thinking", 2))
        self.assertEqual(pt.format_status_badge(st2, m2_done, 0, idx2), ("thinking", "THINKING.", "3 / 8"))

        # Turn 3: 2 prior + 7 new steps + 6 upcoming = 15 rendered
        live3 = [
            {"label": 'Click "Add a card"', "state": "done"},
            {"label": 'Click "Card"', "state": "done"},
            {"label": "Fill Card number", "state": "pending"},
            {"label": "Fill Expiration", "state": "pending"},
            {"label": "Fill Security code", "state": "pending"},
            {"label": "Fill Name on card", "state": "pending"},
            {"label": "Fill ZIP code", "state": "pending"},
            {"label": 'Click "Save my info"', "state": "pending"},
            {"label": 'Click "Save"', "state": "pending"},
        ]
        for active_i in range(2, 9):
            live3[active_i]["state"] = "active"
            m3 = pt.merge_live_and_upcoming(live3, upcoming)
            self.assertEqual(len(m3), 15)
            self.assertEqual(pt.format_status_badge("running", m3, 0, active_i), ("running", "RUNNING", f"{active_i + 1} / 15"))
            live3[active_i]["state"] = "done"
        live3[8]["state"] = "thinking"
        m3_halt = pt.merge_live_and_upcoming(live3, upcoming)
        self.assertEqual(pt.format_status_badge("thinking", m3_halt, 1, 8), ("thinking", "THINKING..", "9 / 15"))

        # Final turn: no upcoming left, all done
        all_done = [{"label": f"Step {i}", "state": "done"} for i in range(4)]
        stf, _txtf, idxf = pt.reconcile_panel_state("done", "Finished", all_done, 3)
        self.assertEqual((stf, idxf), ("done", 3))
        self.assertEqual(pt.format_status_badge(stf, all_done, 0, idxf), ("done", "DONE", "4 / 4"))


if __name__ == "__main__":
    unittest.main()
