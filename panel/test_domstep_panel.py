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
        self.assertEqual(pt.format_status_title("planning", steps, 0), ("planning", "PLANNING."))
        self.assertEqual(pt.format_status_title("thinking", steps, 2), ("thinking", "THINKING... · 2 / 3"))
        self.assertEqual(pt.format_status_title("running", steps, 1), ("running", "RUNNING · 2 / 3"))
        self.assertEqual(pt.format_status_title("running", [{"label": "a", "state": "active"}, {"label": "b", "state": "pending"}], 0), ("running", "RUNNING · 1 / 2"))
        self.assertEqual(pt.format_status_title("running", [{"label": "a", "state": "done"}, {"label": "b", "state": "done"}, {"label": "c", "state": "active"}], 0), ("running", "RUNNING · 3 / 3"))
        self.assertEqual(pt.format_status_title("done", [{"label": "a", "state": "done"}, {"label": "b", "state": "done"}], 0), ("done", "DONE · 2 / 2"))
        self.assertEqual(pt.format_status_badge("running", steps, 0), ("running", "RUNNING", "2 / 3"))


if __name__ == "__main__":
    unittest.main()
