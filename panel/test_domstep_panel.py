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

    def test_format_status_title_progress_and_ellipsis(self):
        steps = [{"label": "a", "state": "done"}, {"label": "b", "state": "active"}]
        self.assertEqual(pt.format_status_title("planning", steps, 0), ("planning", "Planning."))
        self.assertEqual(pt.format_status_title("thinking", steps, 2), ("thinking", "Thinking · 1/2..."))
        self.assertEqual(pt.format_status_title("running", steps, 1), ("running", "Running · 1/2"))
        self.assertEqual(pt.format_status_title("done", steps, 0), ("done", "Done · 1/2"))


if __name__ == "__main__":
    unittest.main()
