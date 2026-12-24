import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panel_theme as pt
from panel_tree import TaskTree


class TestDomstepPanel(unittest.TestCase):
    def test_typography_and_width_restored_for_readability(self):
        css = pt.PANEL_CSS.decode("utf-8")
        self.assertGreaterEqual(pt.PANEL_WIDTH, 360)
        self.assertIn(".ds-goal-text {\n    font-family: \"Inter\", \"Ubuntu\", sans-serif;\n    font-size: 20px;", css)
        self.assertIn(".ds-status {\n    font-family: \"Inter\", \"Ubuntu\", sans-serif;\n    font-size: 15px;", css)
        self.assertIn(".ds-prog {\n    font-family: \"JetBrains Mono\", \"DejaVu Sans Mono\", monospace;\n    font-size: 15px;", css)
        self.assertIn(".ds-row-text {\n    font-family: \"Inter\", \"Ubuntu\", sans-serif;\n    font-size: 15px;", css)
        self.assertIn(".ds-sub-box", css)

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
        self.assertEqual(pt.overlay_bounds_for_window((0, 0, 2560, 1392), (0, 0, 2560, 1392)), (0, 0, pt.PANEL_WIDTH, 1392))
        self.assertEqual(pt.overlay_bounds_for_window((0, 0, 2560, 1392), (64, 27, 2496, 1365)), (64, 27, pt.PANEL_WIDTH, 1365))

    def test_watchdog_auto_quit_rules(self):
        self.assertTrue(pt.should_auto_quit("running", 0.1, False, False, False))
        self.assertTrue(pt.should_auto_quit("stopped", 1.2, True, False, True))
        self.assertTrue(pt.should_auto_quit("done", 11.0, True, False, False))
        self.assertFalse(pt.should_auto_quit("running", 5.0, True, False, False))
        self.assertFalse(pt.should_auto_quit("paused", 120.0, True, True, False))

    def test_compute_panel_height_reserves_detail_slot_and_grows_with_subtasks(self):
        h0 = pt.compute_panel_height(0, False, False, 1392)
        h3_with_detail = pt.compute_panel_height(3, True, False, 1392, has_detail=True)
        h3_no_detail = pt.compute_panel_height(3, True, False, 1392, has_detail=False)
        h3_sub = pt.compute_panel_height(3, True, False, 1392, active_sub_count=4)
        h40 = pt.compute_panel_height(40, True, True, 1392, active_sub_count=10)
        self.assertEqual(h3_with_detail, h3_no_detail)
        self.assertGreater(h3_with_detail, h0)
        self.assertGreater(h3_sub, h3_with_detail)
        self.assertEqual(h40, int(1392 * 0.84))

    def test_ease_out_cubic_and_revealer_accordion(self):
        from panel_layout import ease_out_cubic
        self.assertEqual(ease_out_cubic(200, 400, 0.0), 200)
        self.assertEqual(ease_out_cubic(200, 400, 1.0), 400)
        mid = ease_out_cubic(200, 400, 0.5)
        self.assertGreater(mid, 300)
        self.assertLess(mid, 400)
        steps_src = (Path(__file__).resolve().parent / "panel_steps.py").read_text(encoding="utf-8")
        self.assertIn("Gtk.Revealer" if "Gtk.Revealer" in steps_src else "gtk.Revealer", steps_src)
        self.assertIn("RevealerTransitionType.SLIDE_DOWN", steps_src)

    def test_task_tree_preserves_tasks_and_keeps_top_level_counter_stable(self):
        tree = TaskTree()
        tree.apply_plan(
            "Research Python tools",
            ["Task 1: PyPI & GitHub", "Task 2: Wikipedia", "Task 3: Python docs", "Task 4: Report findings"],
        )
        self.assertEqual(tree.progress(), (1, 4))

        # Task 1 runs 3 computer_run calls (1 + 1 + 7 = 9 subtasks)
        tree.apply_run_state("r1", [{"label": "Open PyPI", "state": "done"}], 0, "done", None, "Task 1: PyPI & GitHub")
        self.assertEqual(tree.progress(), (1, 4))
        self.assertEqual(tree.status, "thinking")
        self.assertFalse(pt.should_auto_quit(tree.status, 11.0, True, False, False))

        tree.apply_run_state("r2", [{"label": "Open httpx", "state": "done"}], 0, "done", None, "Task 1: PyPI & GitHub")
        self.assertEqual(tree.progress(), (1, 4))
        self.assertEqual(len(tree.tasks[0]["subtasks"]), 2)

        batch = [{"label": f"Step {i}", "state": "pending"} for i in range(7)]
        for i in range(7):
            batch[i]["state"] = "active"
            tree.apply_run_state("r3", [dict(s) for s in batch], i, "running", None, "Task 1: PyPI & GitHub")
            self.assertEqual(tree.progress(), (1, 4))
            self.assertEqual(len(tree.tasks[0]["subtasks"]), 9)
            batch[i]["state"] = "done"

        # Escalation inside subtask reflects on parent task without shifting progress
        batch[6]["state"] = "confirm"
        tree.apply_run_state("r3", [dict(s) for s in batch], 6, "confirm", "Need confirmation", "Task 1: PyPI & GitHub")
        self.assertEqual(tree.tasks[0]["state"], "confirm")
        self.assertEqual(tree.progress(), (1, 4))

        # Moving to Task 2 marks Task 1 done, preserves all 9 subtasks, advances progress to 2 / 4
        tree.apply_plan(None, ["Task 2: Wikipedia", "Task 3: Python docs"], active_task="Task 2: Wikipedia")
        self.assertEqual(len(tree.tasks), 4)
        self.assertEqual(tree.tasks[0]["state"], "done")
        self.assertEqual(len(tree.tasks[0]["subtasks"]), 9)
        self.assertEqual(tree.tasks[1]["state"], "active")
        self.assertEqual(tree.progress(), (2, 4))

        # Finish remaining tasks cleanly
        tree.apply_plan(None, None, active_task="Task 4: Report findings")
        self.assertEqual(tree.progress(), (4, 4))
        tree.apply_status("done", "All complete")
        self.assertEqual(tree.status, "done")
        self.assertEqual(tree.progress(), (4, 4))
        self.assertEqual(pt.format_status_badge_from_progress(tree.status, *tree.progress(), 0), ("done", "DONE", "4 / 4"))

    def test_format_status_badge_compat(self):
        steps = [{"label": "a", "state": "done"}, {"label": "b", "state": "active"}, {"label": "c", "state": "pending"}]
        self.assertEqual(pt.format_status_badge("thinking", steps, 2), ("thinking", "THINKING...", "2 / 3"))
        self.assertEqual(pt.format_status_badge("done", [{"label": "a", "state": "done"}, {"label": "b", "state": "done"}], 0), ("done", "DONE", "2 / 2"))

    def test_task_tree_revisit_reopens_accordion_marks_retrying_and_resets_downstream(self):
        tree = TaskTree()
        tree.apply_plan("Shop", ["Task 1", "Task 2", "Task 3", "Task 4"])
        tree.apply_plan(None, None, active_task="Task 2")
        tree.apply_run_state("r1", [{"label": "Add item", "state": "done"}], 0, "done", None, "Task 2")
        tree.apply_plan(None, None, active_task="Task 4")
        self.assertEqual(tree.progress(), (4, 4))
        self.assertEqual(tree.tasks[1]["state"], "done")

        # Revisit Task 2: flips to retrying (attempts=2), keeps Task 1 done, resets Tasks 3 & 4 pending
        tree.apply_plan(None, None, active_task="Task 2")
        self.assertEqual(tree.progress(), (2, 4))
        self.assertEqual(tree.tasks[0]["state"], "done")
        self.assertEqual((tree.tasks[1]["state"], tree.tasks[1]["attempts"]), ("retrying", 2))
        self.assertEqual((tree.tasks[2]["state"], tree.tasks[3]["state"]), ("pending", "pending"))
        self.assertGreater(tree.active_subtask_count(), 0)

        # Running a new run_id under Task 2 preserves retrying state and appends subtasks
        tree.apply_run_state("r2", [{"label": "Re-add item", "state": "active"}], 0, "running", None, "Task 2")
        self.assertEqual((tree.tasks[1]["state"], tree.tasks[1]["attempts"]), ("retrying", 2))
        self.assertEqual(len(tree.tasks[1]["subtasks"]), 2)

        # Advancing forward marks Task 2 done with attempts=2 intact
        tree.apply_plan(None, None, active_task="Task 3")
        self.assertEqual((tree.tasks[1]["state"], tree.tasks[1]["attempts"]), ("done", 2))
        self.assertEqual(tree.progress(), (3, 4))

    def test_panel_ctrl_writes_atomic_stop_and_dismiss_latches(self):
        import json
        import os
        import tempfile
        import panel_ctrl

        with tempfile.TemporaryDirectory() as td:
            sock = Path(td) / "panel.sock"
            panel_ctrl.write_stop(sock, "s-1-1", 1234, 99)
            panel_ctrl.write_dismiss(sock, "s-1-1", 1234, 99)
            sp = panel_ctrl.stop_path(sock)
            dp = panel_ctrl.dismiss_path(sock)
            self.assertEqual(os.stat(sp).st_mode & 0o777, 0o600)
            self.assertEqual(os.stat(dp).st_mode & 0o777, 0o600)
            sd = json.loads(sp.read_text(encoding="utf-8"))
            dd = json.loads(dp.read_text(encoding="utf-8"))
            self.assertEqual((sd["session_id"], sd["owner_pid"], sd["window_id"], sd["reason"]), ("s-1-1", 1234, 99, "user_stopped"))
            self.assertEqual((dd["session_id"], dd["owner_pid"], dd["window_id"], dd["reason"]), ("s-1-1", 1234, 99, "user_closed"))
            self.assertIsInstance(sd["ts_ms"], int)
            self.assertIsInstance(dd["ts_ms"], int)

    def test_panel_wires_instant_button_press_destroy_and_latches(self):
        src = (Path(__file__).resolve().parent / "domstep_panel.py").read_text(encoding="utf-8")
        self.assertIn('close_btn.connect("button-press-event"', src)
        self.assertIn('self.stop_btn.connect("button-press-event"', src)
        self.assertIn('self.win.connect("delete-event", lambda *_: (self.close_now(), True)[1])', src)
        self.assertIn("write_stop(self.sock_path, self.session_id, self.owner_pid, self.target_window_id)", src)
        self.assertIn("write_dismiss(self.sock_path, self.session_id, self.owner_pid, self.target_window_id)", src)
        self.assertIn("self.win.hide()", src)
        self.assertIn("self.win.destroy()", src)


if __name__ == "__main__":
    unittest.main()
