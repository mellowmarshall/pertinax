import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panel_theme as pt
from panel_tree import TaskTree


class TestPertinaxPanel(unittest.TestCase):
    def test_typography_and_width_restored_for_readability(self):
        css = pt.PANEL_CSS.decode("utf-8")
        self.assertGreaterEqual(pt.PANEL_WIDTH, 360)
        self.assertIn(".ds-goal-text {\n    font-family: \"Inter\", \"Ubuntu\", sans-serif;\n    font-size: 20px;", css)
        self.assertIn(".ds-status {\n    font-family: \"Inter\", \"Ubuntu\", sans-serif;\n    font-size: 15px;", css)
        self.assertIn(".ds-prog {\n    font-family: \"Inter\", \"Ubuntu\", sans-serif;\n    font-size: 14px;", css)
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
        # Browser-bound panel stays open until explicitly closed or browser window closes
        self.assertTrue(pt.should_auto_quit("stopped", 1.2, True, False, True, has_target_window=True))
        self.assertFalse(pt.should_auto_quit("done", 30.0, False, False, False, done_elapsed=30.0, hovering=False, has_target_window=True))
        self.assertFalse(pt.should_auto_quit("running", 120.0, False, False, False, has_target_window=True))
        self.assertFalse(pt.should_auto_quit("thinking", 900.0, True, False, False, has_target_window=True))

        # Windowless panel keeps 8s done countdown, dead-owner exit, and 600s idle timeout
        self.assertTrue(pt.should_auto_quit("running", 0.1, False, False, False))
        self.assertTrue(pt.should_auto_quit("stopped", 1.2, True, False, True))
        self.assertFalse(pt.should_auto_quit("done", 2.0, False, False, False, done_elapsed=2.0, hovering=False))
        self.assertFalse(pt.should_auto_quit("done", 11.0, True, False, False, done_elapsed=11.0, hovering=True))
        self.assertTrue(pt.should_auto_quit("done", 11.0, True, False, False, done_elapsed=8.1, hovering=False))
        self.assertFalse(pt.should_auto_quit("running", 120.0, True, False, False))
        self.assertTrue(pt.should_auto_quit("running", 600.0, True, False, False))
        self.assertFalse(pt.should_auto_quit("paused", 900.0, True, True, False))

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
        steps_src = (Path(__file__).resolve().parent / "panel_steps.py").read_text(encoding="utf-8") + (Path(__file__).resolve().parent / "panel_step_rows.py").read_text(encoding="utf-8")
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
        self.assertEqual(pt.format_status_badge_from_progress(tree.status, *tree.progress(), 0), ("done", "Done", "4 / 4"))

    def test_format_status_badge_compat(self):
        steps = [{"label": "a", "state": "done"}, {"label": "b", "state": "active"}, {"label": "c", "state": "pending"}]
        self.assertEqual(pt.format_status_badge("thinking", steps, 2), ("thinking", "Thinking...", "2 / 3"))
        self.assertEqual(pt.format_status_badge("done", [{"label": "a", "state": "done"}, {"label": "b", "state": "done"}], 0), ("done", "Done", "2 / 2"))

    def test_task_tree_keeps_failed_rows_and_spawns_chronological_retry_tasks(self):
        # Toolshop failure-and-retry storyboard
        tree = TaskTree()
        tree.apply_plan("Buy tools", ["Register and sign in", "Add tools", "Complete checkout", "Verify invoice"])
        tree.apply_plan(None, None, active_task="Register and sign in")
        tree.apply_plan(None, None, active_task="Add tools")
        tree.apply_run_state("r1", [{"label": "Check payment", "state": "done"}], 0, "done", None, "Complete checkout")
        tree.apply_run_state("r2", [{"label": 'Click "Confirm"', "state": "failed"}], 0, "failed", 'Click "Confirm" failed: no_effect', "Complete checkout")
        self.assertEqual(len(tree.tasks), 4)
        self.assertEqual((tree.tasks[2]["state"], tree.tasks[2]["attempt"]), ("failed", 1))
        self.assertEqual(tree.tasks[2]["subtasks"][-1]["state"], "failed")
        self.assertIn("failed", tree.tasks[2]["fail_reason"])
        # Repeating same run_id does not spawn a duplicate retry task
        tree.apply_run_state("r2", [{"label": 'Click "Confirm"', "state": "failed"}], 0, "failed", "still failed", "Complete checkout")
        self.assertEqual(len(tree.tasks), 4)

        # Moving to Task 4 keeps Task 3 failed (never falsely green)
        tree.apply_plan(None, None, active_task="Verify invoice")
        self.assertEqual(tree.tasks[2]["state"], "failed")
        self.assertEqual(tree.tasks[3]["state"], "active")

        # Retrying Complete checkout in place resets later unfinished task to pending and keeps one row per task
        tree.apply_plan(None, None, active_task="Complete checkout")
        tree.apply_run_state("r3", [{"label": "Open cart", "state": "done"}], 0, "done", None, "Complete checkout")
        self.assertEqual(len(tree.tasks), 4)
        self.assertEqual(tree.tasks[3]["state"], "pending")
        self.assertEqual((tree.tasks[2]["base_title"], tree.tasks[2]["state"], tree.tasks[2]["attempt"]), ("Complete checkout", "retrying", 2))
        self.assertEqual([s["run_id"] for s in tree.tasks[2]["subtasks"]], ["r1", "r2", "r3"])
        self.assertEqual(tree.progress(), (3, 4))

        # Second batch r4 stays on Task 3; explicit apply_status("failed") marks final status failed
        tree.apply_run_state("r4", [{"label": "Fill address", "state": "done"}], 0, "done", None, "Complete checkout")
        self.assertEqual(len(tree.tasks), 4)
        tree.apply_status("failed", "Payment blocked")
        self.assertEqual((tree.tasks[2]["state"], tree.tasks[2]["attempt"], tree.tasks[2]["explicit_fail"]), ("failed", 2, True))
        tree.apply_plan(None, None, active_task="Verify invoice")
        tree.apply_status("done", "Finished with error")
        self.assertEqual(tree.status, "failed")
        self.assertEqual(tree.tasks[2]["state"], "failed")

        # Successful in-place retry clears engine failure and keeps 3 unique rows
        ok_tree = TaskTree()
        ok_tree.apply_plan("Goal", ["T1", "T2", "T3"])
        ok_tree.apply_plan(None, None, active_task="T2")
        ok_tree.apply_run_state("a1", [{"label": "Try T2", "state": "failed"}], 0, "failed", "boom", "T2")
        ok_tree.apply_plan(None, None, active_task="T2")
        self.assertEqual([t["base_title"] for t in ok_tree.tasks], ["T1", "T2", "T3"])
        self.assertEqual((ok_tree.tasks[1]["state"], ok_tree.tasks[1]["attempt"], ok_tree.tasks[2]["state"]), ("retrying", 2, "pending"))
        ok_tree.apply_plan(None, None, active_task="T3")
        self.assertEqual((ok_tree.tasks[1]["state"], ok_tree.tasks[2]["state"]), ("done", "active"))
        ok_tree.apply_status("done", "All good")
        self.assertEqual(ok_tree.status, "done")
        self.assertEqual(ok_tree.tasks[1]["state"], "done")

    def test_failed_theme_and_step_accordion_rules(self):
        css = pt.PANEL_CSS.decode("utf-8")
        self.assertIn("failed", pt.STATE_META)
        for cls in (".ds-pill-failed", ".ds-row-failed", ".ds-badge-failed", ".ds-sub-failed", ".ds-task-meta-failed"):
            self.assertIn(cls, css)
        import panel_glyphs
        steps_src = (Path(__file__).resolve().parent / "panel_steps.py").read_text(encoding="utf-8") + (Path(__file__).resolve().parent / "panel_step_rows.py").read_text(encoding="utf-8")
        self.assertIn('"failed": "fail"', steps_src)
        self.assertTrue(panel_glyphs.icon_path("fail").is_file())
        self.assertIn('auto_reveal = (i == active_task_idx) and st != "done"', steps_src)
        self.assertNotIn('"failed"', steps_src.split("EXPAND_STATES = (", 1)[1].split(")", 1)[0])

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
        src = (Path(__file__).resolve().parent / "pertinax_panel.py").read_text(encoding="utf-8")
        view_src = (Path(__file__).resolve().parent / "panel_view.py").read_text(encoding="utf-8")
        chrome_src = (Path(__file__).resolve().parent / "panel_chrome.py").read_text(encoding="utf-8")
        ctrl_src = (Path(__file__).resolve().parent / "panel_ctrl.py").read_text(encoding="utf-8")
        self.assertIn('"button-press-event"', ctrl_src)
        for btn in ("panel.stop_btn", "panel.pause_btn", "panel.steer_btn", "send_btn", "cancel_btn"):
            self.assertIn(f"bind_instant_button({btn}, gdk", view_src)
        for btn in ("close_btn", "flip_btn", "collapse_btn", "auto_btn", "focus_btn", "approve_btn", "deny_btn"):
            self.assertIn(f"bind_instant_button({btn}, gdk", chrome_src)
        self.assertIn("present_and_focus_entry(self.win, self.steer_entry, Gdk, GLib, ev_time)", src)
        self.assertIn('self.win.connect("delete-event", lambda *_: (self.close_now(), True)[1])', src)
        self.assertIn("write_stop(self.sock_path, self.session_id, self.owner_pid, self.target_window_id)", src)
        self.assertIn("write_dismiss(self.sock_path, self.session_id, self.owner_pid, self.target_window_id)", src)
        self.assertIn("self.win.hide()", src)
        self.assertIn("self.win.destroy()", src)

    def test_clear_paused_and_ctrl_sync_and_poll_peek(self):
        import panel_ctrl

        tree = TaskTree()
        tree.apply_plan("Complete checkout", ["Sign in", "Checkout"])
        tree.apply_run_state("r1", [{"label": "Click Sign In", "state": "paused"}], 0, "paused", "Paused", "Sign in")
        self.assertEqual((tree.status, tree.tasks[0]["state"], tree.tasks[0]["subtasks"][0]["state"]), ("paused", "paused", "paused"))
        tree.clear_paused("Resuming…")
        self.assertEqual((tree.status, tree.tasks[0]["state"], tree.tasks[0]["subtasks"][0]["state"], tree.llm_text), ("thinking", "active", "active", "Resuming…"))

        class DummyBtn:
            def __init__(self, label):
                self._label = label
            def get_label(self):
                return self._label

        class DummyEntry:
            def has_focus(self):
                return True

        class DummyBox:
            def get_visible(self):
                return True

        class DummyPanel:
            def __init__(self):
                self.tree = TaskTree()
                self.owner_pid = 10
                self.session_id = "s-10-1"
                self.paused = False
                self.auto_paused = False
                self.stopped = False
                self.steer = "pick west coast"
                self.steer_open = True
                self.stop_quit_id = 0
                self.last_poll_ts = 0.0
                self.pause_btn = DummyBtn("Resume")
                self.steer_entry = DummyEntry()
                self.goal_box = DummyBox()
                self.target_h = 640
                self.prefs = {"full_auto": True, "focus_mode": "focus", "dock_side": "left", "collapsed": False}
                self.hover_expanded = False
                self.hovering = False
                self.confirm_pending = False
                self.confirm_decision = None
                self.anchor_xy = (0, 0)
                self.done_remaining_s = lambda: 0.0
                self.step_view = type("SV", (), {"task_blocks": []})()
                self.clear_confirm_prompt = lambda: setattr(self, "confirm_pending", False)
                self.win = type("DummyWin", (), {"get_size": lambda _s: (372, 640)})()
                self.all_tasks_visible = lambda: True

        p = DummyPanel()
        err = panel_ctrl.apply_state_cmd(p, "status", {"status": "paused", "llm_text": "Wait"})
        self.assertIsNone(err)
        self.assertTrue(p.paused)
        p.paused = False
        err = panel_ctrl.apply_state_cmd(p, "state", {"state": {"status": "paused", "steps": [{"label": "s", "state": "paused"}]}})
        self.assertIsNone(err)
        self.assertFalse(p.paused)
        p.paused = True

        peeked = panel_ctrl.handle_query_cmd(p, "poll", {"peek": True}, None, 30)
        self.assertEqual(peeked["steer"], "pick west coast")
        self.assertEqual(p.steer, "pick west coast")
        self.assertGreater(p.last_poll_ts, 0.0)
        popped = panel_ctrl.handle_query_cmd(p, "poll", {"peek": False}, None, 30)
        self.assertEqual(popped["steer"], "pick west coast")
        self.assertIsNone(p.steer)
        snap = panel_ctrl.handle_query_cmd(p, "snapshot", {}, None, 30)
        self.assertEqual((snap["paused"], snap["pause_label"], snap["steer_open"], snap["steer_focused"]), (True, "Resume", True, True))

    def test_list_windows_dbus_reuses_cached_proxy(self):
        import json
        import types
        import unittest.mock as mock
        import panel_layout

        class FakeRes:
            def unpack(self):
                return (json.dumps({"windows": [{"id": 7, "title": "Chrome"}]}),)

        class FakeProxy:
            def __init__(self):
                self.calls = 0
            def call_sync(self, method, *_args):
                self.calls += 1
                assert method == "ListWindows"
                return FakeRes()

        cached = FakeProxy()
        fake_gio = types.SimpleNamespace(
            DBusProxy=types.SimpleNamespace(
                new_for_bus_sync=mock.Mock(side_effect=AssertionError("should not recreate proxy"))
            )
        )
        fake_repo = types.SimpleNamespace(Gio=fake_gio)
        with mock.patch.dict(sys.modules, {"gi": types.SimpleNamespace(repository=fake_repo), "gi.repository": fake_repo}):
            out_proxy, wins = panel_layout.list_windows_dbus(cached)
        self.assertIs(out_proxy, cached)
        self.assertEqual(cached.calls, 1)
        self.assertEqual(wins, [{"id": 7, "title": "Chrome"}])

    def test_measure_panel_height_accounts_for_wrapped_goal_tasks_and_subtasks(self):
        import panel_ctrl

        class W:
            def __init__(self, h, vis=True):
                self._h, self._vis = h, vis
            def get_visible(self):
                return self._vis
            def get_preferred_height_for_width(self, _w):
                return (self._h, self._h)

        class Rev:
            def __init__(self, open_flag):
                self._open = open_flag
            def get_reveal_child(self):
                return self._open

        chrome = [W(56), W(150), W(85), W(0, vis=False), W(56)]
        blocks = [
            {"row": W(56), "revealer": Rev(False), "sub_box": W(0), "sub_rows": []},
            {"row": W(58), "revealer": Rev(False), "sub_box": W(0), "sub_rows": []},
            {"row": W(58), "revealer": Rev(True), "sub_box": W(118), "sub_rows": [1, 2, 3]},
            {"row": W(56), "revealer": Rev(False), "sub_box": W(0), "sub_rows": []},
        ]
        h = panel_ctrl.measure_panel_height(chrome, blocks, 22, 352, 1392)
        self.assertGreaterEqual(h, 740)
        self.assertLessEqual(h, int(1392 * 0.88))

    def test_unpause_cmd_clears_pause_unless_steer_open_or_stopped(self):
        import panel_ctrl

        class P:
            def __init__(self, paused, steer_open, stopped):
                self.paused, self.auto_paused, self.steer_open, self.stopped = paused, paused, steer_open, stopped
                self.tree = TaskTree()
                self.tree.status = "paused"
                self.clear_confirm_prompt = lambda: None

        p = P(True, False, False)
        self.assertIsNone(panel_ctrl.apply_state_cmd(p, "unpause", {"llm_text": "Pause timed out — continuing"}))
        self.assertEqual((p.paused, p.auto_paused, p.tree.status, p.tree.llm_text), (False, False, "thinking", "Pause timed out — continuing"))

        p_steer = P(True, True, False)
        self.assertIsNone(panel_ctrl.apply_state_cmd(p_steer, "unpause", {"llm_text": "x"}))
        self.assertTrue(p_steer.paused)

        p_stop = P(True, False, True)
        self.assertIsNone(panel_ctrl.apply_state_cmd(p_stop, "unpause", {"llm_text": "x"}))
        self.assertTrue(p_stop.paused)

    def test_prefs_round_trip_and_right_dock_and_timers(self):
        import tempfile
        import panel_layout
        import panel_prefs

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "prefs.json"
            self.assertEqual(panel_prefs.load_prefs(p)["full_auto"], True)
            self.assertEqual(panel_prefs.load_prefs(p)["input_mode"], "dom")
            saved = panel_prefs.save_prefs({"full_auto": False, "focus_mode": "background", "input_mode": "dom", "dock_side": "right", "collapsed": True}, p)
            self.assertEqual(panel_prefs.load_prefs(p), saved)
            self.assertEqual(panel_prefs.normalize_prefs({"dock_side": "top", "focus_mode": "bad", "input_mode": "bad"}), {"full_auto": True, "focus_mode": "background", "input_mode": "dom", "dock_side": "left", "collapsed": False})

        self.assertEqual(panel_layout.overlay_bounds_for_window((100, 50, 1200, 800), (0, 0, 2560, 1400), width=372, side="right"), (928, 50, 372, 800))
        self.assertEqual(panel_layout.overlay_bounds_for_window((100, 50, 1200, 800), (64, 27, 2496, 1373), width=372, side="left"), (100, 50, 372, 800))
        self.assertEqual(panel_layout.format_elapsed(8.2), "0:08")
        self.assertEqual(panel_layout.format_elapsed(84.0), "1:24")
        self.assertEqual(panel_layout.format_elapsed(3665.0), "1:01:05")
        self.assertEqual(panel_layout.format_short_dur(4.4), "4s")
        self.assertEqual(panel_layout.format_short_dur(72.0), "1m 12s")

    def test_collapse_logic_confirm_ipc_and_task_timers(self):
        import panel_ctrl
        import panel_modes

        class Rev:
            def __init__(self, open_flag=False):
                self._open = open_flag
            def get_reveal_child(self):
                return self._open
            def set_reveal_child(self, v):
                self._open = v

        # Click-to-expand toggle
        import panel_steps
        sv = panel_steps.StepListView.__new__(panel_steps.StepListView)
        sv.user_expanded = {}
        toggled = []
        sv.on_toggle = lambda: toggled.append(True)
        sv.task_blocks = [{"revealer": Rev(False), "sub_rows": [1, 2]}]
        self.assertTrue(sv.toggle_task(0))
        self.assertTrue(sv.task_blocks[0]["revealer"].get_reveal_child())
        self.assertFalse(sv.toggle_task(0))
        self.assertEqual(len(toggled), 2)
        self.assertIn("4s", sv._task_meta("done", [{"state": "done"}], 1, 4.0))

        # Collapsed pill expands when hovered, steer open, or confirm pending
        p = type("PM", (), {"prefs": {"collapsed": True}, "hover_expanded": False, "steer_open": False, "confirm_pending": False})()
        self.assertTrue(panel_modes.is_collapsed_visual(p))
        p.hover_expanded = True
        self.assertFalse(panel_modes.is_collapsed_visual(p))
        p.hover_expanded, p.confirm_pending = False, True
        self.assertFalse(panel_modes.is_collapsed_visual(p))

        # Inline confirm IPC round-trip
        class ConfirmPanel:
            def __init__(self):
                self.tree = TaskTree()
                self.paused = self.auto_paused = self.stopped = False
                self.steer = None
                self.confirm_pending = False
                self.confirm_decision = None
                self.stop_quit_id = 0
                self.last_poll_ts = 0.0
                self.prefs = {"full_auto": False, "focus_mode": "background"}
            def set_confirm_prompt(self, label, detail):
                self.confirm_pending = True
                self.prompt = (label, detail)
            def apply_prefs_update(self, req):
                self.prefs.update({k: req[k] for k in ("full_auto", "focus_mode") if k in req})

        cp = ConfirmPanel()
        self.assertIsNone(panel_ctrl.apply_state_cmd(cp, "confirm_prompt", {"label": 'Click "Pay"', "detail": "matched pay"}))
        self.assertEqual(cp.prompt, ('Click "Pay"', "matched pay"))
        cp.confirm_decision = True
        peek = panel_ctrl.handle_query_cmd(cp, "poll", {"peek": True}, None, 30)
        self.assertEqual((peek["confirm_decision"], peek["full_auto"], peek["focus_mode"]), (True, False, "background"))
        pop = panel_ctrl.handle_query_cmd(cp, "poll", {"peek": False}, None, 30)
        self.assertEqual(pop["confirm_decision"], True)
        self.assertIsNone(cp.confirm_decision)

        # Task tree freezes elapsed_s and builds done summary
        tree = TaskTree()
        tree.apply_plan("Run quote", ["Enter details", "Verify quote"])
        tree.apply_plan(None, None, active_task="Enter details")
        tree.apply_status("done", "")
        self.assertIsNotNone(tree.tasks[0]["elapsed_s"])
        tree.apply_status("done", "")
        self.assertIsNotNone(tree.run_ended_ts)
        self.assertIn("Done ·", tree.done_summary_text())

    def test_hover_crossing_events_expand_ignore_inferior_and_collapse(self):
        import types
        import unittest.mock as mock
        import panel_modes

        fake_gdk = types.SimpleNamespace(
            NotifyType=types.SimpleNamespace(INFERIOR=2, ANCESTOR=1),
            CrossingMode=types.SimpleNamespace(NORMAL=0, GRAB=1),
        )
        scheduled = []

        class FakeGlib:
            @staticmethod
            def source_remove(_id):
                return None

            @staticmethod
            def timeout_add(_ms, fn):
                scheduled.append(fn)
                return len(scheduled)

        class DummyPanel:
            def __init__(self):
                self.hovering = False
                self.hover_expanded = False
                self.steer_open = False
                self.confirm_pending = False
                self.prefs = {"collapsed": True, "dock_side": "left", "full_auto": True, "focus_mode": "focus"}
                self._leave_timer_id = 0
                self._resize_guard_until = 0.0

        p = DummyPanel()
        with mock.patch.object(panel_modes, "sync_collapse_mode") as sync_mock:
            panel_modes.handle_hover_enter(p, fake_gdk, FakeGlib, types.SimpleNamespace(detail=2))
            self.assertFalse(p.hovering)
            panel_modes.handle_hover_enter(p, fake_gdk, FakeGlib, types.SimpleNamespace(detail=1))
            self.assertTrue(p.hovering and p.hover_expanded)
            panel_modes.handle_hover_leave(p, fake_gdk, FakeGlib, types.SimpleNamespace(detail=2, mode=0))
            panel_modes.handle_hover_leave(p, fake_gdk, FakeGlib, types.SimpleNamespace(detail=1, mode=1))
            self.assertEqual(len(scheduled), 0)
            panel_modes.handle_hover_leave(p, fake_gdk, FakeGlib, types.SimpleNamespace(detail=1, mode=0))
            self.assertEqual(len(scheduled), 1)
            self.assertFalse(scheduled[0]())
            self.assertEqual((p.hovering, p.hover_expanded, p._leave_timer_id), (False, False, 0))
            self.assertEqual(sync_mock.call_count, 2)

    def test_stale_active_subtasks_settle_on_retry_and_completion(self):
        from panel_task_ops import ACTIVE_STATES, TERMINAL_STATES

        # 1. Exact USPS scenario: r1 escalates on step 0 leaving 2 pending, r2 reruns all 3
        t1 = TaskTree()
        t1.apply_plan("USPS quote", ["Enter ZIPs", "Verify"])
        t1.apply_plan(None, None, active_task="Enter ZIPs")
        t1.apply_run_state(
            "r1",
            [
                {"label": "Fill From ZIP", "state": "thinking"},
                {"label": "Fill To ZIP", "state": "pending"},
                {"label": 'Click "Calculate"', "state": "pending"},
            ],
            0,
            "thinking",
            "low score",
            task="Enter ZIPs",
        )
        t1.apply_run_state(
            "r2",
            [
                {"label": "Fill From ZIP", "state": "done"},
                {"label": "Fill To ZIP", "state": "done"},
                {"label": 'Click "Calculate"', "state": "done"},
            ],
            2,
            "done",
            "",
            task="Enter ZIPs",
        )
        self.assertEqual(
            [(s["label"], s["state"]) for s in t1.tasks[0]["subtasks"]],
            [("Fill From ZIP", "done"), ("Fill To ZIP", "done"), ('Click "Calculate"', "done")],
        )

        # 2. Partial abort + full retry on same non-terminal task (r1 step 0 done, step 1 failed, step 2 pending -> r2 full 3 steps)
        t2 = TaskTree()
        t2.apply_plan("USPS quote", ["Enter ZIPs"])
        t2.apply_plan(None, None, active_task="Enter ZIPs")
        t2.apply_run_state(
            "r1",
            [
                {"label": "Fill From ZIP", "state": "done"},
                {"label": "Fill To ZIP", "state": "failed"},
                {"label": 'Click "Calculate"', "state": "pending"},
            ],
            1,
            "thinking",
            "no effect",
            task="Enter ZIPs",
        )
        t2.apply_run_state(
            "r2",
            [
                {"label": "Fill From ZIP", "state": "done"},
                {"label": "Fill To ZIP", "state": "done"},
                {"label": 'Click "Calculate"', "state": "done"},
            ],
            2,
            "done",
            "",
            task="Enter ZIPs",
        )
        self.assertEqual(
            [(s["label"], s["state"]) for s in t2.tasks[0]["subtasks"]],
            [("Fill From ZIP", "done"), ("Fill To ZIP", "done"), ('Click "Calculate"', "done")],
        )

        # 3. Partial abort + tail retry on same task (keeps r1's done step 0, replaces failed/pending tail)
        t3 = TaskTree()
        t3.apply_plan("USPS quote", ["Enter ZIPs"])
        t3.apply_plan(None, None, active_task="Enter ZIPs")
        t3.apply_run_state(
            "r1",
            [
                {"label": "Fill From ZIP", "state": "done"},
                {"label": "Fill To ZIP", "state": "failed"},
                {"label": 'Click "Calculate"', "state": "pending"},
            ],
            1,
            "thinking",
            "no effect",
            task="Enter ZIPs",
        )
        t3.apply_run_state(
            "r2",
            [
                {"label": "Fill To ZIP", "state": "done"},
                {"label": 'Click "Calculate"', "state": "done"},
            ],
            1,
            "done",
            "",
            task="Enter ZIPs",
        )
        self.assertEqual(
            [(s["label"], s["state"]) for s in t3.tasks[0]["subtasks"]],
            [("Fill From ZIP", "done"), ("Fill To ZIP", "done"), ('Click "Calculate"', "done")],
        )

        # 3b. Terminal failed run prunes unexecuted pending row and reopens in place on attempt 2
        t3f = TaskTree()
        t3f.apply_plan("USPS quote", ["Enter ZIPs"])
        t3f.apply_plan(None, None, active_task="Enter ZIPs")
        t3f.apply_run_state(
            "r1",
            [
                {"label": "Fill From ZIP", "state": "done"},
                {"label": "Fill To ZIP", "state": "failed"},
                {"label": 'Click "Calculate"', "state": "pending"},
            ],
            1,
            "failed",
            "no effect",
            task="Enter ZIPs",
        )
        t3f.apply_run_state(
            "r2",
            [
                {"label": "Fill From ZIP", "state": "done"},
                {"label": "Fill To ZIP", "state": "done"},
                {"label": 'Click "Calculate"', "state": "done"},
            ],
            2,
            "done",
            "",
            task="Enter ZIPs",
        )
        self.assertEqual(len(t3f.tasks), 1)
        self.assertEqual(t3f.tasks[0]["attempt"], 2)
        self.assertEqual(
            [(s["label"], s["state"]) for s in t3f.tasks[0]["subtasks"]],
            [("Fill From ZIP", "done"), ("Fill To ZIP", "done"), ('Click "Calculate"', "done")],
        )

        # 4. Clean repeated click keeps both rows
        t4 = TaskTree()
        t4.apply_plan("Wizard", ["Advance"])
        t4.apply_plan(None, None, active_task="Advance")
        t4.apply_run_state("r1", [{"label": 'Click "Next"', "state": "done"}], 0, "done", "", task="Advance")
        t4.apply_run_state("r2", [{"label": 'Click "Next"', "state": "done"}], 0, "done", "", task="Advance")
        self.assertEqual(
            [(s["label"], s["state"]) for s in t4.tasks[0]["subtasks"]],
            [('Click "Next"', "done"), ('Click "Next"', "done")],
        )

        # 5. Different-label pivot drops prior thinking step instead of marking red failed
        t5 = TaskTree()
        t5.apply_plan("USPS quote", ["Select service", "Verify"])
        t5.apply_plan(None, None, active_task="Select service")
        t5.apply_run_state("r1", [{"label": 'Click "Normal Delivery Time"', "state": "thinking"}], 0, "thinking", "low score", task="Select service")
        t5.apply_run_state("r2", [{"label": 'Click "Priority Mail"', "state": "done"}], 0, "done", "", task="Select service")
        self.assertEqual(
            [(s["label"], s["state"]) for s in t5.tasks[0]["subtasks"]],
            [('Click "Priority Mail"', "done")],
        )

        # 6. _freeze_task prunes pending rows and settles lingering thinking rows on done/failed
        t5.tasks[0]["subtasks"].append({"run_id": "r3", "label": "Confirm option", "state": "thinking"})
        t5.tasks[0]["subtasks"].append({"run_id": "r3", "label": "Never ran", "state": "pending"})
        t5.apply_status("done", "")
        in_flight = tuple(st for st in ACTIVE_STATES if st not in (*TERMINAL_STATES, "stopped"))
        self.assertFalse(any(s["state"] in (*in_flight, "pending") for s in t5.tasks[0]["subtasks"]))
        self.assertEqual(
            [(s["label"], s["state"]) for s in t5.tasks[0]["subtasks"]],
            [('Click "Priority Mail"', "done"), ("Confirm option", "done")],
        )

    def test_top_offset_target_window_geom_and_dbus_endpoints(self):
        import types
        import unittest.mock as mock
        import panel_ctrl
        import panel_layout
        import panel_window

        # top_offset_for_panel clears tall bookmarks + infobar chrome up to 200px
        p = types.SimpleNamespace(last_win_geom=(0, 0, 2560, 1392), viewport_h=1244)
        self.assertEqual(panel_window.top_offset_for_panel(p), 148)
        p.viewport_h = 1100
        self.assertEqual(panel_window.top_offset_for_panel(p), 200)
        p.viewport_h = None
        self.assertEqual(panel_window.top_offset_for_panel(p), 112)
        p.last_win_geom = None
        self.assertEqual(panel_window.top_offset_for_panel(p), 0)

        # target_window IPC applies valid geom immediately and schedules refresh
        refreshed = []
        idled = []
        wp = types.SimpleNamespace(
            target_window_id=None,
            last_win_geom=None,
            schedule_height_refresh=lambda: refreshed.append(True),
            track_target_window=lambda: True,
        )
        fake_glib = types.SimpleNamespace(idle_add=lambda fn: idled.append(fn))
        res = panel_ctrl.handle_query_cmd(wp, "target_window", {"window_id": 42, "geom": [0, 0, 2560, 1392]}, fake_glib, 30)
        self.assertEqual(res, {"ok": True})
        self.assertEqual((wp.target_window_id, wp.last_win_geom, len(refreshed), len(idled)), (42, (0, 0, 2560, 1392), 1, 1))
        self.assertIs(idled[0](), False)

        # DBUS_WINDOW_ENDPOINTS tries Greenshot before DesktopBridge
        self.assertEqual(panel_layout.DBUS_WINDOW_ENDPOINTS[0], ("/org/devtools/Greenshot", "org.devtools.Greenshot"))
        self.assertEqual(panel_layout.DBUS_WINDOW_ENDPOINTS[1], ("/org/devtools/DesktopBridge", "org.devtools.DesktopBridge"))
        seen_paths = []

        class FakeRes:
            def unpack(self):
                return ('[{"id": 9, "title": "Agent Chrome"}]',)

        class FakeProxy:
            def call_sync(self, *_args):
                return FakeRes()

        def fake_new_proxy(_bus, _flags, _info, _dest, obj_path, _iface, _cancellable):
            seen_paths.append(obj_path)
            return FakeProxy()

        fake_gio = types.SimpleNamespace(
            BusType=types.SimpleNamespace(SESSION=1),
            DBusProxyFlags=types.SimpleNamespace(NONE=0),
            DBusProxy=types.SimpleNamespace(new_for_bus_sync=fake_new_proxy),
        )
        fake_repo = types.SimpleNamespace(Gio=fake_gio)
        with mock.patch.dict(sys.modules, {"gi": types.SimpleNamespace(repository=fake_repo), "gi.repository": fake_repo}):
            _proxy, wins = panel_layout.list_windows_dbus(None)
        self.assertEqual(seen_paths, ["/org/devtools/Greenshot"])
        self.assertEqual(wins, [{"id": 9, "title": "Agent Chrome"}])

        # _handle_windows_list updates last_win_geom even when unfocused, and anchors y >= 112 when focused
        shown = []
        hidden = []
        hw = types.SimpleNamespace(
            quitting=False,
            stopped=False,
            target_window_id=9,
            steer_open=False,
            confirm_pending=False,
            last_win_geom=None,
            viewport_h=None,
            workarea=(0, 0, 2560, 1392),
            prefs={"dock_side": "right", "collapsed": False},
            anchor_xy=(2188, 0),
            max_panel_h=1392,
            is_collapsed_visual=lambda: False,
            schedule_height_refresh=lambda: shown.append("refresh"),
            quit=lambda: shown.append("quit"),
            win=types.SimpleNamespace(
                get_visible=lambda: True,
                show=lambda: shown.append("show"),
                hide=lambda: hidden.append("hide"),
            ),
        )
        panel_window._handle_windows_list(hw, fake_glib, None, [{"id": 9, "pid": 100, "x": 0, "y": 0, "w": 2560, "h": 1392, "focused": False}])
        self.assertEqual(hw.last_win_geom, (0, 0, 2560, 1392))
        self.assertEqual(hidden, ["hide"])
        hw.win.get_visible = lambda: False
        panel_window._handle_windows_list(hw, fake_glib, None, [{"id": 9, "pid": 100, "x": 0, "y": 0, "w": 2560, "h": 1392, "focused": True}])
        self.assertEqual(shown, ["show", "refresh"])
        self.assertGreaterEqual(panel_window.compute_anchor(hw, 372)[1], 112)

        # Transient missed ListWindows polls do not kill the panel until 3 consecutive misses
        panel_window._handle_windows_list(hw, fake_glib, None, [])
        panel_window._handle_windows_list(hw, fake_glib, None, [])
        self.assertNotIn("quit", shown)
        panel_window._handle_windows_list(hw, fake_glib, None, [{"id": 9, "pid": 100, "x": 0, "y": 0, "w": 2560, "h": 1392, "focused": True}])
        panel_window._handle_windows_list(hw, fake_glib, None, [])
        panel_window._handle_windows_list(hw, fake_glib, None, [])
        self.assertNotIn("quit", shown)
        panel_window._handle_windows_list(hw, fake_glib, None, [])
        self.assertIn("quit", shown)

    def test_toggle_switches_style_and_state_classes(self):
        import panel_chrome

        css = pt.PANEL_CSS.decode("utf-8")
        for needle in (".ds-toggle-btn", ".ds-sw-track", ".ds-sw-thumb", ".ds-toggle-on .ds-sw-thumb", "margin-left: 16px"):
            self.assertIn(needle, css)

        class FakeStyleCtx:
            def __init__(self):
                self.classes = set()

            def add_class(self, c):
                self.classes.add(c)

            def remove_class(self, c):
                self.classes.discard(c)

        class FakeToggleBtn:
            def __init__(self):
                self.ctx = FakeStyleCtx()
                self.tooltip = ""
                self.set_label_called = False

            def get_style_context(self):
                return self.ctx

            def set_tooltip_text(self, text):
                self.tooltip = text

            def set_label(self, _text):
                self.set_label_called = True

        auto_btn, focus_btn = FakeToggleBtn(), FakeToggleBtn()
        natural_btn, dom_btn = FakeToggleBtn(), FakeToggleBtn()
        panel_chrome.apply_toggle_styles(auto_btn, focus_btn, True, "focus", input_mode="natural", natural_btn=natural_btn, dom_btn=dom_btn)
        self.assertIn("ds-toggle-on", auto_btn.ctx.classes)
        self.assertIn("ds-toggle-on", focus_btn.ctx.classes)
        self.assertIn("ds-seg-active", natural_btn.ctx.classes)
        self.assertNotIn("ds-seg-active", dom_btn.ctx.classes)
        self.assertIn("Full Auto ON", auto_btn.tooltip)
        self.assertIn("Keep Focus ON", focus_btn.tooltip)
        self.assertFalse(auto_btn.set_label_called or focus_btn.set_label_called)

        panel_chrome.apply_toggle_styles(auto_btn, focus_btn, False, "background", input_mode="dom", natural_btn=natural_btn, dom_btn=dom_btn)
        self.assertNotIn("ds-toggle-on", auto_btn.ctx.classes)
        self.assertNotIn("ds-toggle-on", focus_btn.ctx.classes)
        self.assertNotIn("ds-seg-active", natural_btn.ctx.classes)
        self.assertIn("ds-seg-active", dom_btn.ctx.classes)
        self.assertIn("Full Auto OFF", auto_btn.tooltip)
        self.assertIn("Keep Focus OFF", focus_btn.tooltip)
        self.assertFalse(auto_btn.set_label_called or focus_btn.set_label_called)

        # Hydrated label update in a later run_id removes the earlier non-done match
        th = TaskTree()
        th.apply_plan("USPS", ["Select Priority Mail"])
        th.apply_plan(None, None, active_task="Select Priority Mail")
        th.apply_run_state("r1", [{"label": 'Click "Normal Delivery Time"', "state": "thinking"}], 0, "thinking", "tie", task="Select Priority Mail")
        th.apply_run_state("r2", [{"label": "Click e120", "state": "active"}], 0, "running", "", task="Select Priority Mail")
        th.apply_run_state("r2", [{"label": 'Click "Normal Delivery Time"', "state": "done"}], 0, "done", "", task="Select Priority Mail")
        self.assertEqual(
            [(s["label"], s["state"]) for s in th.tasks[0]["subtasks"]],
            [('Click "Normal Delivery Time"', "done")],
        )

        # Mars Software horizontal lockup loads cleanly via GdkPixbuf
        import gi
        gi.require_version("GdkPixbuf", "2.0")
        from gi.repository import GdkPixbuf
        import panel_glyphs as pg
        logo_path = pg.ICONS_DIR / "mars-software-horizontal-dark.png"
        self.assertTrue(logo_path.is_file(), f"missing {logo_path}")
        logo_pb = GdkPixbuf.Pixbuf.new_from_file_at_scale(str(logo_path), -1, 20, True)
        self.assertGreater(logo_pb.get_width(), 80)
        self.assertEqual(logo_pb.get_height(), 20)

    def test_state_matrix_truth_fixes_t5_to_t16(self):
        import time
        import types
        import unittest.mock as mock
        import panel_modes
        import panel_state as ps
        import panel_steps

        # T5: retrying in place persists across thinking/pause and Attempt 2 caption stays visible
        t5 = TaskTree()
        t5.apply_plan("Shop", ["Pay"])
        t5.apply_run_state("a1", [{"label": "Try", "state": "failed"}], 0, "failed", "no_effect", "Pay")
        t5.apply_plan(None, None, active_task="Pay")
        t5.apply_run_state("a2", [{"label": "Retry", "state": "active"}], 0, "running", None, "Pay")
        self.assertEqual((len(t5.tasks), t5.status, t5.tasks[0]["state"], t5.tasks[0]["attempt"]), (1, "retrying", "retrying", 2))
        t5.apply_run_state("a2", [{"label": "Retry", "state": "paused"}], 0, "paused", "wait", "Pay")
        t5.clear_paused("go")
        self.assertEqual((t5.status, t5.tasks[0]["state"]), ("retrying", "retrying"))
        sv = panel_steps.StepListView.__new__(panel_steps.StepListView)
        cap, is_err = sv._task_caption(t5.tasks[0], "done", [{"state": "done"}], 2)
        self.assertIn("Attempt 2", cap)
        self.assertFalse(is_err)

        # T6: duplicate failed_tasks matching active retry is ignored (still 1 row in place)
        t6 = TaskTree()
        t6.apply_plan("Shop", ["Checkout"])
        t6.apply_run_state("r1", [{"label": "Confirm", "state": "failed"}], 0, "failed", "no_effect", "Checkout")
        t6.apply_plan(None, None, active_task="Checkout", failed_tasks=["Checkout"])
        self.assertEqual(len(t6.tasks), 1)
        self.assertEqual((t6.tasks[0]["state"], t6.tasks[0]["attempt"]), ("retrying", 2))

        # T7: going back to an earlier task resets later unfinished task cleanly to pending (never red X)
        t7 = TaskTree()
        t7.apply_plan("Shop", ["Sign in", "Add", "Checkout"])
        t7.apply_plan(None, None, active_task="Add")
        t7.apply_plan(None, None, active_task="Checkout")
        t7.apply_plan(None, None, active_task="Add")
        self.assertEqual(len(t7.tasks), 3)
        self.assertEqual((t7.tasks[1]["state"], t7.tasks[1]["attempt"], t7.tasks[2]["state"]), ("retrying", 2, "pending"))
        self.assertEqual(t7.tasks[2]["fail_reason"], "")

        # Engine-level failure alone does not hijack explicit apply_status("done")
        te = TaskTree()
        te.apply_plan("Flights", ["Search", "Book"])
        te.apply_run_state("r1", [{"label": "Click Next", "state": "failed"}], 0, "failed", "no_effect", "Book")
        te.apply_status("done", "Reached checkout")
        self.assertEqual(te.status, "done")
        self.assertEqual(te.tasks[1]["state"], "done")

        # T8: disjoint second objective resets tasks and restarts clock
        t8 = TaskTree()
        t8.apply_plan("First goal", ["Alpha", "Beta"])
        t8.run_started_ts = time.monotonic() - 720.0
        t8.apply_plan("Second goal", ["Gamma", "Delta"])
        self.assertEqual([t["title"] for t in t8.tasks], ["Gamma", "Delta"])
        self.assertLess(t8.elapsed_seconds(), 5.0)

        # T9: run done without llm_text resets slot to Planning next step
        t9 = TaskTree()
        t9.apply_plan("Form", ["Fill"])
        t9.apply_run_state("r1", [{"label": 'Click "Submit"', "state": "active"}], 0, "running", 'Click "Submit"', "Fill")
        t9.apply_run_state("r1", [{"label": 'Click "Submit"', "state": "done"}], 0, "done", None, "Fill")
        self.assertEqual(t9.llm_text, "Planning next step")

        # T10: skipped pending task marked inferred; returning reactivates in place
        t10 = TaskTree()
        t10.apply_plan("Goal", ["One", "Two", "Three"])
        t10.apply_plan(None, None, active_task="Three")
        self.assertTrue(t10.tasks[0]["inferred"])
        cap10, err10 = sv._task_caption(t10.tasks[0], "done", [], 1)
        self.assertEqual((cap10, err10), ("Not run here", False))
        t10.apply_plan(None, None, active_task="One")
        self.assertEqual(len(t10.tasks), 3)
        self.assertFalse(t10.tasks[0]["inferred"])
        self.assertEqual((t10.tasks[0]["state"], t10.tasks[0]["attempt"]), ("active", 1))

        # Numbered tasks 1..14 must never collide on substring ("Carrier step 1" vs "Carrier step 10")
        t14 = TaskTree()
        t14.apply_plan("Goal", [f"Carrier step {i}" for i in range(1, 15)], active_task="Carrier step 10")
        self.assertEqual(len(t14.tasks), 14)
        self.assertEqual(t14.summary(), "Task 10 of 14")

        # T12: visual in ROW_STATES and EXPAND_STATES
        self.assertIn("visual", panel_steps.ROW_STATES)
        self.assertIn("visual", panel_steps.EXPAND_STATES)

        # T15: leave accepted during resize guard, while enter blocks expansion
        fake_gdk = types.SimpleNamespace(
            NotifyType=types.SimpleNamespace(INFERIOR=2, ANCESTOR=1),
            CrossingMode=types.SimpleNamespace(NORMAL=0, GRAB=1),
        )
        scheduled = []
        fake_glib = types.SimpleNamespace(
            source_remove=lambda _id: None,
            timeout_add=lambda _ms, fn: (scheduled.append(fn), len(scheduled))[1],
        )
        gp = types.SimpleNamespace(
            hovering=False, hover_expanded=False, steer_open=False, confirm_pending=False,
            prefs={"collapsed": True, "dock_side": "right", "full_auto": True, "focus_mode": "focus"},
            _leave_timer_id=0, _resize_guard_until=time.monotonic() + 10.0,
        )
        with mock.patch.object(panel_modes, "sync_collapse_mode") as sm:
            panel_modes.handle_hover_enter(gp, fake_gdk, fake_glib, types.SimpleNamespace(detail=1))
            self.assertTrue(gp.hovering)
            self.assertFalse(gp.hover_expanded)
            panel_modes.handle_hover_leave(gp, fake_gdk, fake_glib, types.SimpleNamespace(detail=1, mode=0))
            self.assertEqual(len(scheduled), 1)
            scheduled[0]()
            self.assertFalse(gp.hovering)
            self.assertEqual(sm.call_count, 0)

        # T16: engine failure -> step_failed, overlay failure -> failed
        t16 = TaskTree()
        t16.apply_plan("Goal", ["One"])
        t16.apply_run_state("r1", [{"label": "Click", "state": "failed"}], 0, "failed", "no_effect", "One")
        stub = types.SimpleNamespace(tree=t16, stopped=False, confirm_pending=False, owner_offline=False, paused=False, auto_paused=False, last_activity_ts=time.monotonic())
        self.assertEqual(ps.effective_state(stub), "step_failed")
        t16.apply_status("failed", "gave up")
        self.assertEqual(ps.effective_state(stub), "failed")
        stub.owner_offline = True
        self.assertEqual(ps.effective_state(stub), "failed")  # failed beats offline
        t16.status = "thinking"
        self.assertEqual(ps.effective_state(stub), "offline")
        stub.paused, stub.auto_paused = True, True
        self.assertEqual(ps.effective_state(stub), "offline")  # offline beats takeover
        stub.owner_offline = False
        self.assertEqual(ps.effective_state(stub), "takeover")
        stub.confirm_pending = True
        self.assertEqual(ps.effective_state(stub), "approve")
        stub.stopped = True
        self.assertEqual(ps.effective_state(stub), "stopped")
        stub.stopped = stub.confirm_pending = stub.paused = False
        stub.last_activity_ts = time.monotonic() - 95.0
        self.assertEqual(ps.effective_state(stub), "idle")
        self.assertEqual(ps.format_confirm_reason("query matched `pay` (re-run with confirmed: true only if user authorized)"), "Flagged: contains “pay”")
        self.assertEqual(ps.close_tooltip_for("working"), "Hide panel. Automation continues")
        self.assertEqual(ps.close_tooltip_for("paused"), "Close and stop automation")

        # Full Auto never shows approval prompt; turning it off allows prompt
        class FakeLbl:
            def __init__(self): self.txt = ""
            def set_text(self, t): self.txt = t
        auto_p = types.SimpleNamespace(
            prefs={"full_auto": True, "collapsed": False}, confirm_pending=False, confirm_decision=None,
            paused=False, auto_paused=False, hover_expanded=False,
            confirm_bar={"lbl": FakeLbl(), "detail_lbl": FakeLbl()},
            apply_header=lambda: None,
        )
        panel_modes.set_confirm_prompt(auto_p, fake_glib, 'Click "Order"', "query matched `order`")
        self.assertFalse(auto_p.confirm_pending)
        self.assertTrue(auto_p.confirm_decision)
        auto_p.prefs["full_auto"] = False
        panel_modes.set_confirm_prompt(auto_p, fake_glib, 'Click "Order"', "query matched `order`")
        self.assertTrue(auto_p.confirm_pending)
        self.assertIsNone(auto_p.confirm_decision)
        self.assertEqual(auto_p.confirm_bar["detail_lbl"].txt, "Flagged: contains “order”")

    def test_css_parses_icons_load_and_pango_widths_fit_372px(self):
        import gi
        gi.require_version("Gtk", "3.0")
        gi.require_version("GdkPixbuf", "2.0")
        gi.require_version("Pango", "1.0")
        gi.require_version("PangoCairo", "1.0")
        from gi.repository import GdkPixbuf, Gtk, Pango, PangoCairo
        import panel_glyphs as pg
        import panel_state as ps

        errors = []
        prov = Gtk.CssProvider()
        prov.connect("parsing-error", lambda _p, _s, err: errors.append(err.message))
        prov.load_from_data(pt.PANEL_CSS)
        self.assertEqual(errors, [], f"CSS parse errors: {errors}")
        self.assertNotIn(b"__BRAND_LOGO_URI__", pt.PANEL_CSS)

        self.assertEqual(len(pg.ALL_GLYPHS), 18)
        steps_src = (Path(__file__).resolve().parent / "panel_steps.py").read_text(encoding="utf-8") + (Path(__file__).resolve().parent / "panel_step_rows.py").read_text(encoding="utf-8")
        self.assertNotIn("ds-spin", steps_src)
        self.assertNotIn("MOTION_BY_STATE", steps_src)
        for name in pg.ALL_GLYPHS:
            p = pg.icon_path(name)
            self.assertTrue(p.is_file(), f"missing {p}")
            pb = GdkPixbuf.Pixbuf.new_from_file_at_scale(str(p), 18, 18, True)
            self.assertGreater(pb.get_width(), 0)

        fmap = PangoCairo.font_map_get_default()
        ctx = fmap.create_context()

        def width_of(text: str, size_pt: float, weight: Pango.Weight) -> float:
            layout = Pango.Layout.new(ctx)
            fd = Pango.FontDescription.from_string("Ubuntu")
            fd.set_absolute_size(size_pt * Pango.SCALE)
            fd.set_weight(weight)
            layout.set_font_description(fd)
            layout.set_text(text, -1)
            return layout.get_pixel_size()[0]

        for st, spec in ps.STATE_SPEC.items():
            hw = width_of(spec["header"] + ("..." if spec["ell"] else ""), 15.0, Pango.Weight.SEMIBOLD)
            self.assertLessEqual(hw, 212, f"header too wide for {st}: {spec['header']} ({hw}px)")
            pw = width_of(spec["pill"], 14.0, Pango.Weight.SEMIBOLD)
            self.assertLessEqual(pw + 18 + 8 + 36, 188, f"pill too wide for {st}: {spec['pill']} ({pw}px)")

    def test_flat_runs_group_batches_and_track_active_index(self):
        tree = TaskTree()
        tree.apply_run_state("r1", [{"label": 'Click "Search"', "state": "done"}], 0, "done", None, None)
        tree.apply_run_state("r2", [], 0, "thinking", "Checking", None)
        tree.apply_run_state(
            "r3",
            [
                {"label": "Fill From", "state": "done"},
                {"label": "Fill To", "state": "active"},
                {"label": 'Click "Go"', "state": "pending"},
            ],
            1,
            "running",
            None,
            None,
        )
        items = tree.display_tasks()
        self.assertEqual(len(items), 2)
        self.assertEqual((items[0]["title"], items[0]["state"], items[0]["subtasks"]), ('Click "Search"', "done", []))
        self.assertEqual((items[1]["title"], items[1]["state"], len(items[1]["subtasks"])), ("Fill From", "active", 3))
        self.assertEqual(tree.active_task_idx, 1)
        self.assertEqual(tree.progress(), (2, 2))
        self.assertEqual(tree.summary(), "Task 2 of 2")
        self.assertEqual(tree.unique_counts(), (1, 2))

        # Two separate single-step batches with identical labels stay distinct
        dup = TaskTree()
        dup.apply_run_state("a", [{"label": 'Click "Next"', "state": "done"}], 0, "done", None, None)
        dup.apply_run_state("b", [{"label": 'Click "Next"', "state": "active"}], 0, "running", None, None)
        self.assertEqual((len(dup.display_tasks()), dup.unique_counts(), dup.active_task_idx, dup.summary()), (2, (1, 2), 1, "Step 2 of 2"))

    def test_step_list_autoscroll_ignores_layout_vadj_retries_and_settles(self):
        import types
        import panel_steps

        class FakeGlib:
            def __init__(self):
                self.next_id = 1
                self.idles = []
                self.timeouts = []
                self.removed = []

            def idle_add(self, fn, *args):
                sid = self.next_id
                self.next_id += 1
                self.idles.append((sid, fn, args))
                return sid

            def timeout_add(self, ms, fn, *args):
                sid = self.next_id
                self.next_id += 1
                self.timeouts.append((sid, ms, fn, args))
                return sid

            def source_remove(self, sid):
                self.removed.append(sid)

        class FakeAdj:
            def __init__(self, page_size=200.0, upper=800.0, val=0.0):
                self.page_size = page_size
                self.upper = upper
                self.val = val

            def get_page_size(self):
                return self.page_size

            def get_upper(self):
                return self.upper

            def get_value(self):
                return self.val

            def set_value(self, v):
                self.val = v

        class FakeWidget:
            def __init__(self, y, h):
                self.y = y
                self.h = h

            def get_allocation(self):
                return types.SimpleNamespace(y=self.y, height=self.h)

            def translate_coordinates(self, _box, _x, _y):
                return (0, self.y)

        glib = FakeGlib()
        adj = FakeAdj()
        sv = panel_steps.StepListView.__new__(panel_steps.StepListView)
        sv.glib = glib
        sv.box = object()
        sv.scroll = types.SimpleNamespace(get_vadjustment=lambda: adj)
        sv.last_scroll_key = (-1,)
        sv.last_user_scroll_ts = 0.0
        sv._prog_scroll = False
        sv._scrollbar_dragging = False
        sv._scroll_target = None
        sv._scroll_idle_id = 0
        sv._scroll_retry_id = 0
        sv._scroll_settle_id = 0
        sv.anim_id = 0

        # Layout/resize value-changed does NOT block auto-scroll
        sv._on_vadj_changed()
        self.assertEqual(sv.last_user_scroll_ts, 0.0)

        # Unallocated widget schedules retries and settle pass after revealer duration
        w = FakeWidget(y=500, h=0)
        sv._schedule_scroll(w, settle=True)
        self.assertEqual(len(glib.idles), 1)
        self.assertTrue(any(ms == panel_steps.ACCORDION_MS + 40 for _, ms, _, _ in glib.timeouts))
        _sid, idle_fn, idle_args = glib.idles.pop(0)
        idle_fn(*idle_args)
        self.assertTrue(any(ms == 40 for _, ms, _, _ in glib.timeouts))

        # Once allocated, settle/retry starts scroll animation
        w.h = 40
        retry_entry = next(t for t in glib.timeouts if t[1] == 40)
        retry_entry[2](*retry_entry[3])
        self.assertNotEqual(sv.anim_id, 0)

        # Real user scrollbar drag pauses auto-scroll and cancels active animation
        sv._on_vbar_press()
        self.assertTrue(sv._scrollbar_dragging)
        self.assertGreater(sv.last_user_scroll_ts, 0.0)
        self.assertEqual(sv.anim_id, 0)
        sv._on_vbar_release()
        self.assertFalse(sv._scrollbar_dragging)

    def test_listening_state_and_inbound_panel_controls(self):
        import types
        import panel_ctrl
        import panel_state

        self.assertIn("listening", panel_state.STATE_SPEC)
        self.assertIn("listening", panel_state.STOP_ALLOWED_STATES)
        self.assertFalse(pt.should_auto_quit("listening", 900.0, True, False, False))
        self.assertTrue(pt.should_auto_quit("listening", 1.0, False, False, False))

        stopped_called = []
        decided = []
        fake = types.SimpleNamespace(
            stopped=False,
            paused=False,
            auto_paused=False,
            steer=None,
            steer_open=False,
            confirm_pending=True,
            tree=TaskTree(),
            clear_confirm_prompt=lambda: setattr(fake, "confirm_pending", False),
            do_stop=lambda: (stopped_called.append(True), setattr(fake, "stopped", True)),
            decide_confirm=lambda allow: decided.append(allow),
        )
        self.assertIsNone(panel_ctrl.apply_state_cmd(fake, "pause", {"llm_text": "Paused by voice"}))
        self.assertTrue(fake.paused)
        self.assertIsNone(panel_ctrl.apply_state_cmd(fake, "steer", {"text": "click second"}))
        self.assertEqual(fake.steer, "click second")
        self.assertFalse(fake.paused)
        fake.confirm_pending = True
        self.assertIsNone(panel_ctrl.apply_state_cmd(fake, "confirm_decision", {"allow": "false"}))
        self.assertIsNone(panel_ctrl.apply_state_cmd(fake, "confirm_decision", {"allow": True}))
        self.assertEqual(decided, [False, True])
        self.assertEqual(panel_ctrl.apply_state_cmd(fake, "stop", {}), {"ok": True})
        self.assertEqual(stopped_called, [True])


if __name__ == "__main__":
    unittest.main()
