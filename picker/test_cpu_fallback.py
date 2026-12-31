"""Unit tests for serve_picker KFD queue refusal CPU fallback."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

_PICKER_DIR = Path(__file__).resolve().parent
if str(_PICKER_DIR) not in sys.path:
    sys.path.insert(0, str(_PICKER_DIR))

import rocm_guard  # noqa: E402
import serve_picker  # noqa: E402


class CpuFallbackTests(unittest.TestCase):
    def test_check_desktop_queues_raises_typed_limit_error(self) -> None:
        with patch.object(rocm_guard, "inspect_kfd_queues", return_value=(10, {"1": 6, "2": 4})):
            with self.assertRaises(rocm_guard.KfdQueueLimitError):
                rocm_guard.check_desktop_queues()

    def test_falls_back_to_cpu_on_kfd_queue_refusal_and_caps_threads(self) -> None:
        sentinel = MagicMock(name="cpu_picker")
        calls: list[tuple[str, object]] = []

        def fake_engine(_lock, device: str, tunableop_csv=None):
            calls.append((device, tunableop_csv))
            if device != "cpu":
                raise rocm_guard.KfdQueueLimitError("limit exceeded")
            return sentinel

        with (
            patch.object(serve_picker, "PickerEngine", side_effect=fake_engine),
            patch.object(serve_picker.torch, "set_num_threads") as set_threads,
            patch.object(serve_picker.os, "cpu_count", return_value=16),
        ):
            got = serve_picker._start_picker("cuda:0", Path("/tmp/t.csv"), True)

        self.assertIs(got, sentinel)
        self.assertEqual(calls, [("cuda:0", Path("/tmp/t.csv")), ("cpu", None)])
        set_threads.assert_called_once_with(4)

    def test_does_not_fall_back_on_unrelated_error_or_when_disabled(self) -> None:
        with (
            patch.object(serve_picker, "PickerEngine", side_effect=RuntimeError("missing bundle")),
            patch.object(serve_picker.torch, "set_num_threads") as set_threads,
        ):
            with self.assertRaisesRegex(RuntimeError, "missing bundle"):
                serve_picker._start_picker("cuda:0", None, True)
            set_threads.assert_not_called()

        with (
            patch.object(
                serve_picker,
                "PickerEngine",
                side_effect=rocm_guard.KfdQueueLimitError("limit exceeded"),
            ),
            patch.object(serve_picker.torch, "set_num_threads") as set_threads,
        ):
            with self.assertRaises(rocm_guard.KfdQueueLimitError):
                serve_picker._start_picker("cuda:0", None, False)
            set_threads.assert_not_called()

    def test_main_respects_cpu_fallback_opt_out_and_skips_gpu_warmup_on_cpu(self) -> None:
        cpu_picker = MagicMock(use_gpu=False, bundle_id="b", loaded_models=["m"], device="cpu", backend="cpu_fp32", serve_dtype="fp32")
        with (
            patch.object(serve_picker, "_start_picker", return_value=cpu_picker) as start,
            patch.object(serve_picker, "pick_batch") as batch,
            patch.object(serve_picker, "create_picker_app", return_value=MagicMock()),
            patch.object(serve_picker, "_serve", new=MagicMock(return_value=None)),
            patch.object(serve_picker.asyncio, "run"),
            patch.dict(os.environ, {"PERTINAX_CPU_FALLBACK": "0"}, clear=False),
            patch.object(sys, "argv", ["serve_picker.py", "--sock", "/tmp/test.sock"]),
        ):
            self.assertEqual(serve_picker.main(), 0)
        start.assert_called_once_with("cuda:0", None, False)
        cpu_picker.warm.assert_called_once()
        cpu_picker.pick.assert_not_called()
        batch.assert_not_called()

        with (
            patch.object(serve_picker, "_start_picker", return_value=cpu_picker) as start,
            patch.object(serve_picker, "create_picker_app", return_value=MagicMock()),
            patch.object(serve_picker, "_serve", new=MagicMock(return_value=None)),
            patch.object(serve_picker.asyncio, "run"),
            patch.dict(os.environ, {"PERTINAX_CPU_FALLBACK": "1"}, clear=False),
            patch.object(sys, "argv", ["serve_picker.py", "--sock", "/tmp/test.sock", "--no-cpu-fallback"]),
        ):
            self.assertEqual(serve_picker.main(), 0)
        start.assert_called_once_with("cuda:0", None, False)


if __name__ == "__main__":
    unittest.main()
