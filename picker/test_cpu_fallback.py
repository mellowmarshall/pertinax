"""Unit tests for serve_picker KFD queue refusal CPU fallback."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import serve_picker


class CpuFallbackTests(unittest.TestCase):
    def test_falls_back_to_cpu_on_kfd_queue_refusal(self) -> None:
        sentinel = MagicMock(name="cpu_picker")
        calls: list[tuple[str, object]] = []

        def fake_engine(_lock, device: str, tunableop_csv=None):
            calls.append((device, tunableop_csv))
            if device != "cpu":
                raise RuntimeError("Refusing ROCm startup with 10 active KFD queues (limit 4)")
            return sentinel

        with patch.object(serve_picker, "PickerEngine", side_effect=fake_engine):
            got = serve_picker._start_picker("cuda:0", "/tmp/t.csv", True)

        self.assertIs(got, sentinel)
        self.assertEqual(calls, [("cuda:0", "/tmp/t.csv"), ("cpu", None)])

    def test_does_not_fall_back_on_unrelated_error_or_when_disabled(self) -> None:
        with patch.object(serve_picker, "PickerEngine", side_effect=RuntimeError("missing bundle")):
            with self.assertRaisesRegex(RuntimeError, "missing bundle"):
                serve_picker._start_picker("cuda:0", None, True)

        with patch.object(
            serve_picker,
            "PickerEngine",
            side_effect=RuntimeError("Refusing ROCm startup with 10 active KFD queues (limit 4)"),
        ):
            with self.assertRaisesRegex(RuntimeError, "active KFD queues"):
                serve_picker._start_picker("cuda:0", None, False)


if __name__ == "__main__":
    unittest.main()
