import io
import json
import os
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voice_stt as stt


class TestVoiceStt(unittest.TestCase):
    def test_rms_and_vad_threshold(self):
        silence = b"\x00\x00" * 800
        self.assertEqual(stt.rms_s16(silence), 0.0)
        tone = struct.pack("<800h", *([1000] * 800))
        self.assertAlmostEqual(stt.rms_s16(tone), 1000.0, places=2)
        self.assertEqual(stt.vad_threshold(20.0, 180.0), 180.0)
        self.assertEqual(stt.vad_threshold(100.0, 180.0), 400.0)

    def test_noise_floor_does_not_run_away(self):
        noise = 60.0
        for _ in range(50):
            thresh = stt.vad_threshold(noise, 180.0)
            noise = stt.update_noise(noise, 500.0, thresh)
        self.assertEqual(noise, 60.0)

    def test_hallucination_filter(self):
        self.assertEqual(stt.suppress_hallucination("Thank you."), "")
        self.assertEqual(stt.suppress_hallucination("  you  "), "")
        self.assertEqual(stt.suppress_hallucination("click pricing"), "click pricing")

    def test_read_frame_reassembles_unbuffered_chunks_and_respects_stop(self):
        r_fd, w_fd = os.pipe()
        try:
            stopped = threading.Event()
            os.write(w_fd, b"abc")
            os.write(w_fd, b"defgh")
            data = stt.read_frame(r_fd, 8, stopped, timeout_s=1.0)
            self.assertEqual(data, b"abcdefgh")
            stopped.set()
            self.assertEqual(stt.read_frame(r_fd, 8, stopped, timeout_s=1.0), b"")
        finally:
            os.close(r_fd)
            os.close(w_fd)

    def test_safe_signal_proc_ignores_race_exit(self):
        fake = mock.Mock()
        fake.poll.return_value = None
        fake.send_signal.side_effect = ProcessLookupError()
        stt.safe_signal_proc(fake, signal.SIGINT)
        fake.send_signal.assert_called_once_with(signal.SIGINT)

    def test_main_emits_json_error_when_init_fails(self):
        buf = io.StringIO()
        with mock.patch.object(sys, "stdout", buf):
            rc = stt.main(["--lib", "/nonexistent/libtranscribe.so", "--model", "/nonexistent/model.gguf"])
        self.assertEqual(rc, 2)
        payload = json.loads(buf.getvalue().strip())
        self.assertEqual(payload["type"], "error")
        self.assertIn("STT init failed", payload["message"])

    def test_emit_handles_broken_pipe_and_main_skips_close_on_live_exception(self):
        broken = mock.Mock()
        broken.write.side_effect = BrokenPipeError()
        with mock.patch.object(sys, "stdout", broken):
            self.assertFalse(stt.emit({"type": "speech_start"}))

        fake_asr = mock.Mock()
        with (
            mock.patch.object(stt, "CpuTranscriber", return_value=fake_asr),
            mock.patch.object(stt, "run_live", side_effect=OSError("mic gone")),
            mock.patch.object(stt.os, "_exit", side_effect=SystemExit(1)) as mock_exit,
        ):
            with self.assertRaises(SystemExit):
                stt.main(["--lib", "/tmp/a.so", "--model", "/tmp/m.gguf"])
            fake_asr.close.assert_not_called()
            mock_exit.assert_called_once_with(1)

    def test_launcher_preserves_piped_stdin(self):
        launcher = Path(__file__).resolve().parent / "pertinax-voice"
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "pertinax"
            stub.write_text("#!/usr/bin/env bash\nprintf 'ARGS:%s\\n' \"$*\"\ncat\n")
            stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PERTINAX_BIN": str(stub),
            }
            proc = subprocess.run(
                [str(launcher), "--stdin", "--no-panel"],
                input="click login\nstop\n",
                text=True,
                capture_output=True,
                env=env,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(
                proc.stdout.splitlines(),
                ["ARGS:voice --stdin --no-panel", "click login", "stop"],
            )


if __name__ == "__main__":
    unittest.main()
