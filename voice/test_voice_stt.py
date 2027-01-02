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

    def test_default_silence_ms_and_env_override_applies(self):
        self.assertEqual(stt.DEFAULT_SILENCE_MS, 550)
        fake_asr = mock.Mock()
        seen_silence = []

        def fake_live(_asr, _mic, silence_ms, _min_rms):
            seen_silence.append(silence_ms)
            return (0, True)

        with (
            mock.patch.object(stt, "CpuTranscriber", return_value=fake_asr),
            mock.patch.object(stt, "run_live", side_effect=fake_live),
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("PERTINAX_VOICE_SILENCE_MS", None)
            self.assertEqual(stt.main(["--lib", "/tmp/a.so", "--model", "/tmp/m.gguf"]), 0)
            os.environ["PERTINAX_VOICE_SILENCE_MS"] = "350"
            self.assertEqual(stt.main(["--lib", "/tmp/a.so", "--model", "/tmp/m.gguf"]), 0)
        self.assertEqual(seen_silence, [550, 350])

    def test_run_live_short_silence_keeps_intra_pause_and_prevents_preroll_bleed(self):
        frame_samples = stt.FRAME_SAMPLES
        silent = b"\x00\x00" * frame_samples
        burst1 = struct.pack(f"<{frame_samples}h", *([1001] * frame_samples))
        burst2 = struct.pack(f"<{frame_samples}h", *([2002] * frame_samples))
        stream_pcm = b"".join(
            [silent] * 4
            + [burst1] * 4
            + [silent] * 5
            + [burst1] * 4
            + [silent] * 7
            + [burst2] * 4
            + [silent] * 7
        )
        r_fd, w_fd = os.pipe()
        captured = []
        done_two = threading.Event()

        class FakeAsr:
            backend = "CPU"
            model_name = "parakeet-test"

            def transcribe_pcm(self, pcm: bytes) -> tuple[str, int]:
                captured.append(pcm)
                if len(captured) >= 2:
                    done_two.set()
                return (f"utt-{len(captured)}", 1)

        class FakeProc:
            def __init__(self, fd: int) -> None:
                self.stdout = os.fdopen(fd, "rb", buffering=0)
                self._done = False

            def poll(self):
                return 0 if self._done else None

            def send_signal(self, _sig) -> None:
                self._done = True

            def wait(self, timeout=None) -> int:
                self._done = True
                return 0

            def kill(self) -> None:
                self._done = True

        def write_pcm() -> None:
            try:
                view = memoryview(stream_pcm)
                off = 0
                while off < len(view):
                    n = os.write(w_fd, view[off : off + 4096])
                    if n <= 0:
                        break
                    off += n
            except OSError:
                pass
            finally:
                try:
                    os.close(w_fd)
                except OSError:
                    pass

        writer = threading.Thread(target=write_pcm, daemon=True)
        writer.start()
        fake_proc = FakeProc(r_fd)
        emitted = []

        def fake_emit(obj: dict) -> bool:
            emitted.append(obj)
            return True

        def fake_popen(*_args, **_kwargs):
            return fake_proc

        try:
            with (
                mock.patch.object(stt, "resolve_audio_source", return_value="test-mic"),
                mock.patch.object(stt.subprocess, "Popen", side_effect=fake_popen),
                mock.patch.object(stt, "emit", side_effect=fake_emit),
            ):
                orig_wait = threading.Event.wait

                def stop_on_eof(ev, timeout=None):
                    orig_wait(done_two, 2.0)
                    ev.set()
                    return True

                with mock.patch.object(stt.threading.Event, "wait", autospec=True, side_effect=stop_on_eof):
                    rc, safe = stt.run_live(FakeAsr(), "", silence_ms_limit=350, min_rms=180.0)
        finally:
            try:
                fake_proc.stdout.close()
            except OSError:
                pass
            writer.join(timeout=2.0)
            self.assertFalse(writer.is_alive())

        self.assertEqual((rc, safe), (0, True))
        self.assertEqual(len(captured), 2, emitted)
        utt1_samples = struct.unpack(f"<{len(captured[0]) // 2}h", captured[0])
        utt2_samples = struct.unpack(f"<{len(captured[1]) // 2}h", captured[1])
        self.assertIn(1001, utt1_samples)
        self.assertNotIn(2002, utt1_samples)
        self.assertIn(2002, utt2_samples)
        self.assertNotIn(1001, utt2_samples)
        leading_zeros = 0
        for s in utt2_samples:
            if s == 0:
                leading_zeros += 1
            else:
                break
        self.assertEqual(leading_zeros, 7 * frame_samples)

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

    def test_launcher_records_failed_llm_status_when_llm_exits(self):
        launcher = Path(__file__).resolve().parent / "pertinax-voice"
        with tempfile.TemporaryDirectory() as tmp:
            stub_pertinax = Path(tmp) / "pertinax"
            stub_pertinax.write_text(
                "#!/usr/bin/env bash\n"
                "for _ in $(seq 1 40); do\n"
                "  if [ -f \"${PERTINAX_VOICE_LLM_STATUS:-}\" ] && grep -q '^failed:' \"$PERTINAX_VOICE_LLM_STATUS\"; then\n"
                "    cat \"$PERTINAX_VOICE_LLM_STATUS\"\n"
                "    exit 0\n"
                "  fi\n"
                "  sleep 0.05\n"
                "done\n"
                "echo TIMEOUT\n"
                "exit 1\n"
            )
            stub_pertinax.chmod(stub_pertinax.stat().st_mode | stat.S_IXUSR)
            stub_llm = Path(tmp) / "llama-server"
            stub_llm.write_text("#!/usr/bin/env bash\nexit 42\n")
            stub_llm.chmod(stub_llm.stat().st_mode | stat.S_IXUSR)
            fake_model = Path(tmp) / "model.gguf"
            fake_model.write_bytes(b"GGUF")
            status_path = Path(tmp) / "llm.status"
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PERTINAX_BIN": str(stub_pertinax),
                "PERTINAX_VOICE_LLM_BIN": str(stub_llm),
                "PERTINAX_VOICE_LLM_MODEL": str(fake_model),
                "PERTINAX_VOICE_LLM_PORT": "18999",
                "PERTINAX_VOICE_LLM_LOG": str(Path(tmp) / "llm.log"),
                "PERTINAX_VOICE_LLM_STATUS": str(status_path),
            }
            proc = subprocess.run(
                [str(launcher), "--stdin", "--no-panel"],
                input="",
                text=True,
                capture_output=True,
                env=env,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("failed:local LLM exited (code 42)", proc.stdout)
            self.assertFalse(status_path.exists())

    def test_launcher_kills_stubborn_llm_child_and_preserves_custom_fallback_url(self):
        launcher = Path(__file__).resolve().parent / "pertinax-voice"
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "llm.pid"
            stub_llm = Path(tmp) / "llama-server"
            stub_llm.write_text(
                "#!/usr/bin/env bash\n"
                "trap '' TERM\n"
                f"echo $$ > {pid_file}\n"
                "while true; do sleep 0.2; done\n"
            )
            stub_llm.chmod(stub_llm.stat().st_mode | stat.S_IXUSR)
            stub_pertinax = Path(tmp) / "pertinax"
            stub_pertinax.write_text(
                "#!/usr/bin/env bash\n"
                f"for _ in $(seq 1 40); do [ -s {pid_file} ] && break; sleep 0.05; done\n"
                "exit 0\n"
            )
            stub_pertinax.chmod(stub_pertinax.stat().st_mode | stat.S_IXUSR)
            fake_model = Path(tmp) / "model.gguf"
            fake_model.write_bytes(b"GGUF")
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PERTINAX_BIN": str(stub_pertinax),
                "PERTINAX_VOICE_LLM_BIN": str(stub_llm),
                "PERTINAX_VOICE_LLM_MODEL": str(fake_model),
                "PERTINAX_VOICE_LLM_PORT": "18998",
                "PERTINAX_VOICE_LLM_LOG": str(Path(tmp) / "llm.log"),
            }
            proc = subprocess.run(
                [str(launcher), "--stdin", "--no-panel"],
                input="",
                text=True,
                capture_output=True,
                env=env,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            child_pid = int(pid_file.read_text().strip())
            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)

            stub_env_check = Path(tmp) / "pertinax_env"
            stub_env_check.write_text("#!/usr/bin/env bash\nprintf 'ST=%s\\n' \"${PERTINAX_VOICE_LLM_STATUS:-}\"\n")
            stub_env_check.chmod(stub_env_check.stat().st_mode | stat.S_IXUSR)
            env_custom = dict(env)
            env_custom["PERTINAX_BIN"] = str(stub_env_check)
            env_custom["PERTINAX_VOICE_FALLBACK_URL"] = "http://127.0.0.1:19999/v1/chat/completions"
            proc2 = subprocess.run(
                [str(launcher), "--stdin", "--no-panel"],
                input="",
                text=True,
                capture_output=True,
                env=env_custom,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc2.returncode, 0, proc2.stderr)
            self.assertEqual(proc2.stdout.strip(), "ST=")

            existing = Path(tmp) / "keep.txt"
            existing.write_text("precious\n")
            env_keep = dict(env)
            env_keep["PERTINAX_BIN"] = str(stub_env_check)
            env_keep["PERTINAX_VOICE_LLM_STATUS"] = str(existing)
            proc3 = subprocess.run(
                [str(launcher), "--stdin", "--no-panel"],
                input="",
                text=True,
                capture_output=True,
                env=env_keep,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc3.returncode, 0, proc3.stderr)
            self.assertEqual(proc3.stdout.strip(), "ST=")
            self.assertEqual(existing.read_text(), "precious\n")

    def test_launcher_dispatches_native_llm_serve_with_defaults_and_overrides(self):
        launcher = Path(__file__).resolve().parent / "pertinax-voice"
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / "capture.txt"
            pid_file = Path(tmp) / "native.pid"
            stub_pertinax = Path(tmp) / "pertinax"
            stub_pertinax.write_text(
                "#!/usr/bin/env bash\n"
                "if [ \"${1:-}\" = \"llm-serve\" ]; then\n"
                f"  echo $$ > {pid_file}\n"
                f"  printf 'Q=%s SDMA=%s ARGS=%s\\n' \"${{GPU_MAX_HW_QUEUES:-}}\" \"${{HSA_ENABLE_SDMA:-}}\" \"$*\" > {capture}\n"
                "  trap 'exit 0' TERM INT\n"
                "  while true; do sleep 0.1; done\n"
                "fi\n"
                f"for _ in $(seq 1 40); do [ -s {capture} ] && break; sleep 0.05; done\n"
                "printf 'URL=%s\\n' \"${PERTINAX_VOICE_FALLBACK_URL:-}\"\n"
            )
            stub_pertinax.chmod(stub_pertinax.stat().st_mode | stat.S_IXUSR)
            fake_model = Path(tmp) / "qwen4.gguf"
            fake_model.write_bytes(b"GGUF")
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PERTINAX_BIN": str(stub_pertinax),
                "PERTINAX_VOICE_LLM_BIN": str(stub_pertinax),
                "PERTINAX_VOICE_LLM_MODEL": str(fake_model),
                "PERTINAX_VOICE_LLM_PORT": "18997",
                "PERTINAX_VOICE_LLM_LOG": str(Path(tmp) / "native.log"),
                "PERTINAX_VOICE_LLM_EXTRA_ARGS": "--no-graphs",
            }
            proc = subprocess.run(
                [str(launcher), "--stdin", "--no-panel"],
                input="",
                text=True,
                capture_output=True,
                env=env,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), "URL=http://127.0.0.1:18997/v1/chat/completions")
            self.assertEqual(
                capture.read_text().strip(),
                f"Q=1 SDMA=0 ARGS=llm-serve --model {fake_model} --port 18997 --ctx 1536 --no-graphs",
            )
            child_pid = int(pid_file.read_text().strip())
            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)

            capture2 = Path(tmp) / "capture2.txt"
            custom_bin = Path(tmp) / "pertinax-custom"
            custom_bin.write_text(
                "#!/usr/bin/env bash\n"
                "if [ \"${1:-}\" = \"llm-serve\" ]; then\n"
                f"  printf 'Q=%s SDMA=%s ARGS=%s\\n' \"${{GPU_MAX_HW_QUEUES:-}}\" \"${{HSA_ENABLE_SDMA:-}}\" \"$*\" > {capture2}\n"
                "  printf 'pertinax: refusing GPU load: KFD cap exceeded\\r\\n   \\r\\n' >&2\n"
                "  exit 17\n"
                "fi\n"
                "for _ in $(seq 1 40); do\n"
                "  if [ -f \"${PERTINAX_VOICE_LLM_STATUS:-}\" ] && grep -q '^failed:' \"$PERTINAX_VOICE_LLM_STATUS\"; then\n"
                "    cat \"$PERTINAX_VOICE_LLM_STATUS\"\n"
                "    exit 0\n"
                "  fi\n"
                "  sleep 0.05\n"
                "done\n"
                "echo TIMEOUT\n"
                "exit 1\n"
            )
            custom_bin.chmod(custom_bin.stat().st_mode | stat.S_IXUSR)
            status_path = Path(tmp) / "native.status"
            env_native = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PERTINAX_BIN": str(custom_bin),
                "PERTINAX_VOICE_LLM_BIN": "native",
                "PERTINAX_VOICE_LLM_MODEL": str(fake_model),
                "PERTINAX_VOICE_LLM_PORT": "18996",
                "PERTINAX_VOICE_LLM_CTX": "2048",
                "PERTINAX_VOICE_LLM_HW_QUEUES": "2",
                "PERTINAX_VOICE_LLM_SDMA": "1",
                "PERTINAX_VOICE_LLM_LOG": str(Path(tmp) / "native2.log"),
                "PERTINAX_VOICE_LLM_STATUS": str(status_path),
            }
            proc2 = subprocess.run(
                [str(launcher), "--stdin", "--no-panel"],
                input="",
                text=True,
                capture_output=True,
                env=env_native,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc2.returncode, 0, proc2.stderr)
            self.assertIn("failed:local LLM exited (code 17): pertinax: refusing GPU load: KFD cap exceeded", proc2.stdout)
            self.assertFalse(status_path.exists())
            self.assertEqual(
                capture2.read_text().strip(),
                f"Q=2 SDMA=1 ARGS=llm-serve --model {fake_model} --port 18996 --ctx 2048",
            )

            missing_dir = Path(tmp) / "missing_bin"
            stub_check = Path(tmp) / "pertinax_check"
            stub_check.write_text("#!/usr/bin/env bash\nprintf 'URL=%s ST=%s\\n' \"${PERTINAX_VOICE_FALLBACK_URL:-}\" \"${PERTINAX_VOICE_LLM_STATUS:-}\"\n")
            stub_check.chmod(stub_check.stat().st_mode | stat.S_IXUSR)
            env_missing = {
                "PATH": f"{tmp}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                "PERTINAX_BIN": str(stub_check),
                "PERTINAX_VOICE_LLM_BIN": str(missing_dir / "pertinax"),
                "PERTINAX_VOICE_LLM_MODEL": str(fake_model),
                "PERTINAX_VOICE_LLM_PORT": "18995",
                "PERTINAX_VOICE_LLM_LOG": str(Path(tmp) / "missing.log"),
            }
            proc3 = subprocess.run(
                [str(launcher), "--stdin", "--no-panel"],
                input="",
                text=True,
                capture_output=True,
                env=env_missing,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc3.returncode, 0, proc3.stderr)
            self.assertEqual(proc3.stdout.strip(), "URL= ST=")

            dir_named_pertinax = Path(tmp) / "dir_guard" / "pertinax"
            dir_named_pertinax.mkdir(parents=True)
            env_dir = dict(env_missing)
            env_dir["PERTINAX_VOICE_LLM_BIN"] = str(dir_named_pertinax)
            proc_dir = subprocess.run(
                [str(launcher), "--stdin", "--no-panel"],
                input="",
                text=True,
                capture_output=True,
                env=env_dir,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc_dir.returncode, 0, proc_dir.stderr)
            self.assertEqual(proc_dir.stdout.strip(), "URL= ST=")

            path_dir = Path(tmp) / "path_bin"
            path_dir.mkdir()
            capture_path = Path(tmp) / "capture_path.txt"
            path_pertinax = path_dir / "pertinax"
            path_pertinax.write_text(
                "#!/usr/bin/env bash\n"
                "if [ \"${1:-}\" = \"llm-serve\" ]; then\n"
                f"  printf 'SRC=PATH Q=%s SDMA=%s ARGS=%s\\n' \"${{GPU_MAX_HW_QUEUES:-}}\" \"${{HSA_ENABLE_SDMA:-}}\" \"$*\" > {capture_path}\n"
                "  exit 0\n"
                "fi\n"
                "exit 0\n"
            )
            path_pertinax.chmod(path_pertinax.stat().st_mode | stat.S_IXUSR)
            voice_only = Path(tmp) / "voice_only_pertinax"
            voice_only.write_text(
                "#!/usr/bin/env bash\n"
                "if [ \"${1:-}\" = \"llm-serve\" ]; then\n"
                f"  echo WRONG_BIN > {capture_path}\n"
                "  exit 1\n"
                "fi\n"
                f"for _ in $(seq 1 40); do [ -s {capture_path} ] && break; sleep 0.05; done\n"
            )
            voice_only.chmod(voice_only.stat().st_mode | stat.S_IXUSR)
            env_path = {
                "PATH": f"{path_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                "PERTINAX_BIN": str(voice_only),
                "PERTINAX_VOICE_LLM_BIN": "pertinax",
                "PERTINAX_VOICE_LLM_MODEL": str(fake_model),
                "PERTINAX_VOICE_LLM_PORT": "18993",
                "PERTINAX_VOICE_LLM_LOG": str(Path(tmp) / "path.log"),
            }
            proc4 = subprocess.run(
                [str(launcher), "--stdin", "--no-panel"],
                input="",
                text=True,
                capture_output=True,
                env=env_path,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc4.returncode, 0, proc4.stderr)
            self.assertEqual(
                capture_path.read_text().strip(),
                f"SRC=PATH Q=1 SDMA=0 ARGS=llm-serve --model {fake_model} --port 18993 --ctx 1536",
            )

            capture_bare_native = Path(tmp) / "capture_bare_native.txt"
            bare_dir = Path(tmp) / "bare_bin"
            bare_dir.mkdir()
            bare_bin = bare_dir / "pertinax-alt"
            bare_bin.write_text(
                "#!/usr/bin/env bash\n"
                "if [ \"${1:-}\" = \"llm-serve\" ]; then\n"
                f"  printf 'BARE=1 ARGS=%s\\n' \"$*\" > {capture_bare_native}\n"
                "  exit 0\n"
                "fi\n"
                f"for _ in $(seq 1 40); do [ -s {capture_bare_native} ] && break; sleep 0.05; done\n"
            )
            bare_bin.chmod(bare_bin.stat().st_mode | stat.S_IXUSR)
            env_bare_native = {
                "PATH": f"{bare_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                "PERTINAX_BIN": "pertinax-alt",
                "PERTINAX_VOICE_LLM_BIN": "native",
                "PERTINAX_VOICE_LLM_MODEL": str(fake_model),
                "PERTINAX_VOICE_LLM_PORT": "18991",
                "PERTINAX_VOICE_LLM_LOG": str(Path(tmp) / "bare_native.log"),
            }
            proc_bare = subprocess.run(
                [str(launcher), "--stdin", "--no-panel"],
                input="",
                text=True,
                capture_output=True,
                env=env_bare_native,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc_bare.returncode, 0, proc_bare.stderr)
            self.assertEqual(
                capture_bare_native.read_text().strip(),
                f"BARE=1 ARGS=llm-serve --model {fake_model} --port 18991 --ctx 1536",
            )

            stubborn_pid = Path(tmp) / "stubborn_native.pid"
            stubborn_status = Path(tmp) / "stubborn_native.status"
            stubborn_native = Path(tmp) / "pertinax_stubborn_dir" / "pertinax"
            stubborn_native.parent.mkdir()
            stubborn_native.write_text(
                "#!/usr/bin/env bash\n"
                "if [ \"${1:-}\" = \"llm-serve\" ]; then\n"
                "  trap '' TERM\n"
                f"  echo $$ > {stubborn_pid}\n"
                "  while true; do sleep 0.2; done\n"
                "fi\n"
                f"for _ in $(seq 1 40); do [ -s {stubborn_pid} ] && break; sleep 0.05; done\n"
                "exit 0\n"
            )
            stubborn_native.chmod(stubborn_native.stat().st_mode | stat.S_IXUSR)
            env_stubborn = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PERTINAX_BIN": str(stubborn_native),
                "PERTINAX_VOICE_LLM_BIN": str(stubborn_native),
                "PERTINAX_VOICE_LLM_MODEL": str(fake_model),
                "PERTINAX_VOICE_LLM_PORT": "18990",
                "PERTINAX_VOICE_LLM_LOG": str(Path(tmp) / "stubborn.log"),
                "PERTINAX_VOICE_LLM_STATUS": str(stubborn_status),
            }
            proc_stubborn = subprocess.run(
                [str(launcher), "--stdin", "--no-panel"],
                input="",
                text=True,
                capture_output=True,
                env=env_stubborn,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc_stubborn.returncode, 0, proc_stubborn.stderr)
            self.assertFalse(stubborn_status.exists())
            with self.assertRaises(ProcessLookupError):
                os.kill(int(stubborn_pid.read_text().strip()), 0)

            capture_llama = Path(tmp) / "capture_llama.txt"
            stub_llama = Path(tmp) / "llama-server"
            stub_llama.write_text(
                "#!/usr/bin/env bash\n"
                f"printf 'Q=%s SDMA=%s ARGS=%s\\n' \"${{GPU_MAX_HW_QUEUES:-}}\" \"${{HSA_ENABLE_SDMA:-}}\" \"$*\" > {capture_llama}\n"
                "exit 0\n"
            )
            stub_llama.chmod(stub_llama.stat().st_mode | stat.S_IXUSR)
            stub_wait = Path(tmp) / "wait_pertinax"
            stub_wait.write_text(
                "#!/usr/bin/env bash\n"
                f"for _ in $(seq 1 40); do [ -s {capture_llama} ] && break; sleep 0.05; done\n"
            )
            stub_wait.chmod(stub_wait.stat().st_mode | stat.S_IXUSR)
            env_llama = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PERTINAX_BIN": str(stub_wait),
                "PERTINAX_VOICE_LLM_BIN": str(stub_llama),
                "PERTINAX_VOICE_LLM_MODEL": str(fake_model),
                "PERTINAX_VOICE_LLM_PORT": "18992",
                "PERTINAX_VOICE_LLM_LOG": str(Path(tmp) / "llama.log"),
            }
            proc5 = subprocess.run(
                [str(launcher), "--stdin", "--no-panel"],
                input="",
                text=True,
                capture_output=True,
                env=env_llama,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc5.returncode, 0, proc5.stderr)
            self.assertEqual(
                capture_llama.read_text().strip(),
                f"Q=2 SDMA=1 ARGS=-m {fake_model} --host 127.0.0.1 --port 18992 -ngl 99 -c 4096 -np 1 -sps 0.1 -fa on --cache-type-k q8_0 --cache-type-v q8_0 --no-reasoning-preserve --no-webui",
            )

            # Existing shared log/status directories keep their original mode (never chmod 700'd).
            shared_dir = Path(tmp) / "shared_dir"
            shared_dir.mkdir(mode=0o755)
            os.chmod(shared_dir, 0o755)
            shared_log = shared_dir / "voice.log"
            shared_status = shared_dir / "voice.status"
            env_shared = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PERTINAX_BIN": str(stub_wait),
                "PERTINAX_VOICE_LLM_BIN": str(stub_llama),
                "PERTINAX_VOICE_LLM_MODEL": str(fake_model),
                "PERTINAX_VOICE_LLM_PORT": "18993",
                "PERTINAX_VOICE_LLM_LOG": str(shared_log),
                "PERTINAX_VOICE_LLM_STATUS": str(shared_status),
            }
            proc6 = subprocess.run(
                [str(launcher), "--stdin", "--no-panel"],
                input="",
                text=True,
                capture_output=True,
                env=env_shared,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc6.returncode, 0, proc6.stderr)
            self.assertEqual(stat.S_IMODE(shared_dir.stat().st_mode), 0o755)
            self.assertFalse(shared_status.exists())

            # Newly created nested log/status dirs get mode 0o700 without touching existing parents.
            new_nested = shared_dir / "private_sub" / "logs"
            env_new = dict(env_shared)
            env_new["PERTINAX_VOICE_LLM_PORT"] = "18994"
            env_new["PERTINAX_VOICE_LLM_LOG"] = str(new_nested / "voice.log")
            env_new["PERTINAX_VOICE_LLM_STATUS"] = str(new_nested / "voice.status")
            proc7 = subprocess.run(
                [str(launcher), "--stdin", "--no-panel"],
                input="",
                text=True,
                capture_output=True,
                env=env_new,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc7.returncode, 0, proc7.stderr)
            self.assertEqual(stat.S_IMODE(shared_dir.stat().st_mode), 0o755)
            self.assertEqual(stat.S_IMODE((shared_dir / "private_sub").stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(new_nested.stat().st_mode), 0o700)


if __name__ == "__main__":
    unittest.main()
