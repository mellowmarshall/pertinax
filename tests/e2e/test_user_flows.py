"""Real-binary end-to-end user-flow walks for Pertinax (Playbook §9 & §14).

Every test drives the compiled `pertinax` binary and real repo scripts over real
pipes, loopback TCP HTTP, and AF_UNIX sockets in isolated temporary directories.
"""

from __future__ import annotations

import json
import os
import selectors
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "panel"))

import panel_ctrl  # noqa: E402
from panel_ipc import PanelServer  # noqa: E402


def find_pertinax_bin() -> Path:
    candidates: list[Path] = []
    env_bin = os.environ.get("PERTINAX_BIN", "").strip()
    if env_bin:
        candidates.append(Path(env_bin))
    target_dir = os.environ.get("CARGO_TARGET_DIR", "").strip()
    if target_dir:
        candidates.append(Path(target_dir) / "debug" / "pertinax")
        candidates.append(Path(target_dir) / "release" / "pertinax")
    candidates.append(REPO_ROOT / "target" / "debug" / "pertinax")
    candidates.append(REPO_ROOT / "target" / "release" / "pertinax")
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise RuntimeError(
        "compiled pertinax binary not found; set PERTINAX_BIN or run `cargo build`"
    )


def free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def isolated_env(tmp: Path, bin_path: Path, **extra: str) -> dict[str, str]:
    home = tmp / "home"
    state = tmp / "state"
    runtime = tmp / "run"
    config = tmp / "config"
    ledger = tmp / "ledger"
    for d in (home, state, runtime, config, ledger):
        d.mkdir(parents=True, exist_ok=True)
    os.chmod(runtime, 0o700)
    env = os.environ.copy()
    for key in (
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "XAUTHORITY",
        "PERTINAX_VOICE_FALLBACK_URL",
        "PERTINAX_VOICE_FALLBACK_CMD",
        "PERTINAX_VOICE_FALLBACK_MODEL",
        "PERTINAX_VOICE_LLM_BIN",
        "PERTINAX_VOICE_LLM_MODEL",
        "PERTINAX_VOICE_LLM_EXTRA_ARGS",
        "PERTINAX_VOICE_LLM_STATUS",
        "PERTINAX_PANEL_SOCK",
        "PERTINAX_ALLOW_ORIGINS",
    ):
        env.pop(key, None)
    env.update(
        {
            "HOME": str(home),
            "XDG_STATE_HOME": str(state),
            "XDG_RUNTIME_DIR": str(runtime),
            "XDG_CONFIG_HOME": str(config),
            "PERTINAX_BIN": str(bin_path),
            "PERTINAX_LEDGER_DIR": str(ledger),
            "PERTINAX_BROWSE": "/nonexistent/pertinax-browse",
            "PERTINAX_GNOME_DESKTOP": "/nonexistent/pertinax-gnome-desktop",
            "PERTINAX_PANEL": "0",
            "PERTINAX_VOICE_PAUSE_SERVICE": "",
            "PERTINAX_VOICE_PICKER_SERVICE": "",
        }
    )
    env.update(extra)
    return env


def wait_until(pred: Any, timeout_s: float = 5.0, interval_s: float = 0.015) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(interval_s)
    return bool(pred())


def readline_timeout(stream: Any, timeout_s: float = 5.0) -> str:
    """Read one UTF-8 line from a pipe fd with a strict wall-clock deadline."""
    fd = stream.fileno()
    sel = selectors.DefaultSelector()
    sel.register(fd, selectors.EVENT_READ)
    buf = bytearray()
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline:
            rem = max(0.01, deadline - time.monotonic())
            if not sel.select(timeout=rem):
                break
            ch = os.read(fd, 1)
            if not ch:
                if not buf:
                    return ""
                raise TimeoutError(f"EOF after incomplete line ({len(buf)} bytes)")
            buf.extend(ch)
            if ch == b"\n":
                return buf.decode("utf-8", errors="replace")
        raise TimeoutError(
            f"timed out after {timeout_s:.1f}s waiting for newline ({len(buf)} partial bytes)"
        )
    finally:
        sel.close()


def terminate_proc(proc: subprocess.Popen[Any], timeout_s: float = 3.0) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=timeout_s)
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


class SelectorGlibBridge:
    """Minimal selectors-backed GLib watch loop for driving real PanelServer headless."""

    IO_IN = 1
    IO_HUP = 16
    IO_ERR = 8

    def __init__(self) -> None:
        self._sel = selectors.DefaultSelector()
        self._next_id = 1
        self._sources: dict[int, int] = {}
        self._stop = threading.Event()

    def io_add_watch(self, fd: int, _cond: int, cb: Any) -> int:
        wid = self._next_id
        self._next_id += 1
        self._sources[wid] = fd
        self._sel.register(fd, selectors.EVENT_READ, (wid, cb))
        return wid

    def source_remove(self, wid: int) -> bool:
        fd = self._sources.pop(wid, None)
        if fd is None:
            return False
        try:
            self._sel.unregister(fd)
        except (KeyError, ValueError):
            pass
        return True

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        while not self._stop.is_set():
            events = self._sel.select(timeout=0.05)
            for key, _mask in events:
                _wid, cb = key.data
                cb(key.fd, self.IO_IN)

    def close(self) -> None:
        self._stop.set()
        self._sel.close()


class TestPertinaxUserFlows(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pertinax_bin = find_pertinax_bin()

    def test_voice_launcher_real_binary_control_flow(self) -> None:
        """Real voice/pertinax-voice launcher + real pertinax voice control walk."""
        with tempfile.TemporaryDirectory(prefix="pertinax-e2e-voice-") as raw_tmp:
            tmp = Path(raw_tmp)
            status_file = tmp / "llm.status"
            env = isolated_env(
                tmp,
                self.pertinax_bin,
                PERTINAX_VOICE_LLM_STATUS=str(status_file),
            )
            launcher = REPO_ROOT / "voice" / "pertinax-voice"
            proc = subprocess.run(
                ["bash", str(launcher), "--stdin", "--no-panel", "--no-fallback"],
                input='stop\n{"type":"utterance","text":"stop"}\nexit voice mode\n',
                text=True,
                capture_output=True,
                env=env,
                timeout=15,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
            rows = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
            self.assertEqual(len(rows), 3, f"unexpected outcomes: {rows}")
            self.assertEqual(rows[0]["route"], "control")
            self.assertTrue(rows[0]["handled"])
            self.assertEqual(rows[0]["message"], "Stopped")
            self.assertEqual(rows[1]["route"], "control")
            self.assertTrue(rows[1]["handled"])
            self.assertEqual(rows[2]["route"], "control")
            self.assertTrue(rows[2].get("exit"))
            self.assertFalse(status_file.exists(), "launcher left status file behind")

    def test_voice_fallback_real_http_roundtrip(self) -> None:
        """Real pertinax voice binary -> real 127.0.0.1 HTTP fallback request/response."""
        captured: list[dict[str, Any]] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                captured.append(json.loads(body.decode("utf-8")))
                content = '```json\n{"steps":[],"reply":"Open a browser first"}\n```'
                payload = json.dumps(
                    {"choices": [{"message": {"content": content}}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory(prefix="pertinax-e2e-fb-") as raw_tmp:
                tmp = Path(raw_tmp)
                env = isolated_env(tmp, self.pertinax_bin)
                url = f"http://127.0.0.1:{port}/v1/chat/completions"
                proc = subprocess.run(
                    [
                        str(self.pertinax_bin),
                        "voice",
                        "--stdin",
                        "--no-panel",
                        "--fallback-url",
                        url,
                    ],
                    input="click send\nexit\n",
                    text=True,
                    capture_output=True,
                    env=env,
                    timeout=15,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
                rows = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
                self.assertEqual(len(rows), 2, f"unexpected rows: {rows}")
                self.assertEqual(rows[0]["route"], "llm_fallback")
                self.assertFalse(rows[0]["handled"])
                self.assertEqual(rows[0]["message"], "Open a browser first")
                self.assertTrue(rows[1].get("exit"))
                self.assertEqual(len(captured), 1)
                req = captured[0]
                self.assertEqual(req["messages"][0]["role"], "system")
                self.assertIn("Pertinax JSON steps", req["messages"][0]["content"])
                self.assertEqual(req["response_format"]["type"], "json_schema")
                user_payload = json.loads(req["messages"][1]["content"])
                self.assertEqual(user_payload["utterance"], "click send")
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=3)

    def test_voice_launcher_fail_fast_propagates_llm_error(self) -> None:
        """Real pertinax-voice + real pertinax llm-serve fail fast on bad GGUF before GPU."""
        with tempfile.TemporaryDirectory(prefix="pertinax-e2e-ff-") as raw_tmp:
            tmp = Path(raw_tmp)
            bad_gguf = tmp / "truncated.gguf"
            bad_gguf.write_bytes(b"GGUF" + b"\x00" * 60)
            llm_log = tmp / "llm.log"
            status_file = tmp / "llm.status"
            port = free_loopback_port()
            env = isolated_env(
                tmp,
                self.pertinax_bin,
                PERTINAX_VOICE_LLM_BIN="native",
                PERTINAX_VOICE_LLM_MODEL=str(bad_gguf),
                PERTINAX_VOICE_LLM_PORT=str(port),
                PERTINAX_VOICE_LLM_LOG=str(llm_log),
                PERTINAX_VOICE_LLM_STATUS=str(status_file),
                PERTINAX_VOICE_LLM_EXTRA_ARGS="--ignore-kfd-cap",
            )
            launcher = REPO_ROOT / "voice" / "pertinax-voice"
            t0 = time.monotonic()
            proc = subprocess.run(
                ["bash", str(launcher), "--stdin", "--no-panel"],
                input="click send\nexit\n",
                text=True,
                capture_output=True,
                env=env,
                timeout=15,
                check=False,
            )
            elapsed = time.monotonic() - t0
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
            self.assertLess(elapsed, 8.0, f"fail-fast took too long: {elapsed:.2f}s")
            rows = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
            self.assertEqual(len(rows), 2, f"unexpected rows: {rows}")
            self.assertEqual(rows[0]["route"], "llm_fallback")
            self.assertFalse(rows[0]["handled"])
            self.assertIn("gguf", rows[0]["message"].lower())
            self.assertTrue(rows[1].get("exit"))
            self.assertFalse(status_file.exists(), "launcher did not clean up LLM status file")

    def test_mcp_stdio_real_binary_protocol_and_ledger(self) -> None:
        """Real pertinax mcp JSON-RPC walk + persisted ledger verification via rsi mine."""
        with tempfile.TemporaryDirectory(prefix="pertinax-e2e-mcp-") as raw_tmp:
            tmp = Path(raw_tmp)
            env = isolated_env(tmp, self.pertinax_bin)
            proc = subprocess.Popen(
                [str(self.pertinax_bin), "mcp"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                env=env,
            )
            try:
                assert proc.stdin is not None and proc.stdout is not None

                def rpc(msg: dict[str, Any], expect_reply: bool = True) -> dict[str, Any] | None:
                    proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
                    proc.stdin.flush()
                    if not expect_reply:
                        return None
                    line = readline_timeout(proc.stdout, timeout_s=5.0)
                    self.assertTrue(line, "pertinax mcp closed stdout unexpectedly")
                    return json.loads(line)

                init = rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {},
                            "clientInfo": {"name": "e2e", "version": "1"},
                        },
                    }
                )
                assert init is not None
                self.assertEqual(init["result"]["serverInfo"]["name"], "pertinax")
                self.assertIn("tools", init["result"]["capabilities"])

                rpc({"jsonrpc": "2.0", "method": "notifications/initialized"}, expect_reply=False)

                listed = rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
                assert listed is not None
                names = {t["name"] for t in listed["result"]["tools"]}
                for expected in (
                    "web_run",
                    "web_resolve",
                    "web_overlay",
                    "web_feedback",
                    "computer_run",
                    "computer_observe",
                ):
                    self.assertIn(expected, names)

                fb = rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "web_feedback",
                            "arguments": {
                                "run_id": "e2e-run-1",
                                "step_index": 0,
                                "label": "correct",
                            },
                        },
                    }
                )
                assert fb is not None
                self.assertNotIn("error", fb)
                self.assertFalse(fb["result"].get("isError", False))

                bad = rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "web_overlay",
                            "arguments": {"state": "not-a-valid-state"},
                        },
                    }
                )
                assert bad is not None
                self.assertTrue(
                    "error" in bad or bad.get("result", {}).get("isError") is True,
                    f"invalid state was not rejected: {bad}",
                )

                still_alive = rpc({"jsonrpc": "2.0", "id": 5, "method": "tools/list", "params": {}})
                assert still_alive is not None
                self.assertGreaterEqual(len(still_alive["result"]["tools"]), 6)

                proc.stdin.close()
                rc = proc.wait(timeout=5)
                self.assertEqual(rc, 0, f"mcp exited {rc}")
            finally:
                terminate_proc(proc)

            ledger_files = list((tmp / "ledger").rglob("*.jsonl"))
            self.assertEqual(len(ledger_files), 1, f"expected 1 ledger file, got {ledger_files}")
            entries = [
                json.loads(line)
                for line in ledger_files[0].read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(entries), 1, f"unexpected ledger entries: {entries}")
            self.assertEqual(entries[0].get("run_id"), "e2e-run-1")
            self.assertEqual(entries[0].get("step_index"), 0)
            self.assertEqual(entries[0].get("label"), "correct")

            rsi_out = tmp / "rsi-out"
            mine = subprocess.run(
                [
                    str(self.pertinax_bin),
                    "rsi",
                    "mine",
                    "--ledger",
                    str(tmp / "ledger"),
                    "--out",
                    str(rsi_out),
                ],
                text=True,
                capture_output=True,
                env=env,
                timeout=10,
                check=False,
            )
            self.assertEqual(mine.returncode, 0, f"rsi mine stderr={mine.stderr}")
            failures_path = rsi_out / "failures.json"
            self.assertTrue(failures_path.is_file())
            report = json.loads(failures_path.read_text(encoding="utf-8"))
            self.assertEqual(report.get("feedback"), 1, f"unexpected mine report: {report}")

            bundles = subprocess.run(
                [
                    str(self.pertinax_bin),
                    "bundle",
                    "list",
                    "--bundles",
                    str(tmp / "bundles"),
                ],
                text=True,
                capture_output=True,
                env=env,
                timeout=10,
                check=False,
            )
            self.assertEqual(bundles.returncode, 0, f"bundle list stderr={bundles.stderr}")
            self.assertEqual(json.loads(bundles.stdout)["bundles"], [])

    def test_panel_overlay_real_binary_ipc_and_stop_latch(self) -> None:
        """Real pertinax overlay + pertinax voice IPC against real PanelServer + stop.json."""
        with tempfile.TemporaryDirectory(prefix="pertinax-e2e-panel-") as raw_tmp:
            tmp = Path(raw_tmp)
            sock_path = tmp / "run" / "pertinax" / "panel.sock"
            received: list[dict[str, Any]] = []
            owner: dict[str, Any] = {"pid": 0, "session_id": ""}
            bridge = SelectorGlibBridge()

            def handle(req: dict[str, Any]) -> dict[str, Any]:
                received.append(req)
                cmd = req.get("cmd")
                if cmd == "owner":
                    owner["pid"], owner["session_id"] = panel_ctrl.apply_owner_update(
                        req, owner["pid"], owner["session_id"]
                    )
                if cmd == "poll":
                    return {"ok": True, "paused": False, "stopped": False}
                return {"ok": True}

            server = PanelServer(sock_path, bridge, handle)
            server.start()
            loop_thread = threading.Thread(target=bridge.run, daemon=True)
            loop_thread.start()
            try:
                self.assertEqual(stat.S_IMODE(sock_path.stat().st_mode), 0o600)
                env = isolated_env(
                    tmp,
                    self.pertinax_bin,
                    PERTINAX_PANEL="1",
                    PERTINAX_PANEL_SOCK=str(sock_path),
                    DISPLAY=":99",
                )
                for state, text, step in (
                    ("listening", "Voice Ready", "Idle"),
                    ("active", "Clicking Send", "Click Send"),
                ):
                    before = len(received)
                    res = subprocess.run(
                        [
                            str(self.pertinax_bin),
                            "overlay",
                            "--state",
                            state,
                            "--text",
                            text,
                            "--step",
                            step,
                        ],
                        text=True,
                        capture_output=True,
                        env=env,
                        timeout=10,
                        check=False,
                    )
                    self.assertEqual(res.returncode, 0, f"overlay stderr={res.stderr}")
                    body = json.loads(res.stdout)
                    self.assertTrue(body["ok"])
                    self.assertTrue(body["panel"])
                    self.assertEqual(body["state"], state)
                    status_msgs = [m for m in received[before:] if m.get("cmd") == "status"]
                    self.assertEqual(len(status_msgs), 1, f"expected 1 status msg: {received[before:]}")
                    self.assertEqual(status_msgs[0].get("status"), state)
                    self.assertEqual(status_msgs[0].get("llm_text"), text)
                    self.assertEqual(status_msgs[0].get("active_step"), step)

                # Live pertinax voice with panel enabled -> durable stop.json blocks further updates.
                owner["pid"] = 0
                owner["session_id"] = ""
                voice_start = len(received)
                voice = subprocess.Popen(
                    [str(self.pertinax_bin), "voice", "--stdin"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=env,
                )
                try:
                    assert voice.stdin is not None and voice.stdout is not None
                    self.assertTrue(
                        wait_until(
                            lambda: owner["pid"] == voice.pid
                            and bool(owner["session_id"])
                            and any(
                                m.get("cmd") == "status" and m.get("status") == "listening"
                                for m in received[voice_start:]
                            )
                        ),
                        f"voice never completed panel init; received={received[voice_start:]}",
                    )
                    panel_ctrl.write_stop(sock_path, owner["session_id"], owner["pid"], None)
                    stop_file = panel_ctrl.stop_path(sock_path)
                    self.assertTrue(stop_file.is_file())
                    self.assertEqual(stat.S_IMODE(stop_file.stat().st_mode), 0o600)
                    before_count = len(received)

                    voice.stdin.write("stop\nexit\n")
                    voice.stdin.flush()
                    voice.stdin.close()
                    rc = voice.wait(timeout=10)
                    self.assertEqual(rc, 0)
                    after_cmds = [m.get("cmd") for m in received[before_count:]]
                    self.assertNotIn(
                        "status",
                        after_cmds,
                        f"panel received status update after stop.json latch: {after_cmds}",
                    )
                finally:
                    terminate_proc(voice)

                panel_ctrl.stop_path(sock_path).unlink(missing_ok=True)
                clear = subprocess.run(
                    [str(self.pertinax_bin), "overlay", "--state", "clear"],
                    text=True,
                    capture_output=True,
                    env=env,
                    timeout=10,
                    check=False,
                )
                self.assertEqual(clear.returncode, 0, f"clear stderr={clear.stderr}")
                self.assertIn("close", [m.get("cmd") for m in received])
            finally:
                bridge.stop()
                loop_thread.join(timeout=3)
                server.close()
                bridge.close()

    def test_panel_real_gtk3_xvfb_roundtrip(self) -> None:
        """Real GTK3 panel/pertinax_panel.py spawned by real pertinax overlay inside Xvfb."""
        self.assertIsNotNone(shutil.which("Xvfb"), "Xvfb must be installed (declared in ci.tools)")
        gi_probe = subprocess.run(
            [
                sys.executable,
                "-c",
                "import gi; gi.require_version('Gtk', '3.0'); from gi.repository import Gtk",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if gi_probe.returncode != 0:
            self.skipTest("PyGObject GTK3 unavailable on this host")

        with tempfile.TemporaryDirectory(prefix="pertinax-e2e-gtk-") as raw_tmp:
            tmp = Path(raw_tmp)
            read_fd, write_fd = os.pipe()
            xvfb = subprocess.Popen(
                [
                    "Xvfb",
                    "-displayfd",
                    str(write_fd),
                    "-screen",
                    "0",
                    "1280x720x24",
                    "-nolisten",
                    "tcp",
                ],
                pass_fds=(write_fd,),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            os.close(write_fd)
            try:
                raw_disp = b""
                sel = selectors.DefaultSelector()
                sel.register(read_fd, selectors.EVENT_READ)
                deadline = time.monotonic() + 5.0
                try:
                    while not raw_disp.endswith(b"\n") and time.monotonic() < deadline:
                        rem = max(0.01, deadline - time.monotonic())
                        if not sel.select(timeout=rem):
                            break
                        chunk = os.read(read_fd, 32)
                        if not chunk:
                            break
                        raw_disp += chunk
                finally:
                    sel.close()
                    os.close(read_fd)
                disp = f":{raw_disp.decode('ascii').strip()}"
                self.assertRegex(disp, r"^:\d+$", f"Xvfb failed to report display: {disp!r}")

                sock_path = tmp / "run" / "pertinax" / "panel.sock"
                env = isolated_env(
                    tmp,
                    self.pertinax_bin,
                    DISPLAY=disp,
                    PERTINAX_PANEL="1",
                    PERTINAX_PANEL_SOCK=str(sock_path),
                    PERTINAX_PANEL_BIN=str(REPO_ROOT / "panel" / "pertinax_panel.py"),
                )
                up = subprocess.run(
                    [
                        str(self.pertinax_bin),
                        "overlay",
                        "--state",
                        "listening",
                        "--text",
                        "GTK3 Live Walk",
                        "--step",
                        "Voice",
                    ],
                    text=True,
                    capture_output=True,
                    env=env,
                    timeout=10,
                    check=False,
                )
                self.assertEqual(up.returncode, 0, f"gtk overlay up stderr={up.stderr}")
                self.assertTrue(sock_path.exists(), "GTK3 panel did not bind panel.sock")
                self.assertEqual(stat.S_IMODE(sock_path.stat().st_mode), 0o600)

                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
                    cli.settimeout(3.0)
                    cli.connect(str(sock_path))
                    cli.sendall(b'{"cmd":"poll","peek":true}\n')
                    with cli.makefile("r", encoding="utf-8") as reader:
                        line = reader.readline()
                    self.assertTrue(line, "GTK3 panel closed poll connection without reply")
                    resp = json.loads(line)
                    self.assertTrue(resp.get("ok"))
                    self.assertFalse(resp.get("stopped"))

                down = subprocess.run(
                    [str(self.pertinax_bin), "overlay", "--state", "clear"],
                    text=True,
                    capture_output=True,
                    env=env,
                    timeout=10,
                    check=False,
                )
                self.assertEqual(down.returncode, 0, f"gtk overlay clear stderr={down.stderr}")
                self.assertTrue(
                    wait_until(lambda: not sock_path.exists(), timeout_s=4.0),
                    "GTK3 panel did not remove panel.sock after clear",
                )
            finally:
                terminate_proc(xvfb)

    def test_native_servers_cli_fail_closed(self) -> None:
        """Real pertinax llm-serve & picker-serve reject bad CLI args/bundles deterministically."""
        with tempfile.TemporaryDirectory(prefix="pertinax-e2e-srv-") as raw_tmp:
            tmp = Path(raw_tmp)
            env = isolated_env(tmp, self.pertinax_bin)
            dummy = tmp / "dummy.gguf"
            dummy.write_bytes(b"not-a-gguf")
            empty_bundle = tmp / "empty-bundle"
            empty_bundle.mkdir()
            empty_model = tmp / "empty-model"
            empty_model.mkdir()
            picker_sock = tmp / "picker.sock"

            bad_llm_cases = [
                (["llm-serve"], "--model"),
                (["llm-serve", "--model", str(dummy), "--port", "0"], "--port"),
                (["llm-serve", "--model", str(dummy), "--ctx", "0"], "--ctx"),
                (["llm-serve", "--model", str(dummy), "--ctx", "4096"], "--ctx"),
                (["llm-serve", "--model", str(dummy), "--max-tokens", "0"], "--max-tokens"),
                (["llm-serve", "--model", str(dummy), "--port"], "requires a value"),
            ]
            for argv, expected_err in bad_llm_cases:
                res = subprocess.run(
                    [str(self.pertinax_bin), *argv],
                    text=True,
                    capture_output=True,
                    env=env,
                    timeout=10,
                    check=False,
                )
                self.assertNotEqual(res.returncode, 0, f"expected fail for {argv}")
                self.assertIn(expected_err, res.stderr.lower(), f"argv={argv} stderr={res.stderr}")

            # Deterministic KFD-free picker-serve failure on empty bundle -> exact manifest.json error.
            res_picker = subprocess.run(
                [
                    str(self.pertinax_bin),
                    "picker-serve",
                    "--ignore-kfd-cap",
                    "--sock",
                    str(picker_sock),
                    "--bundle",
                    str(empty_bundle),
                    "--model-dir",
                    str(empty_model),
                ],
                text=True,
                capture_output=True,
                env=env,
                timeout=10,
                check=False,
            )
            self.assertNotEqual(res_picker.returncode, 0)
            self.assertIn("manifest.json", res_picker.stderr.lower(), f"stderr={res_picker.stderr}")
            self.assertFalse(picker_sock.exists(), "picker-serve left stale socket on init failure")

            # Valid manifest + set_config referencing missing weights -> exact weights error.
            bad_bundle = tmp / "bad-weights-bundle"
            bad_bundle.mkdir()
            (bad_bundle / "manifest.json").write_text(
                json.dumps(
                    {
                        "id": "e2e-bad-weights",
                        "created_ts_ms": 1,
                        "picker_model": "ettin-encoder-400m-set",
                        "picker_mode": "auto",
                        "weights_sha256": "0" * 64,
                        "serializer_version": 1,
                        "platt": {"a": -1.0, "b": 0.0},
                        "thresholds": {"tau_abs": 0.8, "tau_margin": 0.2, "tau_none": 0.2},
                        "eval_summary": {
                            "n": 0,
                            "labeled": 0,
                            "top1": 0.0,
                            "auto_accepted": 0,
                            "auto_accept_rate": 0.0,
                            "escalation_rate": 1.0,
                            "wrong_accepts": 0,
                            "wrong_accept_rate": 0.0,
                            "clopper_pearson_upper_95": 1.0,
                            "confirm_cases": 0,
                            "confirm_misses": 0,
                            "confirm_recall": 0.0,
                            "absent_cases": 0,
                            "absent_false_accept_rate": 0.0,
                        },
                        "adapter_file": "missing.safetensors",
                    }
                ),
                encoding="utf-8",
            )
            (bad_bundle / "set_config.json").write_text(
                json.dumps(
                    {
                        "base_model": "ettin-encoder-400m",
                        "pooling": "cls",
                        "max_length": 256,
                        "set_heads": 4,
                        "set_dim": 64,
                    }
                ),
                encoding="utf-8",
            )
            res_weights = subprocess.run(
                [
                    str(self.pertinax_bin),
                    "picker-serve",
                    "--ignore-kfd-cap",
                    "--sock",
                    str(picker_sock),
                    "--bundle",
                    str(bad_bundle),
                    "--model-dir",
                    str(empty_model),
                ],
                text=True,
                capture_output=True,
                env=env,
                timeout=10,
                check=False,
            )
            self.assertNotEqual(res_weights.returncode, 0)
            self.assertIn(
                "weights missing.safetensors",
                res_weights.stderr.lower(),
                f"stderr={res_weights.stderr}",
            )
            self.assertFalse(picker_sock.exists(), "picker-serve left stale socket on weights failure")


if __name__ == "__main__":
    unittest.main()
