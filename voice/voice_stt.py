#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes as c
import json
import os
import queue
import re
import select
import signal
import struct
import subprocess
import sys
import threading
import time
import wave

os.environ["GGML_VK_DISABLE"] = "1"
os.environ["VK_ICD_FILENAMES"] = "/dev/null"

RATE = 16000
FRAME_MS = 50
FRAME_SAMPLES = RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * 2
PRE_ROLL_MS = 450
MIN_SPEECH_MS = 150
MAX_UTT_MS = 15000
DEFAULT_SILENCE_MS = 550
DEFAULT_MIN_RMS = 180.0
NOISE_MULT = 4.0
DEFAULT_THREADS = 6
DEFAULT_CHECK_S = 5.0
HALLUCINATIONS = {"", "you", "thank you", "thanks for watching", "bye", "thank you for watching"}

_EMIT_LOCK = threading.Lock()


def emit(obj: dict) -> bool:
    line = json.dumps(obj, ensure_ascii=True) + "\n"
    with _EMIT_LOCK:
        try:
            sys.stdout.write(line)
            sys.stdout.flush()
            return True
        except BrokenPipeError:
            return False


def rms_s16(frame: bytes) -> float:
    n = len(frame) // 2
    if not n:
        return 0.0
    samples = struct.unpack(f"<{n}h", frame)
    return (sum(x * x for x in samples) / n) ** 0.5


def vad_threshold(noise: float, min_rms: float) -> float:
    return max(noise * NOISE_MULT, min_rms)


def update_noise(noise: float, level: float, thresh: float) -> float:
    if level < noise:
        return 0.95 * noise + 0.05 * level
    if level < thresh:
        return 0.995 * noise + 0.005 * min(level, noise * 1.5 + 10.0)
    return noise


def suppress_hallucination(text: str) -> str:
    norm = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()
    return "" if norm in HALLUCINATIONS else text.strip()


def read_frame(fd: int, size: int, stopped: threading.Event, timeout_s: float = 3.0) -> bytes:
    buf = bytearray()
    deadline = time.monotonic() + timeout_s
    while len(buf) < size and not stopped.is_set():
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        try:
            ready, _, _ = select.select([fd], [], [], min(rem, 0.25))
        except (OSError, ValueError):
            break
        if not ready:
            continue
        try:
            chunk = os.read(fd, size - len(buf))
        except InterruptedError:
            continue
        except OSError:
            break
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def safe_signal_proc(proc: subprocess.Popen | None, sig: int) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.send_signal(sig)
    except (ProcessLookupError, OSError):
        pass


def resolve_audio_source(preferred: str = "") -> str:
    pref = preferred.strip()
    try:
        out = subprocess.run(["pw-dump"], capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            objs = json.loads(out.stdout)
            if isinstance(objs, list):
                available = set()
                default_src = ""
                for obj in objs:
                    if not isinstance(obj, dict):
                        continue
                    otype = obj.get("type")
                    if otype == "PipeWire:Interface:Node":
                        props = (obj.get("info") or {}).get("props") or {}
                        name = str(props.get("node.name") or "")
                        mc = str(props.get("media.class") or "")
                        dc = str(props.get("device.class") or "")
                        if name and not name.endswith(".monitor") and dc != "monitor" and (
                            mc == "Audio/Source" or mc.startswith("Audio/Source/") or mc == "Audio/Duplex"
                        ):
                            available.add(name)
                    elif otype == "PipeWire:Interface:Metadata":
                        props = obj.get("props") or (obj.get("info") or {}).get("props") or {}
                        if props.get("metadata.name") == "default":
                            for entry in obj.get("metadata") or []:
                                if isinstance(entry, dict) and entry.get("key") == "default.audio.source":
                                    val = entry.get("value")
                                    if isinstance(val, str):
                                        try:
                                            val = json.loads(val)
                                        except json.JSONDecodeError:
                                            default_src = val.strip()
                                            continue
                                    if isinstance(val, dict) and isinstance(val.get("name"), str):
                                        default_src = val["name"].strip()
                target = pref or default_src
                if target and target in available:
                    return target
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        pass
    try:
        target = pref
        if not target:
            r = subprocess.run(["pactl", "get-default-source"], capture_output=True, text=True, timeout=5)
            target = r.stdout.strip() if r.returncode == 0 else ""
        if target and not target.endswith(".monitor"):
            return target
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


class LoadParams(c.Structure):
    _fields_ = [("struct_size", c.c_uint64), ("backend", c.c_int), ("device", c.c_void_p)]


class SessionParams(c.Structure):
    _fields_ = [("struct_size", c.c_uint64), ("n_threads", c.c_int), ("kv_type", c.c_int), ("n_ctx", c.c_int32)]


class RunParams(c.Structure):
    _fields_ = [
        ("struct_size", c.c_uint64), ("task", c.c_int), ("timestamps", c.c_int),
        ("pnc", c.c_int), ("itn", c.c_int), ("diarize", c.c_int),
        ("language", c.c_char_p), ("target_language", c.c_char_p),
        ("keep_special_tags", c.c_bool), ("family", c.c_void_p), ("spec_k_drafts", c.c_int32),
    ]


class CpuTranscriber:
    def __init__(self, lib_path: str, model_path: str, threads: int = DEFAULT_THREADS) -> None:
        if not os.path.isfile(lib_path):
            raise FileNotFoundError(f"STT library not found: {lib_path}")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"STT model not found: {model_path}")
        self.model = c.c_void_p()
        self.session = c.c_void_p()
        self.lib = c.CDLL(lib_path)
        self._bind()
        self._check(self._init_backends())
        lp = LoadParams()
        self._load_params_init(c.byref(lp))
        lp.backend = 1
        try:
            self._check(self._model_load(os.fsencode(model_path), c.byref(lp), c.byref(self.model)))
            self.backend = (self._model_backend(self.model) or b"").decode("utf-8", errors="replace")
            if "cpu" not in self.backend.lower():
                raise RuntimeError(f"Expected CPU STT backend, got {self.backend}")
            sp = SessionParams()
            self._session_params_init(c.byref(sp))
            sp.n_threads = max(1, int(threads))
            self._check(self._session_init(self.model, c.byref(sp), c.byref(self.session)))
            self.run_params = RunParams()
            self._run_params_init(c.byref(self.run_params))
            self.run_params.language = b"en"
            self.model_name = os.path.basename(model_path)
        except Exception:
            self.close()
            raise

    def _bind(self) -> None:
        def b(name: str, res, *args):
            fn = getattr(self.lib, "transcribe_" + name)
            fn.restype, fn.argtypes = res, list(args)
            return fn

        self._init_backends = b("init_backends_default", c.c_int)
        self._load_params_init = b("model_load_params_init", None, c.POINTER(LoadParams))
        self._session_params_init = b("session_params_init", None, c.POINTER(SessionParams))
        self._model_load = b("model_load_file", c.c_int, c.c_char_p, c.POINTER(LoadParams), c.POINTER(c.c_void_p))
        self._model_backend = b("model_backend", c.c_char_p, c.c_void_p)
        self._session_init = b("session_init", c.c_int, c.c_void_p, c.POINTER(SessionParams), c.POINTER(c.c_void_p))
        self._run = b("run", c.c_int, c.c_void_p, c.POINTER(c.c_float), c.c_int, c.c_void_p)
        self._full_text = b("full_text", c.c_char_p, c.c_void_p)
        self._free_session = b("session_free", None, c.c_void_p)
        self._free_model = b("model_free", None, c.c_void_p)
        self._run_params_init = b("run_params_init", None, c.POINTER(RunParams))

    @staticmethod
    def _check(rc: int) -> None:
        if rc != 0:
            raise RuntimeError(f"transcribe.cpp returned status {rc}")

    def transcribe_pcm(self, pcm: bytes) -> tuple[str, int]:
        n = len(pcm) // 2
        if n <= 0:
            return ("", 0)
        try:
            import numpy as np

            arr = np.frombuffer(pcm[: n * 2], dtype="<i2").astype(np.float32) / 32768.0
            ptr = arr.ctypes.data_as(c.POINTER(c.c_float))
        except ImportError:
            samples = struct.unpack(f"<{n}h", pcm[: n * 2])
            arr = (c.c_float * n)(*(s / 32768.0 for s in samples))
            ptr = arr
        t0 = time.perf_counter()
        self._check(self._run(self.session, ptr, n, c.byref(self.run_params)))
        raw = (self._full_text(self.session) or b"").decode("utf-8", errors="replace").strip()
        ms = int(round((time.perf_counter() - t0) * 1000.0))
        return (suppress_hallucination(raw), ms)

    def close(self) -> None:
        if getattr(self, "session", None):
            self._free_session(self.session)
            self.session = c.c_void_p()
        if getattr(self, "model", None):
            self._free_model(self.model)
            self.model = c.c_void_p()


def transcribe_wav(asr: CpuTranscriber, wav_path: str) -> int:
    with wave.open(wav_path, "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != RATE:
            raise ValueError("WAV must be 16 kHz mono 16-bit PCM")
        pcm = wf.readframes(wf.getnframes())
    text, ms = asr.transcribe_pcm(pcm)
    emit({"type": "utterance", "text": text, "asr_ms": ms, "backend": asr.backend})
    return 0


def run_live(asr: CpuTranscriber, mic: str, silence_ms_limit: int, min_rms: float) -> tuple[int, bool]:
    stopped = threading.Event()
    rec_holder: list[subprocess.Popen | None] = [None]
    pending: queue.Queue[bytes] = queue.Queue(maxsize=16)

    def stop_handler(_sig, _frame) -> None:
        stopped.set()
        safe_signal_proc(rec_holder[0], signal.SIGINT)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop_handler)

    def open_mic() -> tuple[str, subprocess.Popen] | None:
        while not stopped.is_set():
            src = resolve_audio_source(mic)
            if src:
                proc = subprocess.Popen(
                    [
                        "pw-record", "--rate", str(RATE), "--channels", "1", "--format", "s16",
                        "--target", src, "--properties", '{"node.dont-reconnect":true}', "-",
                    ],
                    stdout=subprocess.PIPE,
                    bufsize=0,
                )
                rec_holder[0] = proc
                return (src, proc)
            stopped.wait(1.0)
        return None

    def close_mic() -> None:
        proc = rec_holder[0]
        rec_holder[0] = None
        if proc is None:
            return
        safe_signal_proc(proc, signal.SIGINT)
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
            proc.wait()

    def worker() -> None:
        while not stopped.is_set():
            try:
                pcm = pending.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                text, ms = asr.transcribe_pcm(pcm)
                if not emit({"type": "utterance", "text": text, "asr_ms": ms, "backend": asr.backend}):
                    stopped.set()
            except Exception as exc:
                if not emit({"type": "error", "message": f"STT error: {exc}"}):
                    stopped.set()
            finally:
                pending.task_done()

    opened = open_mic()
    if opened is None:
        return (0, True)
    current_src, proc = opened
    if not emit({"type": "ready", "backend": asr.backend, "model": asr.model_name, "source": current_src}):
        close_mic()
        return (0, True)
    t = threading.Thread(target=worker, daemon=True)
    t.start()
    noise = 60.0
    pre: list[bytes] = []
    utt: list[bytes] = []
    in_speech = False
    silence_ms = 0
    speech_ms = 0
    last_check = time.monotonic()
    pre_max = PRE_ROLL_MS // FRAME_MS
    try:
        while not stopped.is_set():
            if not in_speech and time.monotonic() - last_check >= DEFAULT_CHECK_S:
                last_check = time.monotonic()
                nxt = resolve_audio_source(mic)
                if nxt and nxt != current_src:
                    close_mic()
                    reopened = open_mic()
                    if reopened is None:
                        break
                    current_src, proc = reopened
                    pre, utt = [], []
                    continue
            assert proc.stdout is not None
            frame = read_frame(proc.stdout.fileno(), FRAME_BYTES, stopped, timeout_s=3.0)
            if len(frame) < FRAME_BYTES:
                if stopped.is_set():
                    break
                close_mic()
                stopped.wait(1.0)
                reopened = open_mic()
                if reopened is None:
                    break
                current_src, proc = reopened
                in_speech, pre, utt = False, [], []
                continue
            level = rms_s16(frame)
            thresh = vad_threshold(noise, min_rms)
            if not in_speech:
                noise = update_noise(noise, level, thresh)
                pre.append(frame)
                if len(pre) > pre_max:
                    pre = pre[-pre_max:]
                if level > thresh:
                    in_speech = True
                    utt = list(pre)
                    silence_ms = 0
                    speech_ms = FRAME_MS
                    if not emit({"type": "speech_start"}):
                        stopped.set()
                        break
            else:
                utt.append(frame)
                if level > thresh:
                    silence_ms = 0
                    speech_ms += FRAME_MS
                else:
                    silence_ms += FRAME_MS
                if silence_ms >= silence_ms_limit or len(utt) * FRAME_MS >= MAX_UTT_MS:
                    in_speech = False
                    keep_silence = min(pre_max, silence_ms // FRAME_MS)
                    pre = [] if (len(utt) * FRAME_MS >= MAX_UTT_MS or keep_silence <= 0) else utt[-keep_silence:]
                    if speech_ms >= MIN_SPEECH_MS:
                        try:
                            pending.put_nowait(b"".join(utt))
                        except queue.Full:
                            pass
                    utt = []
    finally:
        stopped.set()
        close_mic()
        t.join(timeout=1.5)
    return (0, not t.is_alive())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lib", default=os.environ.get("PERTINAX_VOICE_STT_LIB", ""))
    parser.add_argument("--model", default=os.environ.get("PERTINAX_VOICE_STT_MODEL", ""))
    parser.add_argument("--threads", type=int, default=int(os.environ.get("PERTINAX_VOICE_THREADS", str(DEFAULT_THREADS))))
    parser.add_argument("--silence-ms", type=int, default=int(os.environ.get("PERTINAX_VOICE_SILENCE_MS", str(DEFAULT_SILENCE_MS))))
    parser.add_argument("--min-rms", type=float, default=float(os.environ.get("PERTINAX_VOICE_MIN_RMS", str(DEFAULT_MIN_RMS))))
    parser.add_argument("--mic", default=os.environ.get("PERTINAX_VOICE_MIC", ""))
    parser.add_argument("--wav", default="")
    args = parser.parse_args(argv)
    if not args.lib or not args.model:
        emit({"type": "error", "message": "Set PERTINAX_VOICE_STT_LIB and PERTINAX_VOICE_STT_MODEL"})
        return 2
    try:
        asr = CpuTranscriber(args.lib, args.model, threads=args.threads)
    except Exception as exc:
        emit({"type": "error", "message": f"STT init failed: {exc}"})
        return 2
    if args.wav:
        try:
            return transcribe_wav(asr, args.wav)
        finally:
            asr.close()
    safe_to_close = False
    rc = 1
    try:
        rc, safe_to_close = run_live(asr, args.mic, args.silence_ms, args.min_rms)
    finally:
        if safe_to_close:
            asr.close()
        else:
            with _EMIT_LOCK:
                try:
                    sys.stdout.flush()
                except BrokenPipeError:
                    pass
            os._exit(rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
