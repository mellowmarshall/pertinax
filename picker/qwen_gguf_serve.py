from __future__ import annotations

import contextlib
import http.client
import ipaddress
import json
import math
import socket
import threading
import time
from typing import Any
from urllib.parse import urlsplit

from qwen_list_model import LABELS, QWEN_LIST_MODEL_NAME, encode_prompt
from qwen_list_serve import Guard, QwenListRunner, Result

MAX_RESPONSE_BYTES = 256 * 1024
N_PROBS = 64
LETTER_BIAS = 64.0
QWEN_LETTER_IDS = {label: ord(label) - ord("A") + 32 for label in LABELS}
LLAMA_ZERO_LOGPROB = -(2 - 2**-23) * 2**127


class _Prompt:
    text: str

    def encode(self, text: str, *, add_special_tokens: bool, truncation: bool) -> list[int]:
        if add_special_tokens or truncation:
            raise RuntimeError("Unexpected qw-v1 tokenizer settings")
        self.text = text
        return []


def _loopback(endpoint: str) -> tuple[str, int]:
    if not isinstance(endpoint, str) or any(ord(c) <= 32 or ord(c) >= 127 for c in endpoint):
        raise ValueError("Expected a loopback HTTP endpoint")
    url = urlsplit(endpoint)
    if (url.scheme != "http" or url.path not in {"", "/", "/completion"}
            or not url.hostname or url.username is not None or url.netloc.endswith(":")
            or any(c in endpoint for c in "?#%\\")):
        raise ValueError("Expected a loopback HTTP /completion endpoint")
    host = "127.0.0.1" if url.hostname == "localhost" else url.hostname
    address = ipaddress.ip_address(host)
    port = url.port if url.port is not None else 80
    name = f"[{url.hostname}]" if address.version == 6 else url.hostname
    if not address.is_loopback or port == 0 or url.netloc.lower() not in {name, f"{name}:{port}"}:
        raise ValueError("Expected a loopback address and a valid port")
    return str(address), port


def _payload(prompt: str, labels: str) -> bytes:
    return json.dumps({
        "prompt": prompt,
        "n_predict": 1,
        "n_probs": N_PROBS,
        "stream": False,
        "cache_prompt": False,
        "post_sampling_probs": True,
        "samplers": ["top_k", "temperature"],
        "top_k": N_PROBS,
        "temperature": 1.0,
        "mirostat": 0,
        "grammar": f"root ::= [{labels}]",
        "logit_bias": [[label, LETTER_BIAS] for label in labels],
        "response_fields": ["completion_probabilities", "stop", "truncated", "tokens_predicted"],
    }, ensure_ascii=False).encode("utf-8")


def _abort(sock: socket.socket) -> None:
    with contextlib.suppress(OSError):
        sock.shutdown(socket.SHUT_RDWR)


def _post(host: str, port: int, timeout: float, body: bytes) -> bytes:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    deadline = time.monotonic() + timeout
    try:
        conn.connect()
        remaining = deadline - time.monotonic()
        if remaining <= 0 or conn.sock is None:
            raise TimeoutError
        timer = threading.Timer(remaining, _abort, (conn.sock,))
        timer.start()
        try:
            conn.request("POST", "/completion", body, {"Content-Type": "application/json"})
            with conn.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(f"llama-server HTTP status {response.status}")
                length = response.length
                if length is not None and length > MAX_RESPONSE_BYTES:
                    raise RuntimeError("Oversized llama-server response")
                data = response.read(MAX_RESPONSE_BYTES + 1)
                if len(data) > MAX_RESPONSE_BYTES or (length is not None and len(data) != length):
                    raise RuntimeError("Invalid llama-server response length")
                if time.monotonic() >= deadline:
                    raise TimeoutError
                return data
        finally:
            timer.cancel()
            timer.join()
    except (OSError, http.client.HTTPException, OverflowError) as exc:
        raise RuntimeError("llama-server request failed or timed out") from exc
    finally:
        conn.close()


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return fields


def _check_identity(item: dict[str, Any], label: str) -> None:
    token_id = item.get("id", QWEN_LETTER_IDS[label])
    if (type(token_id) is not int or token_id != QWEN_LETTER_IDS[label]
            or item.get("bytes", [ord(label)]) != [ord(label)]):
        raise ValueError("Incorrect Qwen token identity")


def _log_score(entry: dict[str, Any], use_probs: bool) -> float:
    value = entry["prob" if use_probs else "logprob"]
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Invalid token probability")
    if use_probs:
        if not 0 < value <= 1:
            raise ValueError("Invalid token probability")
        return math.log(value)
    if not LLAMA_ZERO_LOGPROB < value <= 0:
        raise ValueError("Invalid token log probability")
    return float(value)


def _offered_logits(data: bytes, labels: str) -> list[float]:
    try:
        result = json.loads(data, parse_float=_finite, parse_constant=_finite, object_pairs_hook=_unique_fields)
        if not isinstance(result, dict) or "error" in result:
            raise ValueError("Invalid completion")
        predicted = result.get("tokens_predicted", 1)
        if (result.get("truncated", False) is not False or result.get("stop", True) is not True
                or type(predicted) is not int or predicted != 1):
            raise ValueError("Incomplete or truncated completion")
        positions = result["completion_probabilities"]
        if not isinstance(positions, list) or len(positions) != 1 or not isinstance(positions[0], dict):
            raise ValueError("Expected one token position")
        position = positions[0]
        use_probs = "top_probs" in position
        if use_probs == ("top_logprobs" in position):
            raise ValueError("Invalid probability format")
        top = position["top_probs" if use_probs else "top_logprobs"]
        if not isinstance(top, list) or len(top) > N_PROBS:
            raise ValueError("Invalid token list")
        offered = set(labels)
        logits = {}
        for item in top:
            if not isinstance(item, dict) or not isinstance(item.get("token"), str):
                raise ValueError("Invalid token")
            logit = _log_score(item, use_probs)
            token = item["token"]
            if token not in offered:
                continue
            if token in logits:
                raise ValueError("Ambiguous Qwen token")
            _check_identity(item, token)
            logits[token] = logit
        if logits.keys() != offered:
            raise ValueError("Missing offered Qwen token")
        if "token" in position:
            selected = position["token"]
            if selected not in offered:
                raise ValueError("Sampled token violates the offered grammar")
            _check_identity(position, selected)
            if ("prob" in position or "logprob" in position) and not math.isclose(
                _log_score(position, use_probs), logits[selected], abs_tol=1e-6,
            ):
                raise ValueError("Inconsistent sampled token probability")
        return [logits[label] for label in labels]
    except (KeyError, ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise RuntimeError("Invalid llama-server token probabilities") from exc


class QwenGgufRunner(QwenListRunner):
    def __init__(
        self, endpoint: str = "http://127.0.0.1:9931/completion", timeout_s: float = 1.0,
        bundle_id: str = "local-qw-v1-gguf",
    ) -> None:
        if type(timeout_s) not in (float, int) or not 0 < timeout_s <= threading.TIMEOUT_MAX:
            raise ValueError("Expected a finite positive timeout")
        self.host, self.port = _loopback(endpoint)
        self.timeout_s = float(timeout_s)
        self.model_name = QWEN_LIST_MODEL_NAME
        self.bundle_mode = "qwen_gguf"
        self.bundle_id = bundle_id
        self.use_gpu = False

    def score(self, query: str, cand_texts: list[str], verb: str | None, guard: Guard) -> Result:
        if not cand_texts:
            return [], [], 1.0
        prompt = _Prompt()
        row = encode_prompt(prompt, query, cand_texts, verb)
        labels = LABELS[:len(row.slots)]
        body = _payload(prompt.text, labels)
        with guard():
            data = _post(self.host, self.port, self.timeout_s, body)
        logits = _offered_logits(data, labels)
        rel = [math.fsum(logits[i] for i in slots) / len(slots) - logits[0] for slots in row.slots[1:]]
        if not all(map(math.isfinite, rel)):
            raise RuntimeError("Non-finite Qwen list logits")
        peak = max(0.0, max(rel))
        weights = [math.exp(x - peak) for x in (0.0, *rel)]
        total = math.fsum(weights)
        return [w / total for w in weights[1:]], rel, weights[0] / total
