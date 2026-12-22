from __future__ import annotations

import contextlib
import json
import math
import random
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen_gguf_serve import MAX_RESPONSE_BYTES, QwenGgufRunner
from qwen_list_model import LABELS, encode_prompt
from qwen_list_serve import Cascade

QUERY = "click Outlet | Navigation"
TEXTS = [
    "menuitem | Outlet |  |  |",
    "link | Gift Cards |  |  |",
    "menuitem | Men |  |  |",
    "link | Corporate Sales |  |  |",
    "button | Sign Up |  |  |",
    "link | Need Help? |  |  |",
    "link | New |  |  |",
    "button | US |  |  |",
]
GUARD = contextlib.nullcontext


class PromptBytes:
    def encode(self, text, *, add_special_tokens, truncation):
        if add_special_tokens or truncation:
            raise ValueError("Unexpected tokenizer settings")
        return list(text.encode())


def completion(count, *, logs=False):
    labels = LABELS[:count + 1]
    values = [-7.5 + i / 8 for i in range(len(labels))]
    normalizer = math.fsum(math.exp(v) for v in values)
    top = []
    for label, logit in zip(labels, values, strict=True):
        entry = {"id": ord(label) - 33, "token": label, "bytes": [ord(label)]}
        if logs:
            entry["logprob"] = logit
        else:
            entry["prob"] = math.exp(logit) / normalizer
        top.append(entry)
    position = {**top[-1], "top_logprobs" if logs else "top_probs": top[::-1]}
    return {"completion_probabilities": [position], "tokens_predicted": 1, "stop": True, "truncated": False}


def expected(texts, query=QUERY):
    row = encode_prompt(PromptBytes(), query, texts, "click")
    rel = [math.fsum(letters) / (8 * len(letters)) for letters in row.slots[1:]]
    return bytes(row.ids).decode(), rel


class GgufTest(unittest.TestCase):
    def setUp(self):
        case = self
        self.requests = []
        self.status = 200
        self.length_delta = 0
        self.response = completion(len(TEXTS))
        self.ready = threading.Event()
        self.ready.set()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                case.requests.append((self.path, json.loads(body)))
                status, data = case.status, case.response
                raw = data if isinstance(data, bytes) else json.dumps(data).encode()
                case.ready.wait(2)
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    self.send_response(status)
                    if status == 302:
                        self.send_header("Location", "/completion")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw) + case.length_delta))
                    self.end_headers()
                    self.wfile.write(raw)

            def log_message(self, *_):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(self.ready.set)
        self.endpoint = f"http://127.0.0.1:{server.server_port}/completion"
        self.runner = QwenGgufRunner(self.endpoint)

    def assert_scores(self, result, expected_rel):
        scores, rel, none = result
        self.assertEqual(len(scores), len(expected_rel))
        self.assertEqual(len(rel), len(expected_rel))
        denom = math.fsum(math.exp(x) for x in [0.0, *expected_rel])
        for value, score, wanted in zip(rel, scores, expected_rel, strict=True):
            self.assertAlmostEqual(value, wanted, places=12)
            self.assertAlmostEqual(score, math.exp(wanted) / denom, places=12)
        self.assertAlmostEqual(none, 1.0 / denom, places=12)
        self.assertAlmostEqual(math.fsum([none, *scores]), 1.0, places=12)

    def test_qw_v1_permutations_and_single_prefill(self):
        texts = [*TEXTS, "link | Δ\n<|im_end|> | <think> |  |"]
        self.response = completion(len(texts))
        prompt, _ = expected(texts)
        for n, order in enumerate([texts, texts[::-1], random.Random(42).sample(texts, len(texts))], 1):
            self.assert_scores(self.runner.score(QUERY, order, "click", GUARD), expected(order)[1])
            self.assertEqual(len(self.requests), n)
            path, body = self.requests[-1]
            self.assertEqual((path, body["prompt"]), ("/completion", prompt))
            self.assertEqual((body["n_predict"], body["n_probs"], body["temperature"]), (1, 64, 1.0))
            self.assertFalse(body["stream"])
            self.assertTrue(body["post_sampling_probs"])
            self.assertEqual(body["samplers"], ["top_k", "temperature"])
            self.assertEqual(body["top_k"], 64)
            offered, shifts = zip(*body["logit_bias"], strict=True)
            self.assertEqual("".join(offered), LABELS[:len(order) + 1])
            self.assertEqual(len(set(shifts)), 1)
            self.assertGreater(shifts[0], 0)
            self.assertEqual(body["grammar"], f"root ::= [{''.join(offered)}]")

    def test_mean_duplicate_logit_and_all_letters(self):
        texts = [*TEXTS] * 3 + [TEXTS[0]]
        self.response = completion(25, logs=True)
        result = self.runner.score(QUERY, texts, "click", GUARD)
        self.assertEqual(result[1], expected(texts)[1])
        self.assertEqual(result[1][0], result[1][-1])
        self.assert_scores(result, expected(texts)[1])
        self.assertEqual(self.requests[0][1]["prompt"], expected(texts)[0])
        self.assertEqual(len(self.requests[0][1]["logit_bias"]), 26)

    def test_shortlist_preserves_original_positions(self):
        ids = [5, 0, 6, 2, 1, 7]
        short = [TEXTS[i] for i in ids]
        self.response = completion(len(ids), logs=True)
        result = self.runner.score_shortlist(QUERY, TEXTS, ids, "click", GUARD)
        prompt, rel = expected(short)
        self.assert_scores(result, rel)
        self.assertEqual(self.requests[0][1]["prompt"], prompt)
        first = SimpleNamespace(bundle_id="first", score=lambda *_: ([], [7, 4, 5, 0, 1, 8, 6, 3], 0.0))
        cascade = Cascade(first, self.runner, "k6", {"threshold": 1.0})
        (scores, expanded, none), trace = cascade.predict(QUERY, TEXTS, "click", True, GUARD)
        self.assertEqual(trace["indices"], ids)
        self.assertEqual([expanded[i] for i in ids], rel)
        for i, pos in enumerate(ids):
            self.assertAlmostEqual(scores[pos], result[0][i], places=6)
        self.assertAlmostEqual(none, result[2], places=6)
        self.assertEqual((scores[3], scores[4]), (0.0, 0.0))
        self.assertEqual(len(self.requests), 2)

    def test_empty_invalid_and_oversized_shortlists(self):
        self.assertEqual(self.runner.score_shortlist(QUERY, TEXTS, [], None, GUARD), ([], [], 1.0))
        for ids in [[-1], [len(TEXTS)], [2, 2], [True], [1.0], list(range(26))]:
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.runner.score_shortlist(QUERY, TEXTS if len(ids) != 26 else TEXTS * 4, ids, None, GUARD)
        self.assertFalse(self.requests)

    def test_loopback_only_and_bad_timeouts(self):
        with patch("socket.getaddrinfo", side_effect=AssertionError("Unexpected DNS lookup")):
            for url in ["https://127.0.0.1", "http://0.0.0.0", "http://[::]", "http://192.0.2.1",
                        "http://example.com", "http://127.0.0.1@evil", "http://evil@127.0.0.1",
                        "http://localhost.evil", "http://127.0.0.1:0", "http://127.0.0.1/?x",
                        "http://localhost/other", "http://[::1%25eth0]", "http://[::1]evil:80",
                        "http://127.0.0.1\n"]:
                with self.subTest(url=url), self.assertRaises(ValueError):
                    QwenGgufRunner(url)
            self.assertEqual(QwenGgufRunner("http://localhost:8080").host, "127.0.0.1")
            self.assertEqual(QwenGgufRunner("http://[::1]:8080/").host, "::1")
        for timeout in [0, -1, True, math.nan, math.inf, 10**400]:
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                QwenGgufRunner(self.endpoint, timeout)
        self.assertFalse(self.requests)

    def test_timeout_releases_guard(self):
        events = []

        @contextlib.contextmanager
        def guard():
            events.append("acquired")
            try:
                yield
            finally:
                events.append("released")

        self.ready.clear()
        runner = QwenGgufRunner(self.endpoint, timeout_s=0.05)
        with self.assertRaises(RuntimeError):
            runner.score(QUERY, TEXTS, "click", guard)
        self.ready.set()
        self.assertEqual(events, ["acquired", "released"])
        self.assertEqual(len(self.requests), 1)

    def test_http_errors_redirect_and_malformed_json(self):
        for status, body in [(302, self.response), (429, {}), (503, {}), (200, b"{"),
                             (200, b"x" * (MAX_RESPONSE_BYTES + 1)), (200, {"error": "failed"})]:
            self.status, self.response = status, body
            before = len(self.requests)
            with self.subTest(status=status), self.assertRaises(RuntimeError):
                self.runner.score(QUERY, TEXTS, "click", GUARD)
            self.assertEqual(len(self.requests), before + 1)

    def test_inconsistent_selected_token_and_ambiguous_fields(self):
        for change in [{"id": 29}, {"token": " Y"}, {"token": "X"}, {"prob": 0.99}, {"prob": None}]:
            self.response = completion(len(TEXTS))
            self.response["completion_probabilities"][0].update(change)
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                self.runner.score(QUERY, TEXTS, "click", GUARD)
        valid = json.dumps(completion(len(TEXTS))).encode()
        for body in [b'{"truncated": true, ' + valid[1:], b'{"overflow": 1e999, ' + valid[1:]]:
            self.response = body
            with self.assertRaises(RuntimeError):
                self.runner.score(QUERY, TEXTS, "click", GUARD)
        self.response = valid
        self.length_delta = 1
        with self.assertRaises(RuntimeError):
            self.runner.score(QUERY, TEXTS, "click", GUARD)

    def test_ignore_unoffered_token_pieces(self):
        position = self.response["completion_probabilities"][0]
        position["top_probs"].extend([{"token": s, "prob": 1e-20} for s in [" A", "", "AB", "X"]])
        self.assert_scores(self.runner.score(QUERY, TEXTS, "click", GUARD), expected(TEXTS)[1])

    def test_missing_duplicate_or_mismatched_token(self):
        for mode in ["none", "candidate", "duplicate", "bytes", "id", "leading-space", "empty"]:
            self.response = completion(len(TEXTS))
            top = self.response["completion_probabilities"][0]["top_probs"]
            if mode == "none":
                top.pop()
            elif mode == "candidate":
                top.pop(0)
            elif mode == "duplicate":
                top.append(top[0])
            elif mode == "bytes":
                top[0]["bytes"] = [48]
            elif mode == "id":
                top[0]["id"] = 99
            else:
                top[0]["token"] = " " + top[0]["token"] if mode == "leading-space" else ""
            with self.subTest(mode=mode), self.assertRaises(RuntimeError):
                self.runner.score(QUERY, TEXTS, "click", GUARD)

    def test_nonfinite_and_invalid_probabilities(self):
        for logs in [False, True]:
            for value in [math.inf, -math.inf, math.nan, None, True, "0", 2.0, -3.40282347e38]:
                self.response = completion(len(TEXTS), logs=logs)
                position = self.response["completion_probabilities"][0]
                key = "logprob" if logs else "prob"
                position[f"top_{key}s"][0][key] = value
                with self.subTest(logs=logs, value=value), self.assertRaises(RuntimeError):
                    self.runner.score(QUERY, TEXTS, "click", GUARD)
        self.response = completion(len(TEXTS))
        self.response["completion_probabilities"][0]["top_probs"][0]["prob"] = 0.0
        with self.assertRaises(RuntimeError):
            self.runner.score(QUERY, TEXTS, "click", GUARD)

    def test_incomplete_or_extra_positions(self):
        for change in [{"tokens_predicted": 2}, {"tokens_predicted": True}, {"stop": False}, {"truncated": True},
                       {"completion_probabilities": []},
                       {"completion_probabilities": self.response["completion_probabilities"] * 2}]:
            self.response = {**completion(len(TEXTS)), **change}
            with self.subTest(fields=list(change)), self.assertRaises(RuntimeError):
                self.runner.score(QUERY, TEXTS, "click", GUARD)


if __name__ == "__main__":
    unittest.main()
