"""Unit tests proving SetRunner.score_batch matches single-query SetRunner.score."""

from __future__ import annotations

import contextlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from fastapi.testclient import TestClient

_PICKER_DIR = Path(__file__).resolve().parent
if str(_PICKER_DIR) not in sys.path:
    sys.path.insert(0, str(_PICKER_DIR))

from pick_service import create_picker_app  # noqa: E402
from set_model import SetConfig, SetRerankerPicker  # noqa: E402
from set_serve import SetRunner  # noqa: E402


class _TinyTok:
    pad_token_id = 0

    def __call__(self, pairs, padding=False, truncation=True, max_length=64, split_special_tokens=True):
        ids = []
        for q, c in pairs:
            seq = [1 + (ord(ch) % 17) for ch in (q + "|" + c)][:max_length]
            ids.append(seq or [1])
        return {"input_ids": ids}


class _TinyEncoder(torch.nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, hidden)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


def _make_runner() -> SetRunner:
    torch.manual_seed(0)
    cfg = SetConfig(base_model="tiny", hidden_size=16, pooling="cls", max_length=32, set_dim=8, set_heads=2, set_layers=1, set_ffn=16, set_dropout=0.0)
    model = SetRerankerPicker(_TinyEncoder(), cfg).eval()
    runner = SetRunner.__new__(SetRunner)
    runner.model = model
    runner.tok = _TinyTok()
    runner.specials = ()
    runner.bundle_id = "tiny-batch-test"
    runner.device = torch.device("cpu")
    runner.use_gpu = False
    runner.tight_buckets = True
    runner.pairs_per_chunk = 8
    runner.model_name = "tiny-set"
    runner.bundle_mode = "set"
    return runner


class TestPickBatch(unittest.TestCase):
    def test_score_batch_matches_single_score_and_handles_empty_items(self) -> None:
        runner = _make_runner()
        guard = contextlib.nullcontext
        cands = ["button '7' region='Calc'", "button '+' region='Calc'", "button '5' region='Calc'"]
        items = [
            ("7", cands, "click"),
            ("empty", [], "click"),
            ("+", cands, "click"),
            ("5", cands[:2], "click"),
        ]
        batched = runner.score_batch(items, guard)
        self.assertEqual(len(batched), len(items))
        self.assertEqual(batched[1], ([], [], 1.0))

        for idx in (0, 2, 3):
            q, cs, v = items[idx]
            single = runner.score(q, cs, v, guard)
            for b_val, s_val in zip(batched[idx][0], single[0]):
                self.assertAlmostEqual(b_val, s_val, places=5)
            for b_val, s_val in zip(batched[idx][1], single[1]):
                self.assertAlmostEqual(b_val, s_val, places=5)
            self.assertAlmostEqual(batched[idx][2], single[2], places=5)

    def test_http_pick_batch_shared_candidates(self) -> None:
        runner = _make_runner()
        engine = SimpleNamespace(
            listwise=runner,
            primary_name=runner.model_name,
            loaded_models=[runner.model_name],
            bundle_id=runner.bundle_id,
            bundle_mode=runner.bundle_mode,
            use_gpu=False,
            device="cpu",
            last_error=None,
            _gpu_guard=contextlib.nullcontext,
        )
        client = TestClient(create_picker_app(engine))
        resp = client.post(
            "/v1/pick_batch",
            json={
                "candidates": [
                    {"id": "a", "text": "textbox 'Name'"},
                    {"id": "b", "text": "textbox 'Email'"},
                ],
                "queries": [
                    {"query": "Name", "verb": "fill"},
                    {"query": "Email", "verb": "fill"},
                ],
            },
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(len(body["results"]), 2)
        self.assertEqual(body["model"], "tiny-set")
        for item in body["results"]:
            self.assertEqual(len(item["scores"]), 2)
            self.assertEqual(len(item["logits"]), 2)

    def test_http_policy_endpoint(self) -> None:
        runner = _make_runner()
        with tempfile.TemporaryDirectory() as td:
            manifest = {"id": "tiny-batch-test", "listwise": {"temperature": 1.31}}
            (Path(td) / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            engine = SimpleNamespace(
                listwise=runner,
                primary_name=runner.model_name,
                loaded_models=[runner.model_name],
                bundle_id=runner.bundle_id,
                bundle_mode=runner.bundle_mode,
                bundle_dir=Path(td),
                use_gpu=False,
                device="cpu",
                last_error=None,
                _gpu_guard=contextlib.nullcontext,
            )
            client = TestClient(create_picker_app(engine))
            ok = client.get("/v1/policy")
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.json(), manifest)

            engine.bundle_dir = None
            missing = client.get("/v1/policy")
            self.assertEqual(missing.status_code, 404)
            self.assertEqual(missing.json(), {"error": "no_active_bundle"})


if __name__ == "__main__":
    unittest.main()
