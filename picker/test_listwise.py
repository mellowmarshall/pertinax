from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch
from transformers import AutoTokenizer, ModernBertConfig, ModernBertModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candidate_norm import default_model_dir
from listwise_model import (
    ListwiseConfig,
    ListwiseModernBertPicker,
    format_query,
    load_listwise_bundle,
    pack_batch,
    save_listwise_bundle,
    score_listwise,
    strip_specials,
)


def _tiny_model(model_dir: Path) -> tuple[ListwiseModernBertPicker, object, tuple[str, ...]]:
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    specials = tuple(sorted((t for t in tok.all_special_tokens if t), key=len, reverse=True))
    mcfg = ModernBertConfig(
        vocab_size=50368,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        global_attn_every_n_layers=1,
        pad_token_id=tok.pad_token_id,
        cls_token_id=tok.cls_token_id,
        sep_token_id=tok.sep_token_id,
        attention_dropout=0.0,
    )
    enc = ModernBertModel(mcfg).float().eval()
    lcfg = ListwiseConfig(
        base_model=model_dir.name,
        hidden_size=64,
        head_layers=2,
        head_heads=4,
        head_ffn=128,
        head_dropout=0.0,
        max_cands_per_pass=8,
        max_seq_len=256,
    )
    return ListwiseModernBertPicker(enc, lcfg).float().eval(), tok, specials


class TestListwise(unittest.TestCase):
    def setUp(self) -> None:
        self.model_root = default_model_dir()
        self.base_dir = self.model_root / "ettin-reranker-400m-v1"
        if not self.base_dir.is_dir():
            self.skipTest("ettin-reranker-400m-v1 not present")
        torch.manual_seed(7)
        self.model, self.tok, self.specials = _tiny_model(self.base_dir)

    def test_format_query_and_special_sanitization(self) -> None:
        self.assertEqual(format_query("Save", "Billing", "click"), "[click] Save | Billing")
        self.assertEqual(format_query("Save | Billing", "Billing", "click"), "[click] Save | Billing")
        self.assertEqual(format_query("[op: CLICK] Goal", None, "click"), "[op: CLICK] Goal")
        self.assertEqual(format_query("[fill] Search", None, "fill"), "[fill] Search")
        dirty = "hello [CLS] world [SEP] [MASK] end"
        clean = strip_specials(dirty, self.specials)
        for sp in ("[CLS]", "[SEP]", "[MASK]"):
            self.assertNotIn(sp, clean)

    def test_rel_logits_match_listwise_softmax(self) -> None:
        cands = ["button | Save | Billing |  | ", "button | Cancel | Billing |  | ", "link | Home |  |  | "]
        probs, rel, p_none = score_listwise(
            self.model, "[click] Save | Billing", cands, self.tok, self.specials, torch.device("cpu"), use_triton=False
        )
        self.assertEqual(len(probs), 3)
        self.assertEqual(len(rel), 3)
        ref = torch.softmax(torch.tensor([0.0, *rel], dtype=torch.float32), dim=-1)
        self.assertAlmostEqual(p_none, float(ref[0].item()), places=5)
        for p, r in zip(probs, ref[1:].tolist()):
            self.assertAlmostEqual(p, r, places=5)

    def test_singleton_and_chunked_scoring(self) -> None:
        p1, r1, n1 = score_listwise(
            self.model, "[click] Save", ["button | Save |  |  | "], self.tok, self.specials, torch.device("cpu"), use_triton=False
        )
        self.assertEqual((len(p1), len(r1)), (1, 1))
        self.assertTrue(0.0 <= n1 <= 1.0 and math.isfinite(r1[0]))
        many = [f"button | Item {i} |  |  | " for i in range(14)]
        pm, rm, nm = score_listwise(
            self.model, "[click] Item 3", many, self.tok, self.specials, torch.device("cpu"), use_triton=False
        )
        self.assertEqual((len(pm), len(rm)), (14, 14))
        self.assertAlmostEqual(sum(pm) + nm, 1.0, places=4)

    def test_pack_batch_masks_and_sha_tamper_rejection(self) -> None:
        enc = pack_batch(
            ["[click] Save"],
            [["button | A |  |  | ", "button | B |  |  | "]],
            self.tok,
            self.specials,
            self.model.cfg,
        )
        self.assertEqual(int(enc["slot_mask"].sum().item()), 3)
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "tiny-listwise"
            save_listwise_bundle(bdir, self.model, self.base_dir, {"val_n": 10, "val_macro_top1": 0.5})
            m = json.loads((bdir / "manifest.json").read_text())
            self.assertEqual(m["picker_model"], "ettin-400m-listwise")
            w = bdir / "weights" / "model.safetensors"
            w.write_bytes(w.read_bytes() + b"\x00")
            with self.assertRaises(ValueError):
                load_listwise_bundle(bdir, self.model_root)

    def test_pick_service_request_verb_and_listwise_runner(self) -> None:
        import contextlib
        from listwise_serve import ListwiseRunner, is_listwise_bundle
        from pick_service import PickRequest

        req = PickRequest(query="Save", candidates=[{"id": "e1", "text": "button | Save |  |  | "}], verb="click")
        self.assertEqual(req.verb, "click")
        self.assertEqual(req.mode, "auto")
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "tiny-lw-serve"
            save_listwise_bundle(bdir, self.model, self.base_dir, {"val_n": 10, "val_macro_top1": 0.5})
            self.assertTrue(is_listwise_bundle(bdir))
            runner = ListwiseRunner.__new__(ListwiseRunner)
            runner.model = self.model
            runner.tok = self.tok
            runner.specials = self.specials
            runner.device = torch.device("cpu")
            runner.use_gpu = False
            runner.model_name = "ettin-400m-listwise"
            runner.gte_model = None
            probs, rel, p_none = runner.score(
                "Save", ["button | Save | Billing |  | ", "button | Cancel | Billing |  | "], "click", contextlib.nullcontext
            )
            self.assertEqual((len(probs), len(rel)), (2, 2))
            self.assertTrue(0.0 <= p_none <= 1.0)
            self.assertAlmostEqual(sum(probs) + p_none, 1.0, places=5)

    def test_encoder_lora_backward_merge_and_bundle_parity(self) -> None:
        from listwise_lora import LoRALinear, attach_encoder_lora, merge_and_detach_lora

        self.model.train()
        trainable_n = attach_encoder_lora(self.model, r=8, alpha=16.0, fp16_base=False)
        self.assertGreater(trainable_n, 0)
        self.assertIsInstance(self.model.encoder.layers[0].attn.Wqkv, LoRALinear)
        enc = pack_batch(
            ["[click] Save"],
            [["button | Save | Billing |  | ", "button | Cancel | Billing |  | "]],
            self.tok,
            self.specials,
            self.model.cfg,
        )
        lg = self.model(enc["input_ids"], enc["seq_lens"], enc["marker_pos"], enc["span_ids"], enc["slot_mask"], use_triton=False)
        loss = torch.nn.functional.cross_entropy(lg, torch.tensor([1]))
        loss.backward()
        with torch.no_grad():
            for p in self.model.parameters():
                if p.requires_grad and p.grad is not None:
                    p.add_(p.grad, alpha=-0.05)
        self.model.eval()
        with torch.no_grad():
            before = self.model(enc["input_ids"], enc["seq_lens"], enc["marker_pos"], enc["span_ids"], enc["slot_mask"], use_triton=False)
        merge_and_detach_lora(self.model)
        self.assertNotIsInstance(self.model.encoder.layers[0].attn.Wqkv, LoRALinear)
        with torch.no_grad():
            after = self.model(enc["input_ids"], enc["seq_lens"], enc["marker_pos"], enc["span_ids"], enc["slot_mask"], use_triton=False)
        diff = float((before - after).abs().max().item())
        self.assertLess(diff, 1e-4, f"merge diff={diff}")
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "tiny-lora-merged"
            save_listwise_bundle(bdir, self.model, self.base_dir, {"val_n": 2, "val_macro_top1": 1.0})
            self.assertTrue((bdir / "weights" / "model.safetensors").is_file())

    def test_hybrid_loader_blend_and_sha_tamper(self) -> None:
        import contextlib
        import safetensors.torch as st
        from transformers import AutoModelForSequenceClassification
        from bundle_integrity import file_sha256
        from listwise_model import HYBRID_MODEL_NAME
        from listwise_serve import ListwiseRunner, is_listwise_bundle

        gte_base = self.model_root / "gte-reranker-modernbert-base"
        if not gte_base.is_dir():
            self.skipTest("gte-reranker-modernbert-base not present")
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "tiny-hybrid"
            save_listwise_bundle(bdir, self.model, self.base_dir, {"val_n": 2, "val_macro_top1": 1.0})
            mpath = bdir / "manifest.json"
            os.chmod(mpath, 0o600)
            m = json.loads(mpath.read_text())
            m["picker_model"] = HYBRID_MODEL_NAME
            mpath.write_text(json.dumps(m))
            gte_ref = AutoModelForSequenceClassification.from_pretrained(str(gte_base), local_files_only=True).float()
            gte_w = bdir / "weights" / "gte.safetensors"
            st.save_file({k: v.detach().cpu().contiguous() for k, v in gte_ref.state_dict().items()}, str(gte_w))
            (bdir / "hybrid_config.json").write_text(
                json.dumps(
                    {
                        "listwise_weight": 0.6,
                        "gte_weight": 0.4,
                        "gte_base_model": "gte-reranker-modernbert-base",
                        "gte_file": "weights/gte.safetensors",
                        "gte_sha256": file_sha256(gte_w),
                    }
                )
            )
            from unittest.mock import patch
            self.assertTrue(is_listwise_bundle(bdir))
            with patch("listwise_serve.load_listwise_bundle", return_value=(self.model, self.tok, self.specials, "tiny-hybrid")):
                runner = ListwiseRunner(bdir, self.model_root, "cpu", False)
            self.assertEqual((runner.model_name, runner.bundle_mode), (HYBRID_MODEL_NAME, "hybrid"))
            cands = ["button | Save | Billing |  | ", "button | Cancel [SEP] [CLS] | Shipping |  | "]
            probs, rel, p_none = runner.score("Save [MASK]", cands, "click", contextlib.nullcontext)
            lw_rel, _ = runner._score_chunk_guarded("[click] Save [MASK]", cands, contextlib.nullcontext)
            gte_rel = runner._score_gte_guarded("Save [MASK]", cands, contextlib.nullcontext)
            for r, a, b in zip(rel, lw_rel, gte_rel):
                self.assertAlmostEqual(r, 0.6 * a + 0.4 * b, places=5)
            self.assertAlmostEqual(sum(probs) + p_none, 1.0, places=5)
            # Tamper GTE weights -> must refuse
            gte_w.write_bytes(gte_w.read_bytes() + b"\x00")
            with patch("listwise_serve.load_listwise_bundle", return_value=(self.model, self.tok, self.specials, "tiny-hybrid")):
                with self.assertRaises(ValueError):
                    ListwiseRunner(bdir, self.model_root, "cpu", False)


if __name__ == "__main__":
    unittest.main()
