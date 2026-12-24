from __future__ import annotations

import contextlib
import json
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, ModernBertConfig, ModernBertModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candidate_norm import default_model_dir
from rocm_guard import safe_geglu
from set_model import (
    SetConfig,
    SetRerankerPicker,
    chunk_ends,
    format_pairs,
    load_set_bundle,
    load_tokenizer,
    save_set_bundle,
)
from set_serve import SetRunner
from triton_geglu import has_triton_geglu, triton_safe_geglu


def _tok_dir() -> Path:
    return default_model_dir() / "ettin-reranker-400m-v1"


def _tiny_cfg(tok) -> ModernBertConfig:
    return ModernBertConfig(
        vocab_size=50368, num_hidden_layers=2, hidden_size=32, intermediate_size=64,
        num_attention_heads=4, max_position_embeddings=256, global_attn_every_n_layers=2,
        local_attention=16, pad_token_id=int(tok.pad_token_id), cls_token_id=int(tok.cls_token_id),
        sep_token_id=int(tok.sep_token_id), bos_token_id=int(tok.cls_token_id),
        eos_token_id=int(tok.sep_token_id), attention_dropout=0.0, mlp_dropout=0.0, embedding_dropout=0.0,
    )


class TestPerfOpts(unittest.TestCase):
    def test_load_set_bundle_config_only_base_and_integrity(self) -> None:
        if not _tok_dir().is_dir():
            self.skipTest("ettin tokenizer unavailable")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models = root / "models"
            base = models / "ettin-reranker-400m-v1"
            base.mkdir(parents=True)
            tok = load_tokenizer(str(_tok_dir()))
            cfg = _tiny_cfg(tok)
            cfg.save_pretrained(str(base))
            tok.save_pretrained(str(base))
            self.assertFalse(any(base.glob("*.safetensors")))

            torch.manual_seed(0)
            enc = AutoModel.from_config(cfg).float()
            scfg = SetConfig(base_model=base.name, hidden_size=32, set_dim=16, set_heads=2, set_layers=1, set_ffn=32)
            model = SetRerankerPicker(enc, scfg).float().eval()
            bdir = save_set_bundle(root / "cfg-only-set", model, {"val_n": 1})

            reloaded, _, _, bid = load_set_bundle(bdir, models)
            self.assertEqual(bid, "cfg-only-set")
            ids = torch.randint(1, 100, (2, 12))
            mask = torch.ones((2, 12), dtype=torch.long)
            with torch.inference_mode():
                a = model([(ids, mask)], torch.arange(2), [2])[0]
                b = reloaded([(ids, mask)], torch.arange(2), [2])[0]
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)

            with open(bdir / "weights" / "model.safetensors", "ab") as f:
                f.write(b"\x00")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_set_bundle(bdir, models)

    def test_rank_single_set_matches_general_path(self) -> None:
        torch.manual_seed(1)
        cfg = SetConfig(hidden_size=16, set_dim=16, set_heads=2, set_layers=1, set_ffn=32)
        model = SetRerankerPicker(torch.nn.Identity(), cfg).float().eval()
        torch.nn.init.normal_(model.delta.weight, std=0.2)
        pooled = torch.randn(5, 16)
        with torch.inference_mode():
            fast_l, fast_m, fast_b = model.rank(pooled, [5])
            pad_l, pad_m, pad_b = model.rank(torch.cat([pooled, torch.zeros(1, 16)], dim=0), [5, 1])
        torch.testing.assert_close(fast_l[0], pad_l[0], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(fast_b, pad_b[:5], atol=1e-6, rtol=1e-6)
        self.assertTrue(bool(fast_m.all()) and fast_m.shape == (1, 6))
        self.assertTrue(torch.equal(fast_m[0], pad_m[0]))

    def test_chunk_ends_shortcut_matches_dp(self) -> None:
        rng = random.Random(42)
        for _ in range(100):
            n = rng.randint(1, 40)
            lens = sorted(rng.randint(8, 200) for _ in range(n))
            if lens[-1] * n - sum(lens) < 256:
                self.assertEqual(chunk_ends(lens, 64, None, True), [n])
        long_lens = [10] * 10 + [60] * 10
        self.assertGreater(len(chunk_ends(long_lens, 64, None, True)), 1)

    def test_score_batch_shared_candidate_hoist_matches_single(self) -> None:
        if not _tok_dir().is_dir():
            self.skipTest("ettin tokenizer unavailable")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models = root / "models"
            base = models / "ettin-reranker-400m-v1"
            base.mkdir(parents=True)
            tok = load_tokenizer(str(_tok_dir()))
            cfg = _tiny_cfg(tok)
            cfg.save_pretrained(str(base))
            tok.save_pretrained(str(base))
            torch.manual_seed(3)
            scfg = SetConfig(base_model=base.name, hidden_size=32, set_dim=16, set_heads=2, set_layers=1, set_ffn=32)
            model = SetRerankerPicker(AutoModel.from_config(cfg).float(), scfg).float().eval()
            bdir = save_set_bundle(root / "hoist-set", model, {"val_n": 1})
            runner = SetRunner(bdir, models, "cpu", use_gpu=False)
            cands = ["button | Save | Billing |  | ", "button | Cancel | Billing |  | ", "link | Help | Billing |  | "]
            items = [("Save", cands, "click"), ("Cancel", cands, None), ("Help", cands, "click")]
            batched = runner.score_batch(items, contextlib.nullcontext)
            for (q, c, v), (_, rel_b, none_b) in zip(items, batched):
                _, rel_s, none_s = runner.score(q, c, v, contextlib.nullcontext)
                torch.testing.assert_close(torch.tensor(rel_b), torch.tensor(rel_s), atol=1e-5, rtol=1e-5)
                self.assertAlmostEqual(none_b, none_s, places=5)

    @unittest.skipUnless(torch.cuda.is_available() and has_triton_geglu(), "CUDA/ROCm + Triton required")
    def test_triton_safe_geglu_matches_reference_fp16_and_bf16(self) -> None:
        torch.manual_seed(0)
        for dtype, tol in ((torch.float16, 1e-2), (torch.bfloat16, 5e-2)):
            wi = torch.randn(32, 5248, device="cuda:0", dtype=dtype)
            if dtype == torch.float16:
                wi[0, 0] = 300.0
                wi[0, 2624] = 300.0
                wi[0, 1] = 300.0
                wi[0, 2625] = -300.0
            with torch.inference_mode():
                got = triton_safe_geglu(wi)
                ref = safe_geglu(wi, F.gelu)
                # Compute pure PyTorch reference without routing through Triton
                a, b = wi.chunk(2, dim=-1)
                prod = F.gelu(a.float()) * b.float()
                if dtype == torch.float16:
                    prod = prod.clamp(-60000.0, 60000.0)
                exact = prod.to(dtype)
            self.assertTrue(torch.isfinite(got).all())
            self.assertEqual(got.dtype, dtype)
            torch.testing.assert_close(got, exact, atol=tol, rtol=1e-2)
            torch.testing.assert_close(ref, got, atol=0.0, rtol=0.0)
            if dtype == torch.float16:
                self.assertEqual(float(got[0, 0]), 60000.0)
                self.assertEqual(float(got[0, 1]), -60000.0)

    @unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, "NVIDIA CUDA required")
    def test_cuda_sdpa_fast_mask_matches_eager_and_blocks_padding(self) -> None:
        torch.manual_seed(0)
        cfg = ModernBertConfig(
            vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, local_attention=16, layer_types=["full_attention", "sliding_attention"],
            pad_token_id=0, attention_dropout=0.0, mlp_dropout=0.0, embedding_dropout=0.0,
        )
        ref = ModernBertModel(cfg).float().eval()
        ref.config._attn_implementation = "eager"
        fast = ModernBertModel(cfg).float().eval()
        fast.load_state_dict(ref.state_dict())
        fast.config._attn_implementation = "sdpa"
        for l in fast.layers:
            l.attn.config._attn_implementation = "sdpa"
        fast.to("cuda:0")
        scfg = SetConfig(hidden_size=32, set_dim=16, set_heads=2, set_layers=1, set_ffn=32)
        sr = SetRerankerPicker(fast, scfg).float().to("cuda:0").eval()

        # Case 1: seq_len <= local_radius + 1 (16 <= 9 is False; test seq_len=8 <= 9 padded & unpadded)
        ids_a = torch.randint(1, 100, (2, 8))
        ids_b = ids_a.clone()
        ids_b[0, 5:] = 99
        mask_pad = torch.ones((2, 8), dtype=torch.long)
        mask_pad[0, 5:] = 0
        mask_full = torch.ones((2, 8), dtype=torch.long)
        with torch.inference_mode():
            r_pad = ref(input_ids=ids_a, attention_mask=mask_pad).last_hidden_state[:, 0]
            r_full = ref(input_ids=ids_a, attention_mask=mask_full).last_hidden_state[:, 0]
            f_pad_a = sr.pooled(ids_a.cuda(), mask_pad.cuda(), has_padding=True).cpu()
            f_pad_b = sr.pooled(ids_b.cuda(), mask_pad.cuda(), has_padding=True).cpu()
            f_full = sr.pooled(ids_a.cuda(), mask_full.cuda(), has_padding=False).cpu()
            torch.testing.assert_close(f_pad_a, r_pad, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(f_pad_a, f_pad_b, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(f_full, r_full, atol=1e-4, rtol=1e-4)
            # Case 2: seq_len > local_radius + 1 (24 > 9) falls back cleanly
            ids_long = torch.randint(1, 100, (2, 24))
            mask_long = torch.ones((2, 24), dtype=torch.long)
            mask_long[1, 12:] = 0
            r_long = ref(input_ids=ids_long, attention_mask=mask_long).last_hidden_state[:, 0]
            f_long = sr.pooled(ids_long.cuda(), mask_long.cuda(), has_padding=True).cpu()
            torch.testing.assert_close(f_long, r_long, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
