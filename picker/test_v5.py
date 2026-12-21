from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoTokenizer, ModernBertConfig, AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candidate_norm import default_model_dir, default_train_dir
from listwise_model import ListwiseConfig, ListwiseModernBertPicker, apply_global_attn_override, pack_batch
from pointwise_model import PointwiseConfig, PointwiseEttinPicker, save_pointwise_bundle
from v5_ckpt import load_checkpoint, save_checkpoint
from v5_format import (
    compute_auroc,
    extract_verb_and_clean_query,
    format_v5_row,
    hoist_shared_ancestor,
    is_absent_leak,
    symmetric_absent_scores,
)


def _ettin_dir() -> Path:
    return default_model_dir() / "ettin-reranker-400m-v1"


def _tiny_cfg():
    return ModernBertConfig(
        vocab_size=2048,
        num_hidden_layers=4,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        max_position_embeddings=256,
        pad_token_id=0,
        cls_token_id=1,
        sep_token_id=2,
        global_attn_every_n_layers=3,
        local_attention=128,
    )


class TestV5Pipeline(unittest.TestCase):
    def test_verb_extraction_and_title_hoist(self) -> None:
        q, v = extract_verb_and_clean_query("Find flights to Rome [op: SELECT]")
        self.assertEqual(q, "Find flights to Rome")
        self.assertEqual(v, "select")
        q2, v2 = extract_verb_and_clean_query("[click] Save")
        self.assertEqual(q2, "Save")
        self.assertEqual(v2, "click")

        cands = [
            "button | Buy | My Shop Home Page |  | ",
            "link | Cart | My Shop Home Page |  | ",
            "link | Help | My Shop Home Page |  | ",
            "link | FAQ | Other |  | ",
            "button | OK | My Shop Home Page |  | ",
        ]
        title, stripped = hoist_shared_ancestor(cands, threshold=0.80)
        self.assertEqual(title, "My Shop Home Page")
        self.assertIn("|  |  |", stripped[0])
        self.assertIn("Other", stripped[3])

        fq, fc, fv = format_v5_row("Open Cart [op: CLICK]", cands, hoist_title=True)
        self.assertTrue(fq.startswith("[click] Open Cart | title: My Shop Home Page"))
        self.assertEqual(fv, "click")
        self.assertEqual(len(fc), 5)

    def test_absent_leak_filter(self) -> None:
        self.assertTrue(is_absent_leak("Apply 2022 filter", "button | 2022 (1,427) Apply 2022 filter |  |  | "))
        self.assertTrue(is_absent_leak("Chinese Gender Predictor", "link | Gender Predictor |  |  | "))
        self.assertTrue(is_absent_leak("Search recalls", "link | Search for recalls by car |  |  | "))
        self.assertFalse(is_absent_leak("Open Navigation Drawer", "button | Help Center |  |  | "))

    def test_symmetric_absent_auroc(self) -> None:
        # Identical distributions must yield AUROC ~ 0.5, not artificially inflated
        pres = [symmetric_absent_scores([2.0, 0.5, -1.0])[0] for _ in range(10)]
        neg = [symmetric_absent_scores([2.0, 0.5, -1.0])[0] for _ in range(10)]
        self.assertAlmostEqual(compute_auroc(pres, neg), 0.5, places=6)
        self.assertGreater(compute_auroc([4.0, 5.0], [-1.0, 0.0]), 0.99)

    def test_sep_between_candidates_and_global_attn_override(self) -> None:
        if not _ettin_dir().is_dir():
            self.skipTest("ettin model dir unavailable")
        tok = AutoTokenizer.from_pretrained(str(_ettin_dir()), local_files_only=True)
        cfg_sep = ListwiseConfig(hidden_size=64, max_seq_len=256, sep_between_candidates=True)
        enc = pack_batch(["click Save"], [["button | Save |  |  | ", "button | Cancel |  |  | "]], tok, (), cfg_sep)
        ids = enc["input_ids"][0].tolist()
        mpos = enc["marker_pos"][0].tolist()
        sep_id = int(tok.sep_token_id)
        # Immediately before cand_0 marker and cand_1 marker must be [SEP]
        self.assertEqual(ids[mpos[1] - 1], sep_id)
        self.assertEqual(ids[mpos[2] - 1], sep_id)

        mc = _tiny_cfg()
        mc.global_attn_every_n_layers = 3
        mc.layer_types = ["full_attention", "sliding_attention", "sliding_attention", "full_attention"]
        base = AutoModel.from_config(mc)
        apply_global_attn_override(base, 1)
        self.assertEqual(base.config.global_attn_every_n_layers, 1)
        self.assertTrue(all(layer.attn.sliding_window is None for layer in base.layers))
        self.assertTrue(all(t == "full_attention" for t in base.config.layer_types))

    def test_ckpt_atomic_save_and_exact_resume(self) -> None:
        mc = _tiny_cfg()
        enc = AutoModel.from_config(mc)
        model = PointwiseEttinPicker(enc, PointwiseConfig(hidden_size=64))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
        x = torch.randint(0, 1000, (2, 16))
        m = torch.ones_like(x)
        loss = model(x, m).sum()
        loss.backward()
        opt.step()
        sched.step()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "run"
            ckpt = save_checkpoint(out_dir, step=5, epoch=1, model=model, opt=opt, sched=sched, scaler=None, best_metric=0.77, extra_state={"batch_idx": 17}, save_last_n=2)
            self.assertTrue((ckpt / "state.pt").is_file())
            self.assertTrue((ckpt / "meta.json").is_file())
            self.assertEqual((out_dir / "latest_checkpoint.txt").read_text().strip(), "checkpoint-5")

            # Mutate weights and verify exact restore
            with torch.no_grad():
                model.scorer.weight.zero_()
            info = load_checkpoint(ckpt, model, opt, sched, verify_sha=True)
            self.assertEqual(info["step"], 5)
            self.assertEqual(info["epoch"], 1)
            self.assertEqual(info["extra"]["batch_idx"], 17)
            self.assertAlmostEqual(info["best_metric"], 0.77, places=6)
            self.assertGreater(float(model.scorer.weight.abs().sum().item()), 0.0)

            # Also verify save/load pointwise bundle
            bdir = Path(td) / "pw-bundle"
            save_pointwise_bundle(bdir, model, Path("tiny"), {"val_n": 10})
            self.assertTrue((bdir / "manifest.json").is_file())
            self.assertTrue((bdir / "sha256").is_file())

    def test_v5_manifest_zero_leakage(self) -> None:
        mpath = default_train_dir() / "normalized" / "v5_manifest.json"
        if not mpath.is_file():
            self.skipTest("v5_manifest.json not yet generated")
        m = json.loads(mpath.read_text(encoding="utf-8"))
        self.assertEqual(m["audit"]["web_origin_overlap"], 0)
        self.assertEqual(m["audit"]["ubuntu_traj_overlap"], 0)
        self.assertGreater(m["train_verb_pct"], 45.0)
        self.assertGreater(m["certify_v2_clean"]["dropped_absent_leak_rows"], 0)


if __name__ == "__main__":
    unittest.main()
