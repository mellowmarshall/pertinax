from __future__ import annotations

import contextlib
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer, ModernBertConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bundle_integrity import file_sha256
from candidate_norm import default_model_dir, default_train_dir
from listwise_model import (
    HYBRID_MODEL_NAME,
    ListwiseConfig,
    ListwiseModernBertPicker,
    apply_global_attn_override,
    pack_batch,
    save_listwise_bundle,
)
from listwise_serve import ListwiseRunner
from pointwise_model import PointwiseConfig, PointwiseEttinPicker, save_pointwise_bundle
from pointwise_serve import PointwiseRunner, is_pointwise_bundle
from v5_ckpt import load_checkpoint, save_best_checkpoint, save_checkpoint, write_pid_file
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


def _tiny_cfg(local_attention: int = 16) -> ModernBertConfig:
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
        bos_token_id=1,
        eos_token_id=2,
        global_attn_every_n_layers=3,
        local_attention=local_attention,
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

    def test_absent_leak_filter_m4(self) -> None:
        self.assertTrue(is_absent_leak("Apply 2022 filter", "button | 2022 (1,427) Apply 2022 filter |  |  | "))
        self.assertTrue(is_absent_leak("Chinese Gender Predictor", "link | Gender Predictor |  |  | "))
        self.assertTrue(is_absent_leak("Search recalls", "link | Search for recalls by car |  |  | "))
        self.assertFalse(is_absent_leak("Search flights to Paris", "button | Search |  |  | "))
        self.assertFalse(is_absent_leak("Open Navigation Drawer", "button | Help Center |  |  | "))

    def test_symmetric_absent_auroc(self) -> None:
        pres = [symmetric_absent_scores([2.0, 0.5, -1.0])[0] for _ in range(10)]
        neg = [symmetric_absent_scores([2.0, 0.5, -1.0])[0] for _ in range(10)]
        self.assertAlmostEqual(compute_auroc(pres, neg), 0.5, places=6)
        self.assertGreater(compute_auroc([4.0, 5.0], [-1.0, 0.0]), 0.99)

    def test_global_attn_override_forward_c1(self) -> None:
        # 1-layer sliding-only ModernBertModel verifies ModernBertModel.forward itself
        # isolates token 0 -> 39 BEFORE override and propagates token 0 -> 39 AFTER override.
        mc = _tiny_cfg(local_attention=16)
        mc.num_hidden_layers = 1
        mc.global_attn_every_n_layers = 3
        mc.layer_types = ["sliding_attention"]
        enc = AutoModel.from_config(mc).eval()
        x1 = torch.randint(10, 500, (1, 40))
        x2 = x1.clone()
        x2[0, 0] = (x1[0, 0] + 17) % 490 + 10
        mask = torch.ones_like(x1)
        with torch.no_grad():
            h1_b = enc(input_ids=x1, attention_mask=mask).last_hidden_state
            h2_b = enc(input_ids=x2, attention_mask=mask).last_hidden_state
            delta_before = float((h1_b[0, 39] - h2_b[0, 39]).abs().max().item())
            self.assertEqual(delta_before, 0.0, f"expected isolated sliding layer before override, got {delta_before}")

        apply_global_attn_override(enc, 1)
        with torch.no_grad():
            h1_a = enc(input_ids=x1, attention_mask=mask).last_hidden_state
            h2_a = enc(input_ids=x2, attention_mask=mask).last_hidden_state
            self.assertTrue(torch.isfinite(h1_a).all())
            delta_after = float((h1_a[0, 39] - h2_a[0, 39]).abs().max().item())
            self.assertGreater(delta_after, 1e-6, f"expected global propagation after override, got {delta_after}")

    def test_sep_and_listwise_one_step_backward(self) -> None:
        if not _ettin_dir().is_dir():
            self.skipTest("ettin model dir unavailable")
        tok = AutoTokenizer.from_pretrained(str(_ettin_dir()), local_files_only=True)
        cfg = ListwiseConfig(hidden_size=64, head_layers=1, head_heads=4, head_ffn=128, max_seq_len=256, sep_between_candidates=True, global_attn_every_n_layers=1, title_hoist=True, use_v5_format=True)
        mc = _tiny_cfg()
        mc.vocab_size = max(len(tok), int(tok.pad_token_id or 0) + 16, 50368)
        mc.pad_token_id = int(tok.pad_token_id)
        mc.cls_token_id = int(tok.cls_token_id)
        mc.sep_token_id = int(tok.sep_token_id)
        enc = AutoModel.from_config(mc)
        apply_global_attn_override(enc, 1)
        model = ListwiseModernBertPicker(enc, cfg)
        fq, fc, _ = format_v5_row("Save billing [op: CLICK]", ["button | Save | Shop |  | ", "button | Cancel | Shop |  | "], hoist_title=True)
        b = pack_batch([fq], [fc], tok, (), cfg)
        ids = b["input_ids"][0].tolist()
        mpos = b["marker_pos"][0].tolist()
        self.assertEqual(ids[mpos[1] - 1], int(tok.sep_token_id))
        self.assertEqual(ids[mpos[2] - 1], int(tok.sep_token_id))
        logits = model(b["input_ids"], b["seq_lens"], b["marker_pos"], b["span_ids"], b["slot_mask"], use_triton=False)
        loss = torch.nn.functional.cross_entropy(logits[:, :3], torch.tensor([1]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_ckpt_best_rotation_rng_and_pid_h3_h5(self) -> None:
        mc = _tiny_cfg()
        enc = AutoModel.from_config(mc)
        model = PointwiseEttinPicker(enc, PointwiseConfig(hidden_size=64))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
        local_rng = random.Random(123)
        _ = local_rng.random()
        saved_rng = local_rng.getstate()
        expected_next = local_rng.random()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "run"
            write_pid_file(out_dir)
            self.assertTrue((out_dir / "train.pid").read_text().strip().isdigit())
            best = save_best_checkpoint(out_dir, step=2, epoch=0, model=model, opt=opt, sched=sched, scaler=None, best_metric=0.91, extra_state={"batch_idx": 17, "local_rng": saved_rng})
            for st_i in (10, 20, 30, 40, 50):
                save_checkpoint(out_dir, step=st_i, epoch=1, model=model, opt=opt, sched=sched, scaler=None, best_metric=0.50, extra_state={"batch_idx": st_i}, save_last_n=2)
            # checkpoint-best must survive 5 rotations!
            self.assertTrue((best / "state.pt").is_file())
            self.assertFalse((out_dir / "checkpoint-10").exists())
            self.assertTrue((out_dir / "checkpoint-50").is_dir())
            with torch.no_grad():
                model.scorer.weight.zero_()
            info = load_checkpoint(best, model, opt, sched, verify_sha=True)
            self.assertEqual(info["extra"]["batch_idx"], 17)
            restored_rng = random.Random(0)
            restored_rng.setstate(info["extra"]["local_rng"])
            self.assertEqual(restored_rng.random(), expected_next)

    def test_pointwise_runner_m2(self) -> None:
        if not _ettin_dir().is_dir():
            self.skipTest("ettin model dir unavailable")
        mc = _tiny_cfg()
        tok = AutoTokenizer.from_pretrained(str(_ettin_dir()), local_files_only=True)
        mc.vocab_size = 50368
        # Match actual config saved into pointwise bundle (use real model_dir lookup only via config mock)
        with tempfile.TemporaryDirectory() as td:
            mroot = Path(td) / "models"
            bbase = mroot / "tiny-mb"
            bbase.mkdir(parents=True)
            base_m = AutoModel.from_config(mc)
            base_m.save_pretrained(str(bbase))
            tok.save_pretrained(str(bbase))
            model = PointwiseEttinPicker(base_m, PointwiseConfig(base_model="tiny-mb", hidden_size=64, max_length=64))
            bdir = Path(td) / "pw-bundle"
            save_pointwise_bundle(bdir, model, bbase, {"val_n": 2})
            self.assertTrue(is_pointwise_bundle(bdir))
            runner = PointwiseRunner(bdir, mroot, "cpu", use_gpu=False)
            probs, logits, p_none = runner.score("Save", ["button | Save | Shop |  | ", "button | Cancel | Shop |  | "], "click", contextlib.nullcontext)
            self.assertEqual(len(probs), 2)
            self.assertEqual(len(logits), 2)
            self.assertGreaterEqual(p_none, 0.0)
            self.assertLessEqual(p_none, 1.0)
            manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["picker_mode"], "auto")
            self.assertEqual(manifest["serializer_version"], 1)
            self.assertIn("eval_summary", manifest)
            self.assertEqual(manifest["eval_summary"]["n"], 2)

    def test_hybrid_pointwise_runner_blend_and_tamper(self) -> None:
        if not _ettin_dir().is_dir():
            self.skipTest("ettin model dir unavailable")
        mc = _tiny_cfg()
        tok = AutoTokenizer.from_pretrained(str(_ettin_dir()), local_files_only=True)
        mc.vocab_size = 50368
        mc.pad_token_id = int(tok.pad_token_id)
        mc.cls_token_id = int(tok.cls_token_id)
        mc.sep_token_id = int(tok.sep_token_id)
        with tempfile.TemporaryDirectory() as td:
            mroot = Path(td) / "models"
            bbase = mroot / "tiny-mb"
            bbase.mkdir(parents=True)
            base_m = AutoModel.from_config(mc)
            base_m.save_pretrained(str(bbase))
            tok.save_pretrained(str(bbase))
            lw_cfg = ListwiseConfig(
                base_model="tiny-mb",
                hidden_size=64,
                head_layers=1,
                head_heads=4,
                head_ffn=128,
                max_seq_len=256,
                sep_between_candidates=True,
                title_hoist=True,
                use_v5_format=True,
            )
            lw_m = ListwiseModernBertPicker(AutoModel.from_config(mc), lw_cfg)
            pw_m = PointwiseEttinPicker(AutoModel.from_config(mc), PointwiseConfig(base_model="tiny-mb", hidden_size=64, max_length=64))
            lw_dir = Path(td) / "lw-b"
            pw_dir = Path(td) / "pw-b"
            hy_dir = Path(td) / "hy-b"
            save_listwise_bundle(lw_dir, lw_m, bbase, {"val_n": 2})
            save_pointwise_bundle(pw_dir, pw_m, bbase, {"val_n": 2})
            (hy_dir / "weights").mkdir(parents=True)
            lw_w = hy_dir / "weights" / "model.safetensors"
            pw_w = hy_dir / "weights" / "pointwise.safetensors"
            lw_w.write_bytes((lw_dir / "weights" / "model.safetensors").read_bytes())
            pw_w.write_bytes((pw_dir / "weights" / "model.safetensors").read_bytes())
            (hy_dir / "listwise_config.json").write_text((lw_dir / "listwise_config.json").read_text(encoding="utf-8"), encoding="utf-8")
            (hy_dir / "pointwise_config.json").write_text((pw_dir / "pointwise_config.json").read_text(encoding="utf-8"), encoding="utf-8")
            (hy_dir / "hybrid_config.json").write_text(
                json.dumps(
                    {
                        "listwise_weight": 0.4,
                        "pointwise_weight": 0.6,
                        "pointwise_file": "weights/pointwise.safetensors",
                        "pointwise_sha256": file_sha256(pw_w),
                        "pointwise_config_file": "pointwise_config.json",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            manifest = json.loads((lw_dir / "manifest.json").read_text(encoding="utf-8"))
            manifest["id"] = "hy-b"
            manifest["picker_model"] = HYBRID_MODEL_NAME
            (hy_dir / "manifest.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")

            cands = ["button | Save | Shop |  | ", "button | Cancel | Shop |  | "]
            _, lw_logits, _ = ListwiseRunner(lw_dir, mroot, "cpu", use_gpu=False).score("Save", cands, "click", contextlib.nullcontext)
            _, pw_logits, _ = PointwiseRunner(pw_dir, mroot, "cpu", use_gpu=False).score("Save", cands, "click", contextlib.nullcontext)
            hy_runner = ListwiseRunner(hy_dir, mroot, "cpu", use_gpu=False)
            self.assertEqual(hy_runner.bundle_mode, "hybrid")
            _, hy_logits, _ = hy_runner.score("Save", cands, "click", contextlib.nullcontext)
            for h, l, p in zip(hy_logits, lw_logits, pw_logits):
                self.assertAlmostEqual(h, 0.4 * l + 0.6 * p, places=5)

            pw_w.write_bytes(pw_w.read_bytes() + b"\x00")
            with self.assertRaises(ValueError):
                ListwiseRunner(hy_dir, mroot, "cpu", use_gpu=False)

    def test_v5_manifest_zero_leakage_h1_h2(self) -> None:
        mpath = default_train_dir() / "normalized" / "v5_manifest.json"
        if not mpath.is_file():
            self.skipTest("v5_manifest.json not yet generated")
        m = json.loads(mpath.read_text(encoding="utf-8"))
        self.assertEqual(m["audit"]["web_origin_overlap"], 0)
        self.assertEqual(m["audit"]["dev_val_web_overlap"], 0)
        self.assertEqual(m["audit"]["ubuntu_traj_overlap"], 0)
        self.assertGreater(m["train_verb_pct"], 45.0)
        self.assertGreater(m["dropped_sealed"]["helium_train"], 0)


if __name__ == "__main__":
    unittest.main()
