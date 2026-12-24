from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from threading import Lock
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bundle_integrity import valid_bundle_id
from candidate_norm import MAX_CAND_TOKENS, candidate_token_count, default_model_dir, format_candidate
from lora_bundle import attach_lora, forward_logits, load_and_merge_lora_bundle, load_lora_state
from pick_service import Candidate, PickRequest, PickerEngine, create_picker_app
from rocm_env import apply_rocm_gpu_safety_env
from rocm_guard import require_kernels_dir


def _parity_bundle_dir() -> Path | None:
    raw = os.getenv("PERTINAX_LORA_PARITY_BUNDLE", "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_dir() else None


class TestParity(unittest.TestCase):
    def test_serializer_parity(self) -> None:
        self.assertEqual(
            format_candidate("combobox", "Country", "Billing", "2 options", "Mexico"),
            "combobox | Country | Billing | 2 options | Mexico",
        )
        self.assertEqual(format_candidate("button", "Save", "Billing", "", ""), "button | Save | Billing |  | ")
        long_txt = "word " * 80
        out = format_candidate("button", long_txt, long_txt, "checked", "")
        self.assertEqual(out, "button | " + " ".join(["word"] * 35) + " |  |  | ")
        self.assertEqual(candidate_token_count(out), MAX_CAND_TOKENS)

    def test_env_hygiene(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PERTINAX_KERNELS_DIR", None)
            with self.assertRaises(RuntimeError):
                require_kernels_dir()
            apply_rocm_gpu_safety_env()
            self.assertEqual(os.environ.get("TORCH_BLAS_PREFER_HIPBLASLT"), "0")
            self.assertEqual(os.environ.get("PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED"), "0")

    @unittest.skipUnless(_parity_bundle_dir() is not None, "PERTINAX_LORA_PARITY_BUNDLE not set")
    def test_manifest_schema(self) -> None:
        bundle_dir = _parity_bundle_dir()
        assert bundle_dir is not None
        m = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(valid_bundle_id(m["id"]) and m["id"] == bundle_dir.name)
        self.assertIn(m["picker_mode"], ("auto", "gte", "laya"))
        self.assertTrue(0 < len(m["picker_model"]) <= 128)
        self.assertEqual(len(m["weights_sha256"]), 64)
        self.assertTrue(all(c in "0123456789abcdefABCDEF" for c in m["weights_sha256"]))
        self.assertEqual(m["serializer_version"], 1)
        self.assertIsInstance(m["platt"]["a"], (int, float))
        self.assertIsInstance(m["platt"]["b"], (int, float))
        th = m["thresholds"]
        self.assertTrue(0.0 <= th["tau_none"] < th["tau_abs"] <= 1.0 and 0.0 <= th["tau_margin"] <= 1.0)
        self.assertEqual(m["adapter_file"], "lora_adapter.safetensors")
        ev = m["eval_summary"]
        self.assertTrue(ev["n"] > 0 and ev["labeled"] == ev["n"] and 0.0 <= ev["top1"] <= 1.0)

    @unittest.skipUnless(_parity_bundle_dir() is not None, "PERTINAX_LORA_PARITY_BUNDLE not set")
    def test_runtime_bundle_merge_and_tamper(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification

        bundle_dir = _parity_bundle_dir()
        assert bundle_dir is not None
        base_dir = default_model_dir() / "gte-reranker-modernbert-base"
        if not base_dir.is_dir():
            self.skipTest("gte-reranker-modernbert-base not present")

        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            shutil.copytree(bundle_dir, store / bundle_dir.name)
            (store / "current").symlink_to(bundle_dir.name)
            with mock.patch.dict(os.environ, {"PERTINAX_BUNDLE_DIR": str(store)}, clear=False):
                os.environ.pop("PERTINAX_LORA_BUNDLE", None)
                eng = PickerEngine(Lock(), device="cpu")
            self.assertEqual(eng.bundle_id, bundle_dir.name)
            app = create_picker_app(eng)
            health_fn = [r.endpoint for r in app.routes if getattr(r, "path", None) == "/healthz"][0]
            self.assertEqual(health_fn()["bundle_id"], bundle_dir.name)

            unmerged = AutoModelForSequenceClassification.from_pretrained(str(base_dir), local_files_only=True).float()
            attach_lora(unmerged, r=8, alpha=16.0)
            load_lora_state(unmerged, bundle_dir / "lora_adapter.safetensors")
            unmerged.eval()

            q = "Click Save within Billing"
            cands = [
                Candidate(id="e5", text="button | Save | Billing |  | "),
                Candidate(id="e9", text="button | Save | Shipping |  | "),
            ]
            res = eng.pick(PickRequest(query=q, candidates=cands, mode="gte"))
            enc = eng.gte_tok([[q, c.text] for c in cands], padding=True, truncation=True, max_length=256, split_special_tokens=True, return_tensors="pt")
            with torch.inference_mode():
                unmerged_logits = forward_logits(unmerged, enc["input_ids"], enc["attention_mask"], False).tolist()
            self.assertLess(max(abs(a - b) for a, b in zip(res["logits"], unmerged_logits)), 1e-5)

            bad_dir = store / "bad-sha-bundle"
            shutil.copytree(bundle_dir, bad_dir)
            man = json.loads((bad_dir / "manifest.json").read_text(encoding="utf-8"))
            man["id"] = "bad-sha-bundle"
            man["weights_sha256"] = "0" * 64
            os.chmod(bad_dir / "manifest.json", 0o600)
            (bad_dir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
            fresh = AutoModelForSequenceClassification.from_pretrained(str(base_dir), local_files_only=True).float()
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_and_merge_lora_bundle(fresh, bad_dir, "gte-reranker-modernbert-base")


if __name__ == "__main__":
    unittest.main()
