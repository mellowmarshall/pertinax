from __future__ import annotations

import json
import os
import random
import shutil
import statistics
import tempfile
from pathlib import Path
from threading import Lock

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

import torch

from bench_picker import _auroc, build_cases
from candidate_norm import MAX_CAND_TOKENS, candidate_token_count, format_candidate
from lora_bundle import attach_lora, forward_logits, load_and_merge_lora_bundle, load_lora_state, valid_bundle_id
from pick_service import Candidate, PickRequest, PickerEngine, create_picker_app
from rocm_guard import require_kernels_dir
from train_picker import _collate_batch, compute_group_loss


def test_serializer_parity() -> None:
    assert format_candidate("combobox", "Country", "Billing", "2 options", "Mexico") == (
        "combobox | Country | Billing | 2 options | Mexico"
    )
    assert format_candidate("button", "Save", "Billing", "", "") == "button | Save | Billing |  | "
    long_txt = "word " * 80
    out = format_candidate("button", long_txt, long_txt, "checked", "")
    assert out == "button | " + " ".join(["word"] * 35) + " |  |  | "
    assert candidate_token_count(out) == MAX_CAND_TOKENS


def test_hard_neg_and_zero_neg_guards() -> None:
    rec = {"query": "click save", "pos": "button | Save | Billing |  | ", "negs": [f"neg_{i}" for i in range(10)]}

    class _DummyTok:
        def __call__(self, pairs, **kwargs):
            return {"pairs": pairs}

    for seed in range(5):
        enc, g = _collate_batch([rec], _DummyTok(), 64, 3, random.Random(seed))
        assert g == [4]
        assert enc["pairs"][1][1] == "neg_0"

    enc0, g0 = _collate_batch([rec], _DummyTok(), 64, 0, random.Random(0))
    assert g0 == [1] and len(enc0["pairs"]) == 1
    loss, ce, bce = compute_group_loss(torch.tensor([0.5]), [1], 1.0, 0.5)
    assert torch.isfinite(loss) and float(ce.item()) == 0.0 and float(bce.item()) > 0.0


def test_env_hygiene() -> None:
    prev = os.environ.pop("DOMSTEP_KERNELS_DIR", None)
    try:
        try:
            require_kernels_dir()
            raise AssertionError("require_kernels_dir must fail when unset")
        except RuntimeError:
            pass
    finally:
        if prev is not None:
            os.environ["DOMSTEP_KERNELS_DIR"] = prev
    assert os.environ.get("TORCH_BLAS_PREFER_HIPBLASLT") == "0"
    assert os.environ.get("PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED") == "0"


def test_manifest_schema(bundle_dir: Path) -> None:
    m = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert valid_bundle_id(m["id"]) and m["id"] == bundle_dir.name
    assert m["picker_mode"] in ("auto", "gte", "laya")
    assert 0 < len(m["picker_model"]) <= 128
    assert len(m["weights_sha256"]) == 64 and all(c in "0123456789abcdefABCDEF" for c in m["weights_sha256"])
    assert m["serializer_version"] == 1
    assert isinstance(m["platt"]["a"], (int, float)) and isinstance(m["platt"]["b"], (int, float))
    th = m["thresholds"]
    assert 0.0 <= th["tau_none"] < th["tau_abs"] <= 1.0 and 0.0 <= th["tau_margin"] <= 1.0
    assert m["adapter_file"] == "lora_adapter.safetensors"
    ev = m["eval_summary"]
    assert ev["n"] > 0 and ev["labeled"] == ev["n"] and 0.0 <= ev["top1"] <= 1.0


def test_runtime_bundle_merge_and_laya(bundle_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = Path(tmp)
        target = store / bundle_dir.name
        shutil.copytree(bundle_dir, target)
        (store / "current").symlink_to(bundle_dir.name)

        prev_store = os.environ.get("DOMSTEP_BUNDLE_DIR")
        prev_lora = os.environ.pop("DOMSTEP_LORA_BUNDLE", None)
        os.environ["DOMSTEP_BUNDLE_DIR"] = str(store)
        try:
            eng = PickerEngine(Lock(), device="cpu")
        finally:
            if prev_store is None:
                os.environ.pop("DOMSTEP_BUNDLE_DIR", None)
            else:
                os.environ["DOMSTEP_BUNDLE_DIR"] = prev_store
            if prev_lora is not None:
                os.environ["DOMSTEP_LORA_BUNDLE"] = prev_lora

        assert eng.bundle_id == bundle_dir.name
        app = create_picker_app(eng)
        health_fn = [r.endpoint for r in app.routes if getattr(r, "path", None) == "/healthz"][0]
        assert health_fn()["bundle_id"] == bundle_dir.name

        from transformers import AutoModelForSequenceClassification

        base_dir = Path(os.getenv("DOMSTEP_MODEL_DIR") or (Path(__file__).resolve().parent.parent / "models")) / "gte-reranker-modernbert-base"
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
        max_diff = max(abs(a - b) for a, b in zip(res["logits"], unmerged_logits))
        assert max_diff < 1e-5, f"Runtime merge parity failed: {max_diff}"

        bad_dir = store / "bad-sha-bundle"
        shutil.copytree(bundle_dir, bad_dir)
        man = json.loads((bad_dir / "manifest.json").read_text(encoding="utf-8"))
        man["id"] = "bad-sha-bundle"
        man["weights_sha256"] = "0" * 64
        os.chmod(bad_dir / "manifest.json", 0o600)
        (bad_dir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
        try:
            fresh = AutoModelForSequenceClassification.from_pretrained(str(base_dir), local_files_only=True).float()
            load_and_merge_lora_bundle(fresh, bad_dir, "gte-reranker-modernbert-base")
            raise AssertionError("Bad SHA-256 bundle was not rejected!")
        except ValueError as e:
            assert "SHA-256 mismatch" in str(e)

        cases = build_cases()
        pres, absts, hits = [], [], 0
        for case in cases:
            req = PickRequest(query=case.query, candidates=[Candidate(**c) for c in case.candidates], mode="laya")
            out = eng.pick(req)
            conf = 1.0 - out["abstention"]
            if case.target_id is None:
                absts.append(conf)
            else:
                pres.append(conf)
                top_i = max(range(len(out["scores"])), key=lambda i: out["scores"][i])
                hits += int(case.candidates[top_i]["id"] == case.target_id)
        auroc = _auroc(pres, absts)
        k2_bill = eng.pick(PickRequest(query="click Save within Billing", candidates=cands, mode="laya"))
        k2_ship = eng.pick(PickRequest(query="click Save within Shipping", candidates=cands, mode="laya"))
        assert k2_bill["abstention"] < 0.05 and auroc >= 0.87
        auto_bill = eng.pick(PickRequest(query="Save | Billing", candidates=cands, mode="auto"))
        assert auto_bill["model"] == "laya-browser", f"expected laya-browser cascade, got {auto_bill}"
        assert cands[max(range(len(auto_bill["scores"])), key=lambda i: auto_bill["scores"][i])].id == "e5"
        assert auto_bill["abstention"] < 0.05, auto_bill
        auto_abs = eng.pick(
            PickRequest(
                query="Nonexistent flux capacitor",
                candidates=[
                    Candidate(id="e1", text="button | Save profile |  |  | "),
                    Candidate(id="e2", text="checkbox | Email alerts |  |  | "),
                ],
                mode="auto",
            )
        )
        assert auto_abs["model"] == "gte-reranker-modernbert-base" or (1.0 - auto_abs["abstention"] < 0.80), auto_abs
        print(
            json.dumps(
                {
                    "serializer_parity": "PASS",
                    "hard_neg_and_zero_neg": "PASS",
                    "env_hygiene": "PASS",
                    "manifest_schema": "PASS",
                    "runtime_bundle_id": eng.bundle_id,
                    "runtime_merge_max_abs_diff": max_diff,
                    "bad_sha256_rejected": True,
                    "auto_cascade_billing": {"model": auto_bill["model"], "abstention": round(auto_bill["abstention"], 4)},
                    "auto_absent_fast_path": {"model": auto_abs["model"], "abstention": round(auto_abs["abstention"], 4)},
                    "laya_top1": f"{hits}/21 ({hits/21:.1%})",
                    "laya_absent_auroc": round(auroc, 4),
                    "laya_present_conf_mean": round(statistics.mean(pres), 4),
                    "laya_absent_conf_mean": round(statistics.mean(absts), 4),
                    "laya_k2_billing": {"scores": [round(x, 4) for x in k2_bill["scores"]], "abstention": round(k2_bill["abstention"], 4)},
                    "laya_k2_shipping": {"scores": [round(x, 4) for x in k2_ship["scores"]], "abstention": round(k2_ship["abstention"], 4)},
                },
                indent=2,
            )
        )


def main() -> None:
    bundle_dir = Path(
        os.getenv("DOMSTEP_TEST_BUNDLE")
        or (Path(__file__).resolve().parent.parent / "train" / "bundles" / "cpu-smoke-lora")
    )
    test_serializer_parity()
    test_hard_neg_and_zero_neg_guards()
    test_env_hygiene()
    test_manifest_schema(bundle_dir)
    test_runtime_bundle_merge_and_laya(bundle_dir)


if __name__ == "__main__":
    main()
