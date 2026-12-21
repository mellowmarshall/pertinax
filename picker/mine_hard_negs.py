from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["DO_NOT_TRACK"] = "1"
os.environ["TORCH_BLAS_PREFER_HIPBLASLT"] = "0"
os.environ["PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED"] = "0"
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bundle_full import load_bundle
from candidate_norm import atomic_write_jsonl, default_model_dir
from rocm_guard import enforce_kfd_safety, patch_modernbert_triton, preserve_rope_fp32


def _query_text(r: dict[str, Any]) -> str:
    w = str(r.get("within") or "").strip()
    return f"{r['query']} | {w}" if w else str(r["query"])


def _cast_fp16(model: torch.nn.Module) -> None:
    for p in model.parameters():
        if p.is_floating_point() and p.dtype != torch.float16:
            p.data = p.data.to(torch.float16)
    for name, b in model.named_buffers():
        if name.endswith("inv_freq"):
            if b.is_floating_point() and b.dtype != torch.float32:
                b.data = b.data.to(torch.float32)
            continue
        if b.is_floating_point() and b.dtype != torch.float16:
            b.data = b.data.to(torch.float16)


@torch.inference_mode()
def score_pairs(model: torch.nn.Module, tok: Any, pairs: list[list[str]], device: torch.device, max_length: int, batch_size: int = 64) -> list[float]:
    out: list[float] = []
    for s in range(0, len(pairs), batch_size):
        enc = tok(pairs[s : s + batch_size], padding=True, truncation=True, max_length=max_length, split_special_tokens=True, return_tensors="pt")
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        lens = mask.sum(dim=1).to(torch.int32)
        h = model.model(input_ids=ids, attention_mask={"full_attention": lens, "sliding_attention": lens})[0]
        if model.config.classifier_pooling == "cls":
            pooled = h[:, 0]
        else:
            m = mask.to(h.dtype).unsqueeze(-1)
            pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        lg = model.classifier(model.head(pooled)).view(-1).float().cpu()
        out.extend(float(x) for x in lg.tolist())
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Re-rank training negatives using a trained picker bundle.")
    p.add_argument("--base-model", type=Path, default=default_model_dir() / "gte-reranker-modernbert-base")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--input", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-negs", type=int, default=15)
    p.add_argument("--max-length", type=int, default=256)
    args = p.parse_args()

    enforce_kfd_safety("cuda", False)
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(str(args.base_model), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(args.base_model), local_files_only=True).float()
    bid, bmode = load_bundle(model, args.bundle, args.base_model.name)
    _cast_fp16(model)
    model.eval().to(device)
    patch_modernbert_triton(model.model)

    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for path in args.input:
        for line in open(path, "r", encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("query") and r.get("negs") and (r.get("pos") or r.get("absent")):
                rows.append(r)

    mined: list[dict[str, Any]] = []
    changed = 0
    for idx, r in enumerate(rows):
        negs = list(r["negs"])
        q_text = _query_text(r)
        if len(negs) > 1:
            scores = score_pairs(model, tok, [[q_text, n] for n in negs], device, args.max_length)
            order = sorted(range(len(negs)), key=lambda i: scores[i], reverse=True)
            new_negs = [negs[i] for i in order[: args.max_negs]]
            if new_negs[0] != negs[0]:
                changed += 1
        else:
            new_negs = negs
        mined.append({**r, "negs": new_negs, "hard_mined_by": bid})
        if (idx + 1) % 2000 == 0:
            print(f"[mine] {idx+1}/{len(rows)} changed_top1={changed} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    atomic_write_jsonl(args.out, mined)
    print(json.dumps({"bundle": bid, "mode": bmode, "rows": len(mined), "changed_hardest_neg": changed, "elapsed_s": round(time.perf_counter() - t0, 2)}))


if __name__ == "__main__":
    main()
