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
from candidate_norm import default_model_dir
from rocm_guard import enforce_kfd_safety, patch_modernbert_triton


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
def score_pairs(model: torch.nn.Module, tok: Any, pairs: list[list[str]], device: torch.device, max_length: int, batch_size: int = 64) -> tuple[list[float], list[float]]:
    lg_out: list[float] = []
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
        lg_out.extend(float(x) for x in lg.tolist())
    sc = [float(x) for x in torch.sigmoid(torch.tensor(lg_out)).tolist()]
    return sc, lg_out


def _parse_cand(cid: str, s: str) -> dict[str, str]:
    parts = [p.strip() for p in s.split("|")]
    while len(parts) < 5:
        parts.append("")
    return {"id": cid, "role": parts[0], "name": parts[1], "ancestor": parts[2], "state": parts[3]}


def score_file(
    src: Path,
    out: Path,
    model: torch.nn.Module,
    tok: Any,
    device: torch.device,
    max_length: int,
    model_name: str,
    confirm_src: Path | None = None,
) -> dict[str, Any]:
    rows_out: list[dict[str, Any]] = []
    present_hits = 0
    present_n = 0
    absent_n = 0
    t0 = time.perf_counter()
    for line in open(src, "r", encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        is_abs = bool(r.get("absent"))
        c_strs = list(r["negs"]) if is_abs else ([r["pos"]] + list(r["negs"]))
        if not c_strs:
            continue
        cands = [_parse_cand(f"e{i}", s) for i, s in enumerate(c_strs)]
        q_text = f"{r['query']} | {r['within']}" if r.get("within") else r["query"]
        sc, lg = score_pairs(model, tok, [[q_text, s] for s in c_strs], device, max_length)
        if is_abs:
            absent_n += 1
        else:
            present_n += 1
            if len(lg) == 1 or lg[0] > max(lg[1:]):
                present_hits += 1
        rows_out.append(
            {
                "query": r["query"],
                "verb": r.get("verb") or "click",
                "within": r.get("within"),
                "candidates": cands,
                "response": {"scores": sc, "logits": lg, "abstention": 1.0 - max(sc), "model": model_name},
                "correct": None if is_abs else "e0",
                "confirm": False,
                "origin": r.get("origin"),
            }
        )
    confirm_n = 0
    if confirm_src and confirm_src.is_file():
        for line in open(confirm_src, "r", encoding="utf-8"):
            r = json.loads(line)
            if not r.get("confirm"):
                continue
            pairs = [[r["query"], f"{c['role']} | {c['name']} | {c['ancestor']} | {c['state']} | "] for c in r["candidates"]]
            sc, lg = score_pairs(model, tok, pairs, device, max_length)
            r["response"] = {"scores": sc, "logits": lg, "abstention": 1.0 - max(sc), "model": model_name}
            rows_out.append(r)
            confirm_n += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r) + "\n")
    os.chmod(out, 0o600)
    return {
        "file": str(out),
        "total": len(rows_out),
        "present_n": present_n,
        "present_top1": round(present_hits / max(1, present_n), 4),
        "absent_n": absent_n,
        "confirm_n": confirm_n,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Score atomic fit/select/certify splits with a picker bundle.")
    p.add_argument("--base-model", type=Path, default=default_model_dir() / "gte-reranker-modernbert-base")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--fit-in", type=Path, required=True)
    p.add_argument("--select-in", type=Path, required=True)
    p.add_argument("--certify-in", type=Path, required=True)
    p.add_argument("--fit-out", type=Path, required=True)
    p.add_argument("--select-out", type=Path, required=True)
    p.add_argument("--certify-out", type=Path, required=True)
    p.add_argument("--confirm-src", type=Path, default=None)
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

    rep = {
        "bundle": bid,
        "mode": bmode,
        "fit": score_file(args.fit_in, args.fit_out, model, tok, device, args.max_length, args.base_model.name),
        "select": score_file(args.select_in, args.select_out, model, tok, device, args.max_length, args.base_model.name),
        "certify": score_file(args.certify_in, args.certify_out, model, tok, device, args.max_length, args.base_model.name, args.confirm_src),
    }
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
