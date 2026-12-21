from __future__ import annotations

import argparse
import json
import os
import random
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candidate_norm import default_model_dir, default_train_dir

_data_picker = str(default_train_dir().parent / "picker")
if _data_picker not in sys.path and Path(_data_picker).is_dir():
    sys.path.append(_data_picker)
import bench_picker
from listwise_model import (
    LISTWISE_MODEL_NAME,
    cast_listwise_fp16,
    format_query,
    load_listwise_bundle,
    score_listwise,
)
from rocm_guard import enforce_kfd_safety, patch_modernbert_triton
from v5_format import compute_auroc, format_v5_row, symmetric_absent_scores


def _auroc(pos_vals: list[float], neg_vals: list[float]) -> float:
    return compute_auroc(pos_vals, neg_vals)


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, int(len(s) * q))]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("query") and r.get("negs") and (r.get("pos") or r.get("absent")):
                rows.append(r)
    return rows


def _score_shuffled(
    model: Any,
    tok: Any,
    specials: tuple[str, ...],
    device: torch.device,
    query: str,
    cands: list[str],
    seed: int,
    use_triton: bool = True,
) -> tuple[list[float], list[float], float, float]:
    perm = list(range(len(cands)))
    random.Random(seed).shuffle(perm)
    shuf = [cands[i] for i in perm]
    t0 = time.perf_counter()
    sp, sr, p_none = score_listwise(model, query, shuf, tok, specials, device, use_triton=use_triton)
    ms = (time.perf_counter() - t0) * 1000.0
    probs = [0.0] * len(cands)
    rel = [0.0] * len(cands)
    for pos_i, orig_i in enumerate(perm):
        probs[orig_i] = sp[pos_i]
        rel[orig_i] = sr[pos_i]
    return probs, rel, p_none, ms


def eval_dataset(
    name: str,
    rows: list[dict[str, Any]],
    model: Any,
    tok: Any,
    specials: tuple[str, ...],
    device: torch.device,
    max_rows: int = 0,
) -> dict[str, Any]:
    if max_rows and len(rows) > max_rows:
        rows = rows[:max_rows]
    hits = 0
    rrs: list[float] = []
    pres_c: list[float] = []
    abs_c: list[float] = []
    pres_p: list[float] = []
    abs_p: list[float] = []
    lats: list[float] = []
    t_all = time.perf_counter()
    for idx, r in enumerate(rows):
        negs = list(r["negs"])
        raw_cands = [str(r["pos"])] + negs
        if model.cfg.title_hoist:
            q, cands, _ = format_v5_row(str(r["query"]), raw_cands, r.get("within"), r.get("verb"), hoist_title=True)
        else:
            q, cands = format_query(str(r["query"]), r.get("within"), r.get("verb")), raw_cands
        probs, rel, p_none, ms = _score_shuffled(model, tok, specials, device, q, cands, 1000 + idx)
        lats.append(ms)
        pos_l = rel[0]
        neg_ls = rel[1:]
        if idx < 256 and len(negs) >= 2:
            eq_pres = [str(r["pos"])] + negs[:-1]
            if model.cfg.title_hoist:
                qp, cp, _ = format_v5_row(str(r["query"]), eq_pres, r.get("within"), r.get("verb"), hoist_title=True)
                qa, ca, _ = format_v5_row(str(r["query"]), negs, r.get("within"), r.get("verb"), hoist_title=True)
            else:
                qp = qa = format_query(str(r["query"]), r.get("within"), r.get("verb"))
                cp, ca = eq_pres, negs
            _, rp, _, _ = _score_shuffled(model, tok, specials, device, qp, cp, 5000 + idx)
            _, ra, _, _ = _score_shuffled(model, tok, specials, device, qa, ca, 6000 + idx)
            pm, pp = symmetric_absent_scores(rp)
            am, ap = symmetric_absent_scores(ra)
            pres_c.append(pm); pres_p.append(pp)
            abs_c.append(am); abs_p.append(ap)
        rank = 1 + sum(1 for nl in neg_ls if nl >= pos_l)
        hits += int(pos_l > max(neg_ls))
        rrs.append(1.0 / rank)
    return {
        "name": name,
        "n": len(rows),
        "hits": hits,
        "top1": round(hits / max(1, len(rows)), 4),
        "mrr": round(sum(rrs) / max(1, len(rrs)), 4),
        "pseudo_absent_auroc_eqk": round(_auroc(pres_c, abs_c), 4),
        "pseudo_absent_auroc_p_none_eqk": round(_auroc(pres_p, abs_p), 4),
        "p50_ms": round(_pct(lats, 0.50), 2),
        "p95_ms": round(_pct(lats, 0.95), 2),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }


def eval_bench27(model: Any, tok: Any, specials: tuple[str, ...], device: torch.device) -> dict[str, Any]:
    cases = bench_picker.build_cases()
    score_listwise(model, cases[0].query, [c["text"] for c in cases[0].candidates], tok, specials, device)
    hits_all, hits_16, hits_32, hits_dup, hits_sem, rrs = [], [], [], [], [], []
    present, absent, lat16, misses = [], [], [], []
    for idx, case in enumerate(cases):
        cands = [c["text"] for c in case.candidates]
        _, rel, p_none, ms = _score_shuffled(model, tok, specials, device, case.query, cands, 2000 + idx)
        if len(cands) <= 16:
            lat16.append(ms)
        conf = 1.0 - p_none
        if case.target_id is None:
            absent.append(conf)
            continue
        present.append(conf)
        order = sorted(range(len(rel)), key=lambda i: rel[i], reverse=True)
        ranked = [case.candidates[i]["id"] for i in order]
        hit = int(ranked[0] == case.target_id)
        if not hit:
            misses.append(f"{case.name}(got={ranked[0]},want={case.target_id})")
        hits_all.append(hit)
        rrs.append(1.0 / (ranked.index(case.target_id) + 1))
        (hits_16 if len(cands) <= 16 else hits_32).append(hit)
        if case.category == "dup_16":
            hits_dup.append(hit)
        elif case.category == "sem_16":
            hits_sem.append(hit)
    return {
        "top1": round(sum(hits_all) / len(hits_all), 4),
        "hits": f"{sum(hits_all)}/{len(hits_all)}",
        "top1_16": round(sum(hits_16) / len(hits_16), 4),
        "top1_32": round(sum(hits_32) / len(hits_32), 4),
        "top1_dup": round(sum(hits_dup) / len(hits_dup), 4),
        "top1_sem": round(sum(hits_sem) / len(hits_sem), 4),
        "mrr": round(sum(rrs) / len(rrs), 4),
        "absent_auroc": round(_auroc(present, absent), 4),
        "warm_16c_p50_ms": round(_pct(lat16, 0.50), 2),
        "warm_16c_p95_ms": round(_pct(lat16, 0.95), 2),
        "misses": misses,
    }


def eval_billing_save(model: Any, tok: Any, specials: tuple[str, ...], device: torch.device) -> dict[str, Any]:
    cands = ["button | Save | Shipping |  | ", "button | Save | Billing |  | "]
    out = {}
    for q in ("Save | Billing", "Click Save within Billing", "Save Billing", "Save"):
        probs, rel, _ = score_listwise(model, q, cands, tok, specials, device)
        out[q] = {
            "e7_billing_p": round(probs[1], 4),
            "e2_shipping_p": round(probs[0], 4),
            "p_margin": round(probs[1] - probs[0], 4),
            "logit_margin": round(rel[1] - rel[0], 4),
            "winner": "e7" if rel[1] > rel[0] else "e2",
        }
    return out


def audit_permutation(model: Any, tok: Any, specials: tuple[str, ...], device: torch.device, rows: list[dict[str, Any]]) -> dict[str, Any]:
    agree = 0
    diffs: list[float] = []
    for r in rows[:64]:
        q = format_query(str(r["query"]), r.get("within"), r.get("verb"))
        cands = [str(r["pos"])] + list(r["negs"])
        _, r1, _ = score_listwise(model, q, cands, tok, specials, device)
        _, r2_rev, _ = score_listwise(model, q, list(reversed(cands)), tok, specials, device)
        r2 = list(reversed(r2_rev))
        agree += int(max(range(len(r1)), key=lambda i: r1[i]) == max(range(len(r2)), key=lambda i: r2[i]))
        diffs.extend(abs(a - b) for a, b in zip(r1, r2))
    return {
        "n": min(64, len(rows)),
        "top1_agreement": round(agree / max(1, min(64, len(rows))), 4),
        "mean_abs_logit_diff": round(sum(diffs) / max(1, len(diffs)), 4),
        "max_abs_logit_diff": round(max(diffs) if diffs else 0.0, 4),
    }


def _parse_cand(cid: str, s: str) -> dict[str, str]:
    parts = [p.strip() for p in s.split("|")]
    while len(parts) < 5:
        parts.append("")
    return {"id": cid, "role": parts[0], "name": parts[1], "ancestor": parts[2], "state": parts[3]}


def score_atomic(
    src: Path,
    out: Path,
    model: Any,
    tok: Any,
    specials: tuple[str, ...],
    device: torch.device,
    confirm_src: Path | None = None,
) -> dict[str, Any]:
    rows_out: list[dict[str, Any]] = []
    hits, pres_n, abs_n = 0, 0, 0
    lats: list[float] = []
    t0 = time.perf_counter()
    for idx, line in enumerate(open(src, "r", encoding="utf-8")):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        is_abs = bool(r.get("absent"))
        c_strs = list(r["negs"]) if is_abs else ([str(r["pos"])] + list(r["negs"]))
        if not c_strs:
            continue
        cands = [_parse_cand(f"e{i}", s) for i, s in enumerate(c_strs)]
        q = format_query(str(r["query"]), r.get("within"), r.get("verb"))
        probs, rel, p_none, ms = _score_shuffled(model, tok, specials, device, q, c_strs, 3000 + idx)
        lats.append(ms)
        if is_abs:
            abs_n += 1
        else:
            pres_n += 1
            if len(rel) == 1 or rel[0] > max(rel[1:]):
                hits += 1
        rows_out.append(
            {
                "query": r["query"],
                "verb": r.get("verb") or "click",
                "within": r.get("within"),
                "candidates": cands,
                "response": {"scores": probs, "logits": rel, "abstention": p_none, "model": LISTWISE_MODEL_NAME},
                "correct": None if is_abs else "e0",
                "confirm": False,
                "origin": r.get("origin"),
            }
        )
    confirm_n = 0
    if confirm_src and confirm_src.is_file():
        for idx, line in enumerate(open(confirm_src, "r", encoding="utf-8")):
            r = json.loads(line)
            if not r.get("confirm"):
                continue
            c_strs = [f"{c['role']} | {c['name']} | {c['ancestor']} | {c['state']} | " for c in r["candidates"]]
            q = format_query(str(r["query"]), r.get("within"), r.get("verb"))
            probs, rel, p_none, _ = _score_shuffled(model, tok, specials, device, q, c_strs, 4000 + idx)
            r["response"] = {"scores": probs, "logits": rel, "abstention": p_none, "model": LISTWISE_MODEL_NAME}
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
        "present_n": pres_n,
        "present_top1": round(hits / max(1, pres_n), 4),
        "absent_n": abs_n,
        "confirm_n": confirm_n,
        "p50_ms": round(_pct(lats, 0.50), 2),
        "p95_ms": round(_pct(lats, 0.95), 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate single-pass listwise Ettin-400M bundle.")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=default_model_dir())
    p.add_argument("--norm-dir", type=Path, default=default_train_dir() / "normalized")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--atomic-prefix", type=str, default="eval_atomic_v4")
    p.add_argument("--confirm-src", type=Path, default=default_train_dir() / "confirm_80.jsonl")
    p.add_argument("--max-rows", type=int, default=0)
    args = p.parse_args()

    enforce_kfd_safety("cuda", False)
    device = torch.device("cuda:0")
    model_fp32, tok, specials, bid = load_listwise_bundle(args.bundle, args.model_dir)
    m2w_rows = _load_jsonl(args.norm_dir / "mind2web_test_website.jsonl")

    # FP32 CPU parity sample before casting to FP16 Triton
    parity_rows = m2w_rows[:2]
    cpu_rels: list[list[float]] = []
    model_fp32.eval()
    for r in parity_rows:
        q = format_query(str(r["query"]), r.get("within"), r.get("verb"))
        _, rel, _ = score_listwise(model_fp32, q, [str(r["pos"])] + list(r["negs"]), tok, specials, torch.device("cpu"), use_triton=False)
        cpu_rels.append(rel)

    cast_listwise_fp16(model_fp32)
    model = model_fp32.eval().to(device)
    patch_modernbert_triton(model.encoder)
    torch.cuda.reset_peak_memory_stats()

    diffs = []
    for r, cr in zip(parity_rows, cpu_rels):
        q = format_query(str(r["query"]), r.get("within"), r.get("verb"))
        _, gr, _ = score_listwise(model, q, [str(r["pos"])] + list(r["negs"]), tok, specials, device, use_triton=True)
        diffs.extend(abs(a - b) for a, b in zip(cr, gr))

    # Measure warm K=24 latency directly
    k24_lat = []
    k24_sample = [r for r in _load_jsonl(args.norm_dir / "webchain_test.jsonl") if len(r["negs"]) >= 23][:20]
    for r in k24_sample:
        q = format_query(str(r["query"]), r.get("within"), r.get("verb"))
        cs = [str(r["pos"])] + list(r["negs"])[:23]
        t0 = time.perf_counter()
        score_listwise(model, q, cs, tok, specials, device, use_triton=True)
        k24_lat.append((time.perf_counter() - t0) * 1000.0)

    train_dir = args.norm_dir.parent
    result: dict[str, Any] = {
        "bundle_id": bid,
        "bundle_mode": "listwise",
        "mind2web_test_website": eval_dataset("mind2web_test_website", m2w_rows, model, tok, specials, device, args.max_rows),
        "webchain_test": eval_dataset("webchain_test", _load_jsonl(args.norm_dir / "webchain_test.jsonl"), model, tok, specials, device, args.max_rows),
        "ubuntu_atspi_test": eval_dataset("ubuntu_atspi_test", _load_jsonl(args.norm_dir / "ubuntu_atspi_test.jsonl"), model, tok, specials, device, args.max_rows),
        "bench_27": eval_bench27(model, tok, specials, device),
        "billing_save": eval_billing_save(model, tok, specials, device),
        "permutation_audit": audit_permutation(model, tok, specials, device, m2w_rows),
        "fp16_vs_fp32": {
            "n_cands": len(diffs),
            "mean_abs_logit_diff": round(sum(diffs) / max(1, len(diffs)), 6),
            "max_abs_logit_diff": round(max(diffs) if diffs else 0.0, 6),
        },
        "warm_24c_latency": {"p50_ms": round(_pct(k24_lat, 0.50), 2), "p95_ms": round(_pct(k24_lat, 0.95), 2)},
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
    }
    if not args.max_rows:
        result["atomic"] = {
            "fit": score_atomic(args.norm_dir / "mind2web_atomic_bal_fit.jsonl", train_dir / f"{args.atomic_prefix}_fit.jsonl", model, tok, specials, device),
            "select": score_atomic(args.norm_dir / "mind2web_atomic_bal_select.jsonl", train_dir / f"{args.atomic_prefix}_select.jsonl", model, tok, specials, device),
            "certify": score_atomic(args.norm_dir / "mind2web_atomic_bal_certify.jsonl", train_dir / f"{args.atomic_prefix}_certify.jsonl", model, tok, specials, device, args.confirm_src),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
