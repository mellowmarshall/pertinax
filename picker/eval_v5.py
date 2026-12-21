from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candidate_norm import default_model_dir, default_train_dir
from listwise_model import load_listwise_bundle, score_listwise, format_query
from pointwise_model import load_pointwise_bundle, score_pointwise
from v5_format import compute_auroc, format_v5_row, symmetric_absent_scores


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


def _parse_cand(cid: str, s: str) -> dict[str, str]:
    parts = [p.strip() for p in s.split("|")]
    while len(parts) < 5:
        parts.append("")
    return {"id": cid, "role": parts[0], "name": parts[1], "ancestor": parts[2], "state": parts[3]}


def _score_one(
    kind: str,
    model: Any,
    tok: Any,
    specials: tuple[str, ...],
    device: torch.device,
    rec: dict[str, Any],
    cands: list[str],
    seed: int,
    amp_dtype: torch.dtype | None,
) -> tuple[list[float], float, int]:
    perm = list(range(len(cands)))
    random.Random(seed).shuffle(perm)
    shuf = [cands[i] for i in perm]
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=amp_dtype)) if (amp_dtype is not None and device.type == "cuda") else contextlib.nullcontext
    t0 = time.perf_counter()
    with amp_ctx():
        if kind == "pointwise":
            shuf_scores = score_pointwise(model, str(rec["query"]), shuf, tok, specials, device, within=rec.get("within"), verb=rec.get("verb"))
        else:
            if model.cfg.title_hoist:
                q_fmt, c_fmt, _ = format_v5_row(str(rec["query"]), shuf, rec.get("within"), rec.get("verb"), hoist_title=True)
            else:
                q_fmt, c_fmt = format_query(str(rec["query"]), rec.get("within"), rec.get("verb")), shuf
            _, shuf_scores, _ = score_listwise(model, q_fmt, c_fmt, tok, specials, device, use_triton=False)
    ms = (time.perf_counter() - t0) * 1000.0
    unshuf = [0.0] * len(cands)
    for pos_i, orig_i in enumerate(perm):
        unshuf[orig_i] = float(shuf_scores[pos_i])
    gold_slot = perm.index(0)
    return unshuf, ms, gold_slot


def _eval_split(
    name: str,
    rows: list[dict[str, Any]],
    models: dict[str, tuple[str, Any, Any, tuple[str, ...]]],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    slot_audit: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[list[float]]]]:
    logits_by_model: dict[str, list[list[float]]] = {m: [] for m in models}
    stats: dict[str, dict[str, Any]] = {
        m: {"hits": 0, "rr": [], "pr": [], "ar": [], "pp": [], "ap": [], "lat": [], "s0_hit": 0, "s0_n": 0, "so_hit": 0, "so_n": 0}
        for m in models
    }
    for idx, r in enumerate(rows):
        cands = [str(r["pos"])] + list(r["negs"])
        for mname, (kind, model, tok, specials) in models.items():
            ls, ms, gold_slot = _score_one(kind, model, tok, specials, device, r, cands, 1000 + idx, amp_dtype)
            logits_by_model[mname].append(ls)
            st = stats[mname]
            st["lat"].append(ms)
            rank = 1 + sum(1 for x in ls[1:] if x >= ls[0])
            hit = int(ls[0] > max(ls[1:]))
            st["hits"] += hit
            st["rr"].append(1.0 / rank)
            pm, pp = symmetric_absent_scores(ls)
            st["pr"].append(pm); st["pp"].append(pp)
            if len(ls) > 1:
                am, ap = symmetric_absent_scores(ls[1:])
                st["ar"].append(am); st["ap"].append(ap)
            if slot_audit and len(cands) == 16:
                if gold_slot == 0:
                    st["s0_n"] += 1; st["s0_hit"] += hit
                else:
                    st["so_n"] += 1; st["so_hit"] += hit
    out: dict[str, dict[str, Any]] = {}
    for mname, st in stats.items():
        d: dict[str, Any] = {
            "name": name, "n": len(rows), "hits": st["hits"],
            "top1": round(st["hits"] / max(1, len(rows)), 4),
            "mrr": round(sum(st["rr"]) / max(1, len(st["rr"])), 4),
            "absent_auroc": round(compute_auroc(st["pr"], st["ar"]), 4),
            "absent_auroc_p_none": round(compute_auroc(st["pp"], st["ap"]), 4),
            "p50_ms": round(_pct(st["lat"], 0.50), 2),
            "p95_ms": round(_pct(st["lat"], 0.95), 2),
        }
        if slot_audit and st["s0_n"]:
            d["slot0_top1"] = round(st["s0_hit"] / st["s0_n"], 4)
            d["slot1_15_top1"] = round(st["so_hit"] / max(1, st["so_n"]), 4)
            d["slot0_gap_pp"] = round(100.0 * (d["slot0_top1"] - d["slot1_15_top1"]), 2)
        out[mname] = d
    return out, logits_by_model


def _perm_audit(kind: str, model: Any, tok: Any, specials: tuple[str, ...], device: torch.device, rows: list[dict[str, Any]], amp_dtype: torch.dtype | None) -> dict[str, Any]:
    if kind == "pointwise":
        return {"n": min(64, len(rows)), "top1_agreement": 1.0, "mean_abs_logit_diff": 0.0, "max_abs_logit_diff": 0.0}
    agree = 0
    diffs: list[float] = []
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=amp_dtype)) if (amp_dtype is not None and device.type == "cuda") else contextlib.nullcontext
    for r in rows[:64]:
        cands = [str(r["pos"])] + list(r["negs"])
        with amp_ctx():
            if model.cfg.title_hoist:
                q1, c1, _ = format_v5_row(str(r["query"]), cands, r.get("within"), r.get("verb"), hoist_title=True)
                q2, c2, _ = format_v5_row(str(r["query"]), list(reversed(cands)), r.get("within"), r.get("verb"), hoist_title=True)
            else:
                q1 = q2 = format_query(str(r["query"]), r.get("within"), r.get("verb"))
                c1, c2 = cands, list(reversed(cands))
            _, r1, _ = score_listwise(model, q1, c1, tok, specials, device, use_triton=False)
            _, r2_rev, _ = score_listwise(model, q2, c2, tok, specials, device, use_triton=False)
        r2 = list(reversed(r2_rev))
        agree += int(max(range(len(r1)), key=lambda i: r1[i]) == max(range(len(r2)), key=lambda i: r2[i]))
        diffs.extend(abs(a - b) for a, b in zip(r1, r2))
    n = max(1, min(64, len(rows)))
    return {"n": n, "top1_agreement": round(agree / n, 4), "mean_abs_logit_diff": round(sum(diffs) / max(1, len(diffs)), 4), "max_abs_logit_diff": round(max(diffs) if diffs else 0.0, 4)}


def _dump_atomic(path: Path, out: Path, kind: str, model: Any, tok: Any, specials: tuple[str, ...], device: torch.device, amp_dtype: torch.dtype | None, confirm_src: Path | None, mname: str) -> dict[str, Any]:
    rows_out, hits, pres_n, abs_n, lats = [], 0, 0, 0, []
    pr, ar = [], []
    for idx, r in enumerate(_load_jsonl(path)):
        is_abs = bool(r.get("absent"))
        c_strs = list(r["negs"]) if is_abs else ([str(r["pos"])] + list(r["negs"]))
        ls, ms, _ = _score_one(kind, model, tok, specials, device, r, c_strs, 3000 + idx, amp_dtype)
        lats.append(ms)
        full = torch.tensor([0.0, *ls], dtype=torch.float32)
        sm = torch.softmax(full, dim=-1)
        probs, p_none = [float(x) for x in sm[1:].tolist()], float(sm[0].item())
        mr, _ = symmetric_absent_scores(ls)
        if is_abs:
            abs_n += 1; ar.append(mr)
        else:
            pres_n += 1; pr.append(mr)
            hits += int(len(ls) == 1 or ls[0] > max(ls[1:]))
        rows_out.append({
            "query": r["query"], "verb": r.get("verb") or "click", "within": r.get("within"),
            "candidates": [_parse_cand(f"e{i}", s) for i, s in enumerate(c_strs)],
            "response": {"scores": probs, "logits": ls, "abstention": p_none, "model": mname},
            "correct": None if is_abs else "e0", "confirm": False, "origin": r.get("origin"),
        })
    confirm_n = 0
    if confirm_src and confirm_src.is_file():
        for idx, line in enumerate(open(confirm_src, "r", encoding="utf-8")):
            r = json.loads(line)
            if not r.get("confirm"):
                continue
            c_strs = [f"{c['role']} | {c['name']} | {c['ancestor']} | {c['state']} | " for c in r["candidates"]]
            ls, _, _ = _score_one(kind, model, tok, specials, device, r, c_strs, 4000 + idx, amp_dtype)
            full = torch.tensor([0.0, *ls], dtype=torch.float32)
            sm = torch.softmax(full, dim=-1)
            r["response"] = {"scores": [float(x) for x in sm[1:].tolist()], "logits": ls, "abstention": float(sm[0].item()), "model": mname}
            rows_out.append(r); confirm_n += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for rr in rows_out:
            f.write(json.dumps(rr) + "\n")
    os.chmod(out, 0o600)
    return {"file": str(out), "present_n": pres_n, "present_top1": round(hits / max(1, pres_n), 4), "absent_n": abs_n, "absent_auroc": round(compute_auroc(pr, ar), 4), "confirm_n": confirm_n, "p50_ms": round(_pct(lats, 0.50), 2)}


def _blend_sweep(logits_map: dict[str, list[list[float]]], m_lw: str, m_pw: str) -> list[dict[str, Any]]:
    lws, pws = logits_map[m_lw], logits_map[m_pw]
    rows = []
    for w in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0):
        hits = sum(int(w * a[0] + (1 - w) * b[0] > max(w * x + (1 - w) * y for x, y in zip(a[1:], b[1:]))) for a, b in zip(lws, pws) if len(a) > 1)
        rows.append({"w_listwise": w, "top1": round(hits / max(1, len(lws)), 4), "hits": hits})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Unified evaluator for v5 pointwise, listwise, and hybrid bundles.")
    p.add_argument("--pw-bundle", type=Path, default=None)
    p.add_argument("--lw-bundle", type=Path, default=None)
    p.add_argument("--model-dir", type=Path, default=default_model_dir())
    p.add_argument("--norm-dir", type=Path, default=default_train_dir() / "normalized")
    p.add_argument("--confirm-src", type=Path, default=default_train_dir() / "confirm_80.jsonl")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None
    models: dict[str, tuple[str, Any, Any, tuple[str, ...]]] = {}
    if args.pw_bundle is not None:
        m, tok, sp, bid = load_pointwise_bundle(args.pw_bundle, args.model_dir)
        models[bid] = ("pointwise", m.eval().to(device), tok, sp)
    if args.lw_bundle is not None:
        m, tok, sp, bid = load_listwise_bundle(args.lw_bundle, args.model_dir)
        models[bid] = ("listwise", m.eval().to(device), tok, sp)
    if not models:
        raise ValueError("Provide at least one of --pw-bundle or --lw-bundle")

    summary: dict[str, Any] = {"models": list(models.keys()), "benchmarks": {}, "perm_audit": {}, "atomic": {}, "hybrid_sweep": {}}
    saved_logits: dict[str, dict[str, list[list[float]]]] = {}
    for bname, fname in (
        ("mind2web_test_website", "mind2web_test_website.jsonl"),
        ("webchain_test", "webchain_test.jsonl"),
        ("ubuntu_atspi_test", "ubuntu_atspi_test.jsonl"),
    ):
        rows = _load_jsonl(args.norm_dir / fname)
        res, lg = _eval_split(bname, rows, models, device, amp_dtype, slot_audit=(bname == "mind2web_test_website"))
        summary["benchmarks"][bname] = res
        saved_logits[bname] = lg

    m2w_rows = _load_jsonl(args.norm_dir / "mind2web_test_website.jsonl")
    for mname, (kind, model, tok, sp) in models.items():
        summary["perm_audit"][mname] = _perm_audit(kind, model, tok, sp, device, m2w_rows, amp_dtype)
        summary["atomic"][mname] = {}
        for tag, fname, csrc in (
            ("fit", "mind2web_atomic_bal_fit.jsonl", None),
            ("select", "mind2web_atomic_bal_select.jsonl", None),
            ("certify", "mind2web_atomic_bal_certify.jsonl", args.confirm_src),
            ("certify_v2_clean", "mind2web_atomic_bal_certify_v2_clean.jsonl", args.confirm_src),
        ):
            fpath = args.norm_dir / fname
            if fpath.is_file():
                summary["atomic"][mname][tag] = _dump_atomic(fpath, args.out_dir / f"eval_atomic_{mname}_{tag}.jsonl", kind, model, tok, sp, device, amp_dtype, csrc, mname)

    if args.pw_bundle and args.lw_bundle:
        pw_id = [k for k, v in models.items() if v[0] == "pointwise"][0]
        lw_id = [k for k, v in models.items() if v[0] == "listwise"][0]
        for bname, lg in saved_logits.items():
            summary["hybrid_sweep"][bname] = _blend_sweep(lg, lw_id, pw_id)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
