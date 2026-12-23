from __future__ import annotations

import contextlib
import math
from collections import defaultdict
from typing import Any

import torch

from prep_v6_data import DEV_BUCKETS, RIVAL_FLAG, row_cands
from set_batches import forward_rows, pack_by_tokens
from set_model import SetRerankerPicker
from v5_format import compute_auroc, parse_cand_fields

VERB_ROLES = {
    "fill": frozenset({"textbox", "searchbox", "combobox", "spinbutton"}),
    "select": frozenset({"combobox", "listbox"}),
}
EXCLUDED_DEV_ORIGINS = frozenset({"imdb"})
ATOMIC_POOL = ("atomic_dev", "atomic_fit")
RISK_CAPS = (0.01, 0.02, 0.03, 0.05)
COVERAGE_WEIGHT, AUROC_WEIGHT = 0.5, 0.25


def coverage_at_risk(items: list[tuple[float, bool, bool]], cap: float, min_accept: int = 50) -> float:
    n_present = sum(p for _, _, p in items)
    wrong = present = best = 0
    for k, (_, ok, is_present) in enumerate(sorted(items, key=lambda x: -x[0]), start=1):
        wrong += not ok
        present += is_present
        if k >= min_accept and wrong / k <= cap:
            best = present
    return best / max(1, n_present)


def dev_metrics(rows: list[dict[str, Any]], rel: list[list[float]]) -> dict[str, Any]:
    stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "hit": 0, "hit_f": 0, "all_n": 0, "all_hit": 0, "pres": [], "abs": [], "risk": [], "clean_pres": [], "clean_risk": []}
    )
    for r, s in zip(rows, rel, strict=True):
        d = stats[str(r["bench"])]
        full = [0.0, *s]
        peak = max(full)
        conf = math.exp(max(s) - peak) / sum(math.exp(x - peak) for x in full)
        if r["absent"]:
            d["abs"].append(max(s))
            d["risk"].append((conf, False, False))
            d["clean_risk"].append((conf, False, False))
            continue
        hit = len(s) == 1 or s[0] > max(s[1:])
        flag = r.get("label_flag")
        d["all_n"] += 1
        d["all_hit"] += hit
        if flag and flag != RIVAL_FLAG:
            continue
        allowed = VERB_ROLES.get(str(r.get("verb")))
        ok = [allowed is None or parse_cand_fields(c)[0].lower() in allowed for c in row_cands(r)]
        rivals = [x for x, o in zip(s[1:], ok[1:]) if o]
        d["n"] += 1
        d["hit"] += hit
        d["hit_f"] += ok[0] and (not rivals or s[0] > max(rivals))
        d["pres"].append(max(s))
        d["risk"].append((conf, hit, True))
        if not flag:
            d["clean_pres"].append(max(s))
            d["clean_risk"].append((conf, hit, True))
    buckets = {
        b: {
            "present_n": d["n"], "hits": d["hit"], "top1": round(d["hit"] / max(1, d["n"]), 4), "top1_role_filtered": round(d["hit_f"] / max(1, d["n"]), 4),
            "top1_with_flagged_labels": round(d["all_hit"] / max(1, d["all_n"]), 4), "absent_n": len(d["abs"]),
            "absent_auroc": round(compute_auroc(d["pres"], d["abs"]), 4) if d["abs"] else None,
        }
        for b, d in sorted(stats.items())
    }
    core = [buckets[b] for b in DEV_BUCKETS if b in buckets]
    if not core:
        raise ValueError(f"Dev data has no row in {DEV_BUCKETS}")
    mean = lambda key: round(sum(b[key] for b in core) / len(core), 4)
    gather = lambda names, key: [x for b in names if b in stats for x in stats[b][key]]
    pool = gather(ATOMIC_POOL, "clean_risk")
    scored = [(gather(names, "clean_pres"), gather(names, "abs")) for names in (ATOMIC_POOL, ("ubuntu_val",))]
    aurocs = [compute_auroc(present, absent) for present, absent in scored if present and absent]
    macro = mean("top1")
    coverage = round(sum(coverage_at_risk(pool, cap) for cap in RISK_CAPS) / len(RISK_CAPS), 4)
    auroc = round(sum(aurocs) / len(aurocs), 4) if aurocs else 0.0
    return {
        "val_n": len(rows), "val_present_n": sum(b["present_n"] for b in buckets.values()), "val_macro_top1": macro,
        "val_macro_top1_role_filtered": mean("top1_role_filtered"),
        "atomic_coverage_at_2pct_wrong": round(coverage_at_risk(gather(("atomic_dev",), "risk"), 0.02), 4),
        "atomic_cov_mean": coverage, "absent_auroc_mean": auroc,
        "val_select_s": round(macro + COVERAGE_WEIGHT * coverage + AUROC_WEIGHT * auroc, 6), "buckets": buckets,
    }


@torch.inference_mode()
def evaluate_dev(
    model: SetRerankerPicker, rows: list[dict[str, Any]], lens: list[list[int]], tok: Any, specials: tuple[str, ...], device: torch.device,
    amp: Any, max_tokens: int, pairs_per_chunk: int,
    use_triton: bool = False, tight_buckets: bool = False, max_chunk_tokens: int | None = None,
) -> dict[str, Any]:
    if any(str(r.get("origin")) in EXCLUDED_DEV_ORIGINS for r in rows):
        raise ValueError("Dev data contains an origin that must not select checkpoints")
    was_training = model.training
    model.eval()
    rel: list[list[float]] = [[] for _ in rows]
    for part in pack_by_tokens(list(range(len(rows))), lens, max_tokens, pairs_per_chunk):
        items = [(rows[i]["query"], row_cands(rows[i]), rows[i].get("within"), rows[i].get("verb")) for i in part]
        with amp():
            logits, _, sizes, _ = forward_rows(model, items, tok, specials, device, pairs_per_chunk, use_triton, tight_buckets, max_chunk_tokens)
        out = logits.float().cpu()
        if not torch.isfinite(out).all():
            ctx = torch.amp.autocast("cuda", enabled=False) if device.type == "cuda" else contextlib.nullcontext()
            with ctx:
                logits, _, sizes, _ = forward_rows(model, items, tok, specials, device, pairs_per_chunk, False, tight_buckets, max_chunk_tokens)
            out = logits.float().cpu()
            if not torch.isfinite(out).all():
                raise RuntimeError("non-finite logits during dev evaluation")
            print(f"[warn] non-finite dev logits ({len(part)} rows); retried batch in fp32", flush=True)
        for row_i, i in enumerate(part):
            rel[i] = (out[row_i, 1 : sizes[row_i] + 1] - out[row_i, 0]).tolist()
    model.train(was_training)
    return dev_metrics(rows, rel)
