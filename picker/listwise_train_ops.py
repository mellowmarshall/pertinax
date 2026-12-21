from __future__ import annotations

import contextlib
import math
import random
from collections import defaultdict
from typing import Any

import torch
import torch.nn.functional as F

from listwise_model import ListwiseModernBertPicker, format_query, pack_batch, score_listwise
from v5_format import compute_auroc, format_v5_row, symmetric_absent_scores


def build_listwise_optimizer(
    model: ListwiseModernBertPicker,
    enc_lr: float,
    head_lr: float,
    llrd: float,
    weight_decay: float,
    warmup_ratio: float,
    total_steps: int,
    lora_wd: float = 0.01,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR, list[torch.nn.Parameter]]:
    no_decay = ("bias", "norm", "Norm", "LayerNorm", "slot_type_emb")
    n_layers = len(model.encoder.layers)
    groups: dict[tuple[float, float], list[torch.nn.Parameter]] = defaultdict(list)

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_lora = ".lora_" in name
        wd = 0.0 if any(nd in name for nd in no_decay) else (lora_wd if is_lora else weight_decay)
        if not name.startswith("encoder."):
            lr = head_lr
        elif name.startswith("encoder.layers."):
            try:
                idx = int(name.split(".")[2])
            except (IndexError, ValueError):
                idx = 0
            lr = enc_lr * (llrd ** max(0, n_layers - 1 - idx))
        elif name.startswith("encoder.embeddings."):
            lr = enc_lr * (llrd ** n_layers)
        else:
            lr = enc_lr
        groups[(lr, wd)].append(p)

    param_groups = [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]
    trainable = [p for _, ps in groups.items() for p in ps]
    opt = torch.optim.AdamW(param_groups, eps=1e-6, fused=torch.cuda.is_available())
    warmup = max(1, int(round(total_steps * warmup_ratio)))

    def _lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = min(1.0, max(0.0, float(step - warmup) / float(max(1, total_steps - warmup))))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn), trainable


def prepare_listwise_item(
    rec: dict[str, Any],
    max_negs: int,
    rng: random.Random,
    verb_drop: float = 0.30,
    title_hoist: bool = False,
) -> tuple[str, list[str], int, list[float] | None]:
    is_abs = bool(rec.get("absent"))
    raw_negs = list(rec["negs"])

    if is_abs:
        cands = raw_negs[:max_negs] if len(raw_negs) <= max_negs else (raw_negs[:4] + rng.sample(raw_negs[4:], max_negs - 4))
        rng.shuffle(cands)
        if title_hoist:
            q, cands, _ = format_v5_row(str(rec["query"]), cands, rec.get("within"), rec.get("verb"), verb_drop=verb_drop, rng=rng, hoist_title=True)
        else:
            v = None if (rec.get("verb") and rng.random() < verb_drop) else rec.get("verb")
            q = format_query(str(rec["query"]), rec.get("within"), v)
        return q, cands, 0, None

    raw_tp = rec.get("teacher_probs")
    if raw_tp and len(raw_tp) == 1 + len(raw_negs) and len(raw_negs) <= max_negs:
        paired = [(str(rec["pos"]), float(raw_tp[0]))] + [(n, float(p)) for n, p in zip(raw_negs, raw_tp[1:])]
        rng.shuffle(paired)
        cands = [c for c, _ in paired]
        tprobs = [0.0] + [max(0.0, p) for _, p in paired]
        s = sum(tprobs)
        tprobs = [p / s for p in tprobs] if s > 0.0 else None
        if title_hoist:
            q, cands, _ = format_v5_row(str(rec["query"]), cands, rec.get("within"), rec.get("verb"), verb_drop=verb_drop, rng=rng, hoist_title=True)
        else:
            v = None if (rec.get("verb") and rng.random() < verb_drop) else rec.get("verb")
            q = format_query(str(rec["query"]), rec.get("within"), v)
        return q, cands, -1, tprobs

    if len(raw_negs) > max_negs:
        hard_k = min(6, max_negs)
        negs = raw_negs[:hard_k] + rng.sample(raw_negs[hard_k:], max_negs - hard_k)
    else:
        negs = raw_negs
    cands = [str(rec["pos"])] + negs
    perm = list(range(len(cands)))
    rng.shuffle(perm)
    cands_shuf = [cands[i] for i in perm]
    y_slot = 1 + perm.index(0)
    if title_hoist:
        q, cands_shuf, _ = format_v5_row(str(rec["query"]), cands_shuf, rec.get("within"), rec.get("verb"), verb_drop=verb_drop, rng=rng, hoist_title=True)
    else:
        v = None if (rec.get("verb") and rng.random() < verb_drop) else rec.get("verb")
        q = format_query(str(rec["query"]), rec.get("within"), v)
    return q, cands_shuf, y_slot, None


def compute_listwise_loss(
    raw_logits: torch.Tensor,
    slot_mask: torch.Tensor,
    targets: list[int],
    tprobs_list: list[list[float] | None],
    margin_w: float,
    margin_val: float,
) -> torch.Tensor:
    terms: list[torch.Tensor] = []
    for bi, (y, tp) in enumerate(zip(targets, tprobs_list)):
        k = int(slot_mask[bi].sum().item())
        lg = raw_logits[bi, :k]
        if tp is not None and len(tp) == k:
            t = torch.tensor(tp, device=lg.device, dtype=torch.float32)
            t = t / t.sum().clamp_min(1e-8)
            terms.append(F.kl_div(F.log_softmax(lg, dim=0), t, reduction="sum"))
        else:
            ce = F.cross_entropy(lg.unsqueeze(0), torch.tensor([y], device=lg.device, dtype=torch.long))
            if y > 0 and k > 2 and margin_w > 0.0:
                others = torch.cat([lg[:y], lg[y + 1 :]], dim=0)
                mg = F.relu(margin_val - (lg[y] - others.max()))
                terms.append(ce + margin_w * mg)
            else:
                terms.append(ce)
    return torch.stack(terms).mean()


def compute_perm_kl_loss(
    model: ListwiseModernBertPicker,
    qs: list[str],
    cl: list[list[str]],
    orig_logits: torch.Tensor,
    orig_slot_mask: torch.Tensor,
    tok: Any,
    specials: tuple[str, ...],
    device: torch.device,
    use_triton: bool,
) -> torch.Tensor:
    rev_cl = [list(reversed(c)) for c in cl]
    enc_r = pack_batch(qs, rev_cl, tok, specials, model.cfg)
    rev_logits = model(
        enc_r["input_ids"].to(device),
        enc_r["seq_lens"].to(device),
        enc_r["marker_pos"].to(device),
        enc_r["span_ids"].to(device),
        enc_r["slot_mask"].to(device),
        use_triton=use_triton,
    )
    kls: list[torch.Tensor] = []
    for bi in range(len(qs)):
        k = int(orig_slot_mask[bi].sum().item())
        if k < 3:
            continue
        p_orig = orig_logits[bi, :k]
        p_rev_aligned = torch.cat([rev_logits[bi, :1], torch.flip(rev_logits[bi, 1:k], dims=(0,))], dim=0)
        lp1, lp2 = F.log_softmax(p_orig, dim=0), F.log_softmax(p_rev_aligned, dim=0)
        q1, q2 = lp1.detach().exp(), lp2.detach().exp()
        kls.append(0.5 * (F.kl_div(lp1, q2, reduction="sum") + F.kl_div(lp2, q1, reduction="sum")))
    return torch.stack(kls).mean() if kls else torch.zeros((), device=orig_logits.device)


@torch.inference_mode()
def evaluate_listwise_dev(
    model: ListwiseModernBertPicker,
    val_rows: list[dict[str, Any]],
    tok: Any,
    specials: tuple[str, ...],
    device: torch.device,
    use_triton: bool,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    model.eval()
    by_b: dict[str, dict[str, Any]] = defaultdict(lambda: {"hits": 0, "pres_n": 0, "abs_n": 0, "pres_r": [], "abs_r": [], "pres_p": [], "abs_p": []})
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=amp_dtype)) if (amp_dtype is not None and device.type == "cuda") else contextlib.nullcontext
    for idx, rec in enumerate(val_rows):
        b = str(rec.get("bench") or "default")
        is_abs = bool(rec.get("absent"))
        raw_cands = list(rec["negs"]) if is_abs else ([str(rec["pos"])] + list(rec["negs"]))
        if not raw_cands:
            continue
        if model.cfg.title_hoist:
            q, fmt_cands, _ = format_v5_row(str(rec["query"]), raw_cands, rec.get("within"), rec.get("verb"), hoist_title=True)
        else:
            q, fmt_cands = format_query(str(rec["query"]), rec.get("within"), rec.get("verb")), raw_cands
        perm = list(range(len(fmt_cands)))
        random.Random(1000 + idx).shuffle(perm)
        shuf = [fmt_cands[i] for i in perm]
        with amp_ctx():
            _, rel, _ = score_listwise(model, q, shuf, tok, specials, device, use_triton=use_triton)
        max_r, one_minus_pn = symmetric_absent_scores(rel)
        st_b = by_b[b]
        if is_abs:
            st_b["abs_n"] += 1
            st_b["abs_r"].append(max_r)
            st_b["abs_p"].append(one_minus_pn)
        else:
            st_b["pres_n"] += 1
            st_b["pres_r"].append(max_r)
            st_b["pres_p"].append(one_minus_pn)
            best_shuf = max(range(len(rel)), key=lambda j: rel[j])
            st_b["hits"] += int(perm[best_shuf] == 0)
            neg_rels = [rel[j] for j in range(len(rel)) if perm[j] != 0]
            if neg_rels:
                nr_max, nr_p = symmetric_absent_scores(neg_rels)
                st_b["abs_r"].append(nr_max)
                st_b["abs_p"].append(nr_p)

    buckets: dict[str, dict[str, Any]] = {}
    top1s: list[float] = []
    for b in sorted(by_b):
        d = by_b[b]
        t1 = d["hits"] / max(1, d["pres_n"])
        top1s.append(t1)
        buckets[b] = {
            "pres_n": d["pres_n"],
            "abs_n": d["abs_n"],
            "top1": round(t1, 4),
            "absent_auroc": round(compute_auroc(d["pres_r"], d["abs_r"]), 4),
            "absent_auroc_p_none": round(compute_auroc(d["pres_p"], d["abs_p"]), 4),
        }
    return {
        "val_n": len(val_rows),
        "val_macro_top1": round(sum(top1s) / max(1, len(top1s)), 4),
        "buckets": buckets,
    }
