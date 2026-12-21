from __future__ import annotations

import contextlib
import random
from typing import Any

import torch
import torch.nn.functional as F

from lora_bundle import forward_logits


def _query_text(rec: dict[str, Any]) -> str:
    w = str(rec.get("within") or "").strip()
    return f"{rec['query']} | {w}" if w else str(rec["query"])


def compute_multitask_loss(
    logits_fp32: torch.Tensor,
    group_sizes: list[int],
    meta: list[dict[str, Any]],
    temperature: float,
    bce_weight: float,
    margin_weight: float = 0.2,
    margin_val: float = 1.0,
    kl_weight: float = 0.3,
    kl_temp: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    infonce_terms: list[torch.Tensor] = []
    margin_terms: list[torch.Tensor] = []
    kl_terms: list[torch.Tensor] = []
    bce_terms: list[torch.Tensor] = []
    offset = 0
    for g, m in zip(group_sizes, meta):
        seg = logits_fp32[offset : offset + g]
        offset += g
        if m.get("absent"):
            bce_terms.append(
                0.5 * F.binary_cross_entropy_with_logits(seg, torch.zeros_like(seg))
                + 0.5 * F.binary_cross_entropy_with_logits(seg.max(), torch.zeros((), device=seg.device, dtype=seg.dtype))
            )
            continue
        tprobs = m.get("teacher_probs")
        if tprobs and len(tprobs) == g:
            tp = torch.tensor(tprobs, device=seg.device, dtype=torch.float32)
            tp = tp.clamp_min(1e-6)
            tp = tp / tp.sum()
            log_sp = F.log_softmax(seg / kl_temp, dim=0)
            kl_terms.append(F.kl_div(log_sp, tp, reduction="sum") * (kl_temp * kl_temp))
        pos_bce = F.binary_cross_entropy_with_logits(seg[0], torch.ones_like(seg[0]))
        if g > 1:
            target = torch.zeros((1,), device=seg.device, dtype=torch.long)
            infonce_terms.append(F.cross_entropy((seg / temperature).unsqueeze(0), target))
            hard_neg = seg[1:].max()
            margin_terms.append(F.relu(margin_val - (seg[0] - hard_neg)))
            neg_bce = F.binary_cross_entropy_with_logits(seg[1:], torch.zeros_like(seg[1:]))
            bce_terms.append(0.5 * (pos_bce + neg_bce))
        else:
            bce_terms.append(pos_bce)

    zero = torch.zeros((), device=logits_fp32.device)
    loss_ce = torch.stack(infonce_terms).mean() if infonce_terms else zero
    loss_mg = torch.stack(margin_terms).mean() if margin_terms else zero
    loss_kl = torch.stack(kl_terms).mean() if kl_terms else zero
    loss_bce = torch.stack(bce_terms).mean() if bce_terms else zero
    total = loss_ce + margin_weight * loss_mg + kl_weight * loss_kl + bce_weight * loss_bce
    return total, loss_ce, loss_bce


def _auroc(pos_vals: list[float], neg_vals: list[float]) -> float:
    if not pos_vals or not neg_vals:
        return 0.0
    ps = sorted(pos_vals)
    ns = sorted(neg_vals)
    i = 0
    wins = 0.0
    n_len = len(ns)
    for p in ps:
        while i < n_len and ns[i] < p:
            i += 1
        j = i
        while j < n_len and ns[j] == p:
            j += 1
        wins += i + 0.5 * (j - i)
    return wins / float(len(ps) * n_len)


def evaluate_val_full(
    model: torch.nn.Module,
    val_rows: list[dict[str, Any]],
    tokenizer: Any,
    device: torch.device,
    use_triton: bool,
    max_length: int,
    temperature: float,
    bce_weight: float,
    chunk_size: int = 64,
) -> dict[str, Any]:
    if not val_rows:
        return {}
    model.eval()
    losses: list[float] = []
    hits = 0
    present_n = 0
    present_scores: list[float] = []
    absent_scores: list[float] = []
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.float16)) if use_triton else contextlib.nullcontext
    with torch.inference_mode():
        for r in val_rows:
            is_abs = bool(r.get("absent"))
            cands = list(r["negs"]) if is_abs else ([r["pos"]] + list(r["negs"]))
            if not cands:
                continue
            pairs = [[_query_text(r), c] for c in cands]
            chunks: list[torch.Tensor] = []
            for start in range(0, len(pairs), chunk_size):
                enc = tokenizer(
                    pairs[start : start + chunk_size],
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    split_special_tokens=True,
                    return_tensors="pt",
                )
                ids = enc["input_ids"].to(device)
                mask = enc["attention_mask"].to(device)
                with amp_ctx():
                    chunks.append(forward_logits(model, ids, mask, use_triton))
            logits = torch.cat(chunks, dim=0)
            loss, _, _ = compute_multitask_loss(
                logits, [len(cands)], [{"absent": is_abs}], temperature, bce_weight
            )
            losses.append(float(loss.item()))
            if is_abs:
                absent_scores.append(float(logits.max().item()))
            else:
                present_n += 1
                present_scores.append(float(logits.max().item()))
                if len(cands) > 1:
                    neg_max = float(logits[1:].max().item())
                    absent_scores.append(neg_max)
                    hits += int(float(logits[0].item()) > neg_max)
                else:
                    hits += int(float(logits[0].item()) > 0.0)
    return {
        "val_n": len(losses),
        "val_present_n": present_n,
        "val_loss": round(sum(losses) / max(1, len(losses)), 6),
        "val_top1": round(hits / max(1, present_n), 4),
        "val_absent_auroc": round(_auroc(present_scores, absent_scores), 4),
    }


def collate_multitask(
    records: list[dict[str, Any]],
    tokenizer: Any,
    max_length: int,
    max_negs: int,
    rng: random.Random,
) -> tuple[dict[str, torch.Tensor], list[int], list[dict[str, Any]]]:
    pairs: list[list[str]] = []
    group_sizes: list[int] = []
    meta: list[dict[str, Any]] = []
    for rec in records:
        q_text = _query_text(rec)
        if rec.get("absent"):
            negs = list(rec["negs"])
            cap = max(1, max_negs)
            if len(negs) > cap:
                hard_k = min(3, cap)
                negs = negs[:hard_k] + rng.sample(negs[hard_k:], cap - hard_k)
            if not negs:
                continue
            for n in negs:
                pairs.append([q_text, n])
            group_sizes.append(len(negs))
            meta.append({"absent": True, "teacher_probs": None})
            continue
        raw_negs = list(rec["negs"])
        raw_tp = rec.get("teacher_probs")
        if raw_tp and len(raw_tp) == 1 + len(raw_negs) and len(raw_negs) <= max_negs:
            negs = raw_negs
            tprobs: list[float] | None = [float(x) for x in raw_tp]
        else:
            tprobs = None
            if max_negs <= 0:
                negs = []
            elif len(raw_negs) > max_negs:
                hard_k = min(3, max_negs)
                negs = raw_negs[:hard_k] + rng.sample(raw_negs[hard_k:], max_negs - hard_k)
            else:
                negs = raw_negs
        pairs.append([q_text, rec["pos"]])
        for n in negs:
            pairs.append([q_text, n])
        group_sizes.append(1 + len(negs))
        meta.append({"absent": False, "teacher_probs": tprobs})
    enc = tokenizer(
        pairs,
        padding=True,
        truncation=True,
        max_length=max_length,
        split_special_tokens=True,
        return_tensors="pt",
    )
    return enc, group_sizes, meta
