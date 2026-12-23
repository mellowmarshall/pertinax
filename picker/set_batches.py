from __future__ import annotations

import random
from typing import Any

import torch

from prep_v6_data import row_cands
from set_model import SetConfig, SetRerankerPicker, collate_pairs, format_pairs


def pair_lengths(rows: list[dict[str, Any]], tok: Any, specials: tuple[str, ...], cfg: SetConfig) -> list[list[int]]:
    result: list[list[int]] = []
    for start in range(0, len(rows), 256):
        pairs: list[list[str]] = []
        ends = [0]
        for r in rows[start : start + 256]:
            pairs += format_pairs(r["query"], row_cands(r), specials, cfg, within=r.get("within"), verb=r.get("verb"))
            ends.append(len(pairs))
        ids = tok(pairs, padding=False, truncation=True, max_length=cfg.max_length, split_special_tokens=True)["input_ids"]
        result.extend(sorted(len(x) for x in ids[a:b]) for a, b in zip(ends, ends[1:]))
    return result


def padded_cost(ordered: list[int], chunk: int) -> int:
    n = len(ordered)
    return sum((min(n, s + chunk) - s) * ordered[min(n, s + chunk) - 1] for s in range(0, n, chunk))


def pack_by_tokens(idx: list[int], lens: list[list[int]], max_tokens: int, chunk: int) -> list[list[int]]:
    out: list[list[int]] = []
    held: list[int] = []
    for i in sorted(idx, key=lambda j: (lens[j][-1], len(lens[j]), j)):
        merged = sorted(held + lens[i])
        if not out or padded_cost(merged, chunk) > max_tokens:
            out.append([])
            merged = lens[i]
        out[-1].append(i)
        held = merged
    return out


def plan_epoch(lens: list[list[int]], rows_per_step: int, max_tokens: int, chunk: int, seed: int, epoch: int) -> list[list[list[int]]]:
    order = list(range(len(lens)))
    random.Random(seed + 1009 * epoch).shuffle(order)
    return [pack_by_tokens(order[s : s + rows_per_step], lens, max_tokens, chunk) for s in range(0, len(order), rows_per_step)]


def forward_rows(
    model: SetRerankerPicker, items: list[tuple[str, list[str], str | None, str | None]], tok: Any,
    specials: tuple[str, ...], device: torch.device, pairs_per_chunk: int,
    use_triton: bool = False, tight_buckets: bool = False, max_chunk_tokens: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[int], int]:
    pairs: list[list[str]] = []
    for query, cands, within, verb in items:
        pairs += format_pairs(query, cands, specials, model.cfg, within=within, verb=verb)
    sizes = [len(c) for _, c, _, _ in items]
    chunks, restore = collate_pairs(
        pairs, tok, model.cfg.max_length, pairs_per_chunk, max_chunk_tokens=max_chunk_tokens, tight_buckets=tight_buckets,
    )
    tokens = sum(ids.numel() for ids, _ in chunks)
    oversized = max_chunk_tokens is not None and tokens > max_chunk_tokens and not getattr(model.encoder, "is_gradient_checkpointing", False)
    moved = [(ids.to(device), mask if use_triton else mask.to(device)) for ids, mask in chunks]
    logits, _, base = model(moved, restore.to(device), sizes, use_triton=use_triton, checkpoint_chunks=oversized)
    return logits, base, sizes, tokens
