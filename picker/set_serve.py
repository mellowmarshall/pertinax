from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any, Callable

import torch

from gpu_backend import configure_modernbert_gpu, gpu_serve_dtype, prepare_cuda_runtime, uses_rocm_triton
from set_model import (
    PAIRS_PER_CHUNK,
    cast_set_dtype,
    collate_pairs,
    format_pairs,
    is_set_bundle,
    load_set_bundle,
    set_model_name,
)

__all__ = ["SetRunner", "is_set_bundle", "relative_scores"]


def relative_scores(logits: list[float]) -> tuple[list[float], list[float], float]:
    none = logits[0]
    rel = [x - none for x in logits[1:]]
    sm = torch.softmax(torch.tensor([0.0, *rel], dtype=torch.float32), dim=-1)
    return [float(p) for p in sm[1:].tolist()], rel, float(sm[0].item())


class SetRunner:
    use_triton: bool = False

    def __init__(
        self, bundle_dir: Path, model_root: Path, device: str, use_gpu: bool, pairs_per_chunk: int = PAIRS_PER_CHUNK,
        *, tight_buckets: bool = False,
    ) -> None:
        self.model, self.tok, self.specials, self.bundle_id = load_set_bundle(bundle_dir, model_root)
        self.device = torch.device(device)
        self.use_gpu = use_gpu
        self.use_triton = use_gpu and uses_rocm_triton(self.device)
        self.serve_dtype = gpu_serve_dtype(self.device) if use_gpu else torch.float32
        self.tight_buckets = tight_buckets
        self.pairs_per_chunk = max(1, int(pairs_per_chunk))
        self.model_name = set_model_name(self.model.cfg.base_model)
        self.bundle_mode = "set"
        if use_gpu:
            prepare_cuda_runtime(self.device)
            cast_set_dtype(self.model, self.serve_dtype)
            self.model.eval().to(self.device)
            self.backend = configure_modernbert_gpu(self.model.encoder, self.device, self.serve_dtype)
        else:
            self.model.float().eval().to(self.device)
            self.backend = "cpu_fp32"

    @torch.inference_mode()
    def score(
        self,
        query: str,
        cand_texts: list[str],
        verb: str | None,
        guard: Callable[[], contextlib.AbstractContextManager[Any]],
    ) -> tuple[list[float], list[float], float]:
        if not cand_texts:
            return [], [], 1.0
        pairs = format_pairs(query, cand_texts, self.specials, self.model.cfg, within=None, verb=verb)
        chunks, restore = collate_pairs(pairs, self.tok, self.model.cfg.max_length, self.pairs_per_chunk, tight_buckets=self.tight_buckets)
        with guard():
            moved = [(ids.to(self.device), mask if self.use_triton else mask.to(self.device)) for ids, mask in chunks]
            logits = self.model(moved, restore.to(self.device), [len(cand_texts)], use_triton=self.use_triton)[0][0].float().cpu()
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite logits from set model")
        return relative_scores([float(x) for x in logits.tolist()])

    @torch.inference_mode()
    def score_batch(
        self,
        items: list[tuple[str, list[str], str | None]],
        guard: Callable[[], contextlib.AbstractContextManager[Any]],
    ) -> list[tuple[list[float], list[float], float]]:
        results: list[tuple[list[float], list[float], float]] = [([], [], 1.0)] * len(items)
        active = [(idx, q, cands, verb) for idx, (q, cands, verb) in enumerate(items) if cands]
        if not active:
            return results
        pairs: list[list[str]] = []
        sizes: list[int] = []
        for _, q, cands, verb in active:
            pairs.extend(format_pairs(q, cands, self.specials, self.model.cfg, within=None, verb=verb))
            sizes.append(len(cands))
        chunks, restore = collate_pairs(
            pairs,
            self.tok,
            self.model.cfg.max_length,
            self.pairs_per_chunk,
            tight_buckets=self.tight_buckets,
        )
        with guard():
            moved = [(ids.to(self.device), mask if self.use_triton else mask.to(self.device)) for ids, mask in chunks]
            logits = self.model(moved, restore.to(self.device), sizes, use_triton=self.use_triton)[0].float().cpu()
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite logits from set model")
        for row_idx, (orig_idx, _, _, _) in enumerate(active):
            row = logits[row_idx, : sizes[row_idx] + 1].tolist()
            results[orig_idx] = relative_scores([float(x) for x in row])
        return results
