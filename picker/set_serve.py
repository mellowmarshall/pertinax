from __future__ import annotations

import contextlib
import warnings
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

from gpu_backend import configure_modernbert_gpu, gpu_serve_dtype, prepare_cuda_runtime, uses_rocm_triton
from listwise_model import strip_specials
from set_model import (
    PAIRS_PER_CHUNK,
    cast_set_dtype,
    collate_pairs_serve,
    format_pairs,
    is_set_bundle,
    load_set_bundle,
    set_model_name,
)
from v5_format import extract_verb_and_clean_query, hoist_shared_ancestor

__all__ = ["SetRunner", "is_set_bundle", "relative_scores"]


def relative_scores(logits: list[float]) -> tuple[list[float], list[float], float]:
    none = logits[0]
    rel = [x - none for x in logits[1:]]
    sm = torch.softmax(torch.tensor([0.0, *rel], dtype=torch.float32), dim=-1)
    return [float(p) for p in sm[1:].tolist()], rel, float(sm[0].item())


def _move_chunks(chunks: list[tuple[torch.Tensor, torch.Tensor, bool]], device: torch.device, use_triton: bool) -> list[tuple[torch.Tensor, torch.Tensor, bool]]:
    return [
        (
            ids.to(device, non_blocking=True),
            mask if (use_triton and mask.ndim == 2) else mask.to(device, non_blocking=True),
            has_pad,
        )
        for ids, mask, has_pad in chunks
    ]


def _quantize_encoder_cpu_int8(encoder: nn.Module) -> bool:
    engines = getattr(torch.backends.quantized, "supported_engines", ())
    if "fbgemm" not in engines:
        return False
    layers = getattr(encoder, "layers", None)
    if not layers:
        return False
    torch.backends.quantized.engine = "fbgemm"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        for layer in layers:
            attn = getattr(layer, "attn", None)
            if attn is not None:
                layer.attn = torch.ao.quantization.quantize_dynamic(attn, {nn.Linear}, dtype=torch.qint8)
            mlp = getattr(layer, "mlp", None)
            wi = getattr(mlp, "Wi", None) if mlp is not None else None
            if isinstance(wi, nn.Linear):
                wi.qconfig = torch.ao.quantization.default_dynamic_qconfig
                mlp.Wi = torch.ao.nn.quantized.dynamic.Linear.from_float(wi)
    return True


class SetRunner:
    use_triton: bool = False

    def __init__(
        self, bundle_dir: Path, model_root: Path, device: str, use_gpu: bool, pairs_per_chunk: int = PAIRS_PER_CHUNK,
        *, tight_buckets: bool = False, cpu_int8: bool = False,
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
            if cpu_int8 and _quantize_encoder_cpu_int8(self.model.encoder):
                self.serve_dtype = torch.qint8
                self.backend = "cpu_int8"
            else:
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
        lengths_only = self.use_triton and self.model.cfg.pooling == "cls"
        chunks, restore = collate_pairs_serve(
            pairs, self.tok, self.model.cfg.max_length, self.pairs_per_chunk,
            tight_buckets=self.tight_buckets, lengths_only=lengths_only,
        )
        with guard():
            moved = _move_chunks(chunks, self.device, self.use_triton)
            logits = self.model(moved, restore.to(self.device, non_blocking=True), [len(cand_texts)], use_triton=self.use_triton)[0][0].float().cpu()
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite logits from set model")
        return relative_scores([float(x) for x in logits.tolist()])

    def _expand_batch_pairs(self, active: list[tuple[int, str, list[str], str | None]]) -> tuple[list[list[str]], list[int]]:
        pairs: list[list[str]] = []
        sizes: list[int] = []
        first_cands = active[0][2]
        shared = len(active) > 1 and all(cands is first_cands or cands == first_cands for _, _, cands, _ in active[1:])
        if shared:
            if self.model.cfg.title_hoist and len(first_cands) >= 2:
                shared_title, out_cands = hoist_shared_ancestor(first_cands)
            else:
                shared_title, out_cands = "", list(first_cands)
            clean_cands = [strip_specials(c, self.specials) for c in out_cands]
            for _, q, cands, verb in active:
                q_clean, eff_verb = extract_verb_and_clean_query(q, verb)
                if shared_title and f"title: {shared_title}" not in q_clean:
                    q_clean = f"{q_clean} | title: {shared_title}"
                if eff_verb:
                    q_clean = f"[{eff_verb}] {q_clean}"
                clean_q = strip_specials(q_clean, self.specials)
                pairs.extend([clean_q, c] for c in clean_cands)
                sizes.append(len(cands))
            return pairs, sizes
        for _, q, cands, verb in active:
            pairs.extend(format_pairs(q, cands, self.specials, self.model.cfg, within=None, verb=verb))
            sizes.append(len(cands))
        return pairs, sizes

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
        pairs, sizes = self._expand_batch_pairs(active)
        lengths_only = self.use_triton and self.model.cfg.pooling == "cls"
        chunks, restore = collate_pairs_serve(
            pairs,
            self.tok,
            self.model.cfg.max_length,
            self.pairs_per_chunk,
            tight_buckets=self.tight_buckets,
            lengths_only=lengths_only,
        )
        with guard():
            moved = _move_chunks(chunks, self.device, self.use_triton)
            logits = self.model(moved, restore.to(self.device, non_blocking=True), sizes, use_triton=self.use_triton)[0].float().cpu()
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite logits from set model")
        for row_idx, (orig_idx, _, _, _) in enumerate(active):
            row = logits[row_idx, : sizes[row_idx] + 1].tolist()
            results[orig_idx] = relative_scores([float(x) for x in row])
        return results
