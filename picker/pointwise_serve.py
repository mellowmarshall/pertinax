from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any, Callable

import torch

from listwise_model import strip_specials
from pointwise_model import (
    POINTWISE_MODEL_NAME,
    cast_pointwise_fp16,
    load_pointwise_bundle,
)
from rocm_guard import patch_modernbert_triton
from v5_format import format_v5_row

_PW_BATCH_SIZE = 64


def is_pointwise_bundle(bundle_dir: Path | None) -> bool:
    if bundle_dir is None:
        return False
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return manifest.get("picker_model") == POINTWISE_MODEL_NAME


class PointwiseRunner:
    def __init__(self, bundle_dir: Path, model_root: Path, device: str, use_gpu: bool) -> None:
        self.model, self.tok, self.specials, self.bundle_id = load_pointwise_bundle(bundle_dir, model_root)
        self.device = torch.device(device)
        self.use_gpu = use_gpu
        self.model_name = POINTWISE_MODEL_NAME
        self.bundle_mode = "pointwise"
        if use_gpu:
            cast_pointwise_fp16(self.model)
            self.model.eval().to(self.device)
            patch_modernbert_triton(self.model.encoder)
        else:
            self.model.float().eval().to(self.device)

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
        q_fmt, c_fmt, _ = format_v5_row(
            query, cand_texts, within=None, verb=verb, hoist_title=self.model.cfg.title_hoist
        )
        clean_q = strip_specials(q_fmt, self.specials)
        pairs = [[clean_q, strip_specials(c, self.specials)] for c in c_fmt]
        logits_out: list[float] = []
        for start in range(0, len(pairs), _PW_BATCH_SIZE):
            enc = self.tok(
                pairs[start : start + _PW_BATCH_SIZE],
                padding=True,
                truncation=True,
                max_length=self.model.cfg.max_length,
                split_special_tokens=True,
                return_tensors="pt",
            )
            with guard():
                chunk = self.model(
                    enc["input_ids"].to(self.device),
                    enc["attention_mask"].to(self.device),
                    use_triton=self.use_gpu,
                ).float().cpu()
            if not torch.isfinite(chunk).all():
                raise RuntimeError("non-finite logits from pointwise model")
            logits_out.extend(float(x) for x in chunk.tolist())
        full = torch.tensor([0.0, *logits_out], dtype=torch.float32)
        sm = torch.softmax(full, dim=-1)
        return [float(p) for p in sm[1:].tolist()], logits_out, float(sm[0].item())
