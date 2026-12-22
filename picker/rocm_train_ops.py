from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from rocm_guard import patch_modernbert_fp16_safe, patch_modernbert_triton


def configure_encoder(encoder: torch.nn.Module, device: torch.device, amp_mode: str, triton: bool, grad_ckpt: bool) -> str:
    if triton:
        if device.type != "cuda" or not torch.version.hip or amp_mode != "fp16":
            raise ValueError("--triton-train requires ROCm and FP16 AMP")
        patch_modernbert_triton(encoder, fused_ops=not grad_ckpt)
        return "triton_flash_checkpointed" if grad_ckpt else "triton_flash_fused"
    if amp_mode == "fp16":
        patch_modernbert_fp16_safe(encoder)
        return "fp16_safe_eager"
    return "native"


def build_adamw(groups: list[dict[str, Any]], device: torch.device, mode: str = "auto") -> torch.optim.AdamW:
    if mode == "auto":
        return torch.optim.AdamW(groups, eps=1e-6, fused=device.type == "cuda" and not torch.version.hip)
    if mode not in ("foreach", "fused"):
        raise ValueError(f"Unsupported AdamW implementation {mode!r}")
    if mode == "fused":
        if device.type != "cuda" or any(p.dtype != torch.float32 or not p.is_cuda for g in groups for p in g["params"]):
            raise ValueError("Fused AdamW requires FP32 master parameters on a GPU")
    return torch.optim.AdamW(groups, eps=1e-6, fused=mode == "fused", foreach=mode == "foreach")


def set_loss_batched(
    logits: torch.Tensor, base: torch.Tensor, sizes: list[int], labels: list[list[float]],
    teachers: list[list[float] | None], weights: list[float], bce_weight: float, teacher_weight: float, temp: float,
) -> torch.Tensor:
    width = logits.shape[1]
    values = logits.float()
    target = values.new_tensor([row + [0.] * (width - len(row)) for row in labels])
    valid = torch.arange(width, device=values.device)[None, :] <= values.new_tensor(sizes, dtype=torch.long)[:, None]
    scores = values.masked_fill(~valid, -torch.inf)
    logprob = F.log_softmax(scores, dim=-1).masked_fill(~valid, 0.)
    rank = -(target * logprob).sum(dim=-1)
    if teacher_weight > 0 and any(row is not None for row in teachers):
        distributions = [row if row is not None else [1.] for row in teachers]
        soft = values.new_tensor([row + [0.] * (width - len(row)) for row in distributions])
        soft = soft.clamp_min(1e-9).pow(1.0 / temp).masked_fill(~valid, 0.)
        soft = soft / soft.sum(dim=-1, keepdim=True)
        logsoft = F.log_softmax(scores / temp, dim=-1).masked_fill(~valid, 0.)
        distil = -(soft * logsoft).sum(dim=-1) * temp * temp
        mix = values.new_tensor([teacher_weight if row is not None else 0. for row in teachers])
        rank = (1.0 - mix) * rank + mix * distil
    slots = valid[:, 1:]
    points = torch.zeros_like(target[:, 1:]).masked_scatter(slots, base.float())
    pos = target[:, 1:] > 0
    neg = slots & ~pos
    npos, nneg = pos.sum(dim=-1), neg.sum(dim=-1)
    plus = (F.softplus(-points) * pos).sum(dim=-1) / npos.clamp_min(1)
    minus = (F.softplus(points) * neg).sum(dim=-1) / nneg.clamp_min(1)
    bce = (plus + minus) / (1 + ((npos > 0) & (nneg > 0)).long())
    return ((rank + bce_weight * bce) * values.new_tensor(weights)).sum()
