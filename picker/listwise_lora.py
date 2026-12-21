from __future__ import annotations

import math
import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from listwise_model import ListwiseModernBertPicker
from rocm_guard import preserve_rope_fp32


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        self.lora_A = nn.Parameter(torch.empty((self.r, base.in_features), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_in = x if x.dtype == self.base.weight.dtype else x.to(self.base.weight.dtype)
        out = self.base(base_in)
        dt = base_in.dtype
        delta = F.linear(F.linear(base_in, self.lora_A.to(dt)), self.lora_B.to(dt))
        return out + delta * self.scaling


def attach_encoder_lora(
    model: ListwiseModernBertPicker,
    r: int = 32,
    alpha: float = 64.0,
    fp16_base: bool = True,
    targets: str = "attn",
) -> int:
    for p in model.encoder.parameters():
        p.requires_grad_(False)
        if fp16_base and p.is_floating_point() and p.dtype != torch.float16:
            p.data = p.data.to(torch.float16)
    for name, b in model.encoder.named_buffers():
        if name.endswith("inv_freq"):
            if b.is_floating_point() and b.dtype != torch.float32:
                b.data = b.data.to(torch.float32)
        elif fp16_base and b.is_floating_point() and b.dtype != torch.float16:
            b.data = b.data.to(torch.float16)
    for layer in model.encoder.layers:
        layer.attn.Wqkv = LoRALinear(layer.attn.Wqkv, r=r, alpha=alpha)
        layer.attn.Wo = LoRALinear(layer.attn.Wo, r=r, alpha=alpha)
        if targets == "all":
            layer.mlp.Wi = LoRALinear(layer.mlp.Wi, r=r, alpha=alpha)
            layer.mlp.Wo = LoRALinear(layer.mlp.Wo, r=r, alpha=alpha)
    for mod in (model.slot_type_emb, model.cand_norm, model.cross_head, model.out_norm, model.scorer):
        for p in mod.parameters():
            p.requires_grad_(True)
            if p.is_floating_point() and p.dtype != torch.float32:
                p.data = p.data.to(torch.float32)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _merge_linear(mod: LoRALinear) -> nn.Linear:
    base = mod.base
    merged_w = base.weight.detach().to(torch.float64) + (
        mod.lora_B.detach().to(torch.float64) @ mod.lora_A.detach().to(torch.float64)
    ) * mod.scaling
    lin = nn.Linear(base.in_features, base.out_features, bias=base.bias is not None, dtype=torch.float32)
    lin.weight.data.copy_(merged_w.to(torch.float32))
    if base.bias is not None and lin.bias is not None:
        lin.bias.data.copy_(base.bias.detach().to(torch.float32))
    return lin


def merge_and_detach_lora(model: ListwiseModernBertPicker) -> None:
    model.cpu()
    for p in model.encoder.parameters():
        if p.is_floating_point() and p.dtype != torch.float32:
            p.data = p.data.to(torch.float32)
    for name, b in model.encoder.named_buffers():
        if b.is_floating_point() and b.dtype != torch.float32:
            b.data = b.data.to(torch.float32)
    for layer in model.encoder.layers:
        for parent, attr in (
            (layer.attn, "Wqkv"),
            (layer.attn, "Wo"),
            (layer.mlp, "Wi"),
            (layer.mlp, "Wo"),
        ):
            cur = getattr(parent, attr)
            if isinstance(cur, LoRALinear):
                setattr(parent, attr, _merge_linear(cur))
    preserve_rope_fp32(model)


def save_trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def load_trainable_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    for n, t in state.items():
        params[n].data.copy_(t.to(device=params[n].device, dtype=params[n].dtype))


def make_dynamic_batches(
    rows: list[dict[str, Any]],
    max_batch_tokens: int,
    max_bs: int,
    rng: random.Random,
    max_negs: int = 15,
    max_seq_len: int = 1024,
) -> list[list[dict[str, Any]]]:
    pool = list(rows)
    rng.shuffle(pool)

    def _est_toks(r: dict[str, Any]) -> int:
        c_chars = len(str(r.get("pos") or "")) + sum(len(str(x)) for x in (r.get("negs") or [])[:max_negs])
        q_chars = len(str(r.get("query") or "")) + len(str(r.get("within") or ""))
        return min(max_seq_len, max(48, (q_chars + c_chars) // 3 + 32))

    batches: list[list[dict[str, Any]]] = []
    for cs in range(0, len(pool), 1024):
        chunk = sorted(pool[cs : cs + 1024], key=_est_toks)
        cur: list[dict[str, Any]] = []
        cur_max = 0
        for r in chunk:
            est = _est_toks(r)
            nxt_max = max(cur_max, est)
            if cur and (len(cur) >= max_bs or nxt_max * (len(cur) + 1) > max_batch_tokens):
                batches.append(cur)
                cur = [r]
                cur_max = est
            else:
                cur.append(r)
                cur_max = nxt_max
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    return batches
