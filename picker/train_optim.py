from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn


def _no_decay_name(name: str, param: nn.Parameter) -> bool:
    low = name.lower()
    return param.ndim <= 1 or low.endswith(".bias") or "norm" in low or "layernorm" in low


def build_optimizer_and_scheduler(
    model: nn.Module,
    mode: str,
    lr: float,
    weight_decay: float,
    llrd: float,
    warmup_ratio: float,
    total_steps: int,
    use_cuda: bool,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR, list[nn.Parameter]]:
    trainable: list[nn.Parameter] = []
    if mode != "full" or llrd >= 1.0 - 1e-9:
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            trainable.append(p)
            if _no_decay_name(name, p):
                no_decay.append(p)
            else:
                decay.append(p)
        groups: list[dict[str, Any]] = []
        if decay:
            groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
    else:
        n_layers = len(model.model.layers)
        buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            trainable.append(p)
            wd = 0.0 if _no_decay_name(name, p) else weight_decay
            if name.startswith("head.") or name.startswith("classifier."):
                g_lr = lr * 3.0
            elif name.startswith("model.layers."):
                parts = name.split(".")
                idx = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
                g_lr = lr * (llrd ** (n_layers - 1 - idx))
            elif name.startswith("model.embeddings."):
                g_lr = lr * (llrd ** n_layers)
            else:
                g_lr = lr
            buckets.setdefault((g_lr, wd), []).append(p)
        groups = [
            {"params": ps, "lr": g_lr, "weight_decay": wd}
            for (g_lr, wd), ps in sorted(buckets.items(), key=lambda kv: (kv[0][0], kv[0][1]))
        ]

    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay, fused=use_cuda)
    warmup_steps = max(1, int(round(total_steps * warmup_ratio))) if total_steps >= 10 else 0

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    return opt, sched, trainable
