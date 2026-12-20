from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

MAX_KFD_QUEUES = 9
EST_TRAIN_KFD_QUEUES = 3


def require_kernels_dir() -> str:
    env_dir = os.getenv("DOMSTEP_KERNELS_DIR", "").strip()
    if not env_dir or not Path(env_dir).is_dir():
        raise RuntimeError(
            "DOMSTEP_KERNELS_DIR must be set to a valid directory containing "
            "rocm_modernbert_flash.py and rocm_modernbert_fused.py"
        )
    return env_dir


def inspect_kfd_queues() -> tuple[int, dict[str, int]]:
    proc_root = Path("/sys/class/kfd/kfd/proc")
    if not proc_root.is_dir():
        return 0, {}
    per_pid: dict[str, int] = {}
    total = 0
    for entry in sorted(proc_root.iterdir()):
        qdir = entry / "queues"
        if not qdir.is_dir():
            continue
        try:
            count = sum(1 for _ in qdir.iterdir())
        except OSError:
            continue
        if count > 0:
            per_pid[entry.name] = count
            total += count
    return total, per_pid


def enforce_kfd_safety(device: str, force_gpu: bool) -> None:
    if device == "cpu" or force_gpu:
        return
    total, per_pid = inspect_kfd_queues()
    if total + EST_TRAIN_KFD_QUEUES > MAX_KFD_QUEUES:
        detail = ", ".join(f"pid={k}:{v}" for k, v in per_pid.items())
        raise RuntimeError(
            f"Refusing GPU training: active KFD queues={total} ({detail}); "
            f"adding training ({EST_TRAIN_KFD_QUEUES}) would exceed cap {MAX_KFD_QUEUES}. "
            "Stop other GPU processes or pass --device cpu / --force-gpu."
        )


def preserve_rope_fp32(model: nn.Module) -> None:
    for name, buf in model.named_buffers():
        if name.endswith("inv_freq") and buf.is_floating_point() and buf.dtype != torch.float32:
            buf.data = buf.data.to(torch.float32)


def patch_modernbert_triton(mb_model: nn.Module) -> None:
    kdir = require_kernels_dir()
    if kdir not in sys.path:
        sys.path.append(kdir)
    from rocm_modernbert_flash import register_modernbert_triton_flash
    from rocm_modernbert_fused import triton_packed_geglu, triton_qkv_rope
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.modernbert.modeling_modernbert import eager_attention_forward

    attn_name = register_modernbert_triton_flash()
    mb_model.config._attn_implementation = attn_name
    for layer in mb_model.layers:
        layer.attn.config._attn_implementation = attn_name
        mlp = layer.mlp

        def _mlp_fwd(hidden_states: torch.Tensor, _mlp=mlp) -> torch.Tensor:
            return _mlp.Wo(triton_packed_geglu(_mlp.Wi(hidden_states)))

        mlp.forward = _mlp_fwd
        attn = layer.attn
        heads = attn.config.num_attention_heads
        head_dim = attn.head_dim
        scale = head_dim**-0.5

        def _attn_fwd(
            hidden_states: torch.Tensor,
            position_embeddings=None,
            attention_mask=None,
            _attn=attn,
            _heads=heads,
            _dim=head_dim,
            _scale=scale,
            **kwargs,
        ):
            shape = hidden_states.shape[:-1]
            qkv = _attn.Wqkv(hidden_states)
            cos, sin = position_embeddings
            q, k, v = triton_qkv_rope(qkv, cos, sin, _heads, _dim)
            iface = ALL_ATTENTION_FUNCTIONS.get_interface(
                _attn.config._attn_implementation, eager_attention_forward
            )
            out, weights = iface(
                _attn,
                q,
                k,
                v,
                attention_mask,
                dropout=0.0,
                scaling=_scale,
                sliding_window=_attn.sliding_window,
                deterministic=_attn.deterministic_flash_attn,
                **kwargs,
            )
            return _attn.Wo(out.reshape(*shape, -1).contiguous()), weights

        attn.forward = _attn_fwd
