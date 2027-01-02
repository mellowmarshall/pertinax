from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from rocm_env import DEFAULT_VRAM_FRACTION, check_rocm_env, vram_fraction
from rocm_replay import configure_rocm_tunableop
from triton_geglu import has_triton_geglu, triton_safe_geglu

MAX_KFD_QUEUES = 9
EST_TRAIN_KFD_QUEUES = 3
MAX_DESKTOP_QUEUES = 4


def require_kernels_dir() -> str:
    env_dir = os.getenv("PERTINAX_KERNELS_DIR", "").strip()
    if not env_dir or not Path(env_dir).is_dir():
        raise RuntimeError(
            "PERTINAX_KERNELS_DIR must be set to a valid directory containing "
            "rocm_modernbert_flash.py and rocm_modernbert_fused.py"
        )
    return env_dir


def _is_compute_kfd_queue(queue_dir: Path) -> bool:
    try:
        qtype = (queue_dir / "type").read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return True
    except OSError:
        return True
    return qtype == "" or qtype == "0"


def inspect_kfd_queues(*, strict: bool = False) -> tuple[int, dict[str, int]]:
    proc_root = Path("/sys/class/kfd/kfd/proc")
    if not proc_root.is_dir():
        if strict:
            raise RuntimeError("Cannot inspect KFD queues on this host")
        return 0, {}
    per_pid: dict[str, int] = {}
    total = 0
    for entry in sorted(proc_root.iterdir()):
        qdir = entry / "queues"
        try:
            queues = list(qdir.iterdir())
        except FileNotFoundError:
            continue
        except OSError:
            if strict:
                raise
            continue
        count = sum(1 for q in queues if _is_compute_kfd_queue(q))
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


def check_desktop_queues() -> None:
    queues, _ = inspect_kfd_queues(strict=True)
    if queues > MAX_DESKTOP_QUEUES:
        raise RuntimeError(f"Refusing ROCm startup with {queues} active KFD queues (limit {MAX_DESKTOP_QUEUES})")


def rocm_desktop_available() -> tuple[bool, str]:
    if any(os.getenv(key) in ("", "-1") for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")):
        return False, "GPU hidden by visibility environment"
    if torch.version.hip:
        try:
            check_rocm_env()
            queues, _ = inspect_kfd_queues(strict=True)
        except Exception as exc:
            return False, str(exc)
        if queues > MAX_DESKTOP_QUEUES:
            return False, f"{queues} active KFD queues (limit {MAX_DESKTOP_QUEUES})"
    if not torch.cuda.is_available():
        return False, "no GPU device available"
    return True, "ok"


def resolve_training_device(requested: str) -> torch.device:
    device = torch.device(requested)
    if device.type == "cpu":
        return device
    if torch.version.hip and device.type == "cuda":
        if any(os.getenv(key) in ("", "-1") for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")):
            return torch.device("cpu")
        check_rocm_env()
        check_desktop_queues()
    return device if torch.cuda.is_available() else torch.device("cpu")


def assert_rocm_blas_safe(device: torch.device) -> None:
    if device.type != "cuda" or not torch.version.hip:
        return
    check_rocm_env()
    torch.backends.cuda.preferred_blas_library("hipblas")
    active = torch.backends.cuda.preferred_blas_library()
    expected = getattr(getattr(torch._C, "_BlasBackend", None), "Cublas", None)
    if expected is None or active != expected:
        raise RuntimeError(f"Cannot verify the hipBLAS backend on ROCm, active={active!r}")


def rocm_preflight(
    device: torch.device, vram_frac: float = DEFAULT_VRAM_FRACTION, tunableop_csv: Path | None = None
) -> str | None:
    fraction = vram_fraction(vram_frac)
    if device.type != "cuda" or not torch.version.hip:
        if tunableop_csv is not None:
            raise ValueError("--tunableop-csv requires ROCm")
        return None
    check_rocm_env()
    check_desktop_queues()
    torch.cuda.set_device(device.index or 0)
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    actual = torch.cuda.get_per_process_memory_fraction(device)
    if not math.isclose(actual, fraction, abs_tol=1e-6):
        raise RuntimeError(f"ROCm VRAM limit mismatch: requested {fraction}, got {actual}")
    assert_rocm_blas_safe(device)
    apply_hip_sdpa_guard(device)
    torch.cuda.empty_cache()
    return configure_rocm_tunableop(tunableop_csv, device)


def resolve_amp_mode(device: torch.device, requested: str) -> str:
    if device.type != "cuda":
        return "fp32"
    if requested == "auto":
        return "fp16" if torch.version.hip or not torch.cuda.is_bf16_supported() else "bf16"
    if requested == "bf16" and torch.version.hip:
        arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
        if not arch or arch.startswith("gfx103"):
            raise ValueError("BF16 GEMM is unsafe on RDNA2 (gfx103x). Use --amp fp16")
    return requested


def preserve_rope_fp32(model: nn.Module) -> None:
    for name, buf in model.named_buffers():
        if name.endswith("inv_freq") and buf.is_floating_point() and buf.dtype != torch.float32:
            buf.data = buf.data.to(torch.float32)


def _load_modernbert_kernels(fused_ops: bool):
    import importlib

    directory = Path(require_kernels_dir()).resolve()
    names = ["rocm_modernbert_flash_kernels", "rocm_modernbert_flash"]
    if fused_ops:
        names.append("rocm_modernbert_fused")
    sys.path.insert(0, str(directory))
    try:
        for name in names:
            expected = directory / f"{name}.py"
            if not expected.is_file() or (name in sys.modules and Path(sys.modules[name].__file__).resolve() != expected):
                raise RuntimeError(f"Missing or conflicting ModernBERT kernel: {name}")
            importlib.import_module(name)
    finally:
        sys.path.pop(0)
    return sys.modules["rocm_modernbert_flash"], sys.modules.get("rocm_modernbert_fused") if fused_ops else None


def safe_geglu(wi: torch.Tensor, activation, fused=None) -> torch.Tensor:
    if not torch.is_grad_enabled() and not wi.requires_grad and wi.is_cuda and wi.dtype in (torch.float16, torch.bfloat16) and has_triton_geglu():
        return triton_safe_geglu(wi)
    if fused is not None and wi.dtype == torch.float16:
        product = fused(wi.float())
    else:
        a, b = wi.chunk(2, dim=-1)
        product = activation(a.float()) * b.float()
    return product.clamp(-60000.0, 60000.0).to(wi.dtype)


def patch_modernbert_triton(mb_model: nn.Module, *, fused_ops: bool = True) -> None:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if mb_model.config.attention_dropout or getattr(mb_model.config, "hidden_activation", None) != "gelu":
        raise ValueError("ModernBERT Triton requires zero attention dropout and exact GELU")
    if any(l.attn.head_dim > 128 or l.attn.head_dim % 2 for l in mb_model.layers):
        raise ValueError("Triton requires an even head dimension up to 128")
    flash, fused = _load_modernbert_kernels(fused_ops)

    def dispatch(module, query, key, value, attention_mask, **kwargs):
        if attention_mask is None or attention_mask.ndim != 1:
            return _fp16_safe_eager_attention(module, query, key, value, attention_mask, **kwargs)
        if query.dtype != torch.float16 or not query.is_cuda or query.shape != key.shape or key.shape != value.shape:
            raise ValueError("Triton FlashAttention requires matching FP16 GPU Q/K/V tensors")
        if attention_mask.dtype != torch.int32 or attention_mask.shape[0] != query.shape[0]:
            raise ValueError("Triton FlashAttention requires one int32 length per sequence")
        return flash.modernbert_triton_attention_forward(module, query, key, value, attention_mask, **kwargs)

    name = "pertinax_modernbert_triton"
    if name not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(name, dispatch)
    if name not in ALL_MASK_ATTENTION_FUNCTIONS:
        ALL_MASK_ATTENTION_FUNCTIONS.register(name, ALL_MASK_ATTENTION_FUNCTIONS["eager"])
    patch_modernbert_fp16_safe(mb_model)
    mb_model.config._attn_implementation = name
    for layer in mb_model.layers:
        attn = layer.attn
        attn.config._attn_implementation = name
        if fused is None:
            continue

        def _mlp_fwd(hidden_states: torch.Tensor, _mlp=layer.mlp) -> torch.Tensor:
            prod = safe_geglu(_mlp.Wi(hidden_states), _mlp.act, fused.triton_packed_geglu)
            return _mlp.Wo(_mlp.drop(prod))

        def _attn_fwd(
            hidden_states: torch.Tensor,
            position_embeddings=None,
            attention_mask=None,
            _attn=attn,
            _standard=attn.forward,
            **kwargs,
        ):
            if attention_mask is None or attention_mask.ndim != 1:
                return _standard(hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask, **kwargs)
            qkv = _attn.Wqkv(hidden_states)
            heads, dim = _attn.config.num_attention_heads, _attn.head_dim
            cos, sin = position_embeddings
            if qkv.dtype != torch.float16 or not qkv.is_cuda or qkv.shape[-1] != 3 * heads * dim:
                raise ValueError("Fused QKV-RoPE requires a packed FP16 GPU projection")
            if cos.shape != sin.shape or cos.shape[0] not in (1, qkv.shape[0]) or cos.shape[1:] != (qkv.shape[1], dim):
                raise ValueError("Unexpected ModernBERT rotary embedding shape")
            q, k, v = fused.triton_qkv_rope(qkv, cos, sin, heads, dim)
            out, weights = dispatch(
                _attn, q, k, v, attention_mask, dropout=0.0, scaling=dim**-0.5,
                sliding_window=_attn.sliding_window, deterministic=_attn.deterministic_flash_attn, **kwargs,
            )
            output = _attn.Wo(out.reshape(*hidden_states.shape[:-1], -1).contiguous())
            return _attn.out_drop(output), weights

        layer.mlp.forward = _mlp_fwd
        attn.forward = _attn_fwd


def apply_hip_sdpa_guard(device: torch.device) -> None:
    if device.type == "cuda" and getattr(torch.version, "hip", None):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)


@torch.amp.autocast("cuda", enabled=False)
def _fp16_safe_eager_attention(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    groups = getattr(module, "num_key_value_groups", 1)
    if groups and groups > 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    attn_weights = torch.matmul(query.float(), key.float().transpose(2, 3)) * scaling
    if attention_mask is not None:
        if attention_mask.dtype == torch.bool:
            attn_weights = attn_weights.masked_fill(~attention_mask, -1e9)
        else:
            attn_weights = attn_weights + attention_mask.float()
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32)
    if dropout > 0.0 and module.training:
        attn_weights = F.dropout(attn_weights, p=dropout, training=True)
    attn_output = torch.matmul(attn_weights, value.float()).to(query.dtype)
    return attn_output.transpose(1, 2).contiguous(), attn_weights


def _register_fp16_safe_attention() -> str:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    name = "fp16_safe_eager"
    if name not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(name, _fp16_safe_eager_attention)
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

        if name not in ALL_MASK_ATTENTION_FUNCTIONS:
            ALL_MASK_ATTENTION_FUNCTIONS.register(name, ALL_MASK_ATTENTION_FUNCTIONS["eager"])
    except ImportError:
        pass
    return name


def patch_modernbert_fp16_safe(mb_model: nn.Module) -> None:
    name = _register_fp16_safe_attention()
    mb_model.config._attn_implementation = name
    for layer in mb_model.layers:
        layer.attn.config._attn_implementation = name
        mlp = layer.mlp

        def _mlp_fwd(hidden_states: torch.Tensor, _mlp=mlp) -> torch.Tensor:
            prod = safe_geglu(_mlp.Wi(hidden_states), _mlp.act)
            return _mlp.Wo(_mlp.drop(prod))

        mlp.forward = _mlp_fwd


def patch_qwen3_fp16_safe(backbone: nn.Module) -> None:
    name = _register_fp16_safe_attention()
    backbone.config._attn_implementation = name
    for layer in backbone.layers:
        layer.self_attn.config._attn_implementation = name
        mlp = layer.mlp

        def _mlp_fwd(x: torch.Tensor, _mlp=mlp) -> torch.Tensor:
            g = _mlp.gate_proj(x).float()
            u = _mlp.up_proj(x).float()
            prod = (_mlp.act_fn(g) * u).clamp(-60000.0, 60000.0).to(x.dtype)
            return _mlp.down_proj(prod)

        mlp.forward = _mlp_fwd
