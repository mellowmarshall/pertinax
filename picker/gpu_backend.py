from __future__ import annotations

import os

import torch
import torch.nn as nn

from rocm_guard import patch_modernbert_fp16_safe, patch_modernbert_triton


def is_rocm_device(device: torch.device | str) -> bool:
    return torch.device(device).type == "cuda" and bool(torch.version.hip)


def is_nvidia_cuda(device: torch.device | str) -> bool:
    return torch.device(device).type == "cuda" and not bool(torch.version.hip)


def has_rocm_kernels() -> bool:
    return bool(os.getenv("PERTINAX_KERNELS_DIR", "").strip())


def uses_rocm_triton(device: torch.device | str) -> bool:
    return is_rocm_device(device) and has_rocm_kernels()


def gpu_serve_dtype(device: torch.device | str) -> torch.dtype:
    dev = torch.device(device)
    if dev.type != "cuda":
        return torch.float32
    if torch.version.hip:
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.qint8:
        return "int8"
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float16:
        return "fp16"
    return "fp32"


def prepare_cuda_runtime(device: torch.device | str) -> None:
    if not is_nvidia_cuda(device):
        return
    torch.cuda.set_device(torch.device(device).index or 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)


def cast_module_dtype(
    model: nn.Module,
    dtype: torch.dtype,
    *,
    keep_fp32_modules: tuple[nn.Module, ...] = (),
    keep_fp32_params: tuple[nn.Parameter, ...] = (),
) -> None:
    fp32_param_ids = {id(p) for m in keep_fp32_modules for p in m.parameters()}
    fp32_param_ids.update(id(p) for p in keep_fp32_params)
    fp32_buf_ids = {id(b) for m in keep_fp32_modules for b in m.buffers()}
    for p in model.parameters():
        want = torch.float32 if id(p) in fp32_param_ids else dtype
        if p.is_floating_point() and p.dtype != want:
            p.data = p.data.to(want)
    for name, b in model.named_buffers():
        want = torch.float32 if (id(b) in fp32_buf_ids or name.endswith("inv_freq")) else dtype
        if b.is_floating_point() and b.dtype != want:
            b.data = b.data.to(want)


def configure_modernbert_gpu(encoder: nn.Module, device: torch.device | str, dtype: torch.dtype) -> str:
    if is_rocm_device(device):
        if has_rocm_kernels():
            patch_modernbert_triton(encoder)
            return "triton_flash_fused"
        patch_modernbert_fp16_safe(encoder)
        return "rocm_fp16_safe"
    if is_nvidia_cuda(device):
        if dtype == torch.float16:
            patch_modernbert_fp16_safe(encoder)
            return "cuda_fp16_safe"
        encoder.config._attn_implementation = "sdpa"
        for layer in getattr(encoder, "layers", ()):
            layer.attn.config._attn_implementation = "sdpa"
        return "cuda_sdpa"
    return "cpu_fp32"


def serve_health_info(
    device: torch.device | str,
    use_gpu: bool,
    backend: str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[str, str]:
    if not use_gpu:
        dt_name = dtype_name(dtype) if isinstance(dtype, torch.dtype) else "fp32"
        bk_name = backend if isinstance(backend, str) and backend else "cpu_fp32"
        return dt_name, bk_name
    dt = dtype if isinstance(dtype, torch.dtype) else gpu_serve_dtype(device)
    if isinstance(backend, str) and backend:
        return dtype_name(dt), backend
    if uses_rocm_triton(device):
        fallback = "triton_flash_fused"
    elif is_rocm_device(device):
        fallback = "rocm_fp16_safe"
    else:
        fallback = "cuda_sdpa" if dt == torch.bfloat16 else "cuda_fp16_safe"
    return dtype_name(dt), fallback
