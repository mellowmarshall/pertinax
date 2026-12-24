from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

_BLOCK_I = 128

if triton is not None:
    @triton.jit
    def _safe_geglu_fwd_kernel(
        wi_ptr,
        out_ptr,
        inter_dim: tl.constexpr,
        CLAMP_FP16: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs = pid_n * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = offs < inter_dim
        row_wi = pid_m * (2 * inter_dim)
        row_out = pid_m * inter_dim
        a = tl.load(wi_ptr + row_wi + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(wi_ptr + row_wi + inter_dim + offs, mask=mask, other=0.0).to(tl.float32)
        u = 0.5 * (1.0 + tl.math.erf(a * 0.7071067811865475))
        prod = a * u * b
        if CLAMP_FP16:
            prod = tl.maximum(tl.minimum(prod, 60000.0), -60000.0)
        tl.store(out_ptr + row_out + offs, prod.to(out_ptr.dtype.element_ty), mask=mask)


def has_triton_geglu() -> bool:
    return triton is not None


def triton_safe_geglu(wi: torch.Tensor) -> torch.Tensor:
    if triton is None:
        raise RuntimeError("Triton is unavailable")
    if not wi.is_cuda or wi.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("triton_safe_geglu requires an FP16/BF16 CUDA tensor")
    two_i = int(wi.shape[-1])
    if two_i % 2 != 0:
        raise ValueError("triton_safe_geglu requires an even last dimension")
    inter_dim = two_i // 2
    wi_c = wi if wi.is_contiguous() else wi.contiguous()
    out = torch.empty((*wi_c.shape[:-1], inter_dim), device=wi_c.device, dtype=wi_c.dtype)
    rows = wi_c.numel() // two_i if two_i else 0
    if rows == 0 or inter_dim == 0:
        return out
    grid = (triton.cdiv(inter_dim, _BLOCK_I), rows)
    _safe_geglu_fwd_kernel[grid](
        wi_c,
        out,
        inter_dim=inter_dim,
        CLAMP_FP16=(wi_c.dtype == torch.float16),
        BLOCK_I=_BLOCK_I,
    )
    return out
