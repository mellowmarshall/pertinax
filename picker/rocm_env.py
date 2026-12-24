from __future__ import annotations

import math
import os
from importlib.metadata import PackageNotFoundError, version

DEFAULT_VRAM_FRACTION = 0.65
HIP_ALLOC_CONF = "max_split_size_mb:128,garbage_collection_threshold:0.6"
SAFETY_ENV = {
    "TORCH_BLAS_PREFER_HIPBLASLT": "0",
    "PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED": "0",
    "PYTORCH_TUNABLEOP_ROCBLAS_ENABLED": "1",
    "PYTORCH_TUNABLEOP_TUNING": "0",
    "PYTORCH_TUNABLEOP_RECORD_UNTUNED": "0",
    "PYTORCH_ROCM_FUSED_SDPA": "0",
}


def apply_rocm_gpu_safety_env() -> None:
    os.environ.update(SAFETY_ENV)
    for key in ("PYTORCH_TUNABLEOP_ENABLED", "PYTORCH_TUNABLEOP_FILENAME", "PYTORCH_TUNABLEOP_UNTUNED_FILENAME"):
        os.environ.pop(key, None)
    os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", HIP_ALLOC_CONF)
    try:
        torch_ver = version("torch")
    except PackageNotFoundError:
        torch_ver = ""
    if "rocm" in torch_ver:
        os.environ.setdefault("PYTORCH_ALLOC_CONF", HIP_ALLOC_CONF)


def check_rocm_env() -> None:
    for key, value in SAFETY_ENV.items():
        if os.environ.get(key) != value:
            raise RuntimeError(f"ROCm preflight requires {key}={value} before importing torch")
    if os.getenv("MRP_ROCM_PREFERRED_BLAS", "").strip().lower() == "hipblaslt":
        raise RuntimeError("hipBLASLt is unsafe on gfx1030")
    if os.environ.get("PYTORCH_HIP_ALLOC_CONF") != HIP_ALLOC_CONF:
        raise RuntimeError(f"ROCm preflight requires PYTORCH_HIP_ALLOC_CONF={HIP_ALLOC_CONF}")
    for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        if os.environ.get(key, HIP_ALLOC_CONF) != HIP_ALLOC_CONF:
            raise RuntimeError(f"Unset {key} or set it to {HIP_ALLOC_CONF} before importing torch")


def vram_fraction(value: float | str) -> float:
    fraction = float(value)
    if not math.isfinite(fraction) or not 0.0 < fraction < 1.0:
        raise ValueError("--vram-frac must be finite and strictly between 0 and 1")
    return fraction
