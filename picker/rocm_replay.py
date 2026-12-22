from __future__ import annotations

import math
import re
from pathlib import Path

import torch

from rocm_env import check_rocm_env


def read_rocblas_replay(path: Path) -> tuple[dict[str, str], dict[tuple[str, str], str]]:
    validators: dict[str, str] = {}
    ops: dict[tuple[str, str], str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "gemm_hipblaslt" in line.lower():
            raise ValueError("Refusing hipBLASLt TunableOp replay")
        fields = line.split(",")
        if len(fields) == 3 and fields[0] == "Validator":
            _, key, value = fields
            if not value or not key or key in validators:
                raise ValueError("Invalid TunableOp validator")
            validators[key] = value
            continue
        if len(fields) not in (3, 4):
            raise ValueError("Malformed TunableOp CSV row")
        op, params, solution = fields[:3]
        if not re.fullmatch(r"Gemm(?:StridedBatched)?TunableOp_(?:Half|float)_[NT]{2}", op):
            raise ValueError(f"Unsupported TunableOp operator {op!r}")
        if not re.fullmatch(r"[nt]{2}_\d+_\d+_\d+(?:_B_\d+)?(?:_ld_\d+_\d+_\d+)?", params) or params[:2] != op[-2:].lower():
            raise ValueError("Invalid TunableOp GEMM signature")
        if not re.fullmatch(r"Gemm_Rocblas_\d+|Default", solution):
            raise ValueError("TunableOp replay permits only rocBLAS and Default")
        if len(fields) == 4 and not math.isfinite(float(fields[-1])):
            raise ValueError("Invalid TunableOp time")
        if (op, params) in ops:
            raise ValueError("Duplicate TunableOp GEMM")
        ops[op, params] = solution
    if not ops or not {"PT_VERSION", "ROCBLAS_VERSION", "GCN_ARCH_NAME"} <= validators.keys():
        raise ValueError("Missing TunableOp solutions or platform validators")
    return validators, ops


def configure_rocm_tunableop(csv_path: str | Path | None, device: torch.device) -> str | None:
    if csv_path is None:
        if device.type == "cuda" and torch.version.hip:
            from torch.cuda import tunable

            tunable.write_file_on_exit(False)
            tunable.enable(False)
            tunable.tuning_enable(False)
            tunable.record_untuned_enable(False)
            if tunable.is_enabled():
                raise RuntimeError("An inherited TunableOp setting prevented safe startup")
        return None
    path = Path(csv_path).expanduser().resolve(strict=True)
    validators, ops = read_rocblas_replay(path)
    if device.type != "cuda" or not torch.version.hip:
        raise ValueError("--tunableop-csv requires ROCm")
    check_rocm_env()
    import torch.cuda.tunable as tunable

    try:
        tunable.write_file_on_exit(False)
        tunable.tuning_enable(False)
        tunable.record_untuned_enable(False)
        tunable.set_filename(str(path), insert_device_ordinal=False)
        if dict(tunable.get_validators()) != validators:
            raise RuntimeError("TunableOp CSV does not match the active ROCm stack")
        tunable.enable(True)
        if not tunable.read_file(str(path)):
            raise RuntimeError("Failed to load TunableOp CSV")
        if not tunable.is_enabled() or tunable.tuning_is_enabled() or tunable.record_untuned_is_enabled():
            raise RuntimeError("TunableOp did not enter replay-only mode")
        loaded = {(op, params): solution for op, params, solution, _ in tunable.get_results()}
        if loaded != ops:
            raise RuntimeError("Active TunableOp results differ from the validated CSV")
    except Exception:
        tunable.enable(False)
        raise
    return str(path)
