#!/usr/bin/env python3
"""Standalone AF_UNIX server for the pertinax W2_Ettin element picker."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path
from threading import Lock

_PICKER_DIR = Path(__file__).resolve().parent
if str(_PICKER_DIR) not in sys.path:
    sys.path.insert(0, str(_PICKER_DIR))

from rocm_env import apply_rocm_gpu_safety_env  # noqa: E402

apply_rocm_gpu_safety_env()

import torch  # noqa: E402
import uvicorn  # noqa: E402

from gpu_backend import serve_health_info  # noqa: E402
from pick_batch import BatchPickRequest, BatchQuery, pick_batch  # noqa: E402
from pick_service import Candidate, PickRequest, PickerEngine, create_picker_app  # noqa: E402
from unix_socket import bind_unix_socket, cleanup_unix_socket  # noqa: E402


def _default_sock() -> str:
    env = os.getenv("PERTINAX_PICKER_SOCK", "").strip()
    if env:
        return env
    runtime = os.getenv("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    return str(Path(runtime) / "pertinax" / "picker.sock")


async def _serve(app, sock_path: str) -> None:
    usock, bound_inode = bind_unix_socket(sock_path)
    cfg = uvicorn.Config(app, ws="none", access_log=False, limit_concurrency=8)
    srv = uvicorn.Server(cfg)
    print(f"Picker listening on unix://{sock_path}", flush=True)
    try:
        await srv.serve(sockets=[usock])
    finally:
        usock.close()
        cleanup_unix_socket(sock_path, bound_inode)


def _is_kfd_queue_refusal(exc: RuntimeError) -> bool:
    return "active KFD queues" in str(exc)


def _start_picker(device: str, tunableop_csv: Path | None, allow_cpu_fallback: bool) -> PickerEngine:
    try:
        return PickerEngine(Lock(), device=device, tunableop_csv=tunableop_csv)
    except RuntimeError as exc:
        if allow_cpu_fallback and device != "cpu" and _is_kfd_queue_refusal(exc):
            torch.set_num_threads(min(4, os.cpu_count() or 1))
            print(f"Picker ROCm preflight refused ({exc}); falling back to CPU", flush=True)
            return PickerEngine(Lock(), device="cpu", tunableop_csv=None)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone pertinax W2_Ettin picker server")
    parser.add_argument("--sock", default=_default_sock())
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tunableop-csv", type=Path, default=Path(os.getenv("PERTINAX_TUNABLEOP_CSV")) if os.getenv("PERTINAX_TUNABLEOP_CSV", "").strip() else None)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--no-cpu-fallback", action="store_true")
    args = parser.parse_args()

    allow_cpu_fallback = not args.no_cpu_fallback and os.getenv("PERTINAX_CPU_FALLBACK", "1") != "0"
    picker = _start_picker(args.device, args.tunableop_csv, allow_cpu_fallback)
    if not args.no_warmup:
        picker.warm()
        if picker.use_gpu:
            for count in (8, 16, 32, 48):
                picker.pick(
                    PickRequest(
                        query="Click Save in dialog",
                        candidates=[Candidate(id=f"c{i}", text=f"button 'Item {i}' region='Main'") for i in range(count)],
                    )
                )
            pick_batch(
                picker,
                BatchPickRequest(
                    candidates=[{"id": f"c{i}", "text": f"button 'Item {i}' region='Main'"} for i in range(32)],
                    queries=[BatchQuery(query=f"Click Item {j}", verb="click") for j in range(3)],
                ),
            )
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    if picker.use_gpu:
        alloc = torch.cuda.memory_allocated()
        resv = torch.cuda.memory_reserved()
    else:
        alloc = resv = 0
    dt, bk = serve_health_info(picker.device, picker.use_gpu, getattr(picker, "backend", None), getattr(picker, "serve_dtype", None))
    print(
        f"Picker ready: bundle={picker.bundle_id} models={picker.loaded_models} "
        f"dtype={dt} backend={bk} allocated={alloc} reserved={resv}",
        flush=True,
    )
    asyncio.run(_serve(create_picker_app(picker), args.sock))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
