from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_backend as gb
from set_model import SetConfig, SetRerankerPicker, cast_set_dtype, head_modules


class _FakeLayer:
    def __init__(self) -> None:
        self.attn = SimpleNamespace(config=SimpleNamespace(_attn_implementation="eager"))


class _FakeEncoder:
    def __init__(self, n_layers: int = 2) -> None:
        self.config = SimpleNamespace(_attn_implementation="eager")
        self.layers = [_FakeLayer() for _ in range(n_layers)]


class _ToyEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 8)
        self.register_buffer("inv_freq", torch.ones(4, dtype=torch.float32))
        self.register_buffer("scale", torch.ones(4, dtype=torch.float32))


class TestGpuBackend(unittest.TestCase):
    def test_device_predicates_and_serve_dtype(self) -> None:
        with mock.patch.object(torch.version, "hip", "6.4"), mock.patch.dict(os.environ, {"PERTINAX_KERNELS_DIR": "/tmp"}):
            self.assertTrue(gb.is_rocm_device("cuda:0"))
            self.assertFalse(gb.is_nvidia_cuda("cuda:0"))
            self.assertTrue(gb.uses_rocm_triton("cuda:0"))
            self.assertEqual(gb.gpu_serve_dtype("cuda:0"), torch.float16)
            self.assertEqual(gb.serve_health_info("cuda:0", True), ("fp16", "triton_flash_fused"))

        with mock.patch.object(torch.version, "hip", None), mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True):
            self.assertFalse(gb.is_rocm_device("cuda:0"))
            self.assertTrue(gb.is_nvidia_cuda("cuda:0"))
            self.assertFalse(gb.uses_rocm_triton("cuda:0"))
            self.assertEqual(gb.gpu_serve_dtype("cuda:0"), torch.bfloat16)
            self.assertEqual(gb.serve_health_info("cuda:0", True), ("bf16", "cuda_sdpa"))

        with mock.patch.object(torch.version, "hip", None), mock.patch.object(torch.cuda, "is_bf16_supported", return_value=False):
            self.assertEqual(gb.gpu_serve_dtype("cuda:0"), torch.float16)
            self.assertEqual(gb.serve_health_info("cuda:0", True), ("fp16", "cuda_fp16_safe"))

        self.assertFalse(gb.is_rocm_device("cpu"))
        self.assertFalse(gb.is_nvidia_cuda("cpu"))
        self.assertEqual(gb.gpu_serve_dtype("cpu"), torch.float32)
        self.assertEqual(gb.serve_health_info("cpu", False), ("fp32", "cpu_fp32"))

    def test_configure_modernbert_gpu_routes_by_backend(self) -> None:
        enc_cuda = _FakeEncoder()
        with (
            mock.patch.object(torch.version, "hip", None),
            mock.patch.dict(os.environ, {"PERTINAX_KERNELS_DIR": ""}),
            mock.patch.object(gb, "patch_modernbert_triton", side_effect=AssertionError("triton must not run on CUDA")),
            mock.patch.object(gb, "patch_modernbert_fp16_safe", side_effect=AssertionError("fp16_safe must not run on bf16 CUDA")),
        ):
            backend = gb.configure_modernbert_gpu(enc_cuda, "cuda:0", torch.bfloat16)
        self.assertEqual(backend, "cuda_sdpa")
        self.assertEqual(enc_cuda.config._attn_implementation, "sdpa")
        self.assertEqual([l.attn.config._attn_implementation for l in enc_cuda.layers], ["sdpa", "sdpa"])

        enc_cuda_fp16 = _FakeEncoder()
        with (
            mock.patch.object(torch.version, "hip", None),
            mock.patch.object(gb, "patch_modernbert_fp16_safe") as fp16_safe,
            mock.patch.object(gb, "patch_modernbert_triton", side_effect=AssertionError),
        ):
            backend = gb.configure_modernbert_gpu(enc_cuda_fp16, "cuda:0", torch.float16)
        self.assertEqual(backend, "cuda_fp16_safe")
        fp16_safe.assert_called_once_with(enc_cuda_fp16)

        enc_rocm_no_k = _FakeEncoder()
        with (
            mock.patch.object(torch.version, "hip", "6.4"),
            mock.patch.dict(os.environ, {"PERTINAX_KERNELS_DIR": ""}),
            mock.patch.object(gb, "patch_modernbert_fp16_safe") as fp16_safe,
            mock.patch.object(gb, "patch_modernbert_triton", side_effect=AssertionError),
        ):
            backend = gb.configure_modernbert_gpu(enc_rocm_no_k, "cuda:0", torch.float16)
        self.assertEqual(backend, "rocm_fp16_safe")
        fp16_safe.assert_called_once_with(enc_rocm_no_k)

        enc_rocm_triton = _FakeEncoder()
        with (
            mock.patch.object(torch.version, "hip", "6.4"),
            mock.patch.dict(os.environ, {"PERTINAX_KERNELS_DIR": "/opt/kernels"}),
            mock.patch.object(gb, "patch_modernbert_triton") as triton,
        ):
            backend = gb.configure_modernbert_gpu(enc_rocm_triton, "cuda:0", torch.float16)
        self.assertEqual(backend, "triton_flash_fused")
        triton.assert_called_once_with(enc_rocm_triton)

    def test_cast_set_dtype_keeps_rope_and_head_fp32(self) -> None:
        cfg = SetConfig(hidden_size=8, set_dim=8, set_heads=2, set_layers=1, set_ffn=16)
        model = SetRerankerPicker(_ToyEncoder(), cfg).float()
        cast_set_dtype(model, torch.bfloat16)
        for p in model.encoder.parameters():
            self.assertEqual(p.dtype, torch.bfloat16)
        self.assertEqual(model.encoder.inv_freq.dtype, torch.float32)
        self.assertEqual(model.encoder.scale.dtype, torch.bfloat16)
        for mod in head_modules(model):
            for p in mod.parameters():
                self.assertEqual(p.dtype, torch.float32)
        self.assertEqual(model.none_vec.dtype, torch.float32)
        self.assertEqual(model.none_logit.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
