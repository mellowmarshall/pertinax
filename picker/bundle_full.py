from __future__ import annotations

import json
from pathlib import Path

import safetensors
import torch
import torch.nn as nn

from bundle_integrity import file_sha256, valid_bundle_id
from lora_bundle import (
    _HEX64_RE,
    load_and_merge_lora_bundle,
)
from rocm_guard import preserve_rope_fp32


def load_full_bundle(
    model: nn.Module,
    bundle_dir: Path,
    expected_base_model: str,
) -> str:
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing bundle manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bundle_id = str(manifest.get("id") or "")
    if not valid_bundle_id(bundle_id):
        raise ValueError(f"Invalid bundle id in manifest: {bundle_id!r}")
    if manifest.get("picker_model") != expected_base_model:
        raise ValueError(
            f"Bundle picker_model mismatch: {manifest.get('picker_model')!r} != {expected_base_model!r}"
        )
    expected_sha = str(manifest.get("weights_sha256") or "")
    if not _HEX64_RE.match(expected_sha):
        raise ValueError("Invalid weights_sha256 in manifest.json")
    rel_file = str(manifest.get("adapter_file") or "weights/model.safetensors")
    weights_path = (bundle_dir / rel_file).resolve()
    bundle_resolved = bundle_dir.resolve()
    if bundle_resolved not in weights_path.parents or not weights_path.is_file():
        raise ValueError(f"Unsafe or missing weights file: {rel_file}")
    actual_sha = file_sha256(weights_path)
    if actual_sha.lower() != expected_sha.lower():
        raise ValueError(f"SHA-256 mismatch for {weights_path.name}: got {actual_sha}, expected {expected_sha}")

    with safetensors.safe_open(str(weights_path), framework="pt", device="cpu") as sf:
        meta = sf.metadata() or {}
        if meta.get("mode") not in ("full", None, ""):
            raise ValueError(f"Expected full weights mode, got {meta.get('mode')!r}")
        if meta.get("base_model") and meta.get("base_model") != expected_base_model:
            raise ValueError(f"Weights base_model mismatch: {meta.get('base_model')!r} != {expected_base_model!r}")
        expected_state = model.state_dict()
        keys = set(sf.keys())
        expected_keys = set(expected_state.keys())
        if keys != expected_keys:
            missing = sorted(expected_keys - keys)[:5]
            extra = sorted(keys - expected_keys)[:5]
            raise ValueError(f"Full state key mismatch: missing={missing} extra={extra}")
        tensors = {k: sf.get_tensor(k) for k in keys}

    model.float()
    for name, ref in expected_state.items():
        t = tensors[name]
        if tuple(t.shape) != tuple(ref.shape):
            raise ValueError(f"Shape mismatch for {name}: {tuple(t.shape)} vs {tuple(ref.shape)}")
        if t.is_floating_point() and not torch.isfinite(t).all():
            raise ValueError(f"Non-finite tensor in full bundle: {name}")
    model.load_state_dict({k: v.to(dtype=expected_state[k].dtype) for k, v in tensors.items()}, strict=True)
    preserve_rope_fp32(model)
    return bundle_id


def load_bundle(
    model: nn.Module,
    bundle_dir: Path,
    expected_base_model: str,
) -> tuple[str, str]:
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing bundle manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rel = str(manifest.get("adapter_file") or "")
    if rel.endswith("model.safetensors") or (bundle_dir / "weights" / "model.safetensors").is_file() and not rel.endswith("lora_adapter.safetensors"):
        return load_full_bundle(model, bundle_dir, expected_base_model), "full"
    return load_and_merge_lora_bundle(model, bundle_dir, expected_base_model), "lora"
