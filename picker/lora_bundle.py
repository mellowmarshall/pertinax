from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import safetensors
import safetensors.torch as st
import torch
import torch.nn as nn
import torch.nn.functional as F

from bundle_integrity import file_sha256, valid_bundle_id
from rocm_guard import preserve_rope_fp32

SERIALIZER_VERSION = 1
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        self.lora_A = nn.Parameter(torch.empty((self.r, base.in_features), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out + delta * self.scaling


def expected_lora_keys(model: nn.Module) -> set[str]:
    keys: set[str] = set()
    for idx in range(len(model.model.layers)):
        for proj in ("Wqkv", "Wo"):
            keys.add(f"model.layers.{idx}.attn.{proj}.lora_A")
            keys.add(f"model.layers.{idx}.attn.{proj}.lora_B")
    for prefix, mod in (("head", model.head), ("classifier", model.classifier)):
        for name, _ in mod.named_parameters():
            keys.add(f"{prefix}.{name}")
    return keys


def attach_lora(model: nn.Module, r: int = 8, alpha: float = 16.0) -> list[str]:
    for p in model.parameters():
        p.requires_grad_(False)
    attached: list[str] = []
    for idx, layer in enumerate(model.model.layers):
        layer.attn.Wqkv = LoRALinear(layer.attn.Wqkv, r=r, alpha=alpha)
        layer.attn.Wo = LoRALinear(layer.attn.Wo, r=r, alpha=alpha)
        attached.append(f"model.layers.{idx}.attn.Wqkv")
        attached.append(f"model.layers.{idx}.attn.Wo")
    for mod in (model.head, model.classifier):
        for p in mod.parameters():
            p.requires_grad_(True)
    return attached


def load_lora_state(model: nn.Module, adapter_path: Path) -> int:
    tensors = st.load_file(str(adapter_path))
    expected = expected_lora_keys(model)
    actual = set(tensors.keys())
    if actual != expected:
        missing = sorted(expected - actual)[:5]
        extra = sorted(actual - expected)[:5]
        raise ValueError(f"Adapter key mismatch: missing={missing} extra={extra}")
    params = dict(model.named_parameters())
    for name, tensor in tensors.items():
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite adapter tensor: {name}")
        if tuple(tensor.shape) != tuple(params[name].shape):
            raise ValueError(f"Shape mismatch for {name}: {tuple(tensor.shape)} vs {tuple(params[name].shape)}")
        params[name].data.copy_(tensor.to(device=params[name].device, dtype=params[name].dtype))
    return len(tensors)


def resolve_bundle_dir() -> Path | None:
    direct = os.getenv("PERTINAX_LORA_BUNDLE", "").strip()
    if direct:
        p = Path(direct).resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"PERTINAX_LORA_BUNDLE does not exist: {p}")
        return p
    store_root = os.getenv("PERTINAX_BUNDLE_DIR", "").strip()
    if store_root:
        cur = Path(store_root) / "current"
        if cur.exists() or cur.is_symlink():
            target = cur.resolve()
            if not target.is_dir():
                raise FileNotFoundError(f"PERTINAX_BUNDLE_DIR/current is broken: {cur}")
            return target
    return None


def load_and_merge_lora_bundle(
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
    rel_adapter = str(manifest.get("adapter_file") or "lora_adapter.safetensors")
    adapter_path = (bundle_dir / rel_adapter).resolve()
    bundle_resolved = bundle_dir.resolve()
    if bundle_resolved not in adapter_path.parents or not adapter_path.is_file():
        raise ValueError(f"Unsafe or missing adapter_file: {rel_adapter}")
    actual_sha = file_sha256(adapter_path)
    if actual_sha.lower() != expected_sha.lower():
        raise ValueError(f"SHA-256 mismatch for {adapter_path.name}: got {actual_sha}, expected {expected_sha}")

    with safetensors.safe_open(str(adapter_path), framework="pt", device="cpu") as sf:
        meta = sf.metadata() or {}
        if meta.get("mode") != "lora":
            raise ValueError(f"Expected lora adapter mode, got {meta.get('mode')!r}")
        if meta.get("base_model") != expected_base_model:
            raise ValueError(f"Adapter base_model mismatch: {meta.get('base_model')!r} != {expected_base_model!r}")
        r = int(meta.get("lora_r") or 0)
        alpha = float(meta.get("lora_alpha") or 0.0)
        if r <= 0 or not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError(f"Invalid LoRA metadata r={r}, alpha={alpha}")
        keys = set(sf.keys())
        expected = expected_lora_keys(model)
        if keys != expected:
            missing = sorted(expected - keys)[:5]
            extra = sorted(keys - expected)[:5]
            raise ValueError(f"Adapter key set mismatch: missing={missing} extra={extra}")
        tensors = {k: sf.get_tensor(k) for k in keys}

    model.float()
    scale = alpha / float(r)
    for idx, layer in enumerate(model.model.layers):
        for proj in ("Wqkv", "Wo"):
            linear = getattr(layer.attn, proj)
            a_key = f"model.layers.{idx}.attn.{proj}.lora_A"
            b_key = f"model.layers.{idx}.attn.{proj}.lora_B"
            a = tensors[a_key].to(device=linear.weight.device, dtype=torch.float32)
            b = tensors[b_key].to(device=linear.weight.device, dtype=torch.float32)
            if tuple(a.shape) != (r, linear.in_features) or tuple(b.shape) != (linear.out_features, r):
                raise ValueError(f"LoRA shape mismatch at layer {idx}.{proj}")
            if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
                raise ValueError(f"Non-finite LoRA weights at layer {idx}.{proj}")
            merged_w = linear.weight.data.to(torch.float64) + (b.to(torch.float64) @ a.to(torch.float64)) * scale
            linear.weight.data.copy_(merged_w.to(torch.float32))

    for prefix, mod in (("head", model.head), ("classifier", model.classifier)):
        for name, param in mod.named_parameters():
            t = tensors[f"{prefix}.{name}"].to(device=param.device, dtype=torch.float32)
            if tuple(t.shape) != tuple(param.shape) or not torch.isfinite(t).all():
                raise ValueError(f"Invalid head/classifier tensor: {prefix}.{name}")
            param.data.copy_(t)

    preserve_rope_fp32(model)
    return bundle_id


def forward_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    use_triton: bool,
) -> torch.Tensor:
    if use_triton:
        seq_lens = attention_mask.sum(dim=1).to(torch.int32)
        hidden = model.model(
            input_ids=input_ids,
            attention_mask={"full_attention": seq_lens, "sliding_attention": seq_lens},
        )[0]
    else:
        hidden = model.model(input_ids=input_ids, attention_mask=attention_mask)[0]
    if model.config.classifier_pooling == "cls":
        pooled = hidden[:, 0]
    else:
        m = attention_mask.to(hidden.dtype).unsqueeze(-1)
        pooled = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
    return model.classifier(model.head(pooled)).view(-1).float()
