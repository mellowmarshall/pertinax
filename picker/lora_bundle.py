from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import safetensors
import safetensors.torch as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification

from rocm_guard import patch_modernbert_triton, preserve_rope_fp32

SERIALIZER_VERSION = 1
_RESERVED_IDS = {"current", "previous", "promotions_frozen"}
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def valid_bundle_id(bundle_id: str) -> bool:
    return bool(_ID_RE.match(bundle_id)) and bundle_id not in _RESERVED_IDS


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


def extract_lora_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().to(device="cpu", dtype=torch.float32).contiguous()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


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


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256_manifest(bundle_dir: Path) -> Path:
    files = sorted(p for p in bundle_dir.rglob("*") if p.is_file() and p.name != "sha256")
    lines = [f"{file_sha256(p)}  {p.relative_to(bundle_dir).as_posix()}" for p in files]
    manifest = bundle_dir / "sha256"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def build_manifest(
    bundle_id: str,
    picker_model: str,
    weights_sha256: str,
    adapter_file: str,
    eval_metrics: dict[str, Any] | None = None,
    picker_mode: str = "gte",
) -> dict[str, Any]:
    if not valid_bundle_id(bundle_id):
        raise ValueError(f"Invalid bundle id: {bundle_id}")
    if not _HEX64_RE.match(weights_sha256):
        raise ValueError("weights_sha256 must be 64 hex chars")
    ev = eval_metrics or {}
    val_n = int(ev.get("val_n", 0))
    val_top1 = float(ev.get("val_top1", 0.0))
    return {
        "id": bundle_id,
        "created_ts_ms": int(time.time() * 1000),
        "picker_model": picker_model,
        "picker_mode": picker_mode,
        "weights_sha256": weights_sha256,
        "serializer_version": SERIALIZER_VERSION,
        "platt": {"a": -1.0, "b": 0.0},
        "thresholds": {"tau_abs": 0.80, "tau_margin": 0.35, "tau_none": 0.20},
        "eval_summary": {
            "n": val_n,
            "labeled": val_n,
            "top1": val_top1,
            "auto_accepted": 0,
            "auto_accept_rate": 0.0,
            "escalation_rate": 1.0,
            "wrong_accepts": 0,
            "wrong_accept_rate": 0.0,
            "clopper_pearson_upper_95": 1.0,
            "confirm_cases": 0,
            "confirm_misses": 0,
            "confirm_recall": 0.0,
            "absent_cases": 0,
            "absent_false_accept_rate": 0.0,
            "latency": {"n": 0, "p50_ms": None, "p95_ms": None, "max_ms": None},
            "suite": None,
        },
        "adapter_file": adapter_file,
    }


def resolve_bundle_dir() -> Path | None:
    direct = os.getenv("DOMSTEP_LORA_BUNDLE", "").strip()
    if direct:
        p = Path(direct).resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"DOMSTEP_LORA_BUNDLE does not exist: {p}")
        return p
    store_root = os.getenv("DOMSTEP_BUNDLE_DIR", "").strip()
    if store_root:
        cur = Path(store_root) / "current"
        if cur.exists() or cur.is_symlink():
            target = cur.resolve()
            if not target.is_dir():
                raise FileNotFoundError(f"DOMSTEP_BUNDLE_DIR/current is broken: {cur}")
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


def verify_lora_reload_parity(
    trained_model: nn.Module,
    base_dir: Path,
    adapter_path: Path,
    enc: dict[str, torch.Tensor],
    device: torch.device,
    use_triton: bool,
    lora_r: int,
    lora_alpha: float,
) -> float:
    import contextlib

    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.float16)) if use_triton else contextlib.nullcontext
    trained_model.eval()
    ids = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)
    with torch.inference_mode(), amp_ctx():
        ref_logits = forward_logits(trained_model, ids, mask, use_triton).cpu()
    reloaded = AutoModelForSequenceClassification.from_pretrained(str(base_dir), local_files_only=True).float()
    attach_lora(reloaded, r=lora_r, alpha=lora_alpha)
    load_lora_state(reloaded, adapter_path)
    preserve_rope_fp32(reloaded)
    reloaded.to(device).eval()
    if use_triton:
        patch_modernbert_triton(reloaded.model)
    with torch.inference_mode(), amp_ctx():
        new_logits = forward_logits(reloaded, ids, mask, use_triton).cpu()
    if not torch.isfinite(new_logits).all():
        raise RuntimeError("Reloaded LoRA logits contain NaN or Inf")
    return float((ref_logits - new_logits).abs().max().item())


def verify_merged_parity(
    trained_lora_model: nn.Module,
    base_dir: Path,
    bundle_dir: Path,
    enc: dict[str, torch.Tensor],
    device: torch.device,
    use_triton: bool,
) -> float:
    import contextlib

    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.float16)) if use_triton else contextlib.nullcontext
    trained_lora_model.eval()
    ids = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)
    with torch.inference_mode(), amp_ctx():
        ref_logits = forward_logits(trained_lora_model, ids, mask, use_triton).cpu()
    merged = AutoModelForSequenceClassification.from_pretrained(str(base_dir), local_files_only=True).float()
    load_and_merge_lora_bundle(merged, bundle_dir, base_dir.name)
    merged.to(device).eval()
    if use_triton:
        patch_modernbert_triton(merged.model)
    with torch.inference_mode(), amp_ctx():
        merged_logits = forward_logits(merged, ids, mask, use_triton).cpu()
    if not torch.isfinite(merged_logits).all():
        raise RuntimeError("Merged LoRA logits contain NaN or Inf")
    diff = float((ref_logits - merged_logits).abs().max().item())
    tol = 0.25 if use_triton else 1e-5
    if diff >= tol:
        raise RuntimeError(f"Merged parity failed: max_abs_diff={diff:.3e} >= {tol}")
    return diff


def write_immutable_bundle(
    out_dir: Path,
    mode: str,
    model: nn.Module,
    base_dir: Path,
    metrics: dict[str, Any],
    lora_r: int,
    lora_alpha: float,
    overwrite: bool,
    stage_verify: Callable[[Path, dict[str, Any]], None] | None = None,
) -> Path:
    bundle_id = out_dir.name
    if not valid_bundle_id(bundle_id):
        raise ValueError(f"Invalid bundle directory name: {bundle_id!r}")
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"Immutable bundle already exists: {out_dir}")

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = out_dir.parent / f".{bundle_id}.tmp.{os.getpid()}"
    if stage.exists():
        shutil.rmtree(stage)

    try:
        weights_dir = stage / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(stage, 0o700)

        if mode == "lora":
            adapter_state = extract_lora_state(model)
            meta = {"mode": "lora", "lora_r": str(lora_r), "lora_alpha": str(lora_alpha), "base_model": base_dir.name}
            adapter_path = stage / "lora_adapter.safetensors"
            st.save_file(adapter_state, str(adapter_path), metadata=meta)
            os.chmod(adapter_path, 0o600)
            shutil.copy2(adapter_path, weights_dir / "lora_adapter.safetensors")
            (weights_dir / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "mode": "lora",
                        "r": lora_r,
                        "alpha": lora_alpha,
                        "target_modules": ["attn.Wqkv", "attn.Wo", "head", "classifier"],
                        "base_model": base_dir.name,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            weights_sha = file_sha256(adapter_path)
            adapter_rel = "lora_adapter.safetensors"
        else:
            full_state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
            w_path = weights_dir / "model.safetensors"
            st.save_file(full_state, str(w_path), metadata={"mode": "full", "base_model": base_dir.name})
            os.chmod(w_path, 0o600)
            for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
                src = base_dir / fname
                if src.is_file():
                    shutil.copy2(src, weights_dir / fname)
            weights_sha = file_sha256(w_path)
            adapter_rel = "weights/model.safetensors"

        manifest = build_manifest(bundle_id, base_dir.name, weights_sha, adapter_rel, eval_metrics=metrics)
        manifest_path = stage / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (stage / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

        if stage_verify is not None:
            stage_verify(stage, metrics)
            manifest = build_manifest(bundle_id, base_dir.name, weights_sha, adapter_rel, eval_metrics=metrics)
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            (stage / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

        os.chmod(manifest_path, 0o400)
        write_sha256_manifest(stage)

        backup: Path | None = None
        if out_dir.exists():
            backup = out_dir.parent / f".{bundle_id}.old.{os.getpid()}"
            if backup.exists():
                shutil.rmtree(backup)
            out_dir.rename(backup)
        try:
            stage.rename(out_dir)
        except Exception:
            if backup is not None and backup.exists():
                backup.rename(out_dir)
            raise
        if backup is not None and backup.exists():
            shutil.rmtree(backup)
        return out_dir
    except Exception:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        raise
