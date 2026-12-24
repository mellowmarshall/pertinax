from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import safetensors
import safetensors.torch as st
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from listwise_model import SERIALIZER_VERSION, apply_global_attn_override, file_sha256, strip_specials, valid_bundle_id
from rocm_guard import preserve_rope_fp32
from v5_format import format_v5_row

POINTWISE_MODEL_NAME = "ettin-400m-pointwise"


@dataclass
class PointwiseConfig:
    base_model: str = "ettin-reranker-400m-v1"
    hidden_size: int = 1024
    max_length: int = 256
    pooling: str = "mean"
    title_hoist: bool = True
    format_version: str = "v5"
    global_attn_every_n_layers: int | None = None


class PointwiseEttinPicker(nn.Module):
    def __init__(self, encoder: nn.Module, cfg: PointwiseConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = encoder
        h = cfg.hidden_size
        self.head_norm = nn.LayerNorm(h)
        self.scorer = nn.Linear(h, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_triton: bool = False,
    ) -> torch.Tensor:
        if use_triton:
            lens = attention_mask.sum(dim=1).to(torch.int32)
            mask_arg: Any = {"full_attention": lens, "sliding_attention": lens}
        else:
            mask_arg = attention_mask
        h = self.encoder(input_ids=input_ids, attention_mask=mask_arg).last_hidden_state
        with torch.amp.autocast("cuda", enabled=False) if h.is_cuda else contextlib.nullcontext():
            h32 = h.float()
            if self.cfg.pooling == "cls":
                pooled = h32[:, 0]
            else:
                mf = attention_mask.to(torch.float32).unsqueeze(-1)
                pooled = (h32 * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
            return self.scorer(self.head_norm(pooled)).squeeze(-1)


def cast_pointwise_dtype(model: PointwiseEttinPicker, dtype: torch.dtype) -> None:
    head_ids = {id(p) for m in (model.head_norm, model.scorer) for p in m.parameters()}
    for p in model.parameters():
        if id(p) in head_ids:
            if p.is_floating_point() and p.dtype != torch.float32:
                p.data = p.data.to(torch.float32)
        elif p.is_floating_point() and p.dtype != dtype:
            p.data = p.data.to(dtype)
    for name, b in model.named_buffers():
        if name.endswith("inv_freq"):
            if b.is_floating_point() and b.dtype != torch.float32:
                b.data = b.data.to(torch.float32)
        elif b.is_floating_point() and b.dtype != dtype:
            b.data = b.data.to(dtype)


def cast_pointwise_fp16(model: PointwiseEttinPicker) -> None:
    cast_pointwise_dtype(model, torch.float16)


@torch.inference_mode()
def score_pointwise(
    model: PointwiseEttinPicker,
    query: str,
    cands: list[str],
    tok: Any,
    specials: tuple[str, ...],
    device: torch.device,
    within: str | None = None,
    verb: str | None = None,
    batch_size: int = 64,
    use_triton: bool = False,
) -> list[float]:
    if not cands:
        return []
    q_fmt, c_fmt, _ = format_v5_row(
        query, cands, within=within, verb=verb, hoist_title=model.cfg.title_hoist
    )
    clean_q = strip_specials(q_fmt, specials)
    pairs = [[clean_q, strip_specials(c, specials)] for c in c_fmt]
    out: list[float] = []
    for start in range(0, len(pairs), batch_size):
        enc = tok(
            pairs[start : start + batch_size],
            padding=True,
            truncation=True,
            max_length=model.cfg.max_length,
            split_special_tokens=True,
            return_tensors="pt",
        )
        logits = model(
            enc["input_ids"].to(device),
            enc["attention_mask"].to(device),
            use_triton=use_triton,
        ).float().cpu()
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite logits from pointwise model")
        out.extend(float(x) for x in logits.tolist())
    return out


def save_pointwise_bundle(
    out_dir: Path,
    model: PointwiseEttinPicker,
    base_dir: Path,
    metrics: dict[str, Any],
    overwrite: bool = True,
) -> Path:
    bundle_id = out_dir.name
    if not valid_bundle_id(bundle_id):
        raise ValueError(f"Invalid bundle id: {bundle_id!r}")
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"Bundle exists: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = out_dir.parent / f".{bundle_id}.tmp.{os.getpid()}"
    if stage.exists():
        shutil.rmtree(stage)
    try:
        wdir = stage / "weights"
        wdir.mkdir(parents=True, exist_ok=True)
        os.chmod(stage, 0o700)
        state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        w_path = wdir / "model.safetensors"
        st.save_file(state, str(w_path), metadata={"mode": "pointwise", "base_model": base_dir.name})
        os.chmod(w_path, 0o600)
        (stage / "pointwise_config.json").write_text(json.dumps(asdict(model.cfg), indent=2) + "\n", encoding="utf-8")
        sha = file_sha256(w_path)
        manifest = {
            "id": bundle_id,
            "created_ts_ms": int(time.time() * 1000),
            "picker_model": POINTWISE_MODEL_NAME,
            "picker_mode": "auto",
            "weights_sha256": sha,
            "serializer_version": SERIALIZER_VERSION,
            "adapter_file": "weights/model.safetensors",
            "format_version": model.cfg.format_version,
            "title_hoist": model.cfg.title_hoist,
            "platt": {"a": -1.0, "b": 0.0},
            "thresholds": {"tau_abs": 0.80, "tau_margin": 0.35, "tau_none": 0.20},
            "eval_summary": {
                "n": int(metrics.get("val_n", 0)),
                "labeled": int(metrics.get("val_n", 0)),
                "top1": float(metrics.get("val_macro_top1", 0.0)),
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
        }
        mpath = stage / "manifest.json"
        mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (stage / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        os.chmod(mpath, 0o400)
        files = sorted(p for p in stage.rglob("*") if p.is_file() and p.name != "sha256")
        (stage / "sha256").write_text(
            "\n".join(f"{file_sha256(p)}  {p.relative_to(stage).as_posix()}" for p in files) + "\n", encoding="utf-8"
        )
        backup = None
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
            shutil.rmtree(backup, ignore_errors=True)
        return out_dir
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def load_pointwise_bundle(bundle_dir: Path, model_root: Path) -> tuple[PointwiseEttinPicker, Any, tuple[str, ...], str]:
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    bundle_id = str(manifest.get("id") or "")
    expected_sha = str(manifest.get("weights_sha256") or "")
    rel = str(manifest.get("adapter_file") or "weights/model.safetensors")
    w_path = (bundle_dir / rel).resolve()
    if not w_path.is_file() or bundle_dir.resolve() not in w_path.parents:
        raise ValueError(f"Unsafe or missing weights file: {rel}")
    actual_sha = file_sha256(w_path)
    if actual_sha.lower() != expected_sha.lower():
        raise ValueError(f"SHA-256 mismatch for {w_path.name}: {actual_sha} != {expected_sha}")
    cfg = PointwiseConfig(**json.loads((bundle_dir / "pointwise_config.json").read_text(encoding="utf-8")))
    base_dir = model_root / cfg.base_model
    tok = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
    specials = tuple(sorted((t for t in tok.all_special_tokens if t), key=len, reverse=True))
    enc = AutoModel.from_pretrained(str(base_dir), local_files_only=True).float()
    enc.config.attention_dropout = 0.0
    apply_global_attn_override(enc, cfg.global_attn_every_n_layers)
    model = PointwiseEttinPicker(enc, cfg).float()
    with safetensors.safe_open(str(w_path), framework="pt", device="cpu") as sf:
        expected_sd = model.state_dict()
        if set(sf.keys()) != set(expected_sd.keys()):
            raise ValueError("Pointwise state_dict key mismatch")
        tensors = {k: sf.get_tensor(k) for k in sf.keys()}
    model.load_state_dict({k: v.to(dtype=expected_sd[k].dtype) for k, v in tensors.items()}, strict=True)
    preserve_rope_fp32(model)
    return model, tok, specials, bundle_id
