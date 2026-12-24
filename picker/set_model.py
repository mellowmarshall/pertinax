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
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerFast

from bundle_integrity import file_sha256, valid_bundle_id
from gpu_backend import cast_module_dtype
from listwise_lora import LoRALinear, _merge_linear
from listwise_model import SERIALIZER_VERSION, strip_specials
from rocm_guard import preserve_rope_fp32
from v5_format import format_v5_row

SET_MODEL_NAMES = {
    "ettin-reranker-400m-v1": "ettin-400m-set",
    "gte-reranker-modernbert-base": "gte-149m-set",
}
SET_SUFFIX = "-set"
CONFIG_FILE = "set_config.json"
WEIGHTS_FILE = "weights/model.safetensors"
PAIRS_PER_CHUNK = 64
_HEAD_FILES = {"pooling": "1_Pooling/config.json", "dense": "2_Dense/model.safetensors", "norm": "3_LayerNorm/model.safetensors", "out": "4_Dense/model.safetensors"}


@dataclass
class SetConfig:
    base_model: str = "ettin-reranker-400m-v1"
    hidden_size: int = 1024
    pooling: str = "cls"
    max_length: int = 256
    set_dim: int = 512
    set_heads: int = 8
    set_layers: int = 2
    set_ffn: int = 1024
    set_dropout: float = 0.1
    title_hoist: bool = True
    format_version: str = "v6-set"


def set_model_name(base_model: str) -> str:
    return SET_MODEL_NAMES.get(base_model, f"{base_model}{SET_SUFFIX}")


def right_padded_lengths(mask: torch.Tensor) -> torch.Tensor:
    if mask.ndim != 2 or not mask.numel() or mask.dtype not in (torch.bool, torch.int32, torch.int64):
        raise ValueError("Expected a nonempty 2D integer attention mask")
    lengths = mask.sum(dim=1, dtype=torch.int32)
    expected = torch.arange(mask.shape[1], device=mask.device) < lengths[:, None]
    if not torch.equal(mask, expected) or not bool(mask[:, 0].all()):
        raise ValueError("Triton requires nonempty, binary, contiguous right-padded sequences")
    return lengths


class SetRerankerPicker(nn.Module):
    def __init__(self, encoder: nn.Module, cfg: SetConfig) -> None:
        super().__init__()
        if cfg.pooling not in ("cls", "mean"):
            raise ValueError(f"Unsupported pooling: {cfg.pooling!r}")
        self.cfg = cfg
        self.encoder = encoder
        h, d = cfg.hidden_size, cfg.set_dim
        self.dense = nn.Linear(h, h, bias=False)
        self.norm = nn.LayerNorm(h)
        self.base_out = nn.Linear(h, 1)
        self.proj = nn.Linear(h, d)
        self.none_vec = nn.Parameter(torch.randn(d) * 0.02)
        self.none_logit = nn.Parameter(torch.zeros(1))
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.set_heads, dim_feedforward=cfg.set_ffn, dropout=cfg.set_dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.set_head = nn.TransformerEncoder(layer, num_layers=cfg.set_layers, enable_nested_tensor=False)
        self.delta = nn.Linear(d, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def pooled(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_triton: bool = False,
        has_padding: bool | None = None,
    ) -> torch.Tensor:
        mask_arg: Any = attention_mask
        if use_triton:
            if attention_mask.ndim == 1:
                if attention_mask.dtype != torch.int32 or attention_mask.shape[0] != input_ids.shape[0] or self.cfg.pooling != "cls":
                    raise ValueError("1D Triton lengths require int32 lengths matching batch size and CLS pooling")
                lens = attention_mask if attention_mask.device == input_ids.device else attention_mask.to(input_ids.device, non_blocking=True)
            else:
                if attention_mask.shape != input_ids.shape:
                    raise ValueError("Input and attention mask shapes differ")
                lens = right_padded_lengths(attention_mask).to(input_ids.device)
            mask_arg = {"full_attention": lens, "sliding_attention": lens}
        elif (
            input_ids.is_cuda
            and attention_mask.ndim == 2
            and getattr(getattr(self.encoder, "config", None), "_attn_implementation", None) == "sdpa"
        ):
            local_radius = int(getattr(self.encoder.config, "local_attention", 128)) // 2
            if input_ids.shape[1] <= local_radius + 1:
                if has_padding is False:
                    mask_arg = {"full_attention": None, "sliding_attention": None}
                else:
                    m4 = attention_mask[:, None, None, :].to(device=input_ids.device, dtype=torch.bool, non_blocking=True)
                    mask_arg = {"full_attention": m4, "sliding_attention": m4}
        hidden = self.encoder(input_ids=input_ids, attention_mask=mask_arg).last_hidden_state
        if self.cfg.pooling == "cls":
            return hidden[:, 0].float()
        m = attention_mask.to(device=hidden.device, dtype=torch.float32).unsqueeze(-1)
        return (hidden.float() * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)

    def rank(self, pooled: torch.Tensor, sizes: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx = torch.amp.autocast("cuda", enabled=False) if pooled.is_cuda else contextlib.nullcontext()
        with ctx:
            vec = self.norm(F.gelu(self.dense(pooled.float())))
            base = self.base_out(vec).squeeze(-1)
            slots = self.proj(vec)
            if len(sizes) == 1:
                x = torch.cat([self.none_vec.unsqueeze(0), slots], dim=0).unsqueeze(0)
                prior = torch.cat([self.none_logit, base], dim=0).unsqueeze(0)
                shift = self.delta(self.set_head(x)).squeeze(-1)
                mask = torch.ones((1, sizes[0] + 1), device=vec.device, dtype=torch.bool)
                return prior + shift, mask, base
            rows, width = len(sizes), max(sizes) + 1
            size_t = torch.tensor(sizes, device=vec.device)
            mask = torch.arange(width, device=vec.device).unsqueeze(0) <= size_t.unsqueeze(1)
            cand = mask.clone()
            cand[:, 0] = False
            x = slots.new_zeros((rows, width, slots.size(-1)))
            x[:, 0] = self.none_vec
            x = x.masked_scatter(cand.unsqueeze(-1), slots)
            prior = base.new_zeros((rows, width)).masked_scatter(cand, base)
            prior = torch.cat([self.none_logit.expand(rows, 1), prior[:, 1:]], dim=1)
            shift = self.delta(self.set_head(x, src_key_padding_mask=~mask)).squeeze(-1)
            return (prior + shift).masked_fill(~mask, -1e4), mask, base

    def forward(
        self,
        chunks: list[tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, bool]],
        restore: torch.Tensor,
        sizes: list[int],
        use_triton: bool = False,
        checkpoint_chunks: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if checkpoint_chunks and self.training and torch.is_grad_enabled():
            vectors = [checkpoint(self.pooled, c[0], c[1], use_triton, use_reentrant=False) for c in chunks]
        else:
            vectors = [self.pooled(c[0], c[1], use_triton, c[2] if len(c) == 3 else None) for c in chunks]
        vec = torch.cat(vectors, dim=0)
        return self.rank(vec[restore], sizes)


def chunk_ends(lengths: list[int], chunk: int, budget: int | None = None, tight: bool = False) -> list[int]:
    if chunk <= 0 or (budget is not None and budget <= 0):
        raise ValueError("Pair count and chunk token limit must be positive")
    if budget is not None and lengths and lengths[-1] > budget:
        raise ValueError("One pair exceeds --max-batch-tokens. Increase the budget or reduce --max-length")
    n = len(lengths)
    if n and n <= chunk and (budget is None or n * lengths[-1] <= budget) and (not tight or n * lengths[-1] - sum(lengths) < 256):
        return [n]
    if not tight:
        ends = []
        start = 0
        for end, width in enumerate(lengths, 1):
            if end - start > chunk or (budget is not None and (end - start) * width > budget):
                ends.append(end - 1)
                start = end - 1
        return ends + [n] if n else []
    launch_cost = 256
    costs, previous = [0], [0]
    for end, width in enumerate(lengths, 1):
        cap = min(chunk, budget // width) if budget is not None else chunk
        cost, start = min((costs[i] + (end - i) * width, i) for i in range(max(0, end - cap), end))
        costs.append(cost + launch_cost)
        previous.append(start)
    ends = []
    while n:
        ends.append(n)
        n = previous[n]
    return ends[::-1]


def collate_pairs(
    pairs: list[list[str]], tok: Any, max_length: int, pairs_per_chunk: int = PAIRS_PER_CHUNK,
    *, max_chunk_tokens: int | None = None, tight_buckets: bool = False,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
    ids = tok(pairs, padding=False, truncation=True, max_length=max_length, split_special_tokens=True)["input_ids"]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    lengths = [len(ids[i]) for i in order]
    pad = int(tok.pad_token_id)
    chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
    start = 0
    for end in chunk_ends(lengths, pairs_per_chunk, max_chunk_tokens, tight_buckets):
        width = lengths[end - 1]
        t = torch.tensor([ids[i] + [pad] * (width - len(ids[i])) for i in order[start:end]], dtype=torch.long)
        mask = torch.arange(width) < torch.tensor(lengths[start:end])[:, None]
        chunks.append((t, mask.long()))
        start = end
    restore = torch.empty(len(order), dtype=torch.long)
    restore[torch.tensor(order, dtype=torch.long)] = torch.arange(len(order))
    return chunks, restore


def collate_pairs_serve(
    pairs: list[list[str]], tok: Any, max_length: int, pairs_per_chunk: int = PAIRS_PER_CHUNK,
    *, max_chunk_tokens: int | None = None, tight_buckets: bool = False, lengths_only: bool = False,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor, bool]], torch.Tensor]:
    ids = tok(pairs, padding=False, truncation=True, max_length=max_length, split_special_tokens=True)["input_ids"]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    lengths = [len(ids[i]) for i in order]
    pad = int(tok.pad_token_id)
    chunks: list[tuple[torch.Tensor, torch.Tensor, bool]] = []
    start = 0
    for end in chunk_ends(lengths, pairs_per_chunk, max_chunk_tokens, tight_buckets):
        width = lengths[end - 1]
        has_pad = lengths[start] < width
        t = torch.tensor([ids[i] + [pad] * (width - len(ids[i])) for i in order[start:end]], dtype=torch.long)
        if lengths_only:
            lens_t = torch.tensor(lengths[start:end], dtype=torch.int32)
            chunks.append((t, lens_t, has_pad))
        else:
            mask = torch.arange(width) < torch.tensor(lengths[start:end])[:, None]
            chunks.append((t, mask.long(), has_pad))
        start = end
    restore = torch.empty(len(order), dtype=torch.long)
    restore[torch.tensor(order, dtype=torch.long)] = torch.arange(len(order))
    return chunks, restore


def format_pairs(query: str, cands: list[str], specials: tuple[str, ...], cfg: SetConfig, within: str | None = None, verb: str | None = None) -> list[list[str]]:
    q_fmt, c_fmt, _ = format_v5_row(query, cands, within=within, verb=verb, hoist_title=cfg.title_hoist)
    clean_q = strip_specials(q_fmt, specials)
    return [[clean_q, strip_specials(c, specials)] for c in c_fmt]


def load_tokenizer(src: str, local: bool = True) -> Any:
    try:
        return AutoTokenizer.from_pretrained(src, local_files_only=local)
    except ValueError as exc:
        if "does not exist or is not currently imported" not in str(exc):
            raise
        return PreTrainedTokenizerFast.from_pretrained(src, local_files_only=local)


def special_tokens(tok: Any) -> tuple[str, ...]:
    return tuple(sorted((t for t in tok.all_special_tokens if t), key=len, reverse=True))


def _head_paths(src: str, head_dir: Path | None, head_repo: str | None) -> dict[str, Path]:
    roots = [p for p in (head_dir, Path(src)) if p is not None and Path(p).is_dir()]
    for root in roots:
        found = {k: root / rel for k, rel in _HEAD_FILES.items()}
        if all(p.is_file() for p in found.values()):
            return found
    repo = head_repo if Path(src).is_dir() else src
    if not repo:
        raise FileNotFoundError("Pretrained reranker head is missing. Pass head_dir with 1_Pooling, 2_Dense, 3_LayerNorm and 4_Dense, or head_repo.")
    from huggingface_hub import hf_hub_download

    return {k: Path(hf_hub_download(repo, rel)) for k, rel in _HEAD_FILES.items()}


def build_set_model(
    src: str, base_name: str, head_dir: Path | None = None, head_repo: str | None = None, max_length: int = 256,
    set_dropout: float = 0.1, resume_from: Path | None = None,
) -> tuple[SetRerankerPicker, Any]:
    local = Path(src).is_dir()
    hf_cfg = AutoConfig.from_pretrained(src, local_files_only=local)
    is_seq_cls = any("ForSequenceClassification" in a for a in (hf_cfg.architectures or []))
    if resume_from is not None and not is_seq_cls and (resume_from.parent / "run_manifest.json").is_file():
        manifest = json.loads((resume_from.parent / "run_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("model") != base_name or manifest.get("pooling") not in ("cls", "mean"):
            raise ValueError("Resume manifest does not identify the requested encoder and pooling")
        pooling = manifest["pooling"]
        encoder = AutoModel.from_pretrained(src, local_files_only=local).float()
        head = None
    elif is_seq_cls:
        full = AutoModelForSequenceClassification.from_pretrained(src, local_files_only=local).float()
        encoder, pooling = full.model, str(full.config.classifier_pooling)
        head = {
            "dense": full.head.dense.weight.data, "norm_w": full.head.norm.weight.data, "norm_b": full.head.norm.bias,
            "out_w": full.classifier.weight.data, "out_b": full.classifier.bias,
        }
        if full.head.dense.bias is not None:
            raise ValueError("Pretrained head uses a dense bias that SetRerankerPicker does not model")
    else:
        paths = _head_paths(src, head_dir, head_repo)
        pooling = str(json.loads(paths["pooling"].read_text(encoding="utf-8")).get("pooling_mode") or "")
        dense, norm, out = (st.load_file(str(paths[k])) for k in ("dense", "norm", "out"))
        encoder = AutoModel.from_pretrained(src, local_files_only=local).float()
        head = {"dense": dense["linear.weight"], "norm_w": norm["norm.weight"], "norm_b": norm["norm.bias"], "out_w": out["linear.weight"], "out_b": out["linear.bias"]}
    encoder.config.attention_dropout = 0.0
    if getattr(encoder.config, "reference_compile", None):
        encoder.config.reference_compile = False
    cfg = SetConfig(base_model=base_name, hidden_size=int(encoder.config.hidden_size), pooling=pooling, max_length=max_length, set_dropout=set_dropout)
    model = SetRerankerPicker(encoder, cfg).float()
    if head is None:
        preserve_rope_fp32(model)
        return model, load_tokenizer(src, local)
    with torch.no_grad():
        model.dense.weight.copy_(head["dense"])
        model.norm.weight.copy_(head["norm_w"])
        model.norm.bias.copy_(head["norm_b"]) if head["norm_b"] is not None else model.norm.bias.zero_()
        model.base_out.weight.copy_(head["out_w"].view(1, -1))
        model.base_out.bias.copy_(head["out_b"].view(1)) if head["out_b"] is not None else model.base_out.bias.zero_()
    preserve_rope_fp32(model)
    return model, load_tokenizer(src, local)


def _lora_slots(model: SetRerankerPicker) -> list[tuple[nn.Module, str]]:
    return [slot for layer in model.encoder.layers for slot in ((layer.attn, "Wqkv"), (layer.attn, "Wo"), (layer.mlp, "Wi"), (layer.mlp, "Wo"))]


def attach_lora(model: SetRerankerPicker, r: int, alpha: float) -> None:
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    for parent, name in _lora_slots(model):
        setattr(parent, name, LoRALinear(getattr(parent, name), r=r, alpha=alpha))


def merge_lora(model: SetRerankerPicker) -> None:
    for parent, name in _lora_slots(model):
        mod = getattr(parent, name)
        if isinstance(mod, LoRALinear):
            setattr(parent, name, _merge_linear(mod.cpu()))
    preserve_rope_fp32(model)


def head_modules(model: SetRerankerPicker) -> tuple[nn.Module, ...]:
    return model.dense, model.norm, model.base_out, model.proj, model.set_head, model.delta


def cast_set_dtype(model: SetRerankerPicker, dtype: torch.dtype) -> None:
    cast_module_dtype(model, dtype, keep_fp32_modules=head_modules(model), keep_fp32_params=(model.none_vec, model.none_logit))


def cast_set_fp16(model: SetRerankerPicker) -> None:
    cast_set_dtype(model, torch.float16)


@torch.inference_mode()
def score_set(
    model: SetRerankerPicker, query: str, cands: list[str], tok: Any, specials: tuple[str, ...], device: torch.device,
    within: str | None = None, verb: str | None = None, use_triton: bool = False,
) -> list[float]:
    if not cands:
        return []
    chunks, restore = collate_pairs(format_pairs(query, cands, specials, model.cfg, within, verb), tok, model.cfg.max_length)
    moved = [(i.to(device), m if use_triton else m.to(device)) for i, m in chunks]
    logits = model(moved, restore.to(device), [len(cands)], use_triton=use_triton)[0][0].float().cpu()
    if not torch.isfinite(logits).all():
        raise RuntimeError("non-finite logits from set model")
    none = float(logits[0])
    return [float(x) - none for x in logits[1:].tolist()]


def _empty_eval(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "n": int(metrics.get("val_n", 0)), "labeled": int(metrics.get("val_present_n", metrics.get("val_n", 0))),
        "top1": float(metrics.get("val_macro_top1", 0.0)), "auto_accepted": 0, "auto_accept_rate": 0.0, "escalation_rate": 1.0,
        "wrong_accepts": 0, "wrong_accept_rate": 0.0, "clopper_pearson_upper_95": 1.0, "confirm_cases": 0, "confirm_misses": 0,
        "confirm_recall": 0.0, "absent_cases": 0, "absent_false_accept_rate": 0.0,
        "latency": {"n": 0, "p50_ms": None, "p95_ms": None, "max_ms": None}, "suite": None,
    }


def save_set_bundle(out_dir: Path, model: SetRerankerPicker, metrics: dict[str, Any], overwrite: bool = True) -> Path:
    bundle_id = out_dir.name
    if not valid_bundle_id(bundle_id):
        raise ValueError(f"Invalid bundle id: {bundle_id!r}")
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"Bundle exists: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = out_dir.parent / f".{bundle_id}.tmp.{os.getpid()}"
    backup = out_dir.parent / f".{bundle_id}.old.{os.getpid()}"
    shutil.rmtree(stage, ignore_errors=True)
    try:
        w_path = stage / WEIGHTS_FILE
        w_path.parent.mkdir(parents=True)
        os.chmod(stage, 0o700)
        state = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
        if any(t.is_floating_point() and not torch.isfinite(t).all() for t in state.values()):
            raise ValueError("Refusing to save non-finite weights")
        st.save_file(state, str(w_path), metadata={"mode": "set", "base_model": model.cfg.base_model})
        os.chmod(w_path, 0o600)
        (stage / CONFIG_FILE).write_text(json.dumps(asdict(model.cfg), indent=2) + "\n", encoding="utf-8")
        (stage / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        manifest = {
            "id": bundle_id,
            "created_ts_ms": int(time.time() * 1000),
            "picker_model": set_model_name(model.cfg.base_model),
            "picker_mode": "auto",
            "weights_sha256": file_sha256(w_path),
            "serializer_version": SERIALIZER_VERSION,
            "format_version": model.cfg.format_version,
            "adapter_file": WEIGHTS_FILE,
            "platt": {"a": -1.0, "b": 0.0},
            "thresholds": {"tau_abs": 0.80, "tau_margin": 0.35, "tau_none": 0.20},
            "eval_summary": _empty_eval(metrics),
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.chmod(stage / "manifest.json", 0o400)
        files = sorted(p for p in stage.rglob("*") if p.is_file())
        (stage / "sha256").write_text("".join(f"{file_sha256(p)}  {p.relative_to(stage).as_posix()}\n" for p in files), encoding="utf-8")
        if out_dir.exists():
            shutil.rmtree(backup, ignore_errors=True)
            out_dir.rename(backup)
        try:
            stage.rename(out_dir)
        except OSError:
            if backup.exists():
                backup.rename(out_dir)
            raise
        shutil.rmtree(backup, ignore_errors=True)
        return out_dir
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def is_set_bundle(bundle_dir: Path | None) -> bool:
    if bundle_dir is None or not (bundle_dir / CONFIG_FILE).is_file():
        return False
    try:
        manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return str(manifest.get("picker_model") or "").endswith(SET_SUFFIX)


def load_set_bundle(bundle_dir: Path, model_root: Path) -> tuple[SetRerankerPicker, Any, tuple[str, ...], str]:
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    bundle_id = str(manifest.get("id") or "")
    if not valid_bundle_id(bundle_id):
        raise ValueError(f"Invalid bundle id: {bundle_id!r}")
    rel = str(manifest.get("adapter_file") or WEIGHTS_FILE)
    w_path = (bundle_dir / rel).resolve()
    if not w_path.is_file() or bundle_dir.resolve() not in w_path.parents:
        raise ValueError(f"Unsafe or missing weights file: {rel}")
    if file_sha256(w_path) != str(manifest.get("weights_sha256") or "").lower():
        raise ValueError(f"SHA-256 mismatch for {w_path.name}")
    cfg = SetConfig(**json.loads((bundle_dir / CONFIG_FILE).read_text(encoding="utf-8")))
    if manifest.get("picker_model") != set_model_name(cfg.base_model):
        raise ValueError(f"picker_model does not match base model {cfg.base_model!r}")
    base_dir = (model_root / cfg.base_model).resolve()
    if model_root.resolve() not in base_dir.parents or not base_dir.is_dir():
        raise ValueError(f"Unsafe or missing base model: {cfg.base_model!r}")
    tok = load_tokenizer(str(base_dir))
    enc_cfg = AutoConfig.from_pretrained(str(base_dir), local_files_only=True)
    enc_cfg.attention_dropout = 0.0
    try:
        from transformers.initialization import no_init_weights
    except ImportError:
        no_init_weights = contextlib.nullcontext
    with no_init_weights():
        encoder = AutoModel.from_config(enc_cfg).float()
        model = SetRerankerPicker(encoder, cfg).float()
    want = model.state_dict()
    with safetensors.safe_open(str(w_path), framework="pt", device="cpu") as sf:
        if set(sf.keys()) != set(want.keys()):
            raise ValueError("Set bundle state_dict key mismatch")
        tensors = {k: sf.get_tensor(k) for k in sf.keys()}
    for k, ref in want.items():
        if tuple(tensors[k].shape) != tuple(ref.shape) or tensors[k].is_floating_point() and not torch.isfinite(tensors[k]).all():
            raise ValueError(f"Invalid tensor in set bundle: {k}")
    model.load_state_dict({k: v.to(dtype=want[k].dtype) for k, v in tensors.items()}, strict=True)
    preserve_rope_fp32(model)
    return model.eval(), tok, special_tokens(tok), bundle_id
