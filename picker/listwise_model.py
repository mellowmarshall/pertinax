from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import safetensors
import safetensors.torch as st
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from rocm_guard import preserve_rope_fp32

SERIALIZER_VERSION = 1
LISTWISE_MODEL_NAME = "ettin-400m-listwise"
HYBRID_MODEL_NAME = "ettin-400m-hybrid"
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_RESERVED_IDS = {"current", "previous", "promotions_frozen"}


@dataclass
class ListwiseConfig:
    base_model: str = "ettin-reranker-400m-v1"
    hidden_size: int = 1024
    head_layers: int = 2
    head_heads: int = 16
    head_ffn: int = 2048
    head_dropout: float = 0.1
    max_query_tokens: int = 160
    max_cand_tokens: int = 44
    max_cands_per_pass: int = 48
    max_seq_len: int = 2048
    sep_between_candidates: bool = False
    global_attn_every_n_layers: int | None = None
    title_hoist: bool = False
    use_v5_format: bool = False
    format_version: str = "v4"


def apply_global_attn_override(encoder: nn.Module, every_n: int | None) -> None:
    if not every_n or int(every_n) <= 0:
        return
    n_step = int(every_n)
    cfg = encoder.config
    cfg.global_attn_every_n_layers = n_step
    if n_step == 1:
        cfg.sliding_window = 1 << 20
    half_win = int(getattr(cfg, "local_attention", 128)) // 2
    for idx, layer in enumerate(encoder.layers):
        is_full = idx % n_step == 0
        if hasattr(layer, "attn"):
            if hasattr(layer.attn, "sliding_window"):
                layer.attn.sliding_window = None if is_full else half_win
            if hasattr(layer.attn, "local_attention"):
                layer.attn.local_attention = (-1, -1) if is_full else (half_win, half_win)


def valid_bundle_id(bundle_id: str) -> bool:
    return bool(_ID_RE.match(bundle_id)) and bundle_id not in _RESERVED_IDS


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_specials(text: str, specials: tuple[str, ...]) -> str:
    out = text
    for tok in specials:
        if tok in out:
            out = out.replace(tok, " ")
    return out


def format_query(query: str, within: str | None = None, verb: str | None = None) -> str:
    q = (query or "").strip()
    w = (within or "").strip()
    if w and f"| {w}" not in q:
        q = f"{q} | {w}"
    v = (verb or "").strip().lower()
    if v and not q.startswith("[") and "[op:" not in q.lower():
        q = f"[{v}] {q}"
    return q


def _head_modules(model: "ListwiseModernBertPicker") -> tuple[nn.Module, ...]:
    return (model.slot_type_emb, model.cand_norm, model.cross_head, model.out_norm, model.scorer)


def cast_listwise_dtype(model: "ListwiseModernBertPicker", dtype: torch.dtype) -> None:
    head_ids = {id(p) for m in _head_modules(model) for p in m.parameters()}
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
            continue
        if b.is_floating_point() and b.dtype != dtype:
            b.data = b.data.to(dtype)


def cast_listwise_fp16(model: "ListwiseModernBertPicker") -> None:
    cast_listwise_dtype(model, torch.float16)


class ListwiseModernBertPicker(nn.Module):
    def __init__(self, encoder: nn.Module, cfg: ListwiseConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = encoder
        h = cfg.hidden_size
        self.slot_type_emb = nn.Embedding(2, h)
        self.cand_norm = nn.LayerNorm(h)
        layer = nn.TransformerEncoderLayer(
            d_model=h,
            nhead=cfg.head_heads,
            dim_feedforward=cfg.head_ffn,
            dropout=cfg.head_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cross_head = nn.TransformerEncoder(layer, num_layers=cfg.head_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(h)
        self.scorer = nn.Linear(h, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        seq_lens: torch.Tensor,
        marker_pos: torch.Tensor,
        span_ids: torch.Tensor,
        slot_mask: torch.Tensor,
        use_triton: bool = True,
    ) -> torch.Tensor:
        if use_triton:
            mask_arg: Any = {"full_attention": seq_lens, "sliding_attention": seq_lens}
        else:
            pos = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
            mask_arg = (pos < seq_lens.unsqueeze(1)).long()
        hidden = self.encoder(input_ids=input_ids, attention_mask=mask_arg).last_hidden_state

        with torch.amp.autocast("cuda", enabled=False) if hidden.is_cuda else _nullctx():
            h32 = hidden.float()
            bsz, seq_len, dim = h32.shape
            slots = marker_pos.size(1)
            safe_mpos = marker_pos.clamp(0, seq_len - 1)
            m_idx = safe_mpos.unsqueeze(-1).expand(bsz, slots, dim)
            marker_vec = torch.gather(h32, 1, m_idx)

            valid_span = span_ids >= 0
            s_idx = span_ids.clamp(min=0)
            span_sum = torch.zeros((bsz, slots, dim), device=h32.device, dtype=torch.float32)
            span_cnt = torch.zeros((bsz, slots, 1), device=h32.device, dtype=torch.float32)
            w = valid_span.unsqueeze(-1).float()
            span_sum.scatter_add_(1, s_idx.unsqueeze(-1).expand(bsz, seq_len, dim), h32 * w)
            span_cnt.scatter_add_(1, s_idx.unsqueeze(-1), w)
            has_span = span_cnt > 0.0
            span_mean = torch.where(has_span, span_sum / span_cnt.clamp_min(1.0), marker_vec)

            vec = 0.5 * marker_vec + 0.5 * span_mean
            types = torch.ones((bsz, slots), device=h32.device, dtype=torch.long)
            types[:, 0] = 0
            x = self.cand_norm(vec) + self.slot_type_emb(types)
            x = self.cross_head(x, src_key_padding_mask=~slot_mask)
            logits = self.scorer(self.out_norm(x)).squeeze(-1)
            return logits.masked_fill(~slot_mask, -1e4)


class _nullctx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> None:
        return None


def pack_batch(
    queries: list[str],
    cands_list: list[list[str]],
    tokenizer: Any,
    specials: tuple[str, ...],
    cfg: ListwiseConfig,
) -> dict[str, torch.Tensor]:
    cls_id = int(tokenizer.cls_token_id)
    sep_id = int(tokenizer.sep_token_id)
    mask_id = int(tokenizer.mask_token_id)
    pad_id = int(tokenizer.pad_token_id)
    none_ids = tokenizer.encode("NONE", add_special_tokens=False) or [mask_id]

    seqs: list[list[int]] = []
    mpos_all: list[list[int]] = []
    spans_all: list[list[int]] = []
    max_slots = max(1 + len(c) for c in cands_list)

    for q_raw, cands in zip(queries, cands_list):
        if len(cands) > cfg.max_cands_per_pass:
            raise ValueError(f"Too many candidates in single pass: {len(cands)} > {cfg.max_cands_per_pass}")
        q_clean = strip_specials(q_raw, specials)
        clean_cands = [strip_specials(c_raw, specials) for c_raw in cands]
        batch_texts = [q_clean, *clean_cands]
        q_ids = tokenizer.encode(q_clean, add_special_tokens=False, truncation=True, max_length=cfg.max_query_tokens)
        ids = [cls_id, *q_ids, sep_id]
        spans = [-1] * len(ids)

        mpos = [len(ids)]
        ids.append(mask_id)
        spans.append(-1)
        ids.extend(none_ids)
        spans.extend([0] * len(none_ids))
        if cfg.sep_between_candidates:
            ids.append(sep_id)
            spans.append(-1)

        sep_overhead = len(cands) if cfg.sep_between_candidates else 0
        avail_budget = max(8, cfg.max_seq_len - len(ids) - 1 - len(cands) - sep_overhead)
        per_cand_cap = min(cfg.max_cand_tokens, max(6, avail_budget // max(1, len(cands))))
        enc_cands = tokenizer(
            batch_texts[1:], add_special_tokens=False, truncation=True, max_length=per_cand_cap, padding=False
        )["input_ids"] if clean_cands else []
        for ci, c_ids in enumerate(enc_cands, start=1):
            mpos.append(len(ids))
            ids.append(mask_id)
            spans.append(-1)
            ids.extend(c_ids)
            spans.extend([ci] * len(c_ids))
            if cfg.sep_between_candidates:
                ids.append(sep_id)
                spans.append(-1)

        if not cfg.sep_between_candidates:
            ids.append(sep_id)
            spans.append(-1)
        seqs.append(ids)
        mpos_all.append(mpos)
        spans_all.append(spans)

    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    t_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    t_spans = torch.full((bsz, max_len), -1, dtype=torch.long)
    t_lens = torch.zeros((bsz,), dtype=torch.int32)
    t_mpos = torch.zeros((bsz, max_slots), dtype=torch.long)
    t_smask = torch.zeros((bsz, max_slots), dtype=torch.bool)

    for bi, (s, sp, mp) in enumerate(zip(seqs, spans_all, mpos_all)):
        ln = len(s)
        t_ids[bi, :ln] = torch.tensor(s, dtype=torch.long)
        t_spans[bi, :ln] = torch.tensor(sp, dtype=torch.long)
        t_lens[bi] = ln
        k = len(mp)
        t_mpos[bi, :k] = torch.tensor(mp, dtype=torch.long)
        t_smask[bi, :k] = True

    return {
        "input_ids": t_ids,
        "seq_lens": t_lens,
        "marker_pos": t_mpos,
        "span_ids": t_spans,
        "slot_mask": t_smask,
    }


def _score_chunk(
    model: ListwiseModernBertPicker,
    query: str,
    cands: list[str],
    tok: Any,
    specials: tuple[str, ...],
    device: torch.device,
    use_triton: bool,
) -> tuple[list[float], float]:
    enc = pack_batch([query], [cands], tok, specials, model.cfg)
    raw = model(
        enc["input_ids"].to(device),
        enc["seq_lens"].to(device),
        enc["marker_pos"].to(device),
        enc["span_ids"].to(device),
        enc["slot_mask"].to(device),
        use_triton=use_triton,
    )[0, : 1 + len(cands)].float().cpu()
    if not torch.isfinite(raw).all():
        raise RuntimeError("non-finite logits from listwise model")
    none_logit = float(raw[0].item())
    rel = [float(x - none_logit) for x in raw[1:].tolist()]
    probs = torch.softmax(raw, dim=-1)
    p_none = float(probs[0].item())
    return rel, p_none


@torch.inference_mode()
def score_listwise(
    model: ListwiseModernBertPicker,
    query: str,
    cands: list[str],
    tok: Any,
    specials: tuple[str, ...],
    device: torch.device,
    use_triton: bool = True,
) -> tuple[list[float], list[float], float]:
    if not cands:
        return [], [], 1.0
    cap = model.cfg.max_cands_per_pass
    if len(cands) <= cap:
        rel, p_none = _score_chunk(model, query, cands, tok, specials, device, use_triton)
    else:
        n_chunks = -(-len(cands) // cap)
        groups = [list(range(i, len(cands), n_chunks)) for i in range(n_chunks)]
        rel = [-20.0] * len(cands)
        winners: list[tuple[int, str]] = []
        chunk_rels: list[list[float]] = []
        for g in groups:
            g_rel, _ = _score_chunk(model, query, [cands[i] for i in g], tok, specials, device, use_triton)
            chunk_rels.append(g_rel)
            best_pos = max(range(len(g_rel)), key=lambda j: g_rel[j])
            winners.append((g[best_pos], cands[g[best_pos]]))
        win_rel, _ = _score_chunk(model, query, [t for _, t in winners], tok, specials, device, use_triton)
        for ci, (g, g_rel) in enumerate(zip(groups, chunk_rels)):
            g_best = max(g_rel)
            shift = win_rel[ci] - g_best
            for idx, r_val in zip(g, g_rel):
                rel[idx] = float(r_val + shift)
        full_t = torch.tensor([0.0, *rel], dtype=torch.float32)
        p_none = float(torch.softmax(full_t, dim=-1)[0].item())

    full = torch.tensor([0.0, *rel], dtype=torch.float32)
    probs = torch.softmax(full, dim=-1)[1:].tolist()
    return [float(p) for p in probs], rel, float(p_none)


def save_listwise_bundle(
    out_dir: Path,
    model: ListwiseModernBertPicker,
    base_dir: Path,
    metrics: dict[str, Any],
    overwrite: bool = True,
    stage_verify: Callable[[Path, dict[str, Any]], None] | None = None,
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
        st.save_file(state, str(w_path), metadata={"mode": "listwise", "base_model": base_dir.name})
        os.chmod(w_path, 0o600)
        (stage / "listwise_config.json").write_text(json.dumps(asdict(model.cfg), indent=2) + "\n", encoding="utf-8")
        sha = file_sha256(w_path)
        manifest = {
            "id": bundle_id,
            "created_ts_ms": int(time.time() * 1000),
            "picker_model": LISTWISE_MODEL_NAME,
            "picker_mode": "auto",
            "weights_sha256": sha,
            "serializer_version": SERIALIZER_VERSION,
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
            "adapter_file": "weights/model.safetensors",
        }
        mpath = stage / "manifest.json"
        mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (stage / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        if stage_verify is not None:
            stage_verify(stage, metrics)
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
            shutil.rmtree(backup)
        return out_dir
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def load_listwise_bundle(bundle_dir: Path, model_root: Path) -> tuple[ListwiseModernBertPicker, Any, tuple[str, ...], str]:
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    bundle_id = str(manifest.get("id") or "")
    if not valid_bundle_id(bundle_id):
        raise ValueError(f"Invalid bundle id: {bundle_id!r}")
    if manifest.get("picker_model") not in (LISTWISE_MODEL_NAME, HYBRID_MODEL_NAME):
        raise ValueError(f"Unexpected picker_model: {manifest.get('picker_model')!r}")
    expected_sha = str(manifest.get("weights_sha256") or "")
    if not _HEX64_RE.match(expected_sha):
        raise ValueError("Invalid weights_sha256")
    rel = str(manifest.get("adapter_file") or "weights/model.safetensors")
    w_path = (bundle_dir / rel).resolve()
    if bundle_dir.resolve() not in w_path.parents or not w_path.is_file():
        raise ValueError(f"Unsafe or missing weights file: {rel}")
    actual_sha = file_sha256(w_path)
    if actual_sha.lower() != expected_sha.lower():
        raise ValueError(f"SHA-256 mismatch for {w_path.name}: {actual_sha} != {expected_sha}")

    cfg = ListwiseConfig(**json.loads((bundle_dir / "listwise_config.json").read_text(encoding="utf-8")))
    base_dir = model_root / cfg.base_model
    tok = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
    specials = tuple(sorted((t for t in tok.all_special_tokens if t), key=len, reverse=True))
    enc = AutoModel.from_pretrained(str(base_dir), local_files_only=True).float()
    enc.config.attention_dropout = 0.0
    apply_global_attn_override(enc, cfg.global_attn_every_n_layers)
    model = ListwiseModernBertPicker(enc, cfg).float()

    with safetensors.safe_open(str(w_path), framework="pt", device="cpu") as sf:
        meta = sf.metadata() or {}
        if meta.get("mode") != "listwise":
            raise ValueError(f"Expected listwise weights mode, got {meta.get('mode')!r}")
        expected_sd = model.state_dict()
        if set(sf.keys()) != set(expected_sd.keys()):
            raise ValueError("Listwise state_dict key mismatch")
        tensors = {k: sf.get_tensor(k) for k in sf.keys()}
    for k, ref in expected_sd.items():
        t = tensors[k]
        if tuple(t.shape) != tuple(ref.shape):
            raise ValueError(f"Shape mismatch on {k}")
        if t.is_floating_point() and not torch.isfinite(t).all():
            raise ValueError(f"Non-finite tensor: {k}")
    model.load_state_dict({k: v.to(dtype=expected_sd[k].dtype) for k, v in tensors.items()}, strict=True)
    preserve_rope_fp32(model)
    return model, tok, specials, bundle_id
