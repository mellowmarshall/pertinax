from __future__ import annotations

import contextlib
import json
import math
import re
from pathlib import Path
from typing import Any, Callable

import safetensors
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from bundle_integrity import file_sha256
from gpu_backend import (
    cast_module_dtype,
    configure_modernbert_gpu,
    gpu_serve_dtype,
    prepare_cuda_runtime,
    uses_rocm_triton,
)
from listwise_model import (
    HYBRID_MODEL_NAME,
    LISTWISE_MODEL_NAME,
    apply_global_attn_override,
    cast_listwise_dtype,
    format_query,
    load_listwise_bundle,
    pack_batch,
    strip_specials,
)
from pointwise_model import PointwiseConfig, PointwiseEttinPicker, cast_pointwise_dtype
from rocm_guard import preserve_rope_fp32
from v5_format import format_v5_row

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_GTE_BATCH_SIZE = 64


def is_listwise_bundle(bundle_dir: Path | None) -> bool:
    if bundle_dir is None:
        return False
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return manifest.get("picker_model") in (LISTWISE_MODEL_NAME, HYBRID_MODEL_NAME)


def load_hybrid_gte(
    bundle_dir: Path,
    model_root: Path,
    device: torch.device,
    use_gpu: bool,
) -> tuple[Any, Any, tuple[str, ...], float, float]:
    cfg_path = bundle_dir / "hybrid_config.json"
    hcfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    w_lw = float(hcfg.get("listwise_weight", 0.0))
    w_gte = float(hcfg.get("gte_weight", 0.0))
    if not (math.isfinite(w_lw) and math.isfinite(w_gte) and w_lw > 0.0 and w_gte > 0.0):
        raise ValueError(f"Invalid hybrid weights: listwise={w_lw}, gte={w_gte}")
    rel = str(hcfg.get("gte_file") or "")
    gte_path = (bundle_dir / rel).resolve()
    if not rel or bundle_dir.resolve() not in gte_path.parents or not gte_path.is_file():
        raise ValueError(f"Unsafe or missing gte_file: {rel!r}")
    expected_sha = str(hcfg.get("gte_sha256") or "")
    if not _HEX64_RE.match(expected_sha):
        raise ValueError("Invalid gte_sha256 in hybrid_config.json")
    actual_sha = file_sha256(gte_path)
    if actual_sha.lower() != expected_sha.lower():
        raise ValueError(f"SHA-256 mismatch for {gte_path.name}: {actual_sha} != {expected_sha}")

    base_name = str(hcfg.get("gte_base_model") or "gte-reranker-modernbert-base")
    base_dir = (model_root / base_name).resolve()
    if model_root.resolve() not in base_dir.parents or not base_dir.is_dir():
        raise ValueError(f"Unsafe or missing gte_base_model: {base_name!r}")

    gte_tok = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
    gte_specials = tuple(sorted((t for t in gte_tok.all_special_tokens if t), key=len, reverse=True))
    gte = AutoModelForSequenceClassification.from_pretrained(str(base_dir), local_files_only=True).float()
    with safetensors.safe_open(str(gte_path), framework="pt", device="cpu") as sf:
        expected_sd = gte.state_dict()
        if set(sf.keys()) != set(expected_sd.keys()):
            raise ValueError("Hybrid GTE state_dict key mismatch")
        tensors = {k: sf.get_tensor(k) for k in sf.keys()}
    for k, ref in expected_sd.items():
        t = tensors[k]
        if tuple(t.shape) != tuple(ref.shape):
            raise ValueError(f"Hybrid GTE shape mismatch on {k}")
        if t.is_floating_point() and not torch.isfinite(t).all():
            raise ValueError(f"Non-finite hybrid GTE tensor: {k}")
    gte.load_state_dict({k: v.to(dtype=expected_sd[k].dtype) for k, v in tensors.items()}, strict=True)
    preserve_rope_fp32(gte)
    if use_gpu:
        dtype = gpu_serve_dtype(device)
        prepare_cuda_runtime(device)
        cast_module_dtype(gte, dtype)
        gte.eval().to(device)
        configure_modernbert_gpu(gte.model, device, dtype)
    else:
        gte.eval().to(device)
    return gte, gte_tok, gte_specials, w_lw, w_gte


def load_hybrid_pointwise(
    bundle_dir: Path,
    model_root: Path,
    device: torch.device,
    use_gpu: bool,
) -> tuple[PointwiseEttinPicker, Any, tuple[str, ...], float, float]:
    hcfg = json.loads((bundle_dir / "hybrid_config.json").read_text(encoding="utf-8"))
    w_lw = float(hcfg.get("listwise_weight", 0.0))
    w_pw = float(hcfg.get("pointwise_weight", 0.0))
    if not (math.isfinite(w_lw) and math.isfinite(w_pw) and w_lw > 0.0 and w_pw > 0.0):
        raise ValueError(f"Invalid hybrid weights: listwise={w_lw}, pointwise={w_pw}")
    rel = str(hcfg.get("pointwise_file") or "")
    pw_path = (bundle_dir / rel).resolve()
    if not rel or bundle_dir.resolve() not in pw_path.parents or not pw_path.is_file():
        raise ValueError(f"Unsafe or missing pointwise_file: {rel!r}")
    expected_sha = str(hcfg.get("pointwise_sha256") or "")
    if not _HEX64_RE.match(expected_sha):
        raise ValueError("Invalid pointwise_sha256 in hybrid_config.json")
    actual_sha = file_sha256(pw_path)
    if actual_sha.lower() != expected_sha.lower():
        raise ValueError(f"SHA-256 mismatch for {pw_path.name}: {actual_sha} != {expected_sha}")

    cfg_rel = str(hcfg.get("pointwise_config_file") or "pointwise_config.json")
    cfg_path = (bundle_dir / cfg_rel).resolve()
    if not cfg_rel or bundle_dir.resolve() not in cfg_path.parents or not cfg_path.is_file():
        raise ValueError(f"Unsafe or missing pointwise_config_file: {cfg_rel!r}")
    cfg = PointwiseConfig(**json.loads(cfg_path.read_text(encoding="utf-8")))

    base_dir = (model_root / cfg.base_model).resolve()
    if model_root.resolve() not in base_dir.parents or not base_dir.is_dir():
        raise ValueError(f"Unsafe or missing pointwise base_model: {cfg.base_model!r}")

    pw_tok = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
    pw_specials = tuple(sorted((t for t in pw_tok.all_special_tokens if t), key=len, reverse=True))
    enc = AutoModel.from_pretrained(str(base_dir), local_files_only=True).float()
    enc.config.attention_dropout = 0.0
    apply_global_attn_override(enc, cfg.global_attn_every_n_layers)
    pw = PointwiseEttinPicker(enc, cfg).float()
    with safetensors.safe_open(str(pw_path), framework="pt", device="cpu") as sf:
        expected_sd = pw.state_dict()
        if set(sf.keys()) != set(expected_sd.keys()):
            raise ValueError("Hybrid pointwise state_dict key mismatch")
        tensors = {k: sf.get_tensor(k) for k in sf.keys()}
    for k, ref in expected_sd.items():
        t = tensors[k]
        if tuple(t.shape) != tuple(ref.shape):
            raise ValueError(f"Hybrid pointwise shape mismatch on {k}")
        if t.is_floating_point() and not torch.isfinite(t).all():
            raise ValueError(f"Non-finite hybrid pointwise tensor: {k}")
    pw.load_state_dict({k: v.to(dtype=expected_sd[k].dtype) for k, v in tensors.items()}, strict=True)
    preserve_rope_fp32(pw)
    if use_gpu:
        dtype = gpu_serve_dtype(device)
        prepare_cuda_runtime(device)
        cast_pointwise_dtype(pw, dtype)
        pw.eval().to(device)
        configure_modernbert_gpu(pw.encoder, device, dtype)
    else:
        pw.eval().to(device)
    return pw, pw_tok, pw_specials, w_lw, w_pw


class ListwiseRunner:
    gte_model: Any = None
    pw_model: Any = None
    use_triton: bool = False

    def __init__(self, bundle_dir: Path, model_root: Path, device: str, use_gpu: bool) -> None:
        self.model, self.tok, self.specials, self.bundle_id = load_listwise_bundle(bundle_dir, model_root)
        self.model.cfg.max_seq_len = max(self.model.cfg.max_seq_len, 2048)
        self.device = torch.device(device)
        self.use_gpu = use_gpu
        self.use_triton = use_gpu and uses_rocm_triton(self.device)
        self.serve_dtype = gpu_serve_dtype(self.device) if use_gpu else torch.float32
        self.gte_model: Any = None
        self.gte_tok: Any = None
        self.gte_specials: tuple[str, ...] = ()
        self.pw_model: Any = None
        self.pw_tok: Any = None
        self.pw_specials: tuple[str, ...] = ()
        self.w_lw = 1.0
        self.w_gte = 0.0
        self.w_pw = 0.0

        manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        hcfg_path = bundle_dir / "hybrid_config.json"
        if manifest.get("picker_model") == HYBRID_MODEL_NAME and hcfg_path.is_file():
            hcfg = json.loads(hcfg_path.read_text(encoding="utf-8"))
            if "pointwise_file" in hcfg:
                self.pw_model, self.pw_tok, self.pw_specials, self.w_lw, self.w_pw = load_hybrid_pointwise(
                    bundle_dir, model_root, self.device, use_gpu
                )
            else:
                self.gte_model, self.gte_tok, self.gte_specials, self.w_lw, self.w_gte = load_hybrid_gte(
                    bundle_dir, model_root, self.device, use_gpu
                )
            self.model_name = HYBRID_MODEL_NAME
            self.bundle_mode = "hybrid"
        else:
            self.model_name = LISTWISE_MODEL_NAME
            self.bundle_mode = "listwise"

        if use_gpu:
            prepare_cuda_runtime(self.device)
            cast_listwise_dtype(self.model, self.serve_dtype)
            self.model.eval().to(self.device)
            self.backend = configure_modernbert_gpu(self.model.encoder, self.device, self.serve_dtype)
        else:
            self.model.float().eval().to(self.device)
            self.backend = "cpu_fp32"

    @torch.inference_mode()
    def _score_chunk_guarded(
        self,
        query: str,
        cands: list[str],
        guard: Callable[[], contextlib.AbstractContextManager[Any]],
    ) -> tuple[list[float], float]:
        enc = pack_batch([query], [cands], self.tok, self.specials, self.model.cfg)
        with guard():
            raw = self.model(
                enc["input_ids"].to(self.device),
                enc["seq_lens"].to(self.device),
                enc["marker_pos"].to(self.device),
                enc["span_ids"].to(self.device),
                enc["slot_mask"].to(self.device),
                use_triton=self.use_triton,
            )[0, : 1 + len(cands)].float().cpu()
        if not torch.isfinite(raw).all():
            raise RuntimeError("non-finite logits from listwise model")
        none_logit = float(raw[0].item())
        rel = [float(x - none_logit) for x in raw[1:].tolist()]
        p_none = float(torch.softmax(raw, dim=-1)[0].item())
        return rel, p_none

    @torch.inference_mode()
    def _score_gte_guarded(
        self,
        query: str,
        cand_texts: list[str],
        guard: Callable[[], contextlib.AbstractContextManager[Any]],
    ) -> list[float]:
        clean_q = strip_specials(query, self.gte_specials)
        pairs = [[clean_q, strip_specials(c, self.gte_specials)] for c in cand_texts]
        out: list[float] = []
        for start in range(0, len(pairs), _GTE_BATCH_SIZE):
            enc = self.gte_tok(
                pairs[start : start + _GTE_BATCH_SIZE],
                padding=True,
                truncation=True,
                max_length=256,
                split_special_tokens=True,
                return_tensors="pt",
            )
            with guard():
                ids = enc["input_ids"].to(self.device)
                mask = enc["attention_mask"].to(self.device)
                if self.use_triton:
                    lens = mask.sum(dim=1).to(torch.int32)
                    mask_arg: Any = {"full_attention": lens, "sliding_attention": lens}
                else:
                    mask_arg = mask
                h = self.gte_model.model(input_ids=ids, attention_mask=mask_arg)[0]
                if self.gte_model.config.classifier_pooling == "cls":
                    pooled = h[:, 0]
                else:
                    mf = mask.to(h.dtype).unsqueeze(-1)
                    pooled = (h * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
                chunk = self.gte_model.classifier(self.gte_model.head(pooled)).view(-1).float().cpu()
            if not torch.isfinite(chunk).all():
                raise RuntimeError("non-finite logits from hybrid gte model")
            out.extend(float(x) for x in chunk.tolist())
        return out

    @torch.inference_mode()
    def _score_pointwise_guarded(
        self,
        query: str,
        cand_texts: list[str],
        verb: str | None,
        guard: Callable[[], contextlib.AbstractContextManager[Any]],
    ) -> list[float]:
        q_fmt, c_fmt, _ = format_v5_row(
            query, cand_texts, within=None, verb=verb, hoist_title=self.pw_model.cfg.title_hoist
        )
        clean_q = strip_specials(q_fmt, self.pw_specials)
        pairs = [[clean_q, strip_specials(c, self.pw_specials)] for c in c_fmt]
        out: list[float] = []
        for start in range(0, len(pairs), _GTE_BATCH_SIZE):
            enc = self.pw_tok(
                pairs[start : start + _GTE_BATCH_SIZE],
                padding=True,
                truncation=True,
                max_length=self.pw_model.cfg.max_length,
                split_special_tokens=True,
                return_tensors="pt",
            )
            with guard():
                chunk = self.pw_model(
                    enc["input_ids"].to(self.device),
                    enc["attention_mask"].to(self.device),
                    use_triton=self.use_triton,
                ).float().cpu()
            if not torch.isfinite(chunk).all():
                raise RuntimeError("non-finite logits from hybrid pointwise model")
            out.extend(float(x) for x in chunk.tolist())
        return out

    @torch.inference_mode()
    def score(
        self,
        query: str,
        cand_texts: list[str],
        verb: str | None,
        guard: Callable[[], contextlib.AbstractContextManager[Any]],
    ) -> tuple[list[float], list[float], float]:
        if not cand_texts:
            return [], [], 1.0
        if self.model.cfg.title_hoist or self.model.cfg.use_v5_format:
            q_fmt, lw_cands, _ = format_v5_row(query, cand_texts, within=None, verb=verb, hoist_title=self.model.cfg.title_hoist)
        else:
            q_fmt, lw_cands = format_query(query, None, verb), cand_texts
        cap = self.model.cfg.max_cands_per_pass
        if len(lw_cands) <= cap:
            lw_rel, _ = self._score_chunk_guarded(q_fmt, lw_cands, guard)
        else:
            n_chunks = -(-len(lw_cands) // cap)
            groups = [list(range(i, len(lw_cands), n_chunks)) for i in range(n_chunks)]
            lw_rel = [-20.0] * len(lw_cands)
            winners: list[tuple[int, str]] = []
            chunk_rels: list[list[float]] = []
            for g in groups:
                g_rel, _ = self._score_chunk_guarded(q_fmt, [lw_cands[i] for i in g], guard)
                chunk_rels.append(g_rel)
                best_pos = max(range(len(g_rel)), key=lambda j: g_rel[j])
                winners.append((g[best_pos], lw_cands[g[best_pos]]))
            win_rel, _ = self._score_chunk_guarded(q_fmt, [t for _, t in winners], guard)
            for ci, (g, g_rel) in enumerate(zip(groups, chunk_rels)):
                shift = win_rel[ci] - max(g_rel)
                for idx, r_val in zip(g, g_rel):
                    lw_rel[idx] = float(r_val + shift)

        if self.pw_model is not None:
            pw_rel = self._score_pointwise_guarded(query, cand_texts, verb, guard)
            rel = [self.w_lw * a + self.w_pw * b for a, b in zip(lw_rel, pw_rel)]
        elif self.gte_model is not None:
            gte_rel = self._score_gte_guarded(query, cand_texts, guard)
            rel = [self.w_lw * a + self.w_gte * b for a, b in zip(lw_rel, gte_rel)]
        else:
            rel = lw_rel
        full = torch.tensor([0.0, *rel], dtype=torch.float32)
        sm = torch.softmax(full, dim=-1)
        return [float(p) for p in sm[1:].tolist()], rel, float(sm[0].item())
