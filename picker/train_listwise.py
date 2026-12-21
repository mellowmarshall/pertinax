from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["DO_NOT_TRACK"] = "1"
os.environ["TORCH_BLAS_PREFER_HIPBLASLT"] = "0"
os.environ["PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED"] = "0"
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candidate_norm import default_model_dir, default_train_dir
from listwise_lora import (
    attach_encoder_lora,
    load_trainable_state,
    make_dynamic_batches,
    merge_and_detach_lora,
    save_trainable_state,
)
from listwise_model import (
    ListwiseConfig,
    ListwiseModernBertPicker,
    cast_listwise_fp16,
    format_query,
    load_listwise_bundle,
    pack_batch,
    save_listwise_bundle,
    score_listwise,
)
from rocm_guard import enforce_kfd_safety, patch_modernbert_triton, preserve_rope_fp32


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("query") and r.get("negs") and (r.get("pos") or r.get("absent")):
                rows.append(r)
    return rows


def build_optimizer(
    model: ListwiseModernBertPicker,
    enc_lr: float,
    head_lr: float,
    llrd: float,
    weight_decay: float,
    warmup_ratio: float,
    total_steps: int,
    lora_wd: float = 0.01,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR, list[torch.nn.Parameter]]:
    no_decay = ("bias", "norm", "Norm", "LayerNorm", "slot_type_emb")
    n_layers = len(model.encoder.layers)
    groups: dict[tuple[float, float], list[torch.nn.Parameter]] = defaultdict(list)

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_lora = ".lora_" in name
        wd = 0.0 if any(nd in name for nd in no_decay) else (lora_wd if is_lora else weight_decay)
        if not name.startswith("encoder."):
            lr = head_lr
        elif name.startswith("encoder.layers."):
            try:
                idx = int(name.split(".")[2])
            except (IndexError, ValueError):
                idx = 0
            lr = enc_lr * (llrd ** max(0, n_layers - 1 - idx))
        elif name.startswith("encoder.embeddings."):
            lr = enc_lr * (llrd ** n_layers)
        else:
            lr = enc_lr
        groups[(lr, wd)].append(p)

    param_groups = [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]
    trainable = [p for _, ps in groups.items() for p in ps]
    opt = torch.optim.AdamW(param_groups, eps=1e-6)
    warmup = max(1, int(round(total_steps * warmup_ratio)))

    def _lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        prog = min(1.0, max(0.0, prog))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
    return opt, sched, trainable


def prepare_training_item(
    rec: dict[str, Any],
    max_negs: int,
    rng: random.Random,
    verb_drop: float = 0.25,
) -> tuple[str, list[str], int, list[float] | None]:
    verb = rec.get("verb")
    if verb and rng.random() < verb_drop:
        verb = None
    q = format_query(str(rec["query"]), rec.get("within"), verb)
    is_abs = bool(rec.get("absent"))
    raw_negs = list(rec["negs"])

    if is_abs:
        cands = raw_negs[:max_negs] if len(raw_negs) <= max_negs else (raw_negs[:4] + rng.sample(raw_negs[4:], max_negs - 4))
        rng.shuffle(cands)
        return q, cands, 0, None

    raw_tp = rec.get("teacher_probs")
    if raw_tp and len(raw_tp) == 1 + len(raw_negs) and len(raw_negs) <= max_negs:
        paired = [(str(rec["pos"]), float(raw_tp[0]))] + [(n, float(p)) for n, p in zip(raw_negs, raw_tp[1:])]
        rng.shuffle(paired)
        cands = [c for c, _ in paired]
        tprobs = [0.0] + [max(0.0, p) for _, p in paired]
        s = sum(tprobs)
        tprobs = [p / s for p in tprobs] if s > 0.0 else None
        return q, cands, -1, tprobs

    if len(raw_negs) > max_negs:
        hard_k = min(6, max_negs)
        negs = raw_negs[:hard_k] + rng.sample(raw_negs[hard_k:], max_negs - hard_k)
    else:
        negs = raw_negs
    pos = str(rec["pos"])
    cands = [pos] + negs
    perm = list(range(len(cands)))
    rng.shuffle(perm)
    cands_shuf = [cands[i] for i in perm]
    y_slot = 1 + perm.index(0)
    return q, cands_shuf, y_slot, None


def compute_loss(
    raw_logits: torch.Tensor,
    slot_mask: torch.Tensor,
    targets: list[int],
    tprobs_list: list[list[float] | None],
    margin_w: float,
    margin_val: float,
) -> torch.Tensor:
    terms: list[torch.Tensor] = []
    for bi, (y, tp) in enumerate(zip(targets, tprobs_list)):
        k = int(slot_mask[bi].sum().item())
        lg = raw_logits[bi, :k]
        if tp is not None and len(tp) == k:
            t = torch.tensor(tp, device=lg.device, dtype=torch.float32)
            t = t / t.sum().clamp_min(1e-8)
            terms.append(F.kl_div(F.log_softmax(lg, dim=0), t, reduction="sum"))
        else:
            ce = F.cross_entropy(lg.unsqueeze(0), torch.tensor([y], device=lg.device, dtype=torch.long))
            if y > 0 and k > 2 and margin_w > 0.0:
                others = torch.cat([lg[:y], lg[y + 1 :]], dim=0)
                mg = F.relu(margin_val - (lg[y] - others.max()))
                terms.append(ce + margin_w * mg)
            else:
                terms.append(ce)
    return torch.stack(terms).mean()


def _auroc(pos_vals: list[float], neg_vals: list[float]) -> float:
    if not pos_vals or not neg_vals:
        return 0.0
    ps, ns = sorted(pos_vals), sorted(neg_vals)
    i = 0
    wins = 0.0
    n_len = len(ns)
    for p in ps:
        while i < n_len and ns[i] < p:
            i += 1
        j = i
        while j < n_len and ns[j] == p:
            j += 1
        wins += i + 0.5 * (j - i)
    return wins / float(len(ps) * n_len)


@torch.inference_mode()
def evaluate_dev(
    model: ListwiseModernBertPicker,
    val_rows: list[dict[str, Any]],
    tok: Any,
    specials: tuple[str, ...],
    device: torch.device,
    use_triton: bool,
) -> dict[str, Any]:
    model.eval()
    by_bench: dict[str, dict[str, Any]] = defaultdict(lambda: {"hits": 0, "pres_n": 0, "abs_n": 0, "pres_c": [], "abs_c": []})
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.float16)) if use_triton else contextlib.nullcontext
    for idx, rec in enumerate(val_rows):
        b = str(rec.get("bench") or "default")
        is_abs = bool(rec.get("absent"))
        q = format_query(str(rec["query"]), rec.get("within"), rec.get("verb"))
        raw_cands = list(rec["negs"]) if is_abs else ([str(rec["pos"])] + list(rec["negs"]))
        perm = list(range(len(raw_cands)))
        random.Random(1000 + idx).shuffle(perm)
        shuf = [raw_cands[i] for i in perm]
        with amp_ctx():
            probs, rel, p_none = score_listwise(model, q, shuf, tok, specials, device, use_triton=use_triton)
        max_p = max(probs) if probs else 0.0
        st_b = by_bench[b]
        if is_abs:
            st_b["abs_n"] += 1
            st_b["abs_c"].append(max_p)
        else:
            st_b["pres_n"] += 1
            st_b["pres_c"].append(1.0 - p_none)
            best_shuf = max(range(len(rel)), key=lambda j: rel[j])
            st_b["hits"] += int(perm[best_shuf] == 0)

    buckets: dict[str, dict[str, Any]] = {}
    top1s: list[float] = []
    for b in sorted(by_bench):
        d = by_bench[b]
        t1 = d["hits"] / max(1, d["pres_n"])
        top1s.append(t1)
        buckets[b] = {
            "pres_n": d["pres_n"],
            "abs_n": d["abs_n"],
            "top1": round(t1, 4),
            "absent_auroc": round(_auroc(d["pres_c"], d["abs_c"]), 4),
        }
    return {
        "val_n": len(val_rows),
        "val_macro_top1": round(sum(top1s) / max(1, len(top1s)), 4),
        "buckets": buckets,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train single-pass listwise Ettin-400M DOM picker.")
    p.add_argument("--base-model", type=Path, default=default_model_dir() / "ettin-reranker-400m-v1")
    p.add_argument("--train-data", type=Path, default=default_train_dir() / "normalized" / "v4_train.jsonl")
    p.add_argument("--val-data", type=Path, default=default_train_dir() / "normalized" / "v4_dev_val.jsonl")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--init-bundle", type=Path, default=None)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=float, default=64.0)
    p.add_argument("--lora-targets", choices=("attn", "all"), default="attn")
    p.add_argument("--lora-lr", type=float, default=1.5e-4)
    p.add_argument("--vram-cap-mb", type=int, default=9500)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-batch-tokens", type=int, default=2800)
    p.add_argument("--max-bs", type=int, default=8)
    p.add_argument("--eff-batch", type=int, default=32)
    p.add_argument("--max-negs", type=int, default=15)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--enc-lr", type=float, default=2.0e-5)
    p.add_argument("--head-lr", type=float, default=1.5e-4)
    p.add_argument("--llrd", type=float, default=0.95)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--warmup-ratio", type=float, default=0.08)
    p.add_argument("--margin-weight", type=float, default=0.15)
    p.add_argument("--margin-val", type=float, default=1.5)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--max-val-samples", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--verify-reload", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    enforce_kfd_safety("cuda", False)
    device = torch.device("cuda:0")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    train_rows = load_jsonl(args.train_data)
    if args.max_samples:
        rng.shuffle(train_rows)
        train_rows = train_rows[: args.max_samples]
    val_rows = load_jsonl(args.val_data)
    if args.max_val_samples:
        val_rows = val_rows[: args.max_val_samples]

    if args.init_bundle is not None:
        model, tok, specials, init_id = load_listwise_bundle(args.init_bundle, args.base_model.parent)
        print(f"[init] warm-started from {init_id}", flush=True)
    else:
        cfg = ListwiseConfig(base_model=args.base_model.name, max_seq_len=args.max_seq_len)
        tok = AutoTokenizer.from_pretrained(str(args.base_model), local_files_only=True)
        specials = tuple(sorted((t for t in tok.all_special_tokens if t), key=len, reverse=True))
        enc = AutoModel.from_pretrained(str(args.base_model), local_files_only=True).float()
        enc.config.attention_dropout = 0.0
        model = ListwiseModernBertPicker(enc, cfg).float()
    use_lora = args.lora_r > 0
    if use_lora:
        trainable_n = attach_encoder_lora(model, r=args.lora_r, alpha=args.lora_alpha, fp16_base=True, targets=args.lora_targets)
        print(f"[lora] attached r={args.lora_r} alpha={args.lora_alpha} targets={args.lora_targets} trainable_params={trainable_n:,}", flush=True)
    else:
        trainable_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    preserve_rope_fp32(model)
    if args.grad_ckpt:
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)
    patch_modernbert_triton(model.encoder)

    eff_bs = max(1, args.eff_batch)
    opt_steps = max(1, math.ceil((len(train_rows) * args.epochs) / eff_bs))
    active_enc_lr = args.lora_lr if use_lora else args.enc_lr
    opt, sched, trainable = build_optimizer(
        model, active_enc_lr, args.head_lr, args.llrd, args.weight_decay, args.warmup_ratio, opt_steps
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=2048.0)
    vram_cap_bytes = args.vram_cap_mb * 1024 * 1024

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    losses: list[float] = []
    val_hist: list[dict[str, Any]] = []
    best_macro = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, Any] = {}
    overflows = 0
    opt_step = 0
    accum_n = 0
    micro_n = 0
    total_toks = 0
    opt.zero_grad(set_to_none=True)

    def _val(tag: str) -> None:
        nonlocal best_macro, best_state, best_metrics
        vm = evaluate_dev(model, val_rows, tok, specials, device, use_triton=True)
        vm.update({"eval_at": tag, "opt_step": opt_step, "overflows": overflows})
        val_hist.append(vm)
        print(f"[val] {json.dumps(vm)}", flush=True)
        if vm["val_macro_top1"] >= best_macro:
            best_macro = vm["val_macro_top1"]
            best_metrics = vm
            best_state = save_trainable_state(model)

    for ep in range(args.epochs):
        model.train()
        ep_batches = make_dynamic_batches(train_rows, args.max_batch_tokens, args.max_bs, rng, max_negs=args.max_negs, max_seq_len=args.max_seq_len)
        eval_at_b = len(ep_batches) // 2 if val_rows and len(ep_batches) >= 8 else 0
        for bi, batch in enumerate(ep_batches, start=1):
            qs, cl, ys, tps = [], [], [], []
            for r in batch:
                q, c, y, tp = prepare_training_item(r, args.max_negs, rng)
                if not c:
                    continue
                qs.append(q)
                cl.append(c)
                ys.append(y)
                tps.append(tp)
            if not qs:
                continue
            enc_b = pack_batch(qs, cl, tok, specials, model.cfg)
            total_toks += int(enc_b["seq_lens"].sum().item())
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(
                    enc_b["input_ids"].to(device),
                    enc_b["seq_lens"].to(device),
                    enc_b["marker_pos"].to(device),
                    enc_b["span_ids"].to(device),
                    enc_b["slot_mask"].to(device),
                    use_triton=True,
                )
                loss = compute_loss(logits, enc_b["slot_mask"].to(device), ys, tps, args.margin_weight, args.margin_val)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep} batch={bi}")
            scaler.scale(loss * (len(qs) / float(eff_bs))).backward()
            losses.append(float(loss.item()))
            accum_n += len(qs)
            micro_n += 1
            if micro_n % 10 == 0 and torch.cuda.memory_reserved() > vram_cap_bytes:
                torch.cuda.empty_cache()
            is_last = bi == len(ep_batches)
            if accum_n >= eff_bs or is_last:
                prev_sc = scaler.get_scale()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() < prev_sc:
                    overflows += 1
                else:
                    sched.step()
                opt.zero_grad(set_to_none=True)
                accum_n = 0
                opt_step += 1
                if opt_step == 1 or opt_step % 50 == 0:
                    dt = max(1e-6, time.perf_counter() - t0)
                    vram = torch.cuda.max_memory_allocated() / (1024 * 1024)
                    res_mb = torch.cuda.memory_reserved() / (1024 * 1024)
                    avg_l = sum(losses[-200:]) / min(200, len(losses))
                    print(
                        f"[train] ep={ep+1}/{args.epochs} opt={opt_step}/{opt_steps} loss={avg_l:.4f} "
                        f"lr={opt.param_groups[0]['lr']:.2e} tok/s={total_toks/dt:.0f} "
                        f"scale={scaler.get_scale():.0f} ovf={overflows} peak_vram_mb={vram:.0f} res_mb={res_mb:.0f}",
                        flush=True,
                    )
            if eval_at_b and bi == eval_at_b and not is_last:
                _val(f"{ep + 0.5:.1f}")
                model.train()
        if val_rows:
            _val(f"{ep + 1}.0")

    if best_state is not None:
        load_trainable_state(model, best_state)
    elapsed_s = time.perf_counter() - t0
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    probe_r = val_rows[0] if val_rows else train_rows[0]
    pq = format_query(str(probe_r["query"]), probe_r.get("within"), probe_r.get("verb"))
    pc = ([str(probe_r["pos"])] if probe_r.get("pos") else []) + list(probe_r["negs"])[:15]
    ref_rel: list[float] | None = None
    if args.verify_reload:
        model.eval()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            _, ref_rel, _ = score_listwise(model, pq, pc, tok, specials, device, use_triton=True)
    del opt, sched, scaler
    torch.cuda.empty_cache()
    if use_lora:
        merge_and_detach_lora(model)
    metrics: dict[str, Any] = {
        "base_model": args.base_model.name,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha if use_lora else 0.0,
        "trainable_params": trainable_n,
        "train_n": len(train_rows),
        "epochs": args.epochs,
        "opt_steps": opt_step,
        "loss_start": round(losses[0], 5),
        "loss_end": round(losses[-1], 5),
        "overflows": overflows,
        "peak_vram_mb": peak_vram_mb,
        "elapsed_s": round(elapsed_s, 1),
        "tokens_per_sec": round(total_toks / max(1e-6, elapsed_s), 1),
        "val_history": val_hist,
        **best_metrics,
    }

    def _verify(stage: Path, m: dict[str, Any]) -> None:
        if not args.verify_reload or ref_rel is None:
            return
        rm, rt, rs, _ = load_listwise_bundle(stage, args.base_model.parent)
        cast_listwise_fp16(rm)
        rm.eval().to(device)
        patch_modernbert_triton(rm.encoder)
        with torch.inference_mode():
            _, r2, _ = score_listwise(rm, pq, pc, rt, rs, device, use_triton=True)
        diff = max(abs(a - b) for a, b in zip(ref_rel, r2))
        m["reload_max_abs_diff"] = round(diff, 6)
        if diff >= 0.35:
            raise RuntimeError(f"Listwise reload parity failed: {diff:.4f}")

    out = save_listwise_bundle(args.out_dir, model, args.base_model, metrics, overwrite=args.overwrite, stage_verify=_verify)
    print(json.dumps({"bundle_dir": str(out), **metrics}, indent=2))


if __name__ == "__main__":
    main()
