from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")
os.environ.setdefault("PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED", "0")

import torch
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
    apply_global_attn_override,
    cast_listwise_fp16,
    format_query,
    load_listwise_bundle,
    pack_batch,
    save_listwise_bundle,
    score_listwise,
)
from listwise_train_ops import (
    build_listwise_optimizer,
    compute_listwise_loss,
    compute_perm_kl_loss,
    evaluate_listwise_dev,
    prepare_listwise_item,
)
from rocm_guard import enforce_kfd_safety, patch_modernbert_triton, preserve_rope_fp32
from v5_ckpt import (
    append_metric,
    load_checkpoint,
    save_best_checkpoint,
    save_checkpoint,
    write_done_marker,
    write_pid_file,
    write_run_manifest,
)
from v5_format import format_v5_row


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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train single-pass listwise Ettin-400M DOM picker (LoRA FP16 or full BF16).")
    p.add_argument("--base-model", type=Path, default=default_model_dir() / "ettin-reranker-400m-v1")
    p.add_argument("--base-model-id", type=str, default=None)
    p.add_argument("--train-data", type=Path, default=default_train_dir() / "normalized" / "v4_train.jsonl")
    p.add_argument("--val-data", type=Path, default=default_train_dir() / "normalized" / "v4_dev_val.jsonl")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--bundle-dir", type=Path, default=None)
    p.add_argument("--init-bundle", type=Path, default=None)
    p.add_argument("--full-ft", action="store_true", help="Full-parameter BF16 fine-tuning (recommended on A100/H100).")
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=float, default=64.0)
    p.add_argument("--lora-targets", choices=("attn", "all"), default="attn")
    p.add_argument("--lora-lr", type=float, default=1.5e-4)
    p.add_argument("--global-attn-every", type=int, default=0, help="Override global_attn_every_n_layers (e.g., 1 for full global).")
    p.add_argument("--sep-between-candidates", action="store_true")
    p.add_argument("--title-hoist", action="store_true")
    p.add_argument("--perm-kl-weight", type=float, default=0.0)
    p.add_argument("--perm-kl-prob", type=float, default=0.20)
    p.add_argument("--verb-drop", type=float, default=0.30)
    p.add_argument("--vram-cap-mb", type=int, default=0)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--max-batch-tokens", type=int, default=2800)
    p.add_argument("--max-bs", type=int, default=8)
    p.add_argument("--eff-batch", type=int, default=32)
    p.add_argument("--max-negs", type=int, default=15)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--enc-lr", type=float, default=2.0e-5)
    p.add_argument("--head-lr", type=float, default=1.0e-4)
    p.add_argument("--llrd", type=float, default=0.92)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--warmup-ratio", type=float, default=0.08)
    p.add_argument("--margin-weight", type=float, default=0.15)
    p.add_argument("--margin-val", type=float, default=1.5)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--checkpoint-every", type=int, default=500)
    p.add_argument("--logging-steps", type=int, default=25)
    p.add_argument("--resume-from", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--use-triton", action="store_true", help="Enable ROCm Triton ModernBERT patch.")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--max-val-samples", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--verify-reload", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.use_triton and args.device.startswith("cuda"):
        enforce_kfd_safety("cuda", False)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    use_bf16 = args.full_ft and device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else None)
    use_scaler = amp_dtype == torch.float16
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    train_rows = load_jsonl(args.train_data)
    if args.max_samples:
        rng.shuffle(train_rows)
        train_rows = train_rows[: args.max_samples]
    val_rows = load_jsonl(args.val_data) if args.val_data.is_file() else []
    if args.max_val_samples:
        val_rows = val_rows[: args.max_val_samples]

    if args.init_bundle is not None:
        model, tok, specials, init_id = load_listwise_bundle(args.init_bundle, args.base_model.parent)
        base_name = model.cfg.base_model
        print(f"[init] warm-started from {init_id}", flush=True)
    else:
        src = str(args.base_model) if args.base_model.is_dir() else (args.base_model_id or str(args.base_model))
        local_only = args.base_model.is_dir()
        base_name = args.base_model.name if local_only else src.split("/")[-1]
        glob_every = args.global_attn_every if args.global_attn_every > 0 else None
        cfg = ListwiseConfig(
            base_model=base_name,
            max_seq_len=args.max_seq_len,
            sep_between_candidates=args.sep_between_candidates,
            global_attn_every_n_layers=glob_every,
            title_hoist=args.title_hoist,
            use_v5_format=args.title_hoist,
            format_version="v5" if (args.title_hoist or args.sep_between_candidates or glob_every) else "v4",
        )
        tok = AutoTokenizer.from_pretrained(src, local_files_only=local_only)
        specials = tuple(sorted((t for t in tok.all_special_tokens if t), key=len, reverse=True))
        enc = AutoModel.from_pretrained(src, local_files_only=local_only).float()
        enc.config.attention_dropout = 0.0
        apply_global_attn_override(enc, glob_every)
        cfg.hidden_size = int(enc.config.hidden_size)
        model = ListwiseModernBertPicker(enc, cfg).float()

    use_lora = (not args.full_ft) and args.lora_r > 0
    if use_lora:
        trainable_n = attach_encoder_lora(model, r=args.lora_r, alpha=args.lora_alpha, fp16_base=True, targets=args.lora_targets)
    else:
        trainable_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    preserve_rope_fp32(model)
    if args.grad_ckpt:
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)
    if args.use_triton and device.type == "cuda":
        patch_modernbert_triton(model.encoder)

    eff_bs = max(1, args.eff_batch)
    est_total_steps = max(1, math.ceil((len(train_rows) * args.epochs) / eff_bs))
    total_steps = args.max_steps if args.max_steps > 0 else est_total_steps
    active_enc_lr = args.lora_lr if use_lora else args.enc_lr
    opt, sched, trainable = build_listwise_optimizer(model, active_enc_lr, args.head_lr, args.llrd, args.weight_decay, args.warmup_ratio, total_steps)
    scaler = torch.amp.GradScaler("cuda", init_scale=2048.0) if use_scaler else None

    start_ep, start_bi, opt_step, best_macro, overflows = 0, 0, 0, -1.0, 0
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, Any] = {}
    if args.resume_from is not None:
        rinfo = load_checkpoint(args.resume_from, model, opt, sched, scaler, map_location="cpu")
        start_ep = int(rinfo["epoch"])
        extra = rinfo.get("extra") or {}
        start_bi = int(extra.get("batch_idx", 0))
        if extra.get("local_rng") is not None:
            rng.setstate(extra["local_rng"])
        opt_step = int(rinfo["step"])
        best_macro = float(rinfo["best_metric"])
        best_metrics = dict(extra.get("best_metrics") or {})
        print(f"[resume] step={opt_step} epoch={start_ep} batch_idx={start_bi} best_macro={best_macro:.4f}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_pid_file(args.out_dir)
    write_run_manifest(args.out_dir, {
        "model": base_name, "mode": "listwise_full_bf16" if use_bf16 else ("listwise_lora" if use_lora else "listwise_full"),
        "trainable_params": trainable_n, "train_n": len(train_rows), "val_n": len(val_rows),
        "epochs": args.epochs, "total_steps": total_steps, "max_negs": args.max_negs, "max_seq_len": args.max_seq_len,
        "global_attn_every_n_layers": model.cfg.global_attn_every_n_layers,
        "sep_between_candidates": model.cfg.sep_between_candidates,
        "title_hoist": model.cfg.title_hoist, "perm_kl_weight": args.perm_kl_weight, "verb_drop": args.verb_drop,
        "enc_lr": active_enc_lr, "head_lr": args.head_lr, "llrd": args.llrd, "seed": args.seed,
        "resumed_from": str(args.resume_from) if args.resume_from else None,
    })

    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=amp_dtype)) if (amp_dtype is not None and device.type == "cuda") else contextlib.nullcontext
    vram_cap_bytes = args.vram_cap_mb * 1024 * 1024 if args.vram_cap_mb > 0 else 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    win_t, win_steps = t0, 0
    losses: list[float] = []
    val_hist: list[dict[str, Any]] = []
    accum_n, micro_n, total_toks = 0, 0, 0
    done_early = False
    opt.zero_grad(set_to_none=True)

    def _val(tag: str, cur_ep: int, ckpt_bi: int) -> None:
        nonlocal best_macro, best_state, best_metrics
        if not val_rows:
            return
        vm = evaluate_listwise_dev(model, val_rows, tok, specials, device, use_triton=args.use_triton, amp_dtype=amp_dtype)
        vm.update({"kind": "val", "eval_at": tag, "step": opt_step, "overflows": overflows})
        val_hist.append(vm)
        append_metric(args.out_dir, vm)
        print(f"[val] {json.dumps(vm)}", flush=True)
        if vm["val_macro_top1"] >= best_macro:
            best_macro = vm["val_macro_top1"]
            best_metrics = vm
            best_state = save_trainable_state(model)
            extra_s = {"best_metrics": best_metrics, "batch_idx": ckpt_bi, "local_rng": rng.getstate()}
            save_best_checkpoint(args.out_dir, opt_step, cur_ep, model, opt, sched, scaler, best_macro, extra_state=extra_s, extra_meta={"tag": f"best_{tag}"})
            save_checkpoint(args.out_dir, opt_step, cur_ep, model, opt, sched, scaler, best_macro, extra_state=extra_s, extra_meta={"tag": f"best_{tag}"})
        model.train()

    for ep in range(start_ep, args.epochs):
        if done_early:
            break
        model.train()
        ep_rng = random.Random(args.seed + 1009 * ep)
        ep_batches = make_dynamic_batches(train_rows, args.max_batch_tokens, args.max_bs, ep_rng, max_negs=args.max_negs, max_seq_len=args.max_seq_len)
        eval_at_b = len(ep_batches) // 2 if (val_rows and len(ep_batches) >= 12) else 0
        for bi, batch in enumerate(ep_batches, start=1):
            if ep == start_ep and bi <= start_bi:
                continue
            qs, cl, ys, tps = [], [], [], []
            for r in batch:
                q, c, y, tp = prepare_listwise_item(r, args.max_negs, rng, verb_drop=args.verb_drop, title_hoist=args.title_hoist)
                if not c:
                    continue
                qs.append(q); cl.append(c); ys.append(y); tps.append(tp)
            if not qs:
                continue
            enc_b = pack_batch(qs, cl, tok, specials, model.cfg)
            total_toks += int(enc_b["seq_lens"].sum().item())
            sm_dev = enc_b["slot_mask"].to(device)
            with amp_ctx():
                logits = model(enc_b["input_ids"].to(device), enc_b["seq_lens"].to(device), enc_b["marker_pos"].to(device), enc_b["span_ids"].to(device), sm_dev, use_triton=args.use_triton)
                loss = compute_listwise_loss(logits, sm_dev, ys, tps, args.margin_weight, args.margin_val)
                if args.perm_kl_weight > 0.0 and rng.random() < args.perm_kl_prob:
                    loss = loss + args.perm_kl_weight * compute_perm_kl_loss(model, qs, cl, logits, sm_dev, tok, specials, device, use_triton=args.use_triton)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep} batch={bi}")
            scaled_loss = loss * (len(qs) / float(eff_bs))
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            losses.append(float(loss.item()))
            accum_n += len(qs)
            micro_n += 1
            if vram_cap_bytes and micro_n % 10 == 0 and torch.cuda.memory_reserved() > vram_cap_bytes:
                torch.cuda.empty_cache()
            is_last = bi == len(ep_batches)
            if accum_n >= eff_bs or is_last:
                if scaler is not None:
                    prev_sc = scaler.get_scale()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    scaler.step(opt)
                    scaler.update()
                    if scaler.get_scale() < prev_sc:
                        overflows += 1
                    else:
                        sched.step()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                    sched.step()
                opt.zero_grad(set_to_none=True)
                accum_n = 0
                opt_step += 1
                win_steps += 1
                if opt_step == 1 or opt_step % args.logging_steps == 0:
                    now = time.perf_counter()
                    step_s = (now - win_t) / max(1, win_steps)
                    win_t, win_steps = now, 0
                    dt = max(1e-6, now - t0)
                    vram = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0
                    row = {"kind": "train", "step": opt_step, "epoch": round(ep + bi / len(ep_batches), 3), "loss": round(sum(losses[-200:]) / min(200, len(losses)), 5), "lr": float(opt.param_groups[0]["lr"]), "step_s": round(step_s, 4), "tok_s": round(total_toks / dt, 1), "ovf": overflows, "peak_vram_mb": round(vram, 1)}
                    append_metric(args.out_dir, row)
                    print(f"[train] {json.dumps(row)}", flush=True)
                if args.checkpoint_every > 0 and opt_step % args.checkpoint_every == 0:
                    save_checkpoint(args.out_dir, opt_step, ep, model, opt, sched, scaler, best_macro, extra_state={"best_metrics": best_metrics, "batch_idx": bi, "local_rng": rng.getstate()})
                if args.max_steps > 0 and opt_step >= args.max_steps:
                    done_early = True
                    break
            if eval_at_b and bi == eval_at_b and not is_last and not done_early:
                _val(f"{ep + 0.5:.1f}", ep, bi)
        if not done_early:
            _val(f"{ep + 1}.0", ep + 1, 0)

    if best_state is not None:
        load_trainable_state(model, best_state)
    elif (args.out_dir / "checkpoint-best" / "state.pt").is_file():
        load_checkpoint(args.out_dir / "checkpoint-best", model, map_location="cpu", verify_sha=True)
        print("[final] restored weights from checkpoint-best", flush=True)
    elapsed_s = time.perf_counter() - t0
    peak_vram_mb = round((torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0, 1)
    save_checkpoint(args.out_dir, opt_step, args.epochs, model, opt, sched, scaler, best_macro, extra_state={"best_metrics": best_metrics, "batch_idx": 0, "local_rng": rng.getstate()}, extra_meta={"tag": "final"})
    del opt, sched, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if use_lora:
        merge_and_detach_lora(model)

    metrics: dict[str, Any] = {
        "base_model": base_name, "mode": "listwise_full_bf16" if use_bf16 else ("listwise_lora" if use_lora else "listwise_full"),
        "trainable_params": trainable_n, "train_n": len(train_rows), "epochs": args.epochs, "opt_steps": opt_step,
        "loss_start": round(losses[0], 5) if losses else None, "loss_end": round(losses[-1], 5) if losses else None,
        "overflows": overflows, "peak_vram_mb": peak_vram_mb, "elapsed_s": round(elapsed_s, 1),
        "tokens_per_sec": round(total_toks / max(1e-6, elapsed_s), 1), "val_history": val_hist, **best_metrics,
    }
    bundle_target = args.bundle_dir or (args.out_dir / "bundle")
    out = save_listwise_bundle(bundle_target, model, Path(base_name), metrics, overwrite=args.overwrite)
    metrics["bundle_dir"] = str(out)
    write_done_marker(args.out_dir, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
