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

if "--cpu-smoke" in sys.argv or (
    "--device" in sys.argv
    and sys.argv[sys.argv.index("--device") + 1 : sys.argv.index("--device") + 2] == ["cpu"]
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["ROCR_VISIBLE_DEVICES"] = ""

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from candidate_norm import default_model_dir, default_train_dir
from bundle_full import verify_full_reload_parity
from lora_bundle import (
    attach_lora,
    forward_logits,
    verify_lora_reload_parity,
    verify_merged_parity,
    write_immutable_bundle,
)
from rocm_guard import enforce_kfd_safety, patch_modernbert_triton, preserve_rope_fp32
from train_optim import build_optimizer_and_scheduler


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("query") and rec.get("pos") and rec.get("negs"):
                rows.append(rec)
    return rows


def stratified_sample(rows: list[dict[str, Any]], target_n: int, rng: random.Random) -> list[dict[str, Any]]:
    if target_n <= 0 or not rows:
        return []
    if len(rows) <= target_n:
        out = list(rows)
        rng.shuffle(out)
        return out
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[str(r.get("origin") or r.get("role") or "default")].append(r)
    keys = sorted(groups.keys())
    for k in keys:
        rng.shuffle(groups[k])
    out: list[dict[str, Any]] = []
    idx = {k: 0 for k in keys}
    while len(out) < target_n:
        progressed = False
        for k in keys:
            i = idx[k]
            if i < len(groups[k]):
                out.append(groups[k][i])
                idx[k] = i + 1
                progressed = True
                if len(out) >= target_n:
                    break
        if not progressed:
            break
    rng.shuffle(out)
    return out


def build_training_records(args: argparse.Namespace, rng: random.Random) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if args.mode == "lora":
        failures = [r for p in args.failures for r in load_jsonl(p)]
        replay_pool = [r for p in args.replay for r in load_jsonl(p)]
        if not failures and not replay_pool:
            replay_pool = load_jsonl(default_train_dir() / "normalized" / "webchain_train.jsonl")
        if failures and replay_pool:
            replay_target = max(1, int(round(len(failures) * args.replay_ratio)))
            replay_sel = stratified_sample(replay_pool, replay_target, rng)
            mixed = failures + replay_sel
        elif failures:
            replay_sel = []
            mixed = list(failures)
        else:
            replay_sel = stratified_sample(replay_pool, args.max_samples or len(replay_pool), rng)
            mixed = replay_sel
        rng.shuffle(mixed)
        if args.max_samples and len(mixed) > args.max_samples:
            mixed = mixed[: args.max_samples]
        return mixed, {"failures": len(failures), "replay": len(replay_sel), "total": len(mixed)}

    paths = list(args.train_data)
    if not paths:
        norm = default_train_dir() / "normalized"
        paths = [norm / "webchain_train.jsonl", norm / "ubuntu_atspi_train.jsonl"]
    all_rows = [r for p in paths if p.is_file() for r in load_jsonl(p)]
    rng.shuffle(all_rows)
    if args.max_samples and len(all_rows) > args.max_samples:
        all_rows = all_rows[: args.max_samples]
    return all_rows, {"failures": 0, "replay": 0, "total": len(all_rows)}


def compute_group_loss(
    logits_fp32: torch.Tensor,
    group_sizes: list[int],
    temperature: float,
    bce_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    infonce_terms: list[torch.Tensor] = []
    bce_terms: list[torch.Tensor] = []
    offset = 0
    for g in group_sizes:
        seg = logits_fp32[offset : offset + g]
        offset += g
        pos_bce = F.binary_cross_entropy_with_logits(seg[0], torch.ones_like(seg[0]))
        if g > 1:
            target = torch.zeros((1,), device=seg.device, dtype=torch.long)
            infonce_terms.append(F.cross_entropy((seg / temperature).unsqueeze(0), target))
            neg_bce = F.binary_cross_entropy_with_logits(seg[1:], torch.zeros_like(seg[1:]))
            bce_terms.append(0.5 * (pos_bce + neg_bce))
        else:
            bce_terms.append(pos_bce)
    loss_ce = torch.stack(infonce_terms).mean() if infonce_terms else torch.zeros((), device=logits_fp32.device)
    loss_bce = torch.stack(bce_terms).mean() if bce_terms else torch.zeros((), device=logits_fp32.device)
    return loss_ce + bce_weight * loss_bce, loss_ce, loss_bce


def _collate_batch(
    records: list[dict[str, Any]],
    tokenizer: Any,
    max_length: int,
    max_negs: int,
    rng: random.Random,
) -> tuple[dict[str, torch.Tensor], list[int]]:
    pairs: list[list[str]] = []
    group_sizes: list[int] = []
    for rec in records:
        raw_negs = list(rec["negs"])
        if max_negs <= 0:
            negs: list[str] = []
        elif len(raw_negs) > max_negs:
            negs = [raw_negs[0]] + rng.sample(raw_negs[1:], max_negs - 1)
        else:
            negs = raw_negs
        pairs.append([rec["query"], rec["pos"]])
        for n in negs:
            pairs.append([rec["query"], n])
        group_sizes.append(1 + len(negs))
    enc = tokenizer(
        pairs,
        padding=True,
        truncation=True,
        max_length=max_length,
        split_special_tokens=True,
        return_tensors="pt",
    )
    return enc, group_sizes


def _auroc(pos_vals: list[float], neg_vals: list[float]) -> float:
    if not pos_vals or not neg_vals:
        return 0.0
    wins = 0.0
    for p in pos_vals:
        for n in neg_vals:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(len(pos_vals) * len(neg_vals))


def evaluate_val(
    model: torch.nn.Module,
    val_rows: list[dict[str, Any]],
    tokenizer: Any,
    device: torch.device,
    use_triton: bool,
    batch_size: int,
    max_length: int,
    max_negs: int,
    temperature: float,
    bce_weight: float,
    seed: int,
) -> dict[str, Any]:
    if not val_rows:
        return {}
    rng = random.Random(seed)
    model.eval()
    losses: list[float] = []
    hits = 0
    present_scores: list[float] = []
    absent_scores: list[float] = []
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.float16)) if use_triton else contextlib.nullcontext
    with torch.inference_mode():
        for start in range(0, len(val_rows), batch_size):
            batch = val_rows[start : start + batch_size]
            enc, g_sizes = _collate_batch(batch, tokenizer, max_length, max_negs, rng)
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            with amp_ctx():
                logits = forward_logits(model, ids, mask, use_triton)
                loss, _, _ = compute_group_loss(logits, g_sizes, temperature, bce_weight)
            losses.append(float(loss.item()))
            offset = 0
            for g in g_sizes:
                seg = logits[offset : offset + g].cpu()
                offset += g
                present_scores.append(float(seg.max().item()))
                if g > 1:
                    neg_max = float(seg[1:].max().item())
                    absent_scores.append(neg_max)
                    hits += int(float(seg[0].item()) > neg_max)
                else:
                    hits += int(float(seg[0].item()) > 0.0)
    return {
        "val_n": len(val_rows),
        "val_loss": round(sum(losses) / max(1, len(losses)), 6),
        "val_top1": round(hits / max(1, len(val_rows)), 4),
        "val_absent_auroc": round(_auroc(present_scores, absent_scores), 4),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ModernBERT DOM picker (LoRA RSI or full fine-tune).")
    p.add_argument("--mode", choices=("lora", "full"), default="lora")
    p.add_argument("--base-model", type=Path, default=default_model_dir() / "gte-reranker-modernbert-base")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--failures", type=Path, action="append", default=[])
    p.add_argument("--replay", type=Path, action="append", default=[])
    p.add_argument("--train-data", type=Path, action="append", default=[])
    p.add_argument("--val", type=Path, action="append", default=[])
    p.add_argument("--max-val-samples", type=int, default=0)
    p.add_argument("--replay-ratio", type=float, default=3.0)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-negs", type=int, default=7)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--llrd", type=float, default=None)
    p.add_argument("--warmup-ratio", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--bce-weight", type=float, default=0.5)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--force-gpu", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--cpu-smoke", action="store_true")
    p.add_argument("--verify-reload", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.cpu_smoke:
        args.device = "cpu"
        args.max_samples = args.max_samples or 16
        args.max_val_samples = args.max_val_samples or 8
        args.batch_size = min(args.batch_size, 4)
        args.max_negs = min(args.max_negs, 3)
        args.max_length = min(args.max_length, 96)
        args.epochs = max(args.epochs, 3)
        if args.lr is None:
            args.lr = 2e-5 if args.mode == "full" else 1e-3
        args.verify_reload = True
        args.overwrite = True
    elif args.lr is None:
        args.lr = 2e-5 if args.mode == "full" else 2e-4
    if args.llrd is None:
        args.llrd = 0.90 if args.mode == "full" else 1.0
    if args.warmup_ratio is None:
        args.warmup_ratio = 0.10 if args.mode == "full" else 0.05
    if args.weight_decay is None:
        args.weight_decay = 0.02 if args.mode == "full" else 0.01

    dev_str = "cpu" if args.device == "cpu" else ("cuda" if (args.device == "cuda" or torch.cuda.is_available()) else "cpu")
    enforce_kfd_safety(dev_str, args.force_gpu)
    use_cuda = dev_str == "cuda"
    device = torch.device("cuda:0" if use_cuda else "cpu")

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    records, data_counts = build_training_records(args, rng)
    if not records:
        raise RuntimeError("No valid training records found")

    val_rows = [r for p in args.val if p.is_file() for r in load_jsonl(p)]
    if args.max_val_samples and len(val_rows) > args.max_val_samples:
        val_rows = stratified_sample(val_rows, args.max_val_samples, random.Random(args.seed + 1))

    tokenizer = AutoTokenizer.from_pretrained(str(args.base_model), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(args.base_model), local_files_only=True).float()
    preserve_rope_fp32(model)

    if args.mode == "lora":
        attach_lora(model, r=args.lora_r, alpha=args.lora_alpha)
    else:
        for p in model.parameters():
            p.requires_grad_(True)

    model.to(device)
    if use_cuda:
        patch_modernbert_triton(model.model)

    steps_per_epoch = math.ceil(len(records) / max(1, args.batch_size))
    total_steps = max(1, steps_per_epoch * args.epochs)
    half_epoch_step = max(1, steps_per_epoch // 2) if steps_per_epoch >= 4 else 0
    opt, sched, trainable = build_optimizer_and_scheduler(
        model, args.mode, args.lr, args.weight_decay, args.llrd, args.warmup_ratio, total_steps, use_cuda
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0) if use_cuda else None
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.float16)) if use_cuda else contextlib.nullcontext

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    loss_history: list[float] = []
    epoch_metrics: list[dict[str, Any]] = []
    probe_enc: dict[str, torch.Tensor] | None = None
    total_tokens = 0
    overflows = 0
    best_score: tuple[float, float] = (-1.0, -1e9)
    best_state: dict[str, torch.Tensor] | None = None
    best_step = 0

    def _run_val_check(label: str, ep_loss_avg: float) -> None:
        nonlocal best_score, best_state, best_step
        ep_val = evaluate_val(
            model, val_rows, tokenizer, device, use_cuda, args.batch_size, args.max_length, args.max_negs, args.temperature, args.bce_weight, args.seed + 7
        )
        info = {"eval_at": label, "step": len(loss_history), "train_loss": round(ep_loss_avg, 6), "overflows": overflows, **ep_val}
        epoch_metrics.append(info)
        print(f"[val] {json.dumps(info)}", flush=True)
        if ep_val:
            score = (ep_val["val_top1"], -ep_val["val_loss"])
            if score > best_score:
                best_score = score
                best_step = len(loss_history)
                best_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

    for epoch in range(args.epochs):
        model.train()
        epoch_rows = list(records)
        rng.shuffle(epoch_rows)
        ep_losses: list[float] = []
        ep_step = 0
        for start in range(0, len(epoch_rows), args.batch_size):
            ep_step += 1
            batch = epoch_rows[start : start + args.batch_size]
            enc, g_sizes = _collate_batch(batch, tokenizer, args.max_length, args.max_negs, rng)
            if probe_enc is None:
                probe_enc = enc
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            total_tokens += int(mask.sum().item())
            opt.zero_grad(set_to_none=True)
            with amp_ctx():
                logits = forward_logits(model, ids, mask, use_cuda)
                loss, _, _ = compute_group_loss(logits, g_sizes, args.temperature, args.bce_weight)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch={epoch} step={len(loss_history)}")
            if scaler is not None:
                prev_scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() < prev_scale:
                    overflows += 1
                else:
                    sched.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
            lv = round(float(loss.item()), 6)
            loss_history.append(lv)
            ep_losses.append(lv)
            step_n = len(loss_history)
            if step_n % 100 == 0 or step_n == 1:
                dt = max(1e-6, time.perf_counter() - t0)
                vram = torch.cuda.max_memory_allocated() / (1024 * 1024) if use_cuda else 0.0
                scale_s = scaler.get_scale() if scaler is not None else 1.0
                print(
                    f"[train] epoch={epoch+1}/{args.epochs} step={step_n}/{total_steps} "
                    f"loss={sum(ep_losses[-50:])/min(50,len(ep_losses)):.4f} "
                    f"lr={opt.param_groups[0]['lr']:.2e} tok/s={total_tokens/dt:.0f} "
                    f"scale={scale_s:.0f} overflows={overflows} peak_vram_mb={vram:.0f}",
                    flush=True,
                )
            if half_epoch_step and ep_step == half_epoch_step and val_rows:
                _run_val_check(f"{epoch + 0.5:.1f}", sum(ep_losses) / max(1, len(ep_losses)))
                model.train()
        _run_val_check(f"{epoch + 1}.0", sum(ep_losses) / max(1, len(ep_losses)))

    if best_state is not None:
        params = dict(model.named_parameters())
        for n, t in best_state.items():
            params[n].data.copy_(t.to(device=params[n].device, dtype=params[n].dtype))

    val_metrics = evaluate_val(
        model, val_rows, tokenizer, device, use_cuda, args.batch_size, args.max_length, args.max_negs, args.temperature, args.bce_weight, args.seed + 7
    )
    elapsed_s = time.perf_counter() - t0
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if use_cuda else 0.0
    out_dir = args.out_dir or (default_train_dir() / "bundles" / f"picker-{args.mode}-{'smoke' if args.cpu_smoke else int(time.time())}")
    metrics: dict[str, Any] = {
        "mode": args.mode,
        "device": str(device),
        "base_model": args.base_model.name,
        "data": data_counts,
        "epochs": args.epochs,
        "steps": len(loss_history),
        "best_step": best_step,
        "lr": args.lr,
        "llrd": args.llrd,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "max_length": args.max_length,
        "trainable_params": sum(p.numel() for p in trainable),
        "loss_start": loss_history[0],
        "loss_end": loss_history[-1],
        "loss_min": min(loss_history),
        "loss_decreased": bool(loss_history[-1] < loss_history[0]),
        "has_nan": False,
        "overflows": overflows,
        "peak_vram_mb": peak_vram_mb,
        "tokens_per_sec": round(total_tokens / max(1e-6, elapsed_s), 1),
        "elapsed_s": round(elapsed_s, 2),
        "epoch_metrics": epoch_metrics,
        **val_metrics,
    }

    def _verify_stage(stage_dir: Path, stage_metrics: dict[str, Any]) -> None:
        if args.verify_reload and probe_enc is not None:
            if args.mode == "lora":
                stage_metrics["reload_max_abs_diff"] = verify_lora_reload_parity(
                    model, args.base_model, stage_dir / "lora_adapter.safetensors", probe_enc, device, use_cuda, args.lora_r, args.lora_alpha
                )
                stage_metrics["merged_max_abs_diff"] = verify_merged_parity(
                    model, args.base_model, stage_dir, probe_enc, device, use_cuda
                )
            else:
                stage_metrics["full_reload_max_abs_diff"] = verify_full_reload_parity(
                    model, args.base_model, stage_dir, probe_enc, device, use_cuda
                )

    bundle_dir = write_immutable_bundle(
        out_dir, args.mode, model, args.base_model, metrics, args.lora_r, args.lora_alpha, args.overwrite, stage_verify=_verify_stage
    )
    print(json.dumps({"bundle_dir": str(bundle_dir), **metrics}, indent=2))


if __name__ == "__main__":
    main()
