from __future__ import annotations

import argparse
import json
import math
import random
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, Qwen3Model

from candidate_norm import default_train_dir
from rocm_guard import apply_hip_sdpa_guard, patch_qwen3_fp16_safe
from qwen_list_model import (
    FORMAT, Encoded, QwenListPicker, candidates_for, encode_prompt, is_imdb, load_qwen_list_bundle,
    merge_and_detach_lora, read_rows, row_query, save_qwen_list_bundle,
)
from bundle_integrity import file_sha256
from v5_ckpt import (
    append_metric, load_checkpoint, save_best_checkpoint, save_checkpoint,
    write_done_marker, write_pid_file, write_run_manifest,
)
from v5_format import compute_auroc

DEV_BUCKETS = ("atomic_dev", "mind2web_val", "webchain_val", "ubuntu_val", "weblinx_val")
EFFECTIVE_BATCH = 64


@dataclass
class Example:
    encoded: Encoded
    target: list[float]
    weight: float
    bench: str
    flagged: bool


def make_example(row: dict[str, Any], tok: Any, rng: random.Random | None = None) -> Example:
    query, verb = row_query(row)
    cands = candidates_for(row)
    weight = float(row.get("weight", 1.0))
    drop = float(row.get("verb_drop", 0.0))
    if not math.isfinite(weight) or weight <= 0 or not 0 <= drop <= 1:
        raise ValueError("Invalid example weight or verb_drop")
    encoded = encode_prompt(tok, query, cands, verb, rng=rng, verb_drop=drop)
    teacher = row.get("teacher_probs")
    if row.get("absent"):
        if teacher is not None:
            raise ValueError("Absent row cannot assign mass to a candidate")
        target = [1.0] + [0.0] * len(cands)
    elif teacher is None:
        target = [0.0, 1.0] + [0.0] * (len(cands) - 1)
    else:
        mass = sum(teacher)
        if (len(teacher) != len(cands) or any(p < 0 for p in teacher)
                or not math.isclose(mass, 1.0, abs_tol=0.001)):
            raise ValueError("Expected a probability per candidate in [pos, *negs] order")
        target = [0.0, *(p / mass for p in teacher)]
    return Example(encoded, target, weight, row["bench"], bool(row.get("label_flag")))


def loss_sum(logits: torch.Tensor, rows: list[Example]) -> torch.Tensor:
    targets = [r.target + [0.0] * (logits.size(1) - len(r.target)) for r in rows]
    ce = F.cross_entropy(logits.float(), logits.new_tensor(targets, dtype=torch.float32), reduction="none")
    return (ce * logits.new_tensor([r.weight for r in rows])).sum()


def microbatch_size(row: Example) -> int:
    n = len(row.encoded.ids)
    if n > 3072:
        raise ValueError(f"Training prompt of {n} tokens exceeds the per-microbatch budget")
    return 4 if n <= 768 else 2 if n <= 1536 else 1


def epoch_batches(rows: list[dict[str, Any]], tok: Any, seed: int) -> list[list[Example]]:
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for row in rows:
        ex = make_example(row, tok, rng)
        buckets[microbatch_size(ex)].append(ex)
    blocks, leftovers = [], []
    for bucket in buckets.values():
        rng.shuffle(bucket)
        stop = len(bucket) // EFFECTIVE_BATCH * EFFECTIVE_BATCH
        blocks.extend(bucket[i:i + EFFECTIVE_BATCH] for i in range(0, stop, EFFECTIVE_BATCH))
        leftovers.extend(bucket[stop:])
    rng.shuffle(blocks)
    rng.shuffle(leftovers)
    blocks.extend(leftovers[i:i + EFFECTIVE_BATCH] for i in range(0, len(leftovers), EFFECTIVE_BATCH))
    return blocks


def microbatches(block: list[Example]) -> Iterator[list[Example]]:
    buckets = defaultdict(list)
    for row in block:
        buckets[microbatch_size(row)].append(row)
    for size, rows in buckets.items():
        rows.sort(key=lambda row: len(row.encoded.ids))
        for i in range(0, len(rows), size):
            yield rows[i:i + size]


@torch.inference_mode()
def evaluate(model: QwenListPicker, dev: list[Example]) -> dict[str, Any]:
    model.eval()
    by_bench = defaultdict(lambda: {"hits": 0, "present": [], "absent": [], "flagged_n": 0, "flagged_hits": 0})
    for batch in microbatches(dev):
        logits = model.score_batch([x.encoded for x in batch]).cpu()
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite dev logits")
        for row, scores in zip(batch, logits, strict=True):
            stat = by_bench[row.bench]
            cand = scores[1:len(row.target)]
            category = "absent" if row.target[0] else "present"
            if category == "present":
                hit = int(len(cand) == 1 or cand[0] > cand[1:].max())
                if row.flagged:
                    stat["flagged_n"] += 1
                    stat["flagged_hits"] += hit
                    continue
                stat["hits"] += hit
            stat[category].append(float(cand.max() - scores[0]))
    metrics = {}
    for key in DEV_BUCKETS:
        s = by_bench[key]
        n, a = len(s["present"]), len(s["absent"])
        if not n:
            raise ValueError(f"Missing present dev rows for {key}")
        metrics[key] = {"hits": s["hits"], "pres_n": n, "abs_n": a, "top1": s["hits"] / n,
                        "flagged_n": s["flagged_n"], "flagged_hits": s["flagged_hits"],
                        "top1_with_flagged_labels": (s["hits"] + s["flagged_hits"]) / (n + s["flagged_n"]),
                        "absent_auroc": compute_auroc(s["present"], s["absent"]) if a else None}
    macro = sum(m["top1"] for m in metrics.values()) / len(metrics)
    return {"val_n": len(dev), "val_macro_top1": macro, "buckets": metrics}


def train_step(
    model: QwenListPicker, block: list[Example], opt: torch.optim.Optimizer, scheduler: Any,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[float, int]:
    model.train()
    opt.zero_grad(set_to_none=True)
    mass = sum(row.weight for row in block)
    total = torch.zeros((), device=model.label_ids.device)
    tokens = 0
    for batch in microbatches(block):
        scores = model.score_batch([row.encoded for row in batch])
        loss = loss_sum(scores, batch) / mass
        (scaler.scale(loss) if scaler else loss).backward()
        total += loss.detach()
        tokens += sum(len(row.encoded.ids) for row in batch)
    params = opt.param_groups[0]["params"]
    if scaler:
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        prev_scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= prev_scale:
            scheduler.step()
    else:
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
    return total.item(), tokens


def emit(out_dir: Path, kind: str, **fields: Any) -> None:
    record = {"kind": kind, **fields}
    print(json.dumps(record, allow_nan=False), flush=True)
    append_metric(out_dir, record)


def schedule(step: int, steps: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


def train(
    args: argparse.Namespace,
    model: QwenListPicker,
    adapter: torch.nn.ParameterDict,
    rows: list[dict[str, Any]],
    dev: list[Example],
    signature: dict[str, Any],
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, Any]:
    out = args.out_dir
    steps_per_epoch = math.ceil(len(rows) / EFFECTIVE_BATCH)
    total_steps = steps_per_epoch * args.epochs
    eval_steps = {math.ceil(steps_per_epoch * k / 4) for k in range(1, 5)}
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup = math.ceil(args.warmup * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: schedule(i, total_steps, warmup))
    step, best, start_epoch, start_block = 0, -1.0, 0, 0
    if args.resume:
        path = out / (out / "latest_checkpoint.txt").read_text().strip() if args.resume == "latest" else Path(args.resume)
        state = load_checkpoint(path, adapter, opt, sched, scaler)
        if state["extra"]["signature"] != signature:
            raise ValueError("Training data or configuration changed since the checkpoint")
        step, best = state["step"], state["best_metric"]
        start_epoch, start_block = divmod(step, steps_per_epoch)
        emit(out, "resume", step=step, epoch=start_epoch, block=start_block, best=best)
    device = model.label_ids.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start_epoch, args.epochs):
        blocks = epoch_batches(rows, model.tokenizer, args.seed + 1009 * epoch)
        sizes = Counter(microbatch_size(row) for block in blocks for row in block)
        emit(out, "epoch", epoch=epoch + 1, rows_per_microbatch=dict(sizes), updates=len(blocks))
        loss_total, tokens, updates, start = 0.0, 0, 0, time.perf_counter()
        for i, block in enumerate(blocks, 1):
            if epoch == start_epoch and i <= start_block:
                continue
            loss, seen = train_step(model, block, opt, sched, scaler)
            step += 1
            tokens += seen
            loss_total += loss
            updates += 1
            validate = i in eval_steps
            checkpoint = validate or step % args.save_every == 0
            if checkpoint or step % args.log_every == 0:
                elapsed = time.perf_counter() - start
                peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
                emit(out, "train", step=step, epoch=epoch + i / len(blocks), loss=loss_total / updates,
                     tokens=tokens, tokens_per_sec=tokens / elapsed, peak_vram_bytes=peak, lr=sched.get_last_lr()[0])
                loss_total, tokens, updates = 0.0, 0, 0
            extra = {"signature": signature}
            if validate:
                metrics = evaluate(model, dev)
                emit(out, "val", step=step, epoch=epoch + i / len(blocks), **metrics)
                if metrics["val_macro_top1"] > best:
                    best = metrics["val_macro_top1"]
                    save_best_checkpoint(out, step, epoch, adapter, opt, sched, scaler, best,
                                         extra_state={**extra, "metrics": metrics})
            if checkpoint:
                save_checkpoint(out, step, epoch, adapter, opt, sched, scaler, best, extra_state=extra)
            if not updates:
                start = time.perf_counter()
    result = load_checkpoint(out / "checkpoint-best", adapter)
    if result["extra"]["signature"] != signature or result["best_metric"] != best:
        raise RuntimeError("Best checkpoint does not match this run")
    return result


@torch.inference_mode()
def export(
    model: QwenListPicker, bundle: Path, rows: list[dict[str, Any]], dev: list[Example], best: dict[str, Any],
) -> dict[str, Any]:
    device = model.label_ids.device
    model.eval()
    model.backbone.gradient_checkpointing_disable()
    probes = [next(r for r in rows if r["bench"] == key) for key in DEV_BUCKETS]

    def predict(picker: QwenListPicker) -> list[torch.Tensor]:
        return [picker.score_batch([make_example(r, picker.tokenizer).encoded]).cpu() for r in probes]

    before = predict(model)
    merge_and_detach_lora(model)
    merged = predict(model)
    if device.type == "cpu":
        for param in model.parameters():
            param.copy_(param.to(torch.bfloat16))
    reference = predict(model) if device.type == "cpu" else merged
    metrics = evaluate(model, dev)
    metrics.update(best_step=best["step"], best_macro_before_merge=best["best_metric"])
    bundle.parent.mkdir(parents=True, exist_ok=True)
    raw_dtype = next(model.backbone.parameters()).dtype
    export_dtype = raw_dtype if raw_dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    with tempfile.TemporaryDirectory(dir=bundle.parent) as tmp:
        staged = save_qwen_list_bundle(model, Path(tmp) / bundle.name, metrics, dtype=export_dtype)
        loaded, _, _ = load_qwen_list_bundle(staged, device)
        actual = predict(loaded)
        for a, b in zip(reference, actual, strict=True):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=0.0)
        staged.rename(bundle)
    return {
        **metrics, "bundle_id": bundle.name, "reload_probes": len(probes),
        "merge_max_abs_diff": max((a - b).abs().max().item() for a, b in zip(before, merged, strict=True)),
        "export_cast_max_abs_diff": max((a - b).abs().max().item() for a, b in zip(merged, reference, strict=True)),
        "reload_max_abs_diff": max((a - b).abs().max().item() for a, b in zip(reference, actual, strict=True)),
    }


def parse_args() -> argparse.Namespace:
    norm = default_train_dir() / "normalized"
    p = argparse.ArgumentParser(description="Train the single-pass Qwen3 picker with LoRA")
    p.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--revision")
    p.add_argument("--train-data", type=Path, default=norm / "v6a_train.jsonl")
    p.add_argument("--dev-val", "--val-data", type=Path, default=norm / "v6_dev_val.jsonl")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--bundle-dir", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", choices=("auto", "fp16", "bf16"), default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--rank", type=int, choices=(16, 32), default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup", type=float, default=0.05)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--resume", nargs="?", const="latest")
    args = p.parse_args()
    if min(args.epochs, args.log_every, args.save_every) < 1 or not 0 <= args.warmup < 1:
        p.error("Invalid schedule")
    return args


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
        apply_hip_sdpa_guard(device)
        mode = args.dtype if args.dtype != "auto" else ("fp16" if getattr(torch.version, "hip", None) or not torch.cuda.is_bf16_supported() else "bf16")
        if mode == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 training requires BF16 support")
        dtype = torch.float16 if mode == "fp16" else torch.bfloat16
    else:
        dtype = torch.float32
    scaler = torch.amp.GradScaler("cuda", init_scale=512.0) if dtype == torch.float16 and device.type == "cuda" else None
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = read_rows(args.train_data)
    raw_dev = read_rows(args.dev_val)
    dev_rows = [r for r in raw_dev if not is_imdb(r)]
    if {r["bench"] for r in dev_rows} != set(DEV_BUCKETS):
        raise ValueError(f"Expected five dev buckets: {DEV_BUCKETS}")
    out = args.out_dir
    bundle = args.bundle_dir or out / "qwen3-1.7b-qw-v1"
    if bundle.exists() or ((out / "latest_checkpoint.txt").exists() and not args.resume):
        raise FileExistsError("Choose a new output directory or resume the interrupted run")
    write_pid_file(out)
    tok = AutoTokenizer.from_pretrained(args.base_model, revision=args.revision)
    base, info = Qwen3Model.from_pretrained(
        args.base_model, revision=args.revision, dtype=dtype, use_safetensors=True, output_loading_info=True,
    )
    if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"Incomplete Qwen3 base checkpoint: {info}")
    model = QwenListPicker(base, tok).to(device)
    if dtype == torch.float16:
        patch_qwen3_fp16_safe(model.backbone)
    adapter = model.attach_lora(args.rank, args.alpha, args.dropout)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    signature = {
        "format": FORMAT, "base": args.base_model, "revision": getattr(base.config, "_commit_hash", None),
        "seed": args.seed, "epochs": args.epochs, "rank": args.rank, "alpha": args.alpha,
        "dropout": args.dropout, "lr": args.lr, "weight_decay": args.weight_decay, "warmup": args.warmup,
        "train_sha256": file_sha256(args.train_data), "dev_sha256": file_sha256(args.dev_val),
        "effective_batch": EFFECTIVE_BATCH, "dtype": str(dtype),
    }
    dev = [make_example(r, tok) for r in dev_rows]
    if not args.resume:
        write_run_manifest(out, signature)
    emit(out, "start", train_n=len(rows), dev_n=len(dev), dev_excluded=len(raw_dev) - len(dev),
         trainable=sum(p.numel() for p in adapter.parameters()), **signature)
    best = train(args, model, adapter, rows, dev, signature, scaler=scaler)
    result = export(model, bundle, dev_rows, dev, best)
    emit(out, "export", **result)
    write_done_marker(out, result)


if __name__ == "__main__":
    main()
