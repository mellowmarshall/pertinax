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

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candidate_norm import default_model_dir, default_train_dir
from listwise_model import strip_specials
from pointwise_model import (
    PointwiseConfig,
    PointwiseEttinPicker,
    save_pointwise_bundle,
    score_pointwise,
)
from v5_ckpt import (
    append_metric,
    load_checkpoint,
    save_best_checkpoint,
    save_checkpoint,
    write_done_marker,
    write_pid_file,
    write_run_manifest,
)
from v5_format import compute_auroc, format_v5_row


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("query") and r.get("negs") and (r.get("pos") or r.get("absent")):
                rows.append(r)
    return rows


def _build_optimizer(
    model: PointwiseEttinPicker,
    lr: float,
    head_lr: float,
    llrd: float,
    weight_decay: float,
    warmup_ratio: float,
    total_steps: int,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR, list[torch.nn.Parameter]]:
    no_decay = ("bias", "norm", "Norm", "LayerNorm")
    n_layers = len(model.encoder.layers)
    groups: dict[tuple[float, float], list[torch.nn.Parameter]] = defaultdict(list)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay
        if not name.startswith("encoder."):
            p_lr = head_lr
        elif name.startswith("encoder.layers."):
            try:
                idx = int(name.split(".")[2])
            except (IndexError, ValueError):
                idx = 0
            p_lr = lr * (llrd ** max(0, n_layers - 1 - idx))
        elif name.startswith("encoder.embeddings."):
            p_lr = lr * (llrd ** n_layers)
        else:
            p_lr = lr
        groups[(p_lr, wd)].append(p)
    pgs = [{"params": ps, "lr": g_lr, "weight_decay": g_wd} for (g_lr, g_wd), ps in groups.items()]
    params = [p for _, ps in groups.items() for p in ps]
    opt = torch.optim.AdamW(pgs, eps=1e-6, fused=torch.cuda.is_available())
    warmup = max(1, int(round(total_steps * warmup_ratio)))

    def _lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = min(1.0, max(0.0, float(step - warmup) / float(max(1, total_steps - warmup))))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn), params


def _collate_group_batch(
    records: list[dict[str, Any]],
    tok: Any,
    specials: tuple[str, ...],
    max_length: int,
    max_negs: int,
    rng: random.Random,
    title_hoist: bool,
    verb_drop: float,
) -> tuple[dict[str, torch.Tensor], list[int], list[bool]]:
    pairs: list[list[str]] = []
    sizes: list[int] = []
    is_abs_list: list[bool] = []
    for r in records:
        is_abs = bool(r.get("absent"))
        raw_negs = list(r["negs"])
        if is_abs:
            cands = raw_negs[:max_negs] if len(raw_negs) <= max_negs else (raw_negs[:4] + rng.sample(raw_negs[4:], max_negs - 4))
        else:
            negs = raw_negs[:max_negs] if len(raw_negs) <= max_negs else (raw_negs[:6] + rng.sample(raw_negs[6:], max_negs - 6))
            cands = [str(r["pos"])] + negs
        if not cands:
            continue
        q_fmt, c_fmt, _ = format_v5_row(
            str(r["query"]), cands, within=r.get("within"), verb=r.get("verb"),
            verb_drop=verb_drop, rng=rng, hoist_title=title_hoist,
        )
        cq = strip_specials(q_fmt, specials)
        for c in c_fmt:
            pairs.append([cq, strip_specials(c, specials)])
        sizes.append(len(c_fmt))
        is_abs_list.append(is_abs)
    if not pairs:
        return {}, [], []
    enc = tok(
        pairs, padding=True, truncation=True, max_length=max_length,
        split_special_tokens=True, return_tensors="pt",
    )
    return enc, sizes, is_abs_list


def _compute_loss(
    logits: torch.Tensor,
    sizes: list[int],
    is_abs_list: list[bool],
    temperature: float,
    margin_w: float,
    margin_val: float,
    bce_w: float,
) -> torch.Tensor:
    ce_terms, mg_terms, bce_terms = [], [], []
    off = 0
    for g, is_abs in zip(sizes, is_abs_list):
        seg = logits[off : off + g]
        off += g
        if is_abs:
            bce_terms.append(
                0.5 * F.binary_cross_entropy_with_logits(seg, torch.zeros_like(seg))
                + 0.5 * F.binary_cross_entropy_with_logits(seg.max(), torch.zeros((), device=seg.device, dtype=seg.dtype))
            )
            continue
        pos_bce = F.binary_cross_entropy_with_logits(seg[0], torch.ones_like(seg[0]))
        if g > 1:
            ce_terms.append(F.cross_entropy((seg / temperature).unsqueeze(0), torch.zeros((1,), device=seg.device, dtype=torch.long)))
            mg_terms.append(F.relu(margin_val - (seg[0] - seg[1:].max())))
            neg_bce = F.binary_cross_entropy_with_logits(seg[1:], torch.zeros_like(seg[1:]))
            bce_terms.append(0.5 * (pos_bce + neg_bce))
        else:
            bce_terms.append(pos_bce)
    zero = torch.zeros((), device=logits.device)
    l_ce = torch.stack(ce_terms).mean() if ce_terms else zero
    l_mg = torch.stack(mg_terms).mean() if mg_terms else zero
    l_bce = torch.stack(bce_terms).mean() if bce_terms else zero
    return l_ce + margin_w * l_mg + bce_w * l_bce


@torch.inference_mode()
def _eval_dev_full(
    model: PointwiseEttinPicker,
    val_rows: list[dict[str, Any]],
    tok: Any,
    specials: tuple[str, ...],
    device: torch.device,
    use_bf16: bool,
) -> dict[str, Any]:
    model.eval()
    by_b: dict[str, dict[str, Any]] = defaultdict(lambda: {"hits": 0, "pres_n": 0, "abs_n": 0, "pres_c": [], "abs_c": []})
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)) if (use_bf16 and device.type == "cuda") else contextlib.nullcontext
    with amp_ctx():
        for r in val_rows:
            b = str(r.get("bench") or "default")
            is_abs = bool(r.get("absent"))
            cands = list(r["negs"]) if is_abs else ([str(r["pos"])] + list(r["negs"]))
            if not cands:
                continue
            ls = score_pointwise(model, str(r["query"]), cands, tok, specials, device, within=r.get("within"), verb=r.get("verb"))
            d = by_b[b]
            if is_abs:
                d["abs_n"] += 1
                d["abs_c"].append(max(ls))
            else:
                d["pres_n"] += 1
                d["pres_c"].append(max(ls))
                if len(ls) > 1:
                    d["hits"] += int(ls[0] > max(ls[1:]))
                else:
                    d["hits"] += int(ls[0] > 0.0)
    buckets: dict[str, dict[str, Any]] = {}
    top1s = []
    for b in sorted(by_b):
        d = by_b[b]
        t1 = d["hits"] / max(1, d["pres_n"])
        top1s.append(t1)
        buckets[b] = {
            "pres_n": d["pres_n"],
            "abs_n": d["abs_n"],
            "top1": round(t1, 4),
            "absent_auroc": round(compute_auroc(d["pres_c"], d["abs_c"]), 4),
        }
    return {
        "val_n": len(val_rows),
        "val_macro_top1": round(sum(top1s) / max(1, len(top1s)), 4),
        "buckets": buckets,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Full-parameter BF16 pointwise Ettin-400M DOM picker trainer.")
    p.add_argument("--base-model", type=Path, default=default_model_dir() / "ettin-reranker-400m-v1")
    p.add_argument("--base-model-id", type=str, default=None, help="HuggingFace ID fallback when --base-model is absent.")
    p.add_argument("--train-data", type=Path, default=default_train_dir() / "normalized" / "v5_train.jsonl")
    p.add_argument("--val-data", type=Path, default=default_train_dir() / "normalized" / "v5_dev_val.jsonl")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--bundle-dir", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--group-batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-negs", type=int, default=24)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--lr", type=float, default=2.0e-5)
    p.add_argument("--head-lr", type=float, default=1.0e-4)
    p.add_argument("--llrd", type=float, default=0.92)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--warmup-ratio", type=float, default=0.10)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--margin-weight", type=float, default=0.20)
    p.add_argument("--margin-val", type=float, default=1.5)
    p.add_argument("--bce-weight", type=float, default=0.35)
    p.add_argument("--verb-drop", type=float, default=0.30)
    p.add_argument("--title-hoist", action="store_true", default=True)
    p.add_argument("--no-title-hoist", dest="title_hoist", action="store_false")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--checkpoint-every", type=int, default=500)
    p.add_argument("--logging-steps", type=int, default=25)
    p.add_argument("--eval-every-half-epoch", action="store_true", default=True)
    p.add_argument("--resume-from", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    src = str(args.base_model) if args.base_model.is_dir() else (args.base_model_id or str(args.base_model))
    local_only = args.base_model.is_dir()
    base_name = args.base_model.name if args.base_model.is_dir() else src.split("/")[-1]
    tok = AutoTokenizer.from_pretrained(src, local_files_only=local_only)
    specials = tuple(sorted((t for t in tok.all_special_tokens if t), key=len, reverse=True))
    enc = AutoModel.from_pretrained(src, local_files_only=local_only).float()
    enc.config.attention_dropout = 0.0
    cfg = PointwiseConfig(base_model=base_name, hidden_size=int(enc.config.hidden_size), max_length=args.max_length, title_hoist=args.title_hoist)
    model = PointwiseEttinPicker(enc, cfg).float()
    if args.grad_ckpt:
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)

    train_rows = _load_jsonl(args.train_data)
    val_rows = _load_jsonl(args.val_data) if args.val_data.is_file() else []
    steps_per_ep = math.ceil(math.ceil(len(train_rows) / max(1, args.group_batch_size)) / max(1, args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else max(1, steps_per_ep * args.epochs)
    opt, sched, trainable = _build_optimizer(model, args.lr, args.head_lr, args.llrd, args.weight_decay, args.warmup_ratio, total_steps)

    start_ep, start_bi, opt_step, best_macro = 0, 0, 0, -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, Any] = {}
    if args.resume_from is not None:
        rinfo = load_checkpoint(args.resume_from, model, opt, sched, map_location="cpu")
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
        "model": base_name, "mode": "pointwise_full_bf16", "dtype": "bf16" if use_bf16 else "fp32",
        "trainable_params": sum(p.numel() for p in trainable), "train_n": len(train_rows), "val_n": len(val_rows),
        "epochs": args.epochs, "total_steps": total_steps, "lr": args.lr, "head_lr": args.head_lr, "llrd": args.llrd,
        "max_negs": args.max_negs, "max_length": args.max_length, "title_hoist": args.title_hoist,
        "verb_drop": args.verb_drop, "seed": args.seed, "resumed_from": str(args.resume_from) if args.resume_from else None,
    })

    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)) if use_bf16 else contextlib.nullcontext
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    win_t = t_start
    win_steps = 0
    loss_buf: list[float] = []
    val_hist: list[dict[str, Any]] = []
    done_early = False

    def _run_val(tag: str, ckpt_ep: int, ckpt_bi: int) -> None:
        nonlocal best_macro, best_state, best_metrics
        if not val_rows:
            return
        vm = _eval_dev_full(model, val_rows, tok, specials, device, use_bf16)
        vm.update({"kind": "val", "eval_at": tag, "step": opt_step})
        val_hist.append(vm)
        append_metric(args.out_dir, vm)
        print(f"[val] {json.dumps(vm)}", flush=True)
        if vm["val_macro_top1"] >= best_macro:
            best_macro = vm["val_macro_top1"]
            best_metrics = vm
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            extra_s = {"best_metrics": best_metrics, "batch_idx": ckpt_bi, "local_rng": rng.getstate()}
            save_best_checkpoint(args.out_dir, opt_step, ckpt_ep, model, opt, sched, None, best_macro, extra_state=extra_s, extra_meta={"tag": f"best_{tag}"})
            save_checkpoint(args.out_dir, opt_step, ckpt_ep, model, opt, sched, None, best_macro, extra_state=extra_s, extra_meta={"tag": f"best_{tag}"})
        model.train()

    for ep in range(start_ep, args.epochs):
        if done_early:
            break
        model.train()
        ep_rng = random.Random(args.seed + 1009 * ep)
        order = list(range(len(train_rows)))
        ep_rng.shuffle(order)
        batches = [order[i : i + args.group_batch_size] for i in range(0, len(order), args.group_batch_size)]
        half_bi = len(batches) // 2 if (args.eval_every_half_epoch and len(batches) >= 16) else 0
        opt.zero_grad(set_to_none=True)
        accum_cnt = 0
        for bi, idxs in enumerate(batches, start=1):
            if ep == start_ep and bi <= start_bi:
                continue
            recs = [train_rows[i] for i in idxs]
            enc_b, sizes, is_abs_l = _collate_group_batch(recs, tok, specials, args.max_length, args.max_negs, rng, args.title_hoist, args.verb_drop)
            if not sizes:
                continue
            with amp_ctx():
                logits = model(enc_b["input_ids"].to(device), enc_b["attention_mask"].to(device), use_triton=False)
                loss = _compute_loss(logits, sizes, is_abs_l, args.temperature, args.margin_weight, args.margin_val, args.bce_weight)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep} step={opt_step}")
            (loss / float(args.grad_accum)).backward()
            loss_buf.append(float(loss.item()))
            accum_cnt += 1
            if accum_cnt >= args.grad_accum or bi == len(batches):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                accum_cnt = 0
                opt_step += 1
                win_steps += 1
                if opt_step == 1 or opt_step % args.logging_steps == 0:
                    now = time.perf_counter()
                    step_s = (now - win_t) / max(1, win_steps)
                    win_t, win_steps = now, 0
                    vram_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0
                    avg_l = sum(loss_buf[-100:]) / max(1, min(100, len(loss_buf)))
                    row = {"kind": "train", "step": opt_step, "epoch": round(ep + bi / len(batches), 3), "loss": round(avg_l, 5), "lr": float(opt.param_groups[0]["lr"]), "step_s": round(step_s, 4), "peak_vram_mb": round(vram_mb, 1)}
                    append_metric(args.out_dir, row)
                    print(f"[train] {json.dumps(row)}", flush=True)
                if args.checkpoint_every > 0 and opt_step % args.checkpoint_every == 0:
                    save_checkpoint(args.out_dir, opt_step, ep, model, opt, sched, None, best_macro, extra_state={"best_metrics": best_metrics, "batch_idx": bi, "local_rng": rng.getstate()})
                if args.max_steps > 0 and opt_step >= args.max_steps:
                    done_early = True
                    break
            if half_bi and bi == half_bi and not done_early:
                _run_val(f"{ep + 0.5:.1f}", ep, bi)
        if not done_early:
            _run_val(f"{ep + 1}.0", ep + 1, 0)

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
    elif (args.out_dir / "checkpoint-best" / "state.pt").is_file():
        load_checkpoint(args.out_dir / "checkpoint-best", model, map_location="cpu", verify_sha=True)
        print("[final] restored weights from checkpoint-best", flush=True)
    save_checkpoint(args.out_dir, opt_step, args.epochs, model, opt, sched, None, best_macro, extra_state={"best_metrics": best_metrics, "batch_idx": 0, "local_rng": rng.getstate()}, extra_meta={"tag": "final"})
    bundle_target = args.bundle_dir or (args.out_dir / "bundle")
    elapsed_s = round(time.perf_counter() - t_start, 1)
    summary = {
        "mode": "pointwise_full_bf16", "base_model": base_name, "opt_steps": opt_step,
        "loss_end": round(loss_buf[-1], 5) if loss_buf else None, "elapsed_s": elapsed_s,
        "peak_vram_mb": round((torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0, 1),
        "val_history": val_hist, **best_metrics,
    }
    bdir = save_pointwise_bundle(bundle_target, model, Path(base_name), summary, overwrite=args.overwrite)
    summary["bundle_dir"] = str(bdir)
    write_done_marker(args.out_dir, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
