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
from typing import Any, Iterator

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candidate_norm import default_model_dir, default_train_dir
from prep_v6_data import _normalized, load_rows, row_cands, row_targets
from rocm_guard import apply_hip_sdpa_guard, patch_modernbert_fp16_safe
from set_model import (
    SetConfig,
    SetRerankerPicker,
    attach_lora,
    build_set_model,
    collate_pairs,
    format_pairs,
    merge_lora,
    save_set_bundle,
    special_tokens,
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
from v5_format import compute_auroc, parse_cand_fields

VERB_ROLES = {
    "fill": frozenset({"textbox", "searchbox", "combobox", "spinbutton"}),
    "select": frozenset({"combobox", "listbox"}),
}
OLD_HEAD = ("dense", "norm", "base_out")
EXCLUDED_DEV_ORIGINS = frozenset({"imdb"})
DEFAULT_BASE_ID = "cross-encoder/ettin-reranker-400m-v1"
MIN_KEPT_NEGS = 3


def pair_lengths(rows: list[dict[str, Any]], tok: Any, specials: tuple[str, ...], cfg: SetConfig) -> list[list[int]]:
    pairs: list[list[str]] = []
    ends = [0]
    for r in rows:
        pairs += format_pairs(r["query"], row_cands(r), specials, cfg, within=r.get("within"), verb=r.get("verb"))
        ends.append(len(pairs))
    ids = tok(pairs, padding=False, truncation=True, max_length=cfg.max_length, split_special_tokens=True)["input_ids"]
    return [sorted(len(x) for x in ids[a:b]) for a, b in zip(ends, ends[1:])]


def padded_cost(ordered: list[int], chunk: int) -> int:
    n = len(ordered)
    return sum((min(n, s + chunk) - s) * ordered[min(n, s + chunk) - 1] for s in range(0, n, chunk))


def augment(row: dict[str, Any], rng: random.Random, neg_drop: float) -> tuple[list[str], list[float], list[float] | None, str | None]:
    cands, (label, teacher) = row_cands(row), row_targets(row)
    loose = [i for i in range(len(cands)) if label[i + 1] == 0.0]
    n_drop = min(int(rng.random() * neg_drop * len(loose)), max(0, len(loose) - MIN_KEPT_NEGS))
    dropped = set(rng.sample(loose, n_drop)) if n_drop else set()
    keep = [i for i in range(len(cands)) if i not in dropped]
    rng.shuffle(keep)
    verb = row.get("verb")
    if verb and rng.random() < float(row.get("verb_drop") or 0.0):
        verb = None
    if teacher is not None:
        teacher = [teacher[0], *(teacher[i + 1] for i in keep)]
        teacher = _normalized(teacher) if sum(teacher) > 1e-6 else None
    return [cands[i] for i in keep], [label[0], *(label[i + 1] for i in keep)], teacher, verb


def pack_by_tokens(idx: list[int], lens: list[list[int]], max_tokens: int, chunk: int) -> list[list[int]]:
    out: list[list[int]] = []
    held: list[int] = []
    for i in sorted(idx, key=lambda j: (lens[j][-1], len(lens[j]), j)):
        merged = sorted(held + lens[i])
        if not out or padded_cost(merged, chunk) > max_tokens:
            out.append([])
            merged = lens[i]
        out[-1].append(i)
        held = merged
    return out


def plan_epoch(lens: list[list[int]], rows_per_step: int, max_tokens: int, chunk: int, seed: int, epoch: int) -> list[list[list[int]]]:
    order = list(range(len(lens)))
    random.Random(seed + 1009 * epoch).shuffle(order)
    return [pack_by_tokens(order[s : s + rows_per_step], lens, max_tokens, chunk) for s in range(0, len(order), rows_per_step)]


def set_loss(
    logits: torch.Tensor, base: torch.Tensor, sizes: list[int], labels: list[list[float]], teachers: list[list[float] | None], weights: list[float],
    bce_weight: float, teacher_weight: float = 0.0, temp: float = 1.0,
) -> torch.Tensor:
    logits = logits.float()
    total, off = logits.new_zeros(()), 0
    for i, (g, label, teacher, w) in enumerate(zip(sizes, labels, teachers, weights)):
        row = logits[i, : g + 1]
        t = row.new_tensor(label)
        b = base[off : off + g].float()
        off += g
        is_pos = t[1:] > 0
        parts = [F.softplus(-b[is_pos]).mean()] if bool(is_pos.any()) else []
        parts += [F.softplus(b[~is_pos]).mean()] if bool((~is_pos).any()) else []
        rank = -(t * F.log_softmax(row, dim=-1)).sum()
        if teacher is not None and teacher_weight > 0.0:
            soft = row.new_tensor(teacher).clamp_min(1e-9).pow(1.0 / temp)
            distil = -((soft / soft.sum()) * F.log_softmax(row / temp, dim=-1)).sum() * temp * temp
            rank = (1.0 - teacher_weight) * rank + teacher_weight * distil
        total = total + w * (rank + bce_weight * torch.stack(parts).mean())
    return total


def forward_rows(
    model: SetRerankerPicker, items: list[tuple[str, list[str], str | None, str | None]], tok: Any, specials: tuple[str, ...], device: torch.device, pairs_per_chunk: int
) -> tuple[torch.Tensor, torch.Tensor, list[int], int]:
    pairs: list[list[str]] = []
    for query, cands, within, verb in items:
        pairs += format_pairs(query, cands, specials, model.cfg, within=within, verb=verb)
    sizes = [len(c) for _, c, _, _ in items]
    chunks, restore = collate_pairs(pairs, tok, model.cfg.max_length, pairs_per_chunk)
    moved = [(ids.to(device, non_blocking=False), mask.to(device, non_blocking=False)) for ids, mask in chunks]
    logits, _, base = model(moved, restore.to(device), sizes)
    return logits, base, sizes, sum(int(ids.numel()) for ids, _ in chunks)


def coverage_at_risk(items: list[tuple[float, bool, bool]], cap: float, min_accept: int = 50) -> float:
    n_present = sum(p for _, _, p in items)
    wrong = present = best = 0
    for k, (_, ok, is_present) in enumerate(sorted(items, key=lambda x: -x[0]), start=1):
        wrong += not ok
        present += is_present
        if k >= min_accept and wrong / k <= cap:
            best = present
    return best / max(1, n_present)


@torch.inference_mode()
def evaluate_dev(
    model: SetRerankerPicker, rows: list[dict[str, Any]], lens: list[list[int]], tok: Any, specials: tuple[str, ...], device: torch.device,
    amp: Any, max_tokens: int, pairs_per_chunk: int,
) -> dict[str, Any]:
    if any(str(r.get("origin")) in EXCLUDED_DEV_ORIGINS for r in rows):
        raise ValueError("Dev data contains an origin that must not select checkpoints")
    was_training = model.training
    model.eval()
    rel: dict[int, list[float]] = {}
    for part in pack_by_tokens(list(range(len(rows))), lens, max_tokens, pairs_per_chunk):
        items = [(rows[i]["query"], row_cands(rows[i]), rows[i].get("within"), rows[i].get("verb")) for i in part]
        with amp():
            logits, _, sizes, _ = forward_rows(model, items, tok, specials, device, pairs_per_chunk)
        out = logits.float().cpu()
        if not torch.isfinite(out).all():
            raise RuntimeError("non-finite logits during dev evaluation")
        for row_i, i in enumerate(part):
            rel[i] = (out[row_i, 1 : sizes[row_i] + 1] - out[row_i, 0]).tolist()
    model.train(was_training)
    stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"n": 0, "hit": 0, "hit_f": 0, "all_n": 0, "all_hit": 0, "pres": [], "abs": [], "risk": []})
    for i, r in enumerate(rows):
        s, d = rel[i], stats[str(r["bench"])]
        full = [0.0, *s]
        peak = max(full)
        conf = math.exp(max(s) - peak) / sum(math.exp(x - peak) for x in full)
        if r["absent"]:
            d["abs"].append(max(s))
            d["risk"].append((conf, False, False))
            continue
        hit = len(s) == 1 or s[0] > max(s[1:])
        d["all_n"] += 1
        d["all_hit"] += hit
        if r.get("label_flag"):
            continue
        allowed = VERB_ROLES.get(str(r.get("verb")))
        ok = [allowed is None or parse_cand_fields(c)[0].lower() in allowed for c in row_cands(r)]
        rivals = [x for x, o in zip(s[1:], ok[1:]) if o]
        d["n"] += 1
        d["hit"] += hit
        d["hit_f"] += ok[0] and (not rivals or s[0] > max(rivals))
        d["pres"].append(max(s))
        d["risk"].append((conf, hit, True))
    buckets = {
        b: {
            "present_n": d["n"], "top1": round(d["hit"] / max(1, d["n"]), 4), "top1_role_filtered": round(d["hit_f"] / max(1, d["n"]), 4),
            "top1_with_flagged_labels": round(d["all_hit"] / max(1, d["all_n"]), 4), "absent_n": len(d["abs"]),
            "absent_auroc": round(compute_auroc(d["pres"], d["abs"]), 4) if d["abs"] else None,
        }
        for b, d in sorted(stats.items())
    }
    mean = lambda key: round(sum(b[key] for b in buckets.values()) / max(1, len(buckets)), 4)
    atomic = stats["atomic_dev"]["risk"] if "atomic_dev" in stats else []
    return {
        "val_n": len(rows), "val_present_n": sum(b["present_n"] for b in buckets.values()), "val_macro_top1": mean("top1"),
        "val_macro_top1_role_filtered": mean("top1_role_filtered"), "atomic_coverage_at_2pct_wrong": round(coverage_at_risk(atomic, 0.02), 4), "buckets": buckets,
    }


class Ema:
    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay, self.updates = decay, 0
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        params = dict(model.named_parameters())
        torch._foreach_lerp_(list(self.shadow.values()), [params[n].detach() for n in self.shadow], 1.0 - d)

    @contextlib.contextmanager
    def swapped(self, model: torch.nn.Module) -> Iterator[None]:
        params = dict(model.named_parameters())
        backup = {n: params[n].detach().clone() for n in self.shadow}
        self.copy_to(model)
        try:
            yield
        finally:
            for n, t in backup.items():
                params[n].data.copy_(t)

    def copy_to(self, model: torch.nn.Module) -> None:
        params = dict(model.named_parameters())
        for n, t in self.shadow.items():
            params[n].data.copy_(t)

    def state(self) -> dict[str, Any]:
        return {"updates": self.updates, "shadow": {n: t.cpu() for n, t in self.shadow.items()}}

    def load(self, state: dict[str, Any]) -> None:
        if set(state["shadow"]) != set(self.shadow):
            raise ValueError("EMA checkpoint does not match the trainable parameters")
        self.updates = int(state["updates"])
        for n, t in state["shadow"].items():
            self.shadow[n].copy_(t)


def param_lr(name: str, n_layers: int, args: argparse.Namespace) -> float:
    if name.startswith("encoder.layers."):
        return args.encoder_lr * args.llrd ** (n_layers - 1 - int(name.split(".")[2]))
    if name.startswith("encoder.embeddings."):
        return args.encoder_lr * args.llrd**n_layers
    if name.startswith("encoder."):
        return args.encoder_lr
    return args.old_head_lr if name.split(".")[0] in OLD_HEAD else args.new_head_lr


def build_optimizer(model: SetRerankerPicker, args: argparse.Namespace, total_steps: int) -> tuple[torch.optim.Optimizer, Any, list[torch.nn.Parameter]]:
    n_layers = len(model.encoder.layers)
    groups: dict[tuple[float, float], list[torch.nn.Parameter]] = defaultdict(list)
    for name, p in model.named_parameters():
        if p.requires_grad:
            decay = 0.0 if p.ndim <= 1 or "norm" in name.lower() else args.weight_decay
            groups[(param_lr(name, n_layers, args), decay)].append(p)
    opt = torch.optim.AdamW([{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()], eps=1e-6, fused=next(model.parameters()).is_cuda and not getattr(torch.version, "hip", None))
    warmup = max(1, round(total_steps * args.warmup_ratio))

    def scale(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, scale), [p for ps in groups.values() for p in ps]


@torch.no_grad()
def init_none_logit(model: SetRerankerPicker, rows: list[dict[str, Any]], run: Any, seed: int, sample: int) -> float:
    pick = random.Random(seed).sample(range(len(rows)), min(sample, len(rows)))
    pick += [i for i in random.Random(seed + 1).sample(range(len(rows)), len(rows)) if rows[i]["absent"]][: sample // 4]
    model.eval()
    seen: list[tuple[torch.Tensor, torch.Tensor]] = []
    for i in range(0, len(pick), 8):
        part = [rows[j] for j in pick[i : i + 8]]
        _, base, sizes, _ = run([(r["query"], row_cands(r), r.get("within"), r.get("verb")) for r in part])
        seen += [(b.float().cpu(), torch.tensor(row_targets(r)[0])) for b, r in zip(base.split(sizes), part)]
    grid = [x * 0.25 for x in range(-48, 57)]
    nll = lambda z: sum(float(-(t * F.log_softmax(torch.cat([torch.tensor([z]), b]), dim=0)).sum()) for b, t in seen)
    best = min(grid, key=nll)
    model.none_logit.fill_(best)
    return best


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    norm = default_train_dir() / "normalized"
    p = argparse.ArgumentParser(description="BF16 trainer for the v6 order-free set reranker.")
    p.add_argument("--base-model", type=Path, default=None, help="Local base directory. Default: the model directory entry with the name of --base-model-id.")
    p.add_argument("--base-model-id", type=str, default=None, help="Hugging Face id. Used when no local directory exists and for missing head files.")
    p.add_argument("--head-dir", type=Path, default=None, help="Directory with the pretrained reranker head modules when --base-model lacks them.")
    p.add_argument("--train-data", type=Path, default=norm / "v6a_train.jsonl")
    p.add_argument("--val-data", type=Path, default=norm / "v6_dev_val.jsonl")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--bundle-dir", type=Path, default=None)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--full-ft", action="store_true")
    mode.add_argument("--lora-r", type=int, default=0)
    p.add_argument("--lora-alpha", type=float, default=0.0)
    for flag, value in (
        ("encoder-lr", 1e-5), ("old-head-lr", 2e-5), ("new-head-lr", 1e-4), ("llrd", 0.95), ("weight-decay", 0.01), ("warmup-ratio", 0.06),
        ("min-lr-ratio", 0.10), ("bce-weight", 0.15), ("teacher-weight", 0.7), ("teacher-temp", 1.0), ("neg-drop", 0.20), ("set-dropout", 0.10), ("ema", 0.999), ("eval-frac", 0.25),
    ):
        p.add_argument(f"--{flag}", type=float, default=value)
    for flag, value in (
        ("epochs", 2), ("max-steps", 0), ("rows-per-step", 32), ("max-batch-tokens", 12000), ("pairs-per-chunk", 64), ("max-length", 256),
        ("patience", 3), ("checkpoint-every", 0), ("logging-steps", 25), ("none-init-rows", 192), ("seed", 42),
    ):
        p.add_argument(f"--{flag}", type=int, default=value)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--amp", choices=("auto", "fp16", "bf16", "fp32"), default="auto")
    p.add_argument("--resume-from", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    if not args.full_ft and args.lora_r <= 0:
        p.error("--lora-r must be positive")
    if not 0.0 <= args.teacher_weight <= 1.0 or args.teacher_temp <= 0.0:
        p.error("--teacher-weight must be in [0, 1] and --teacher-temp must be positive")
    return args


def resolve_base(base_model: Path | None, base_id: str | None) -> tuple[str, str, str | None]:
    if base_model is not None:
        if not base_model.is_dir():
            raise FileNotFoundError(f"--base-model is not a directory: {base_model.name}")
        if base_id and base_id.rstrip("/").split("/")[-1] != base_model.name:
            raise ValueError("--base-model and --base-model-id name different models")
        return str(base_model), base_model.name, base_id
    repo = (base_id or DEFAULT_BASE_ID).rstrip("/")
    name = repo.split("/")[-1]
    local = default_model_dir() / name
    return (str(local) if local.is_dir() else repo), name, repo


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    apply_hip_sdpa_guard(device)
    amp_mode = "fp32" if device.type != "cuda" else (args.amp if args.amp != "auto" else ("fp16" if getattr(torch.version, "hip", None) or not torch.cuda.is_bf16_supported() else "bf16"))
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}[amp_mode]
    amp = (lambda: torch.amp.autocast("cuda", dtype=amp_dtype)) if amp_dtype is not None else contextlib.nullcontext
    scaler = torch.amp.GradScaler("cuda", init_scale=512.0) if amp_dtype == torch.float16 else None
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    src, base_name, head_repo = resolve_base(args.base_model, args.base_model_id)
    model, tok = build_set_model(src, base_name, head_dir=args.head_dir, head_repo=head_repo, max_length=args.max_length, set_dropout=args.set_dropout)
    specials = special_tokens(tok)
    if args.lora_r > 0:
        attach_lora(model, args.lora_r, args.lora_alpha or 2.0 * args.lora_r)
    if args.grad_ckpt:
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)
    if amp_dtype == torch.float16: patch_modernbert_fp16_safe(model.encoder)

    rows, val_rows = load_rows(args.train_data), load_rows(args.val_data)
    lens, val_lens = (pair_lengths(x, tok, specials, model.cfg) for x in (rows, val_rows))
    mean_w = sum(float(r["weight"]) for r in rows) / len(rows)
    distilled = sum(row_targets(r)[1] is not None for r in rows)
    steps_per_epoch = math.ceil(len(rows) / args.rows_per_step)
    total_steps = args.max_steps or steps_per_epoch * args.epochs
    eval_every = max(1, round(steps_per_epoch * args.eval_frac))
    opt, sched, trainable = build_optimizer(model, args, total_steps)

    def run(items: list[tuple[str, list[str], str | None, str | None]]) -> tuple[torch.Tensor, torch.Tensor, list[int], int]:
        with amp():
            return forward_rows(model, items, tok, specials, device, args.pairs_per_chunk)

    step, epoch, cursor, best, bad = 0, 0, 0, -1.0, 0
    best_metrics: dict[str, Any] = {}
    if args.resume_from is None:
        none_init = init_none_logit(model, rows, run, args.seed, args.none_init_rows)
        ema = Ema(model, args.ema)
    else:
        ema = Ema(model, args.ema)
        info = load_checkpoint(args.resume_from, model, opt, sched, scaler, map_location="cpu")
        extra = info["extra"]
        ema.load(extra["ema"])
        rng.setstate(extra["local_rng"])
        step, epoch, cursor, best = int(info["step"]), int(info["epoch"]), int(extra["cursor"]), float(info["best_metric"])
        bad, best_metrics, none_init = int(extra["bad"]), dict(extra["best_metrics"]), float(extra["none_init"])
        print(f"[resume] step={step} epoch={epoch} cursor={cursor} best={best:.4f}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_pid_file(args.out_dir)
    hyper = {k: v for k, v in vars(args).items() if not isinstance(v, Path) and k != "base_model_id"}
    write_run_manifest(args.out_dir, {
        "model": model.cfg.base_model, "mode": "set_full" if args.full_ft else f"set_lora_r{args.lora_r}", "dtype": amp_mode,
        "pooling": model.cfg.pooling, "trainable_params": sum(p.numel() for p in trainable), "train_n": len(rows), "teacher_rows": distilled, "val_n": len(val_rows),
        "steps_per_epoch": steps_per_epoch, "total_steps": total_steps, "eval_every_steps": eval_every, "none_logit_init": none_init, **hyper,
    })

    def snapshot(ep: int, cur: int) -> dict[str, Any]:
        return {"cursor": cur, "local_rng": rng.getstate(), "ema": ema.state(), "bad": bad, "best_metrics": best_metrics, "none_init": none_init}

    def validate(ep: int, cur: int) -> bool:
        nonlocal best, bad, best_metrics
        with ema.swapped(model):
            vm = evaluate_dev(model, val_rows, val_lens, tok, specials, device, amp, 4 * args.max_batch_tokens, args.pairs_per_chunk)
            vm.update({"kind": "val", "step": step, "epoch": round(step / steps_per_epoch, 3)})
            append_metric(args.out_dir, vm)
            print(f"[val] {json.dumps(vm)}", flush=True)
            if vm["val_macro_top1"] > best:
                best, bad, best_metrics = vm["val_macro_top1"], 0, vm
                save_best_checkpoint(args.out_dir, step, ep, model, opt, sched, scaler, best, extra_state={"best_metrics": vm}, extra_meta={"weights": "ema"})
            else:
                bad += 1
        save_checkpoint(args.out_dir, step, ep, model, opt, sched, scaler, best, extra_state=snapshot(ep, cur), save_last_n=2)
        return bad >= args.patience

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = last_t = time.perf_counter()
    window: list[float] = []
    tokens, last_eval, stop = 0, -1, False
    model.train()
    opt.zero_grad(set_to_none=True)
    while step < total_steps and not stop:
        plan = plan_epoch(lens, args.rows_per_step, args.max_batch_tokens, args.pairs_per_chunk, args.seed, epoch)
        for cur in range(cursor, len(plan)):
            step_loss = 0.0
            for micro in plan[cur]:
                aug = [augment(rows[i], rng, args.neg_drop) for i in micro]
                logits, base, sizes, n_tok = run([(rows[i]["query"], c, rows[i].get("within"), v) for i, (c, _, _, v) in zip(micro, aug)])
                loss = set_loss(
                    logits, base, sizes, [a[1] for a in aug], [a[2] for a in aug], [float(rows[i]["weight"]) for i in micro],
                    args.bce_weight, args.teacher_weight, args.teacher_temp,
                ) / (args.rows_per_step * mean_w)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at step {step}")
                (scaler.scale(loss) if scaler else loss).backward()
                step_loss += float(loss.detach())
                tokens += n_tok
            if scaler:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                prev_s = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                stepped = scaler.get_scale() >= prev_s
            else:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                stepped = True
            opt.zero_grad(set_to_none=True)
            if stepped:
                sched.step()
                ema.update(model)
            step += 1
            window.append(step_loss)
            if step == 1 or step % args.logging_steps == 0:
                now = time.perf_counter()
                row = {
                    "kind": "train", "step": step, "epoch": round(step / steps_per_epoch, 3), "loss": round(sum(window) / len(window), 5),
                    "lr_max": max(float(g["lr"]) for g in opt.param_groups), "step_s": round((now - last_t) / len(window), 3), "tok_s": round(tokens / max(1e-6, now - last_t), 1),
                    "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if device.type == "cuda" else 0.0,
                }
                window, tokens, last_t = [], 0, now
                append_metric(args.out_dir, row)
                print(f"[train] {json.dumps(row)}", flush=True)
            if step % eval_every == 0 or step >= total_steps:
                last_eval, stop = step, validate(epoch, cur + 1)
                last_t = time.perf_counter()
            elif args.checkpoint_every and step % args.checkpoint_every == 0:
                save_checkpoint(args.out_dir, step, epoch, model, opt, sched, scaler, best, extra_state=snapshot(epoch, cur + 1), save_last_n=2)
            if stop or step >= total_steps:
                break
        epoch, cursor = epoch + 1, 0

    load_checkpoint(args.out_dir / "checkpoint-best", model, map_location="cpu")
    del opt, sched
    model.cpu()
    if args.lora_r > 0:
        merge_lora(model)
    summary = {
        "mode": "set_full" if args.full_ft else f"set_lora_r{args.lora_r}", "base_model": model.cfg.base_model, "amp": amp_mode, "opt_steps": step, "early_stopped": bool(stop and step < total_steps),
        "last_eval_step": last_eval, "none_logit_init": none_init, "teacher_rows": distilled, "elapsed_s": round(time.perf_counter() - t0, 1), **{k: v for k, v in best_metrics.items() if k != "kind"},
    }
    bundle = save_set_bundle(args.bundle_dir or args.out_dir / "bundle", model, summary, overwrite=args.overwrite or args.bundle_dir is None)
    summary["bundle_id"] = bundle.name
    write_done_marker(args.out_dir, summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    main()
