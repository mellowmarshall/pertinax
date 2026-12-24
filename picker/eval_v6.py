from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Iterator

from rocm_env import DEFAULT_VRAM_FRACTION, apply_rocm_gpu_safety_env, vram_fraction

apply_rocm_gpu_safety_env()

import torch

from candidate_norm import default_model_dir, default_train_dir
from gpu_backend import is_nvidia_cuda
from rocm_guard import rocm_preflight
from qwen_list_model import MAX_CANDIDATES, candidates_for, is_imdb, iter_rows, read_rows, row_query
from qwen_list_serve import Cascade, QwenListRunner, Result, teacher_probabilities
from bundle_integrity import file_sha256
from v5_ckpt import atomic_write_text
from v5_format import cand_role, compute_auroc, parse_cand_fields

DEV_FILES = {
    "dev_val": "v6_dev_val.jsonl", "fit": "mind2web_atomic_bal_fit.jsonl",
    "select": "mind2web_atomic_bal_select.jsonl", "clean_fit": "mind2web_atomic_bal_fit_v2_clean.jsonl",
    "clean_select": "mind2web_atomic_bal_select_v2_clean.jsonl",
}
SEALED_FILES = {
    "certify_v2_clean": "mind2web_atomic_bal_certify_v2_clean.jsonl",
    "certify": "mind2web_atomic_bal_certify.jsonl", "mind2web_test_website": "mind2web_test_website.jsonl",
    "webchain_test": "webchain_test.jsonl", "ubuntu_atspi_test": "ubuntu_atspi_test.jsonl",
}
ROLES = {"fill": {"textbox", "searchbox", "combobox", "spinbutton"}, "select": {"combobox", "listbox"}}
FIELDS = ("role", "name", "ancestor", "state", "value")


def serialized(candidate: dict[str, Any]) -> str:
    parts = []
    budget = 36
    reserve = 4 if (candidate.get("state") or "").strip() else 0
    for j, field in enumerate(FIELDS):
        words = (candidate.get(field) or "").replace("|", " ").split()
        take = words[:max(0, budget - (reserve if j < 3 else 0))]
        budget -= len(take)
        parts.append(" ".join(take))
    return " | ".join(parts)


@dataclass
class Case:
    item: dict[str, Any]
    query: str
    verb: str | None
    texts: list[str]

    def allowed(self) -> list[int]:
        roles = ROLES.get(self.verb)
        return [i for i, s in enumerate(self.texts) if roles is None or cand_role(s) in roles]

    def subset(self, ids: list[int]) -> Case:
        cands = [self.item["candidates"][i] for i in ids]
        return Case({**self.item, "candidates": cands}, self.query, self.verb, [self.texts[i] for i in ids])

    def target(self) -> int | None:
        gold = self.item["correct"]
        if gold is None:
            return None
        return next((i for i, c in enumerate(self.item["candidates"]) if c["id"] == gold), -1)


def as_case(row: dict[str, Any], split: str) -> Case:
    query, verb = row_query(row)
    if "candidates" in row:
        cands = row["candidates"]
        texts = [c["text"] if "text" in c else serialized(c) for c in cands]
        ids = [str(c["id"]) for c in cands]
        correct = row.get("correct")
    else:
        texts = candidates_for(row)
        ids = [f"e{i}" for i in range(len(texts))]
        correct = None if row.get("absent") else ids[0]
    if len(set(ids)) != len(ids) or (correct is not None and str(correct) not in ids):
        raise ValueError("Invalid candidate IDs or missing target in input")
    candidates = []
    for i, text in enumerate(texts):
        fields = dict(zip(FIELDS, parse_cand_fields(text), strict=False))
        if "candidates" in row:
            fields.update({k: row["candidates"][i].get(k) or "" for k in FIELDS if k in row["candidates"][i]})
        candidates.append({"id": ids[i], **fields})
    item = {
        "query": row["query"], "verb": verb or "click", "within": row.get("within"),
        "origin": row.get("origin"), "confirm": bool(row.get("confirm")),
        "correct": str(correct) if correct is not None else None, "candidates": candidates,
        "bench": row.get("bench") or split, "label_flag": row.get("label_flag"),
        "key": row.get("key"), "field_sensitive": bool(row.get("field_sensitive")),
    }
    return Case(item, query, verb, texts)


def input_splits(args: argparse.Namespace) -> Iterator[tuple[str, list[Case]]]:
    norm = args.norm_dir
    for key, default in DEV_FILES.items():
        value = getattr(args, key)
        if not value:
            continue
        path = norm / default if value == "DEFAULT" else Path(value)
        rows = read_rows(path)
        cases = [as_case(r, path.stem if key == "dev_val" else key) for r in rows if key != "dev_val" or not is_imdb(r)]
        yield key, cases
        goals = [c for c in cases if c.item["bench"] == "mind2web_val"]
        if goals:
            yield "mind2web_val_live_roles", [c.subset(c.allowed()) for c in goals]
    if not args.sealed:
        return
    confirm_path = args.confirm_src or norm.parent / "confirm_80.jsonl"
    bench_dir = args.bench_picker_dir or norm.parent
    for path in [confirm_path, bench_dir / "bench_picker.py", *(norm / name for name in SEALED_FILES.values())]:
        if not path.is_file():
            raise FileNotFoundError(path)
    (args.out_dir / "sealed.started").touch(exist_ok=False)
    confirm = [as_case(r, "confirm") for r in read_rows(confirm_path, sealed=True) if r.get("confirm")]
    if len(confirm) != 80:
        raise ValueError(f"Expected 80 Confirm rows, got {len(confirm)}")
    for key, name in SEALED_FILES.items():
        cases = [as_case(r, key) for r in read_rows(norm / name, sealed=True)]
        if key.startswith("certify"):
            cases.extend(confirm)
        yield key, cases
        if key == "mind2web_test_website":
            yield key + "_live_roles", [c.subset(c.allowed()) for c in cases]
    sys.path.insert(0, str(bench_dir))
    import bench_picker

    yield "bench_27", [as_case({"query": c.query, "candidates": c.candidates, "correct": c.target_id,
                               "bench": c.category}, "bench_27") for c in bench_picker.build_cases()]


def build_models(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    nvidia = is_nvidia_cuda(device)
    first = []
    if args.set_bundles:
        from set_model import cast_set_fp16
        from set_serve import SetRunner

        for bundle in args.set_bundles:
            triton = getattr(args, "triton", False)
            use_gpu = nvidia or triton
            runner = SetRunner(bundle, args.model_dir, str(device), use_gpu=use_gpu, tight_buckets=getattr(args, "tight_buckets", False))
            if cuda and not use_gpu:
                cast_set_fp16(runner.model)
            first.append(runner)
    if args.pw_bundle:
        from pointwise_model import cast_pointwise_fp16
        from pointwise_serve import PointwiseRunner

        runner = PointwiseRunner(args.pw_bundle, args.model_dir, str(device), use_gpu=nvidia)
        if cuda and not nvidia:
            cast_pointwise_fp16(runner.model)
        first.append(runner)
    runners = list(first)
    if args.qwen_bundle:
        qw = QwenListRunner(args.qwen_bundle, args.model_dir, str(device), use_gpu=cuda)
        runners.append(qw)
        for model in first:
            spec = {"threshold": args.early_p}
            if args.pw_router and model.bundle_mode == "pointwise":
                spec = json.loads(args.pw_router.read_text(encoding="utf-8"))
                if spec["model"] != model.bundle_id:
                    raise ValueError("Pointwise router is for a different bundle")
            runners.extend(Cascade(model, qw, mode, spec) for mode in ("k6", "m6", "full"))
    models = {runner.bundle_id: runner for runner in runners}
    if len(models) != len(runners) or any(not re.fullmatch(r"[a-zA-Z0-9_.-]{1,160}", k) for k in models):
        raise ValueError("Duplicate or invalid model ID")
    return models


def predict(model: Any, case: Case) -> tuple[Result, dict[str, Any]]:
    if not case.texts:
        return ([], [], 1.0), {"stage": "empty"}
    if isinstance(model, Cascade):
        return model.predict(case.query, case.texts, case.verb, bool(case.item["within"]), contextlib.nullcontext)
    score = model.score_windows if isinstance(model, QwenListRunner) else model.score
    return score(case.query, case.texts, case.verb, contextlib.nullcontext), {"stage": "standalone"}


def timed_score(model: Any, case: Case, device: torch.device) -> dict[str, Any]:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter_ns()
    (scores, rel, none), trace = predict(model, case)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ms = (time.perf_counter_ns() - start) / 1e6 if case.texts else None
    if len(scores) != len(rel) or len(rel) != len(case.texts) or not all(map(math.isfinite, [*scores, *rel, none])):
        raise ValueError("Malformed model response")
    trace["multiwindow"] = len(rel) > MAX_CANDIDATES and (isinstance(model, QwenListRunner) or trace["stage"] == "full")
    response = {"model": model.bundle_id, "scores": scores, "logits": rel, "abstention": none, "latency_ms": ms}
    return {**case.item, "response": response, "latency_ms": ms, "trace": trace}


def unique_hit(logits: list[float], gold: int, ids: list[int]) -> bool:
    return gold in ids and all(logits[gold] > logits[j] for j in ids if j != gold)


def summarize(rows: list[tuple[Case, dict[str, Any]]]) -> dict[str, Any]:
    times, present, absent = [], [], []
    counts = Counter()
    stages = Counter()
    for case, item in rows:
        trace = item["trace"]
        stages[trace["stage"]] += 1
        counts["multiwindow_n"] += trace["multiwindow"]
        if item["latency_ms"] is not None:
            times.append(item["latency_ms"])
        if item["confirm"]:
            counts["confirm_n"] += 1
            continue
        logits = item["response"]["logits"]
        best = max(logits, default=-1e4)
        gold = case.target()
        if gold is None:
            absent.append(best)
            continue
        ids = list(range(len(logits)))
        hit = unique_hit(logits, gold, ids)
        counts["all_hits"] += hit
        if item.get("label_flag"):
            counts["flagged_n"] += 1
            continue
        present.append(best)
        counts["hits"] += hit
        counts["replay_hits"] += bool(ids) and logits.index(best) == gold
        counts["ties"] += logits.count(best) > 1
        allowed = case.allowed()
        counts["filtered_hits"] += gold in trace.get("indices", ids) and unique_hit(logits, gold, allowed)
        counts["role_excluded_gold"] += gold not in allowed
        if trace["stage"] in ("shortlist", "full"):
            counts["routed_present"] += 1
            counts["retained"] += gold in trace.get("indices", ids)
    n, a, f = len(present), len(absent), counts["flagged_n"]
    times.sort()

    def pct(q: float) -> float | None:
        return times[math.ceil(q * len(times)) - 1] if times else None

    return {
        "n": len(rows), "present_n": n, "absent_n": a, "confirm_n": counts["confirm_n"],
        "hits": counts["hits"], "top1": counts["hits"] / n if n else None,
        "replay_hits": counts["replay_hits"], "ties": counts["ties"],
        "role_filtered_hits": counts["filtered_hits"], "top1_role_filtered": counts["filtered_hits"] / n if n else None,
        "role_excluded_gold": counts["role_excluded_gold"], "flagged_n": f, "all_hits": counts["all_hits"],
        "top1_with_flagged_labels": counts["all_hits"] / (n + f) if n + f else None,
        "absent_auroc": compute_auroc(present, absent) if n and a else None,
        "routed_present": counts["routed_present"], "retained": counts["retained"], "stages": dict(stages),
        "multiwindow_n": counts["multiwindow_n"], "timed_n": len(times),
        "p50_ms": pct(0.50), "p95_ms": pct(0.95), "max_ms": pct(1.0),
    }


def audit(model: Any, rows: list[tuple[Case, dict[str, Any]]]) -> dict[str, Any]:
    rng = random.Random(607)
    eligible = [(c, item) for c, item in rows if len(c.texts) > 1 and not c.item["confirm"]]
    sample = rng.sample(eligible, min(64, len(eligible)))
    diffs, agree, route_changes = [], 0, 0
    for j, (case, item) in enumerate(sample):
        ids = list(reversed(range(len(case.texts))))
        if j % 2:
            rng.shuffle(ids)
            if ids == list(range(len(ids))):
                ids.reverse()
        (_, perm, _), trace = predict(model, case.subset(ids))
        original = item["response"]["logits"]
        restored = [0.0] * len(ids)
        for i, logit in zip(ids, perm, strict=True):
            restored[i] = logit
        diffs.extend(abs(x - y) for x, y in zip(original, restored, strict=True))
        agree += original.index(max(original)) == restored.index(max(restored))
        route_changes += trace["stage"] != item["trace"]["stage"]
    return {"n": len(sample), "agree": agree, "top1_agreement": agree / len(sample) if sample else None,
            "mean_abs_logit_diff": sum(diffs) / len(diffs) if diffs else None,
            "max_abs_logit_diff": max(diffs, default=None), "route_changes": route_changes}


def evaluate(
    model: Any, cases: list[Case], device: torch.device, path: Path, permute: bool,
) -> dict[str, Any]:
    rows = []
    groups = defaultdict(list)
    with path.open("x", encoding="utf-8") as stream:
        os.chmod(path, 0o600)
        for i, case in enumerate(cases, 1):
            item = timed_score(model, case, device)
            stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            rows.append((case, item))
            groups[item["bench"]].append((case, item))
            if i % 250 == 0:
                print(f"{path.name} {i}/{len(cases)}", flush=True)
                stream.flush()
    stats = summarize(rows)
    stats["file"] = path.name
    stats["sha256"] = file_sha256(path)
    if len(groups) > 1 or "mind2web_val" in groups:
        stats["buckets"] = {k: summarize(group) for k, group in groups.items()}
        values = [m["top1"] for m in stats["buckets"].values() if m["top1"] is not None]
        stats["macro_top1"] = sum(values) / len(values) if values else None
    if permute:
        stats["permutation"] = audit(model, rows)
    return stats


def dump_teacher(model: QwenListRunner, path: Path, args: argparse.Namespace) -> dict[str, Any]:
    if re.search(r"(^|_)(?:fit|select|dev|val|test)(_|$)", path.stem, re.I):
        raise ValueError("Teacher export accepts training data only")
    out = args.out_dir / f"teacher_{model.bundle_id}_{path.stem}.jsonl"
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=args.out_dir) as tmp:
        stage = Path(tmp) / out.name
        result = write_labels(model, path, args, stage)
        stage.rename(out)
    return result


def write_labels(model: QwenListRunner, path: Path, args: argparse.Namespace, out: Path) -> dict[str, Any]:
    rows = iter_rows(path)
    n = 0
    start = time.perf_counter()
    with out.open("x", encoding="utf-8") as stream:
        os.chmod(out, 0o600)
        for chunk in iter(lambda: list(islice(rows, 128)), []):
            inputs = []
            for r in chunk:
                if (str(r.get("bench", "")).lower().endswith(("_dev", "_val", "_test"))
                        or (r.get("split") or "train").lower() not in {"train", "training", "tier_b"}):
                    raise ValueError("Teacher export accepts training data only")
                if r.get("teacher_probs_layout"):
                    raise ValueError("Input already contains a teacher distribution")
                query, verb = row_query(r)
                if "candidates" in r:
                    texts = [c if isinstance(c, str) else c["text"] if "text" in c else serialized(c)
                             for c in r["candidates"]]
                else:
                    texts = candidates_for(r)
                inputs.append((query, texts, verb))
            distributions = teacher_probabilities(model, inputs, args.teacher_temperature, args.teacher_batch_tokens)
            for row, probs in zip(chunk, distributions, strict=True):
                original = row.get("teacher_probs")
                ties = row.get("label_probs") or (original if original and len(original) == len(probs) - 1 else None)
                labeled = {**row, "label_probs": ties, "source_teacher_probs": original, "teacher_probs": probs,
                           "teacher_probs_layout": "none_first", "teacher_temperature": args.teacher_temperature,
                           "teacher_bundle": model.bundle_id}
                stream.write(json.dumps(labeled, ensure_ascii=False, allow_nan=False) + "\n")
                n += 1
            if n % 1024 == 0:
                print(f"{out.name} {n} rows", flush=True)
                stream.flush()
    return {"n": n, "file": out.name, "sha256": file_sha256(out), "source_sha256": file_sha256(path),
            "weights_sha256": file_sha256(args.qwen_bundle / "weights" / "model.safetensors"),
            "temperature": args.teacher_temperature, "rows_per_sec": n / (time.perf_counter() - start)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score picker bundles and cascades on matched examples", allow_abbrev=False)
    p.add_argument("--set-bundles", nargs="+", type=Path)
    p.add_argument("--pw-bundle", type=Path)
    p.add_argument("--qwen-bundle", type=Path)
    p.add_argument("--teacher-data", type=Path, nargs="+", help="Write [NONE, *candidates] labels for training JSONL")
    p.add_argument("--teacher-temperature", type=float, default=1.0)
    p.add_argument("--teacher-batch-tokens", type=int, default=8192)
    p.add_argument("--pw-router", type=Path, help="Optional frozen two-head pointwise router fitted on fit only")
    p.add_argument("--early-p", type=float, default=0.995, help="First-stage joint probability for early exit")
    p.add_argument("--model-dir", type=Path, default=default_model_dir())
    p.add_argument("--norm-dir", type=Path, default=default_train_dir() / "normalized")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--triton", action="store_true", help="Score set bundles with the FP16 Triton serving path.")
    p.add_argument("--tight-buckets", action="store_true", help="Optimize sorted pair boundaries for set bundles.")
    p.add_argument("--vram-frac", type=vram_fraction, default=DEFAULT_VRAM_FRACTION)
    p.add_argument("--tunableop-csv", type=Path, help="Validated rocBLAS replay CSV. No live tuning.")
    for key, filename in DEV_FILES.items():
        p.add_argument("--" + key.replace("_", "-"), nargs="?", const="DEFAULT", help=f"Default {filename}")
    p.add_argument("--sealed", action="store_true", help="Include the one-shot sealed evaluation")
    p.add_argument("--confirm-src", type=Path)
    p.add_argument("--bench-picker-dir", type=Path)
    args = p.parse_args()
    if not args.set_bundles and not args.pw_bundle and not args.qwen_bundle:
        p.error("Supply at least one model bundle")
    if (args.triton or args.tight_buckets) and not args.set_bundles:
        p.error("--triton and --tight-buckets require a set bundle")
    if args.triton and (torch.device(args.device).type != "cuda" or not torch.version.hip):
        p.error("--triton requires ROCm")
    if args.teacher_data and (not args.qwen_bundle or args.sealed):
        p.error("Teacher labels require --qwen-bundle in a non-sealed run")
    if not args.teacher_data and not args.sealed and not any(getattr(args, k) for k in DEV_FILES):
        p.error("Select at least one development split")
    if not args.sealed and (args.confirm_src or args.bench_picker_dir):
        p.error("Confirm and bench inputs require --sealed")
    if args.pw_router and not (args.pw_bundle and args.qwen_bundle):
        p.error("The pointwise router requires both pointwise and Qwen bundles")
    return args


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.version.hip:
        torch.cuda.set_device(device.index or 0)
    replay = rocm_preflight(device, args.vram_frac, args.tunableop_csv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / "eval_summary.json").exists() or (out / "sealed.started").exists() or any(out.glob("eval_v6_*.jsonl")):
        raise FileExistsError("Choose a fresh directory for each evaluation")
    models = build_models(args)
    summary = {
        "device": str(device), "sealed": args.sealed, "models": list(models), "splits": {},
        "triton": args.triton, "tight_buckets": args.tight_buckets, "replay_csv": Path(replay).name if replay else None,
        "routers": {k: m.spec for k, m in models.items() if isinstance(m, Cascade)}, "perm_audit": {},
    }
    if args.teacher_data:
        teacher = next(model for model in models.values() if isinstance(model, QwenListRunner))
        summary["teacher"] = [dump_teacher(teacher, path, args) for path in args.teacher_data]
        print(json.dumps(summary["teacher"], allow_nan=False), flush=True)
        atomic_write_text(out / "eval_summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for split, cases in input_splits(args):
        if not cases:
            raise ValueError(f"No rows in {split}")
        by_model = {}
        for name, model in models.items():
            path = out / f"eval_v6_{name}_{split}.jsonl"
            check_perm = summary["perm_audit"].get(name, {}).get("n", 0) < 64
            stats = evaluate(model, cases, device, path, check_perm)
            if check_perm and stats["permutation"]["n"] >= summary["perm_audit"].get(name, {}).get("n", 0):
                summary["perm_audit"][name] = {"split": split, **stats["permutation"]}
            by_model[name] = stats
            print(json.dumps({"split": split, "model": name, **stats}, allow_nan=False), flush=True)
        summary["splits"][split] = by_model
        atomic_write_text(out / "eval_summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")
    atomic_write_text(out / "DONE", file_sha256(out / "eval_summary.json") + "\n")
    if device.type == "cuda" and torch.version.hip:
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
