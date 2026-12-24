from __future__ import annotations

import concurrent.futures
import importlib.util
import json
import os
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from candidate_norm import (
    atomic_write_jsonl,
    candidate_token_count,
    clean_text,
    format_candidate,
    load_special_tokens,
    select_negs,
)

AGENTNET_REPO = "gui-wm/agentnet-success-v1"
AGENTNET_COLS = [
    "task_id",
    "domain",
    "instruction",
    "action_nl",
    "action_target",
    "transition_role",
    "judged_outcome",
    "split",
    "split_key",
    "trajectory",
    "before_a11y_txt",
]
_POS_RE = re.compile(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")


def _parse_xy(cell: str) -> tuple[int, int] | None:
    m = _POS_RE.search(cell or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def _parse_a11y_table(table_text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not table_text:
        return rows
    for line in table_text.splitlines()[1:]:
        cols = line.split("\t")
        if len(cols) < 5:
            continue
        rows.append(
            {
                "role": cols[0].strip(),
                "name": cols[1].strip(),
                "text": cols[2].strip(),
                "cls": cols[3].strip(),
                "desc": cols[4].strip(),
                "pos": _parse_xy(cols[5]) if len(cols) > 5 else None,
                "size": _parse_xy(cols[6]) if len(cols) > 6 else None,
            }
        )
    return rows


def _a11y_row_str(item: dict[str, Any], domain: str, specials: tuple[str, ...]) -> tuple[str, str]:
    role = clean_text(item["role"] or "element", specials) or "element"
    name = clean_text(item["name"] or item["text"] or item["desc"], specials)
    ancestor = clean_text(f"{domain} {item['cls']}".strip(), specials)
    state = clean_text(item["desc"] if item["desc"] and item["desc"] != item["name"] else "", specials)
    value = clean_text(item["text"] if item["text"] and item["text"] != item["name"] else "", specials)
    return role, format_candidate(role, name, ancestor, state, value, specials)


def _match_a11y_target(rows: list[dict[str, Any]], target: dict[str, Any]) -> int | None:
    t_role = str(target.get("role") or "").strip().lower()
    t_name = str(target.get("name") or "").strip().lower()
    bounds = target.get("bounds")
    point = target.get("point")
    best_i: int | None = None
    best_score = -1
    for idx, r in enumerate(rows):
        role_match = bool(t_role and r["role"].lower() == t_role)
        r_name = (r["name"] or r["text"]).lower()
        name_match = bool(t_name and r_name == t_name)
        bounds_match = False
        point_match = False
        if bounds and len(bounds) == 4 and r["pos"] and r["size"]:
            bx, by, bw, bh = bounds
            rx, ry = r["pos"]
            rw, rh = r["size"]
            bounds_match = abs(rx - bx) <= 4 and abs(ry - by) <= 4 and abs(rw - bw) <= 4 and abs(rh - bh) <= 4
        if point and len(point) == 2 and r["pos"] and r["size"]:
            px, py = point
            rx, ry = r["pos"]
            rw, rh = r["size"]
            point_match = rx <= px <= rx + rw and ry <= py <= ry + rh
        if not role_match or not (bounds_match or point_match):
            continue
        if t_name and not (name_match or (len(t_name) >= 3 and (t_name in r_name or r_name in t_name))):
            continue
        score = (10 if bounds_match else 3) + (6 if name_match else 0) + 4
        if score > best_score:
            best_score = score
            best_i = idx
    return best_i


def normalize_agentnet_row(row: dict[str, Any], specials: tuple[str, ...]) -> tuple[dict[str, Any] | None, str]:
    if row.get("transition_role") != "main" or row.get("judged_outcome") != "success":
        return None, "filtered"
    split = str(row.get("split") or "").strip()
    if split not in ("train", "val", "test"):
        return None, "filtered"
    tgt_raw = row.get("action_target")
    if not tgt_raw:
        return None, "no_target"
    try:
        target = json.loads(tgt_raw) if isinstance(tgt_raw, str) else tgt_raw
    except Exception:
        return None, "bad_target"
    if not isinstance(target, dict):
        return None, "bad_target"
    domain = clean_text(row.get("domain") or "ubuntu", specials).lower()
    query = clean_text(row.get("action_nl") or row.get("instruction") or "", specials)
    a11y_rows = _parse_a11y_table(row.get("before_a11y_txt") or "")
    if not query or not a11y_rows:
        return None, "empty_a11y"
    match_idx = _match_a11y_target(a11y_rows, target)
    if match_idx is None:
        return None, "unmatched_target"
    pos_role, pos_str = _a11y_row_str(a11y_rows[match_idx], domain, specials)
    raw_negs = [
        _a11y_row_str(item, domain, specials)[1]
        for idx, item in enumerate(a11y_rows)
        if idx != match_idx and (item["name"] or item["text"] or item["desc"])
    ]
    negs = select_negs(query, pos_str, raw_negs)
    if not pos_str or not negs:
        return None, "no_negs"
    traj_id = str(row.get("split_key") or row.get("task_id") or row.get("trajectory") or "")
    return (
        {
            "query": query,
            "pos": pos_str,
            "negs": negs,
            "origin": domain,
            "role": pos_role,
            "label_source": "agentnet_success_v1_apache_2",
            "split": split,
            "trajectory_id": traj_id,
        },
        "ok",
    )


def _dedup_cross_split(buckets: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, list[dict[str, Any]]], int, int]:
    held_pairs: set[tuple[str, str]] = set()
    cleaned: dict[str, list[dict[str, Any]]] = {}
    cross_dropped = 0
    within_dropped = 0
    for split in ("test", "val", "train"):
        seen_local: set[tuple[str, str]] = set()
        kept: list[dict[str, Any]] = []
        for rec in buckets[split]:
            key = (rec["query"], rec["pos"])
            if key in held_pairs:
                cross_dropped += 1
                continue
            if key in seen_local:
                within_dropped += 1
                continue
            seen_local.add(key)
            kept.append(rec)
        held_pairs.update(seen_local)
        cleaned[split] = kept
    return cleaned, cross_dropped, within_dropped


def run_agentnet_worker(out_dir: Path, workers: int) -> dict[str, Any]:
    from huggingface_hub import HfApi, HfFileSystem
    import pyarrow.parquet as pq

    specials = load_special_tokens()
    shards = sorted(s.rfilename for s in HfApi().dataset_info(AGENTNET_REPO).siblings if s.rfilename.endswith(".parquet"))

    def _read_shard(rfilename: str) -> tuple[list[dict[str, Any]], Counter[str]]:
        fs = HfFileSystem()
        out: list[dict[str, Any]] = []
        reasons: Counter[str] = Counter()
        with fs.open(f"datasets/{AGENTNET_REPO}/{rfilename}", "rb") as f:
            pf = pq.ParquetFile(f)
            avail = set(pf.schema.names)
            tbl = pf.read(columns=[c for c in AGENTNET_COLS if c in avail])
            for row in tbl.to_pylist():
                rec, status = normalize_agentnet_row(row, specials)
                reasons[status] += 1
                if rec is not None:
                    out.append(rec)
        return out, reasons

    buckets: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    total_reasons: Counter[str] = Counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for shard_recs, reasons in ex.map(_read_shard, shards):
            total_reasons.update(reasons)
            for rec in shard_recs:
                buckets[rec["split"]].append(rec)

    buckets, cross_dropped, within_dropped = _dedup_cross_split(buckets)
    stats: dict[str, Any] = {
        "shards_read": len(shards),
        "dropped_unmatched_target": total_reasons["unmatched_target"],
        "dedup_cross_split_pairs": cross_dropped,
        "dedup_within_split_pairs": within_dropped,
        "splits": {},
    }
    split_trajs: dict[str, set[str]] = {}
    split_pairs: dict[str, set[tuple[str, str]]] = {}
    for split in ("train", "val", "test"):
        out_path = out_dir / f"ubuntu_atspi_{split}.jsonl"
        recs = buckets[split]
        atomic_write_jsonl(out_path, recs)
        trajs = {r["trajectory_id"] for r in recs}
        pairs = {(r["query"], r["pos"]) for r in recs}
        apps = Counter(r["origin"] for r in recs)
        neg_total = sum(len(r["negs"]) for r in recs)
        max_tok = max(
            (max(candidate_token_count(r["pos"]), *(candidate_token_count(x) for x in r["negs"])) for r in recs),
            default=0,
        )
        split_trajs[split] = trajs
        split_pairs[split] = pairs
        stats["splits"][split] = {
            "file": str(out_path),
            "records": len(recs),
            "negatives": neg_total,
            "avg_negs": round(neg_total / max(1, len(recs)), 2),
            "unique_trajectories": len(trajs),
            "apps": dict(sorted(apps.items())),
            "max_cand_tokens": max_tok,
        }
    stats["traj_overlap_train_val"] = len(split_trajs["train"] & split_trajs["val"])
    stats["traj_overlap_train_test"] = len(split_trajs["train"] & split_trajs["test"])
    stats["traj_overlap_val_test"] = len(split_trajs["val"] & split_trajs["test"])
    stats["pair_overlap_train_val"] = len(split_pairs["train"] & split_pairs["val"])
    stats["pair_overlap_train_test"] = len(split_pairs["train"] & split_pairs["test"])
    stats["pair_overlap_val_test"] = len(split_pairs["val"] & split_pairs["test"])
    assert stats["traj_overlap_train_val"] == 0
    assert stats["traj_overlap_train_test"] == 0
    assert stats["traj_overlap_val_test"] == 0
    assert stats["pair_overlap_train_val"] == 0
    assert stats["pair_overlap_train_test"] == 0
    assert stats["pair_overlap_val_test"] == 0
    return stats


def _find_parquet_python() -> str | None:
    candidates: list[str] = []
    env_py = os.getenv("PERTINAX_PARQUET_PYTHON", "").strip()
    if env_py:
        candidates.append(env_py)
    sys_py = shutil.which("python3")
    if sys_py:
        candidates.append(sys_py)
    for py in candidates:
        res = subprocess.run(
            [py, "-c", "import pyarrow.parquet, huggingface_hub"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if res.returncode == 0:
            return py
    return None


def prep_agentnet(out_dir: Path, workers: int, entry_script: Path) -> dict[str, Any]:
    if importlib.util.find_spec("pyarrow") is not None:
        return run_agentnet_worker(out_dir, workers)
    py = _find_parquet_python()
    if not py:
        raise RuntimeError(
            "pyarrow + huggingface_hub are required for agentnet-success-v1; "
            "set PERTINAX_PARQUET_PYTHON to a Python binary with pyarrow installed."
        )
    env = dict(os.environ)
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [py, str(entry_script), "--agentnet-worker", "--out-dir", str(out_dir), "--workers", str(workers)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"agentnet worker failed ({proc.returncode}): {proc.stderr.strip()}")
    return json.loads(proc.stdout.strip().splitlines()[-1])
