from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")

from candidate_norm import (
    atomic_write_jsonl,
    candidate_token_count,
    clean_text,
    default_train_dir,
    format_candidate,
    load_special_tokens,
    select_negs,
)
from prep_agentnet import prep_agentnet, run_agentnet_worker

WEBCHAIN_REPO = "cklxx/webchain-elements"


def _webchain_cand_str(c: dict[str, Any], ancestor: str, specials: tuple[str, ...]) -> tuple[str, str]:
    role = clean_text(c.get("role") or c.get("kind") or "element", specials) or "element"
    name = clean_text(c.get("label") or "", specials)
    st_bits = [f"{k}={str(c[k]).lower()}" for k in ("checked", "selected", "expanded") if c.get(k) is not None]
    val = clean_text(c.get("value") or "", specials)
    return role, format_candidate(role, name, ancestor, " ".join(st_bits), val, specials)


def _webchain_query(row: dict[str, Any], specials: tuple[str, ...]) -> str:
    goal = clean_text(row.get("goal") or "", specials)
    op = clean_text(row.get("gold_op") or "", specials).lower()
    hist = row.get("history") or []
    recent = [
        clean_text(h.get("action") or "", specials)
        for h in hist[-2:]
        if isinstance(h, dict) and h.get("action") and h.get("action") != "launchApp"
    ]
    if recent:
        return f"{goal} [prev: {' > '.join(recent)}]"
    if op == "type_text" and row.get("gold_text"):
        return f"{goal} [type: {clean_text(row.get('gold_text'), specials)}]"
    return goal


def prep_webchain(out_dir: Path, specials: tuple[str, ...]) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    buckets: dict[str, list[dict[str, Any]]] = {}
    skipped_counts: dict[str, int] = {}

    for split, remote in (("test", "data/test.jsonl"), ("train", "data/train.jsonl")):
        local = hf_hub_download(WEBCHAIN_REPO, remote, repo_type="dataset")
        recs: list[dict[str, Any]] = []
        skipped = 0
        with open(local, "r", encoding="utf-8") as fin:
            for line in fin:
                row = json.loads(line)
                gold_id = row.get("gold_id")
                cands = row.get("candidates") or []
                if not gold_id or row.get("gold_op") == "PRESS_ENTER":
                    skipped += 1
                    continue
                origin = clean_text(row.get("website") or "", specials).lower()
                title = clean_text(row.get("title") or origin, specials)
                query = _webchain_query(row, specials)
                if not query:
                    skipped += 1
                    continue
                pos_str = ""
                pos_role = ""
                raw_negs: list[str] = []
                for c in cands:
                    r_name, c_str = _webchain_cand_str(c, title, specials)
                    if c.get("id") == gold_id:
                        pos_str = c_str
                        pos_role = r_name
                    else:
                        raw_negs.append(c_str)
                negs = select_negs(query, pos_str, raw_negs) if pos_str else []
                if not pos_str or not negs:
                    skipped += 1
                    continue
                recs.append(
                    {
                        "query": query,
                        "pos": pos_str,
                        "negs": negs,
                        "origin": origin,
                        "role": pos_role,
                        "label_source": "webchain_elements_cc_by_4",
                        "split": split,
                        "trajectory_id": str(row.get("task_id") or ""),
                    }
                )
        buckets[split] = recs
        skipped_counts[split] = skipped

    test_pairs = {(r["query"], r["pos"]) for r in buckets["test"]}
    cross_dropped = 0
    filtered_train: list[dict[str, Any]] = []
    for r in buckets["train"]:
        if (r["query"], r["pos"]) in test_pairs:
            cross_dropped += 1
            continue
        filtered_train.append(r)
    buckets["train"] = filtered_train

    stats: dict[str, Any] = {"dedup_cross_split_pairs": cross_dropped, "splits": {}}
    split_sites: dict[str, set[str]] = {}
    split_trajs: dict[str, set[str]] = {}
    split_pairs: dict[str, set[tuple[str, str]]] = {}

    for split in ("train", "test"):
        recs = buckets[split]
        out_path = out_dir / f"webchain_{split}.jsonl"
        atomic_write_jsonl(out_path, recs)
        sites = {r["origin"] for r in recs}
        trajs = {r["trajectory_id"] for r in recs}
        pairs = {(r["query"], r["pos"]) for r in recs}
        neg_total = sum(len(r["negs"]) for r in recs)
        max_tok = max(
            (max(candidate_token_count(r["pos"]), *(candidate_token_count(x) for x in r["negs"])) for r in recs),
            default=0,
        )
        split_sites[split] = sites
        split_trajs[split] = trajs
        split_pairs[split] = pairs
        stats["splits"][split] = {
            "file": str(out_path),
            "records": len(recs),
            "negatives": neg_total,
            "avg_negs": round(neg_total / max(1, len(recs)), 2),
            "skipped": skipped_counts[split],
            "unique_sites": len(sites),
            "unique_trajectories": len(trajs),
            "max_cand_tokens": max_tok,
        }

    stats["site_overlap_train_test"] = len(split_sites["train"] & split_sites["test"])
    stats["traj_overlap_train_test"] = len(split_trajs["train"] & split_trajs["test"])
    stats["pair_overlap_train_test"] = len(split_pairs["train"] & split_pairs["test"])
    assert stats["site_overlap_train_test"] == 0
    assert stats["traj_overlap_train_test"] == 0
    assert stats["pair_overlap_train_test"] == 0
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and normalize HF DOM/AT-SPI datasets on CPU.")
    parser.add_argument("--out-dir", type=Path, default=default_train_dir() / "normalized")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-webchain", action="store_true")
    parser.add_argument("--skip-agentnet", action="store_true")
    parser.add_argument("--agentnet-worker", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.agentnet_worker:
        print(json.dumps(run_agentnet_worker(args.out_dir, args.workers)))
        return

    specials = load_special_tokens()
    summary: dict[str, Any] = {"out_dir": str(args.out_dir)}
    if not args.skip_webchain:
        summary["webchain"] = prep_webchain(args.out_dir, specials)
    if not args.skip_agentnet:
        summary["agentnet"] = prep_agentnet(args.out_dir, args.workers, Path(__file__).resolve())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
