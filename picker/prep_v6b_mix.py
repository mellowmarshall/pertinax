from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candidate_norm import atomic_write_jsonl, default_train_dir
from bundle_integrity import file_sha256
from prep_v6_data import (
    DEV_BUCKETS, ROW_KEYS, _read_field, load_rows, norm_name, rival_label_flag, row_cands, row_targets, sealed_web_hosts, to_schema, zero_leak_audit,
)
from prep_weblinx import host_keys
from v5_format import parse_cand_fields

SOURCES = {"v6a": "v6a_train.jsonl", "tierb": "v6b_tierb_train.jsonl", "actions": "v6b_actions_train.jsonl"}
DEV_SOURCE = "v6_dev_val.jsonl"
FIT_SOURCE = "mind2web_atomic_bal_fit_v2_clean.jsonl"
FIT_BUCKET = "atomic_fit"
SELECT_SPLITS = ("mind2web_atomic_bal_select.jsonl", "mind2web_atomic_bal_select_v2_clean.jsonl")
TRAIN_OUT, DEV_OUT, MANIFEST_OUT = "v6b_train_mix.jsonl", "v6b_dev_val.jsonl", "v6b_mix_manifest.json"
MIX_KEYS = (*ROW_KEYS, "source")
VERB_KIND = {"click": "click", "fill": "fill+select", "select": "fill+select"}
WEIGHTS = {
    "v6a atomic click": 1.5, "v6a atomic fill+select": 2.0, "v6a m2w_goal": 0.7, "v6a webchain": 1.0, "v6a ubuntu": 2.0, "v6a weblinx": 1.5, "v6a helium": 2.0,
    "tierb click": 0.25, "tierb fill+select": 1.0, "actions": 0.3,
}
OTHER_ROLE_MASS = 0.25
ROLE_SHARE = {
    ("button", "tab"): 0.87, ("button", "menuitem"): 0.86, ("button", "option"): 0.73, ("button", "link"): 0.65,
    ("link", "tab"): 0.76, ("link", "option"): 0.73, ("link", "menuitem"): 0.63, ("checkbox", "gridcell"): 0.89,
}


def weight_group(source: str, row: dict[str, Any]) -> str:
    if source == "actions":
        return source
    if source == "tierb":
        return f"tierb {VERB_KIND[row['verb']]}"
    return f"v6a atomic {VERB_KIND[row['verb']]}" if row["bench"] == "atomic" else f"v6a {row['bench']}"


def role_and_name(cand: str) -> tuple[str, str]:
    fields = parse_cand_fields(cand)
    return fields[0].lower(), norm_name(fields[1])


def pair_share(first: str, second: str) -> float | None:
    if (first, second) in ROLE_SHARE:
        return ROLE_SHARE[(first, second)]
    return round(1.0 - ROLE_SHARE[(second, first)], 6) if (second, first) in ROLE_SHARE else None


def gold_mass(source: str, row: dict[str, Any], golds: dict[int, tuple[str, str]], mass: list[float]) -> dict[int, float]:
    out = {i: mass[i] for i in golds}
    if source == "v6a" and row["bench"] == "atomic":
        role, name = golds[0]
        out.update({i: OTHER_ROLE_MASS * mass[0] for i, (other, label) in golds.items() if other != role and label == name})
    elif source != "v6a" and len(golds) == 2:
        (a, (first, _)), (b, (second, _)) = golds.items()
        share = pair_share(first, second)
        if share is not None:
            out = {a: share, b: 1.0 - share}
    return out


def mix_row(source: str, row: dict[str, Any]) -> dict[str, Any] | None:
    out = {**{k: row.get(k) for k in ROW_KEYS}, "weight": WEIGHTS[weight_group(source, row)], "teacher_probs": None, "source": source}
    if row["absent"]:
        return out
    cands, mass = row_cands(row), row_targets(row)[0][1:]
    marked = {i: role_and_name(cands[i]) for i, m in enumerate(mass) if m > 0.0}
    if not marked[0][1]:
        return None
    golds = gold_mass(source, row, {i: g for i, g in marked.items() if g[1]}, mass)
    first = max(golds, key=lambda i: golds[i])
    keep = [first, *(i for i in range(len(cands)) if i != first and (i in golds or i not in marked))]
    out.update(pos=cands[first], negs=[cands[i] for i in keep[1:]], role=marked[first][0] if first else row.get("role"))
    if len(golds) > 1:
        total = sum(golds.values())
        out["teacher_probs"] = [round(golds.get(i, 0.0) / total, 6) for i in keep]
    return out


def dev_rows(norm: Path, sealed: set[str]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    old = [{**r, "label_flag": rival_label_flag(r) or r["label_flag"]} if r["bench"] == "atomic_dev" else r for r in load_rows(norm / DEV_SOURCE)]
    fit = [to_schema({**r, "bench": FIT_BUCKET, "split": "fit"}) for r in load_rows(norm / FIT_SOURCE)]
    shared = Counter(r["origin"] for r in fit if host_keys(r["origin"]) & sealed)
    return old + [{**r, "label_flag": rival_label_flag(r)} for r in fit if r["origin"] not in shared], dict(sorted(shared.items()))


def web_hosts(rows: list[dict[str, Any]]) -> set[str]:
    return {h for r in rows if not r["bench"].startswith("ubuntu") for h in host_keys(str(r["origin"] or ""))}


def audit_mix(train: list[dict[str, Any]], dev: list[dict[str, Any]], norm: Path, sealed: set[str]) -> tuple[dict[str, int], dict[str, list[str]]]:
    counts = zero_leak_audit(train, dev, norm, sealed)
    select = {h for name in SELECT_SPLITS for origin in _read_field(norm / name, "origin") for h in host_keys(origin)}
    shared = {b: sorted(web_hosts([r for r in dev if r["bench"] == b]) & select) for b in (*DEV_BUCKETS, FIT_BUCKET)}
    counts["train_select_host_overlap"] = len(web_hosts(train) & select)
    counts["atomic_fit_select_host_overlap"] = len(shared.pop(FIT_BUCKET))
    if any(counts.values()):
        raise RuntimeError(f"v6b mix zero-leak audit failed: {counts}")
    return counts, {b: hosts for b, hosts in shared.items() if hosts}


def describe_train(rows: list[dict[str, Any]]) -> dict[str, Any]:
    parts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        parts[weight_group(r["source"], r)].append(r)
    total = sum(r["weight"] for r in rows)
    ties = Counter(r["source"] for r in rows if r["teacher_probs"])
    return {
        "rows": len(rows), "present": sum(not r["absent"] for r in rows), "absent": sum(r["absent"] for r in rows), "weight_sum": round(total, 2),
        "rows_with_label_ties": dict(sorted(ties.items())),
        "groups": {
            g: {"rows": len(parts[g]), "absent": sum(r["absent"] for r in parts[g]), "weight_each": w, "weight_sum": round(w * len(parts[g]), 2), "share": round(w * len(parts[g]) / total, 4)}
            for g, w in WEIGHTS.items()
        },
    }


def describe_dev(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"rows": len(rows), "buckets": {}}
    for b in (*DEV_BUCKETS, FIT_BUCKET):
        part = [r for r in rows if r["bench"] == b]
        flags = Counter(r["label_flag"] for r in part if r["label_flag"])
        out["buckets"][b] = {"present": sum(not r["absent"] for r in part), "absent": sum(r["absent"] for r in part), "label_flags": dict(sorted(flags.items()))}
    return out


def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description="Build the weighted v6b training mix and the v6b dev file from existing v6 rows.")
    p.add_argument("--norm-dir", type=Path, default=default_train_dir() / "normalized")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    norm, out = args.norm_dir, args.out_dir or args.norm_dir
    train: list[dict[str, Any]] = []
    inputs, dropped = {}, {}
    for source, name in SOURCES.items():
        rows = load_rows(norm / name)
        mixed = [m for r in rows if (m := mix_row(source, r)) is not None]
        inputs[name], dropped[source] = len(rows), len(rows) - len(mixed)
        train += mixed
    random.Random(args.seed).shuffle(train)
    sealed = sealed_web_hosts(norm)
    dev, excluded = dev_rows(norm, sealed)
    counts, shared = audit_mix(train, dev, norm, sealed)
    atomic_write_jsonl(out / TRAIN_OUT, train)
    atomic_write_jsonl(out / DEV_OUT, dev)
    manifest = {
        "version": "v6b_mix", "seed": args.seed, "row_keys": list(MIX_KEYS),
        "recipe": {"weights": WEIGHTS, "other_role_mass_v6a_atomic": OTHER_ROLE_MASS, "role_share": {f"{a}>{b}": s for (a, b), s in ROLE_SHARE.items()}},
        "input_rows": inputs, "input_sha256": {n: file_sha256(norm / n) for n in (*SOURCES.values(), DEV_SOURCE, FIT_SOURCE)},
        "dropped_nameless_gold_rows": dropped, "train": describe_train(train), "dev": describe_dev(dev),
        "audit": counts, "fit_rows_excluded_for_sealed_hosts": excluded, "old_dev_hosts_shared_with_select": shared, "sha256": {n: file_sha256(out / n) for n in (TRAIN_OUT, DEV_OUT)},
    }
    (out / MANIFEST_OUT).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
