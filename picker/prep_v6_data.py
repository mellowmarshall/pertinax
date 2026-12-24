from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candidate_norm import atomic_write_jsonl, default_train_dir
from bundle_integrity import file_sha256
from prep_v5_mix import _audit_leakage, _build_certify_v2_clean, _clean_row, _load
from prep_weblinx import host_keys
from v5_format import compute_auroc, extract_verb_and_clean_query, is_absent_leak, parse_cand_fields

clean_atomic_split = _build_certify_v2_clean

SEALED_WEB = ("mind2web_atomic_bal_certify.jsonl", "mind2web_test_website.jsonl", "webchain_test.jsonl")
SEALED_DESKTOP = "ubuntu_atspi_test.jsonl"
CLEAN_SPLITS = {
    "mind2web_atomic_bal_fit.jsonl": "mind2web_atomic_bal_fit_v2_clean.jsonl",
    "mind2web_atomic_bal_select.jsonl": "mind2web_atomic_bal_select_v2_clean.jsonl",
}
DEV_BUCKETS = ("atomic_dev", "mind2web_val", "webchain_val", "ubuntu_val", "weblinx_val")
RIVAL_FLAG = "exact_rival_conflict"
ROW_KEYS = (
    "query", "verb", "within", "pos", "negs", "absent", "origin", "bench", "weight", "verb_drop", "teacher_probs",
    "label_flag", "role", "label_source", "split", "trajectory_id",
)
WEIGHT = {"atomic": 2.0, "m2w_goal": 1.0, "webchain": 0.8, "ubuntu": 1.5, "weblinx": 1.0, "helium": 1.5}
VERB_DROP = {"atomic": 0.1, "weblinx": 0.1}
ELEMENT_QUERY = ("atomic", "ubuntu", "helium", "atomic_dev", "ubuntu_val")
ABSENT_FRAC = {"atomic": 0.30, "ubuntu": 0.12, "helium": 0.20}
DEV_ABSENT = {"atomic_dev": 45, "ubuntu_val": 20}
NEAR_FILL = {"atomic": 1.0, "helium": 1.0, "ubuntu": 0.3, "atomic_dev": 1.0, "ubuntu_val": 0.3}
NAMELESS_FACTOR = 0.4
OTHER_ROLE_MASS = 0.4
NEAR_MISS = 0.5

_WORD = re.compile(r"\w+", re.UNICODE)
_CELL = re.compile(r"^[A-Z]{1,3}[0-9]{1,6}$")
_ADDR = re.compile(r"\b[A-Z]{1,3}[0-9]{1,6}\b")
_GRID = re.compile(r"\b(cells?|columns?|rows?|ranges?|headers?)\b", re.IGNORECASE)
_CTRL = (
    r"(?:menu items?|sub-?menu|menu|button|tab|option|check ?box|drop-?down|link|icon|command|toggle|radio button|dialog|entry|item)"
)
_NAMED = re.compile(r"[\"“]([^\"”]{1,70})[\"”]\s+(?:\w+\s+){0,1}?" + _CTRL + r"\b", re.IGNORECASE)
_PLAIN = re.compile(r"\b(OK|Ok|Cancel|Apply|Close|Yes|No|Next|Back|Finish|Reset|Insert|Export|Replace All|Find All)\s+button\b")
_TYPED = re.compile(
    r"\b(?:type|enter|input|write|fill|typing|search(?:ing)? for|set|named|name)\b[^\"“]{0,40}$", re.IGNORECASE
)
_CAMEL = re.compile(r"([a-z0-9])([A-Z])")


def words(s: str) -> list[str]:
    return _WORD.findall((s or "").replace("_", " ").lower())


def norm_name(s: str) -> str:
    return " ".join(words(s))


def similarity(query: str, name: str) -> float:
    q, n = words(query), words(name)
    if not q or not n:
        return 0.0
    qs, ns = " ".join(q), " ".join(n)
    if qs == ns:
        return 1.0
    hits = sum(t in n for t in q)
    jaccard = hits / max(1, len(q) + len(n) - hits)
    contain = 0.0
    if qs in ns or ns in qs:
        lo, hi = sorted((len(qs), len(ns)))
        contain = 0.5 + 0.4 * lo / hi
    prefix = sum(len(t) >= 3 and any(w.startswith(t) for w in n) for t in q) / len(q)
    return min(0.95, max(jaccard, contain, 0.6 * prefix))


def same_when_squashed(query: str, name: str) -> bool:
    q, n = "".join(words(query)), "".join(words(name))
    return min(len(q), len(n)) >= 4 and (q in n or n in q)


def named_target(query: str) -> str | None:
    for m in _NAMED.finditer(query):
        if not _TYPED.search(query[: m.start()]):
            return m.group(1)
    m = _PLAIN.search(query)
    return m.group(1) if m else None


def label_agrees(label: str, cand: str) -> bool:
    fields = parse_cand_fields(cand)
    split = lambda s: words(_CAMEL.sub(r"\1 \2", s))
    want, have, name = split(label), split(" ".join(fields[1:])), split(fields[1])
    if not want or not have:
        return False
    if sum(t in have for t in want) / len(want) >= 0.5:
        return True
    return 0 < len(name) <= 4 and all(t in want for t in name)


def desktop_label_flag(row: dict[str, Any]) -> str | None:
    query, gold = str(row["query"]), parse_cand_fields(str(row.get("pos") or ""))
    if row.get("origin") == "libreoffice_calc" and gold[0].lower() == "table-cell" and _CELL.match(gold[1]):
        addr = _ADDR.findall(query)
        if addr and gold[1] not in addr:
            return "grid_cell_address_conflict"
        if not addr and not _GRID.search(query):
            return "grid_cell_for_other_target"
    target = named_target(query)
    if target and words(target) and not label_agrees(target, str(row["pos"])):
        if gold[1] and not any(ch.isalpha() for ch in gold[1]):
            return None
        return "named_control_not_in_gold"
    return None


def rival_label_flag(row: dict[str, Any]) -> str | None:
    query, name = norm_name(str(row["query"])), lambda cand: norm_name(parse_cand_fields(str(cand))[1])
    if row["absent"] or not query or name(row["pos"]) == query:
        return None
    return RIVAL_FLAG if any(name(n) == query for n in row["negs"]) else None


def _fields(cand: str) -> tuple[str, str, str]:
    f = parse_cand_fields(cand)
    return f[0].lower(), f[1], norm_name(f[1])


def web_host_unknown(row: dict[str, Any]) -> bool:
    origin = str(row.get("origin") or "")
    return not row["bench"].startswith("ubuntu") and (origin.startswith("weblinx:") or not host_keys(origin))


def _present_key(row: dict[str, Any]) -> str:
    return json.dumps(
        [row["bench"], row["query"], row.get("verb"), row.get("within"), row["pos"], row["negs"], row.get("trajectory_id")],
        ensure_ascii=False,
    )


def to_schema(row: dict[str, Any], weight: float = 1.0, verb_drop: float = 0.0) -> dict[str, Any]:
    out = {k: row.get(k) for k in ROW_KEYS}
    out["absent"] = bool(row.get("absent"))
    out["pos"] = "" if out["absent"] else str(row["pos"])
    out["negs"] = [str(n) for n in row["negs"]]
    out["weight"] = round(float(row.get("weight", weight)), 4)
    out["verb_drop"] = float(row.get("verb_drop", verb_drop))
    return out


def soften_row(row: dict[str, Any], stats: Counter) -> dict[str, Any] | None:
    query, _ = extract_verb_and_clean_query(str(row["query"]), row.get("verb"))
    g_role, g_name, g_norm = _fields(row["pos"])
    negs = [_fields(n) for n in row["negs"]]
    element = row["bench"] in ELEMENT_QUERY
    exact = [i for i, n in enumerate(negs) if n[1] and similarity(query, n[1]) >= 0.999] if element else []
    mass = [0.0] * len(negs)
    if not g_name and exact:
        stats["dropped_nameless_gold_with_exact_negative"] += 1
        return None
    if exact and similarity(query, g_name) < 0.999:
        nested = [i for i in exact if negs[i][2] and negs[i][2] in g_norm]
        if not nested:
            stats["dropped_exact_negative_conflict"] += 1
            return None
        for i in nested:
            mass[i] = 1.0
        stats["soft_nested_equivalent"] += 1
    for i, (role, _, name) in enumerate(negs):
        if not g_norm or name != g_norm or row.get("within"):
            continue
        if role == g_role:
            mass[i] = 1.0
            stats["soft_same_role_name"] += 1
        elif element:
            mass[i] = max(mass[i], OTHER_ROLE_MASS)
            stats["soft_same_name_other_role"] += 1
    out = dict(row)
    total = 1.0 + sum(mass)
    out["teacher_probs"] = [round(x / total, 6) for x in (1.0, *mass)] if any(mass) else None
    out["weight"] = WEIGHT[row["bench"]] * (1.0 if g_name else NAMELESS_FACTOR)
    out["verb_drop"] = VERB_DROP.get(row["bench"], 0.0)
    stats["nameless_gold_low_weight"] += not g_name
    return out


def mask_sibling_golds(rows: list[dict[str, Any]], stats: Counter) -> None:
    def key(r: dict[str, Any]) -> tuple[Any, ...]:
        return r["bench"], r.get("origin"), r["query"], r.get("within"), r.get("verb")

    golds: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    for r in rows:
        golds[key(r)].add(r["pos"])
    for r in rows:
        other = golds[key(r)] - {r["pos"]}
        if not other or r.get("teacher_probs"):
            continue
        kept = [n for n in r["negs"] if n not in other]
        if 3 <= len(kept) < len(r["negs"]):
            r["negs"] = kept
            stats["masked_sibling_gold_rows"] += 1


def make_swap_absent(rows: list[dict[str, Any]], count: int, rng: random.Random, stats: Counter) -> list[dict[str, Any]]:
    pools: dict[tuple[Any, Any], set[str]] = defaultdict(set)
    for r in rows:
        pools[(r.get("origin"), r.get("verb"))].update((r["pos"], *r["negs"]))
    fixed = {k: sorted(v) for k, v in pools.items()}
    order = list(range(len(rows)))
    rng.shuffle(order)
    out: list[dict[str, Any]] = []
    for idx in order:
        if len(out) >= count:
            break
        r = rows[idx]
        query, _ = extract_verb_and_clean_query(str(r["query"]), r.get("verb"))
        _, g_name, g_norm = _fields(r["pos"])
        target = named_target(query) if r["bench"].startswith("ubuntu") else None
        if not g_norm or r["bench"].startswith("ubuntu") and not (target and label_agrees(target, r["pos"])):
            continue

        def alive(cand: str) -> bool:
            _, name, norm = _fields(cand)
            if not norm or norm == g_norm or (len(norm) >= 3 and (norm in g_norm or g_norm in norm)):
                return False
            if is_absent_leak(query, cand, g_name) or target and label_agrees(target, cand):
                return False
            if not target and same_when_squashed(query, name):
                return False
            return similarity(query, name) < 0.75

        keep = [n for n in r["negs"] if alive(n)]
        want = 1 + len(r["negs"])
        have = {*keep, r["pos"]}
        fill = [c for c in fixed[(r.get("origin"), r.get("verb"))] if c not in have and alive(c)]
        rng.shuffle(fill)
        if rng.random() < NEAR_FILL[r["bench"]]:
            fill.sort(key=lambda c: -min(similarity(query, _fields(c)[1]), NEAR_MISS))
        keep += fill[: max(0, want - len(keep))]
        if len(keep) < want:
            stats[f"absent_skipped_short_pool/{r['bench']}"] += 1
            continue
        rng.shuffle(keep)
        base = {k: r.get(k) for k in ("query", "verb", "within", "origin", "role", "split", "trajectory_id", "bench")}
        out.append({**base, "pos": "", "negs": keep, "absent": True, "label_source": f"absent_v6_swap_{r['bench']}", "verb_drop": r.get("verb_drop", 0.0)})
    return out


def absent_audit(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for bench in sorted({r["bench"] for r in rows if r["absent"]}):
        pres = [r for r in rows if r["bench"] == bench and not r["absent"]]
        absn = [r for r in rows if r["bench"] == bench and r["absent"]]
        near = sum(any(similarity(r["query"], _fields(n)[1]) >= NEAR_MISS for n in r["negs"]) for r in absn)
        roles = {(r.get("verb"), _fields(c)[0]) for r in pres for c in (r["pos"], *r["negs"])}
        out[bench] = {
            "present": len(pres),
            "absent": len(absn),
            "near_miss_pct": round(100.0 * near / max(1, len(absn)), 1),
            "length_auroc": round(compute_auroc([1.0 + len(r["negs"]) for r in pres], [float(len(r["negs"])) for r in absn]), 4),
            "absent_rows_with_role_unseen_for_verb": sum(any((r.get("verb"), _fields(c)[0]) not in roles for c in r["negs"]) for r in absn),
        }
    return out


def build_train(norm: Path, rng: random.Random, stats: Counter) -> list[dict[str, Any]]:
    seen: set[str] = set()
    present: list[dict[str, Any]] = []
    for r in _load(norm / "v5_train.jsonl"):
        if r.get("absent"):
            stats["v5_absent_rows_dropped"] += 1
            continue
        k = _present_key(r)
        if k in seen:
            stats["duplicate_rows_dropped"] += 1
            continue
        seen.add(k)
        if web_host_unknown(r):
            stats[f"unknown_host_rows_dropped/{r['bench']}"] += 1
            continue
        if r["bench"] == "ubuntu":
            flag = desktop_label_flag(r)
            if flag:
                stats[f"ubuntu_label_dropped/{flag}/{r['origin']}"] += 1
                continue
        soft = soften_row(r, stats)
        if soft is not None:
            present.append(soft)
    mask_sibling_golds(present, stats)
    rows = list(present)
    for bench, frac in ABSENT_FRAC.items():
        pool = [r for r in present if r["bench"] == bench]
        made = make_swap_absent(pool, int(round(frac * len(pool))), rng, stats)
        rows += [{**r, "weight": WEIGHT[bench]} for r in made]
    rng.shuffle(rows)
    return [to_schema(r) for r in rows]


def build_dev(norm: Path, sealed: set[str], rng: random.Random, stats: Counter) -> list[dict[str, Any]]:
    rows = [r for r in _load(norm / "v5_dev_val.jsonl") if not r.get("absent")]
    for r in _load(norm / "mind2web_val.jsonl"):
        c = _clean_row(r, "mind2web_val")
        if c is not None:
            rows.append(c)
    kept: list[dict[str, Any]] = []
    for r in rows:
        if web_host_unknown(r):
            stats[f"unknown_host_rows_dropped/{r['bench']}"] += 1
            continue
        if r["bench"] != "ubuntu_val" and host_keys(str(r.get("origin") or "")) & sealed:
            stats[f"dev_sealed_host_rows_dropped/{r['bench']}"] += 1
            continue
        flag = desktop_label_flag(r) if r["bench"] == "ubuntu_val" else None
        if flag:
            stats[f"dev_label_flagged/{flag}"] += 1
        kept.append({**r, "label_flag": flag})
    out = list(kept)
    for bench, count in DEV_ABSENT.items():
        out += make_swap_absent([r for r in kept if r["bench"] == bench and not r["label_flag"]], count, rng, stats)
    order = {b: i for i, b in enumerate(DEV_BUCKETS)}
    out.sort(key=lambda r: (order[r["bench"]], bool(r.get("absent"))))
    return [to_schema(r) for r in out]


def _read_field(path: Path, field: str) -> set[str]:
    vals: set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                vals.add(str(json.loads(line).get(field) or ""))
    return vals - {""}


def sealed_web_hosts(norm: Path) -> set[str]:
    return {h for name in SEALED_WEB for origin in _read_field(norm / name, "origin") for h in host_keys(origin)}


def zero_leak_audit(train: list[dict[str, Any]], dev: list[dict[str, Any]], norm: Path, sealed: set[str]) -> dict[str, int]:
    try:
        counts = dict(_audit_leakage(train, dev, norm))
    except RuntimeError:
        raise RuntimeError("v6 zero-leak audit failed on train hosts, dev hosts or desktop trajectories") from None
    test_traj = _read_field(norm / SEALED_DESKTOP, "trajectory_id")
    traj = lambda rows: {str(r["trajectory_id"]) for r in rows if r.get("trajectory_id")}
    counts["dev_sealed_web_host_overlap"] = sum(
        bool(host_keys(str(r["origin"] or "")) & sealed) for r in dev if r["bench"] != "ubuntu_val"
    )
    counts["dev_sealed_desktop_trajectory_overlap"] = len(traj(dev) & test_traj)
    counts["train_dev_trajectory_overlap"] = len(traj(train) & traj(dev))
    counts["unknown_web_host_rows"] = sum(web_host_unknown(r) for r in (*train, *dev))
    if any(counts.values()):
        raise RuntimeError(f"v6 zero-leak audit failed: {counts}")
    return counts


def follows_schema(row: dict[str, Any]) -> bool:
    if row.get("absent") is None or not isinstance(row.get("negs"), list):
        return False
    return bool(row["negs"] if row["absent"] else row.get("pos"))


def load_rows(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows or not all(map(follows_schema, rows)):
        raise ValueError(f"{path.name} is empty or does not follow the v6 row schema")
    return rows


def row_cands(row: dict[str, Any]) -> list[str]:
    return list(row["negs"]) if row["absent"] else [row["pos"], *row["negs"]]


def _normalized(probs: list[Any]) -> list[float]:
    vals = [float(p) for p in probs]
    total = sum(vals)
    if not all(math.isfinite(v) and v >= 0.0 for v in vals) or total <= 0.0:
        raise ValueError("target probabilities must be finite, non-negative and not all zero")
    return [v / total for v in vals]


def row_targets(row: dict[str, Any]) -> tuple[list[float], list[float] | None]:
    absent, n = bool(row["absent"]), len(row_cands(row))
    label = [1.0, *([0.0] * n)] if absent else [0.0, 1.0, *([0.0] * (n - 1))]
    ties, teacher = row.get("label_probs"), row.get("teacher_probs")
    if teacher and len(teacher) == n and not absent and not ties:
        ties, teacher = teacher, None
    if ties:
        if absent or len(ties) != n:
            raise ValueError("label ties must cover every candidate of a present row")
        label = [0.0, *_normalized(ties)]
    if teacher and len(teacher) != n + 1:
        raise ValueError("teacher_probs must cover [NONE, *candidates] or, for label ties, the candidates of a present row")
    return label, _normalized(teacher) if teacher else None


def _by_bench(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for b in sorted({r["bench"] for r in rows}):
        rs = [r for r in rows if r["bench"] == b]
        out[b] = {"present": sum(not r["absent"] for r in rs), "absent": sum(r["absent"] for r in rs), "label_flagged": sum(bool(r["label_flag"]) for r in rs)}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Build canonical v6a train, v6 dev and clean fit/select splits with a zero-leak audit.")
    p.add_argument("--norm-dir", type=Path, default=default_train_dir() / "normalized")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    norm, out = args.norm_dir, args.out_dir or args.norm_dir
    out.mkdir(parents=True, exist_ok=True)

    v5 = json.loads((norm / "v5_manifest.json").read_text(encoding="utf-8"))
    sources = ("v5_train.jsonl", "v5_dev_val.jsonl", "mind2web_val.jsonl", *CLEAN_SPLITS)
    source_sha = {name: file_sha256(norm / name) for name in sources}
    for name in ("v5_train.jsonl", "v5_dev_val.jsonl"):
        if source_sha[name] != v5["sha256"][name]:
            raise RuntimeError(f"{name} does not match v5_manifest.json")

    sealed = sealed_web_hosts(norm)
    tr_stats, dv_stats = Counter(), Counter()
    train = build_train(norm, random.Random(args.seed), tr_stats)
    dev = build_dev(norm, sealed, random.Random(args.seed + 1), dv_stats)
    audit = zero_leak_audit(train, dev, norm, sealed)

    atomic_write_jsonl(out / "v6a_train.jsonl", train)
    atomic_write_jsonl(out / "v6_dev_val.jsonl", dev)
    clean = {dst: clean_atomic_split(norm / src, out / dst) for src, dst in CLEAN_SPLITS.items()}
    total_w = sum(r["weight"] for r in train)
    manifest = {
        "version": "v6a",
        "seed": args.seed,
        "format": "dom_candidate_group_manifest",
        "row_keys": list(ROW_KEYS),
        "clean_split_function": f"{clean_atomic_split.__module__}.{clean_atomic_split.__name__}",
        "source_sha256": source_sha,
        "train_total": len(train),
        "train_present": sum(not r["absent"] for r in train),
        "train_absent": sum(r["absent"] for r in train),
        "train_soft_target_rows": sum(bool(r["teacher_probs"]) for r in train),
        "train_by_bench": _by_bench(train),
        "train_weight_share_pct": {b: round(100.0 * sum(r["weight"] for r in train if r["bench"] == b) / total_w, 1) for b in WEIGHT},
        "train_rules": dict(sorted(tr_stats.items())),
        "train_absent_audit": absent_audit(train),
        "dev_total": len(dev),
        "dev_by_bench": _by_bench(dev),
        "dev_rules": dict(sorted(dv_stats.items())),
        "dev_absent_audit": absent_audit(dev),
        "clean_splits": clean,
        "audit": audit,
        "sha256": {n: file_sha256(out / n) for n in ("v6a_train.jsonl", "v6_dev_val.jsonl", *CLEAN_SPLITS.values())},
    }
    (out / "v6a_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
