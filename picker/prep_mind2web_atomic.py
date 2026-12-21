from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candidate_norm import atomic_write_jsonl, clean_text, default_train_dir, load_special_tokens, select_negs
from prep_mind2web import _DomExtractor, _cand_str

_REPR_RE = re.compile(r"^\[[^\]]+\]\s*(.*?)\s*->\s*([A-Z]+)(?::\s*(.*))?$")
_WS = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[^0-9a-z]+")
_CLICKABLE = {"button", "link", "checkbox", "radio", "switch", "tab", "menuitem", "menuitemcheckbox", "menuitemradio", "option", "treeitem", "combobox", "gridcell", "cell", "row", "summary"}
_FILLABLE = {"textbox", "searchbox", "combobox", "spinbutton"}
_SELECTABLE = {"combobox", "listbox"}


def _role_allowed(verb: str, role: str) -> bool:
    r = role.lower()
    if verb == "click":
        return r in _CLICKABLE
    if verb == "fill":
        return r in _FILLABLE
    if verb == "select":
        return r in _SELECTABLE
    return True


def _norm_tok(s: str) -> str:
    return _NON_ALNUM.sub(" ", s.lower()).strip()


def _atomic_query(action_repr: str, op_raw: str, specials: tuple[str, ...]) -> tuple[str, str]:
    verb_map = {"CLICK": "click", "TYPE": "fill", "SELECT": "select"}
    verb = verb_map.get(op_raw.upper(), "click")
    m = _REPR_RE.match((action_repr or "").strip())
    if m:
        label = clean_text(m.group(1), specials)
        # Drop pure icon glyphs / trailing punctuation
        label = _WS.sub(" ", re.sub(r"[\uf000-\uf8ff]+", " ", label)).strip(" .:")
        if label and label.lower() != "null":
            return label[:90], verb
    return "", verb


def _extract_atomic_rows(
    task: dict[str, Any],
    split: str,
    specials: tuple[str, ...],
    max_negs: int,
) -> tuple[list[dict[str, Any]], int]:
    website = clean_text(task.get("website") or "unknown", specials).lower()
    domain = clean_text(task.get("domain") or "unknown", specials).lower()
    reprs = list(task.get("action_reprs") or [])
    tid = str(task.get("annotation_id") or hashlib.sha1(f"{website}:{task.get('confirmed_task','')}".encode()).hexdigest()[:16])
    rows: list[dict[str, Any]] = []
    skipped = 0
    for idx, act in enumerate(task.get("actions") or []):
        pos_cands = list(act.get("pos_candidates") or [])
        neg_cands = list(act.get("neg_candidates") or [])
        html = act.get("cleaned_html") or act.get("raw_html") or ""
        if not pos_cands or not neg_cands or not html or idx >= len(reprs):
            skipped += 1
            continue
        op_raw = str((act.get("operation") or {}).get("op") or "CLICK").upper()
        query, verb = _atomic_query(reprs[idx], op_raw, specials)
        if not query or len(query.split()) > 12:
            skipped += 1
            continue
        wanted = {str(c.get("backend_node_id") or "") for c in (pos_cands[:1] + neg_cands)}
        wanted.discard("")
        parser = _DomExtractor(wanted)
        try:
            parser.feed(html)
            parsed = parser.finalize()
        except Exception:
            parsed = {}
        pos_str, pos_role = _cand_str(pos_cands[0], parsed, specials)
        if not _role_allowed(verb, pos_role):
            skipped += 1
            continue
        pos_parts = [p.strip() for p in pos_str.split("|")]
        while len(pos_parts) < 5:
            pos_parts.append("")
        if not pos_parts[1] and not pos_parts[4]:
            skipped += 1
            continue
        raw_negs: list[str] = []
        dup_name = 0
        for nc in neg_cands:
            ns, nr = _cand_str(nc, parsed, specials)
            if not ns or ns == pos_str or not _role_allowed(verb, nr):
                continue
            raw_negs.append(ns)
            np_ = [p.strip() for p in ns.split("|")]
            if nr == pos_role and len(np_) > 1 and np_[1].lower() == pos_parts[1].lower():
                dup_name += 1
        negs = select_negs(query, pos_str, raw_negs, limit=max_negs)
        if not negs:
            skipped += 1
            continue
        within = pos_parts[2] if (dup_name > 0 and pos_parts[2]) else None
        rows.append(
            {
                "query": query,
                "verb": verb,
                "within": within,
                "pos": pos_str,
                "negs": negs,
                "origin": website,
                "domain": domain,
                "role": pos_role,
                "absent": False,
                "label_source": "mind2web_atomic_cc_by_4",
                "split": split,
                "trajectory_id": tid,
            }
        )
    return rows, skipped


def _make_absent_rows(rows: list[dict[str, Any]], frac: float, rng: random.Random) -> list[dict[str, Any]]:
    candidates = [r for r in rows if len(r["negs"]) >= 3]
    k = int(round(len(rows) * frac))
    if not candidates or k <= 0:
        return []
    sample = rng.sample(candidates, min(k, len(candidates)))
    out: list[dict[str, Any]] = []
    for r in sample:
        negs = [n for n in r["negs"] if n != r["pos"]]
        # Drop any negative matching gold name or query name so it is genuinely absent
        gold_name = _norm_tok(r["pos"].split("|")[1])
        query_name = _norm_tok(r["query"])
        clean_negs = [
            n
            for n in negs
            if _norm_tok(n.split("|")[1]) not in ({gold_name, query_name} - {""})
        ]
        if len(clean_negs) < 2:
            continue
        out.append(
            {
                "query": r["query"],
                "verb": r["verb"],
                "within": r["within"],
                "pos": "",
                "negs": clean_negs,
                "origin": r["origin"],
                "domain": r["domain"],
                "role": r["role"],
                "absent": True,
                "label_source": "mind2web_atomic_absent",
                "split": r["split"],
                "trajectory_id": r["trajectory_id"],
            }
        )
    return out


def _assert_no_special_leaks(rows: list[dict[str, Any]], specials: tuple[str, ...]) -> None:
    check = tuple(t for t in specials if len(t) >= 4 and (t.startswith("<") or t.startswith("[")))
    for r in rows[:2000]:
        for txt in (r["query"], r["pos"], *r["negs"][:3]):
            for tok in check:
                if tok in txt:
                    raise RuntimeError(f"Special token leak {tok!r} in {txt[:80]!r}")


def main() -> None:
    p = argparse.ArgumentParser(description="Build strict 4-way site-disjoint atomic Mind2Web splits.")
    p.add_argument("--raw-dir", type=Path, default=default_train_dir() / "hf-mind2web")
    p.add_argument("--out-dir", type=Path, default=default_train_dir() / "normalized")
    p.add_argument("--max-negs", type=int, default=15)
    p.add_argument("--val-frac", type=float, default=0.10)
    p.add_argument("--absent-frac", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    specials = load_special_tokens()
    rng = random.Random(args.seed)

    raw_train = [t for f in sorted(args.raw_dir.glob("train_*.json")) for t in json.loads(f.read_text(encoding="utf-8"))]
    raw_tw = [t for f in sorted((args.raw_dir / "test_unpacked" / "test_website").glob("*.json")) for t in json.loads(f.read_text(encoding="utf-8"))]
    raw_td = [t for f in sorted((args.raw_dir / "test_unpacked" / "test_domain").glob("*.json")) for t in json.loads(f.read_text(encoding="utf-8"))]

    site_of = lambda t: clean_text(t.get("website") or "", specials).lower()
    tw_sites = {site_of(t) for t in raw_tw if t.get("website")}
    td_sites = {site_of(t) for t in raw_td if t.get("website")} - tw_sites
    train_pool = [t for t in raw_train if site_of(t) not in tw_sites and site_of(t) not in td_sites]
    pool_sites = sorted({site_of(t) for t in train_pool if t.get("website")})
    rng.shuffle(pool_sites)
    n_fit_old = max(1, int(round(len(pool_sites) * args.val_frac)))
    old_fit_sites = set(pool_sites[:n_fit_old])
    train_sites = set(pool_sites[n_fit_old:])

    held_out_sites = sorted(old_fit_sites | tw_sites | td_sites)
    rng_bal = random.Random(args.seed)
    rng_bal.shuffle(held_out_sites)
    n_fit = 15 if len(held_out_sites) >= 43 else max(1, int(round(len(held_out_sites) * 0.21)))
    n_sel = 28 if len(held_out_sites) >= 43 else max(1, int(round((len(held_out_sites) - n_fit) * 0.5)))
    fit_sites = set(held_out_sites[:n_fit])
    sel_sites = set(held_out_sites[n_fit : n_fit + n_sel])
    cert_sites = set(held_out_sites[n_fit + n_sel :])

    all_tasks_held = [t for t in train_pool if site_of(t) in old_fit_sites] + raw_tw + [t for t in raw_td if site_of(t) in td_sites]
    assert not (train_sites & fit_sites)
    assert not (train_sites & sel_sites)
    assert not (train_sites & cert_sites)
    assert not (fit_sites & sel_sites)
    assert not (fit_sites & cert_sites)
    assert not (sel_sites & cert_sites)

    splits = {
        "train": [t for t in train_pool if site_of(t) in train_sites],
        "fit": [t for t in all_tasks_held if site_of(t) in fit_sites],
        "select": [t for t in all_tasks_held if site_of(t) in sel_sites],
        "certify": [t for t in all_tasks_held if site_of(t) in cert_sites],
    }
    out_rows: dict[str, list[dict[str, Any]]] = {}
    skipped: Counter[str] = Counter()
    for name, tasks in splits.items():
        rows: list[dict[str, Any]] = []
        for task in tasks:
            r, sk = _extract_atomic_rows(task, name, specials, args.max_negs)
            rows.extend(r)
            skipped[name] += sk
        if name in ("fit", "select", "certify"):
            rows.extend(_make_absent_rows(rows, args.absent_frac, rng))
        _assert_no_special_leaks(rows, specials)
        out_rows[name] = rows
        atomic_write_jsonl(args.out_dir / f"mind2web_atomic_{name}.jsonl", rows)

    summary = {
        "sites": {k: len(s) for k, s in [("train", train_sites), ("fit", fit_sites), ("select", sel_sites), ("certify", cert_sites)]},
        "rows": {k: len(v) for k, v in out_rows.items()},
        "absent_rows": {k: sum(1 for r in v if r.get("absent")) for k, v in out_rows.items()},
        "skipped": dict(skipped),
        "site_overlap": 0,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
