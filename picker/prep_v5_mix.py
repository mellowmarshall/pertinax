from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candidate_norm import atomic_write_jsonl, default_train_dir
from prep_weblinx import host_keys
from v5_format import (
    cand_name,
    cand_role,
    extract_verb_and_clean_query,
    is_absent_leak,
    strip_raw_tags,
)

_INTERACTIVE_ROLES = frozenset(
    {
        "button", "link", "textbox", "searchbox", "combobox", "checkbox", "radio", "switch",
        "tab", "menuitem", "menuitemcheckbox", "menuitemradio", "option", "treeitem", "gridcell",
        "spinbutton", "listbox", "summary", "img",
    }
)
_INPUT_ROLES = frozenset({"textbox", "searchbox", "combobox", "spinbutton"})
_ALLOWED_SHORT = frozenset({"+", "-", "x", ">", "<", "?", "»", "«"})
_JUNK_NAMES = frozenset(
    {
        "", "div", "span", "svg", "path", "a", "img", "script div", "div div", "a a", "ul", "li",
        "button", "input button", "svg span", "div span", "p", "h1", "h2", "h3", "webtasks", "script",
    }
)
_BAD_ENDINGS = ("titled", "called", "named", "for", "the", "a", "to", "of", "in", "on", ":")
_DESKTOP_ORIGINS = frozenset(
    {
        "ubuntu", "os_atlas_linux", "chrome", "libreoffice_calc", "libreoffice_writer",
        "libreoffice_impress", "gimp", "vscode", "thunderbird", "vlc", "os",
    }
)


def _web_hosts(rows: list[dict[str, Any]]) -> set[str]:
    out: set[str] = set()
    for r in rows:
        orig = str(r.get("origin") or "").lower()
        if not orig or orig in _DESKTOP_ORIGINS or orig.startswith("weblinx:") or r.get("bench") == "ubuntu":
            continue
        out.update(host_keys(orig))
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("query") and r.get("negs") and (r.get("pos") or r.get("absent")):
                rows.append(r)
    return rows


def _filter_weblinx_v5(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for r in rows:
        pos_s = strip_raw_tags(str(r.get("pos") or ""))
        role = cand_role(pos_s)
        name = cand_name(pos_s)
        nl = name.lower()
        if role not in _INTERACTIVE_ROLES or nl in _JUNK_NAMES:
            continue
        if len(name) < 2 and role not in _INPUT_ROLES and name.lower() not in _ALLOWED_SHORT:
            continue
        q_raw = str(r.get("query") or "").strip()
        if len(q_raw.split()) < 2 or q_raw.endswith(_BAD_ENDINGS) or "\\n" in q_raw or "\\t" in q_raw:
            continue
        good_negs: list[str] = []
        for n in r.get("negs") or []:
            ns = strip_raw_tags(str(n))
            nr, nn = cand_role(ns), cand_name(ns)
            if nr in _INTERACTIVE_ROLES and nn.lower() not in _JUNK_NAMES and ns != pos_s:
                good_negs.append(ns)
        if len(good_negs) < 3:
            continue
        q_clean, verb = extract_verb_and_clean_query(q_raw, r.get("verb"))
        out = dict(r)
        out["query"] = q_clean
        out["verb"] = verb
        out["pos"] = pos_s
        out["negs"] = good_negs
        kept.append(out)
    return kept


def _clean_row(r: dict[str, Any], bench: str) -> dict[str, Any] | None:
    q_clean, verb = extract_verb_and_clean_query(str(r.get("query") or ""), r.get("verb"))
    if not q_clean:
        return None
    negs = [strip_raw_tags(str(n)) for n in (r.get("negs") or [])]
    negs = [n for n in negs if n]
    if not negs:
        return None
    is_abs = bool(r.get("absent"))
    pos = "" if is_abs else strip_raw_tags(str(r.get("pos") or ""))
    if not is_abs and not pos:
        return None
    out = dict(r)
    out["query"] = q_clean
    out["verb"] = verb
    out["pos"] = pos
    out["negs"] = negs
    out["bench"] = bench
    return out


def _make_absent_v5(pool: list[dict[str, Any]], count: int, source_tag: str, rng: random.Random) -> list[dict[str, Any]]:
    elig = [r for r in pool if not r.get("absent") and r.get("pos") and len(r.get("negs") or []) >= 4]
    if not elig or count <= 0:
        return []
    sample = rng.sample(elig, min(count * 3, len(elig)))
    out: list[dict[str, Any]] = []
    for r in sample:
        if len(out) >= count:
            break
        gold_name = cand_name(str(r["pos"]))
        q_str = str(r["query"])
        keep_negs = [
            n
            for n in r["negs"]
            if n != r["pos"] and not is_absent_leak(q_str, n, gold_name)
        ]
        if len(keep_negs) < 3:
            continue
        out.append(
            {
                "query": q_str,
                "verb": r.get("verb"),
                "within": r.get("within"),
                "pos": "",
                "negs": keep_negs,
                "origin": r.get("origin"),
                "role": r.get("role"),
                "absent": True,
                "label_source": f"absent_v5_{source_tag}",
                "split": r.get("split", "train"),
                "trajectory_id": r.get("trajectory_id", ""),
                "bench": r.get("bench", source_tag),
            }
        )
    return out


def _build_certify_v2_clean(src: Path, dst: Path) -> dict[str, int]:
    rows = _load(src)
    kept: list[dict[str, Any]] = []
    dropped_absent_leak = 0
    dropped_empty_gold = 0
    absent_orig = 0
    absent_clean = 0
    for r in rows:
        if r.get("absent"):
            absent_orig += 1
            leaked = [n for n in r["negs"] if is_absent_leak(str(r["query"]), str(n))]
            if leaked:
                dropped_absent_leak += 1
                continue
            absent_clean += 1
            kept.append(r)
            continue
        if not cand_name(str(r.get("pos") or "")):
            dropped_empty_gold += 1
            continue
        kept.append(r)
    atomic_write_jsonl(dst, kept)
    return {
        "orig_total": len(rows),
        "clean_total": len(kept),
        "orig_absent": absent_orig,
        "clean_absent": absent_clean,
        "dropped_absent_leak_rows": dropped_absent_leak,
        "dropped_empty_gold_rows": dropped_empty_gold,
    }


def _audit_leakage(train_rows: list[dict[str, Any]], dev_rows: list[dict[str, Any]], norm: Path) -> dict[str, int]:
    eval_hosts: set[str] = set()
    for name in (
        "mind2web_atomic_bal_fit.jsonl",
        "mind2web_atomic_bal_select.jsonl",
        "mind2web_atomic_bal_certify.jsonl",
        "mind2web_test_website.jsonl",
        "webchain_test.jsonl",
    ):
        for r in _load(norm / name):
            eval_hosts.update(host_keys(str(r.get("origin") or "")))
    train_web_hosts = _web_hosts(train_rows)
    dev_web_hosts = _web_hosts(dev_rows)
    web_overlap = sorted(train_web_hosts & eval_hosts)
    dev_overlap = sorted(train_web_hosts & dev_web_hosts)
    test_trajs = {str(r.get("trajectory_id") or "") for r in _load(norm / "ubuntu_atspi_test.jsonl") if r.get("trajectory_id")}
    train_trajs = {str(r.get("trajectory_id") or "") for r in train_rows if r.get("bench") == "ubuntu" and r.get("trajectory_id")}
    traj_overlap = sorted(train_trajs & test_trajs)
    if web_overlap:
        raise RuntimeError(f"Leakage audit failed: {len(web_overlap)} web overlaps: {web_overlap[:10]}")
    if dev_overlap:
        raise RuntimeError(f"Dev leakage audit failed: {len(dev_overlap)} dev overlaps: {dev_overlap[:10]}")
    if traj_overlap:
        raise RuntimeError(f"Leakage audit failed: {len(traj_overlap)} ubuntu trajectory overlaps")
    return {
        "web_origin_overlap": len(web_overlap),
        "dev_val_web_overlap": len(dev_overlap),
        "ubuntu_traj_overlap": len(traj_overlap),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build leak-free v5 DOM picker dataset mix + manifest + clean certify slice.")
    p.add_argument("--norm-dir", type=Path, default=default_train_dir() / "normalized")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    norm = args.norm_dir
    rng = random.Random(args.seed)

    sealed_hosts: set[str] = set()
    for name in (
        "mind2web_atomic_bal_fit.jsonl",
        "mind2web_atomic_bal_select.jsonl",
        "mind2web_atomic_bal_certify.jsonl",
        "mind2web_test_website.jsonl",
        "webchain_test.jsonl",
    ):
        for r in _load(norm / name):
            sealed_hosts.update(host_keys(str(r.get("origin") or "")))

    def _drop_sealed(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        kept, dropped = [], 0
        for r in rows:
            if host_keys(str(r.get("origin") or "")) & sealed_hosts:
                dropped += 1
                continue
            kept.append(r)
        return kept, dropped

    def _clean_list(rows: list[dict[str, Any]], bench: str) -> list[dict[str, Any]]:
        out = []
        for r in rows:
            c = _clean_row(r, bench)
            if c is not None:
                out.append(c)
        return out

    atomic_all, drop_at = _drop_sealed(_clean_list(_load(norm / "mind2web_atomic_train.jsonl"), "atomic"))
    atomic_sites = sorted({str(r.get("origin") or "") for r in atomic_all if r.get("origin")})
    rng.shuffle(atomic_sites)
    dev_sites = set(atomic_sites[:6])
    atomic_dev = [{**r, "bench": "atomic_dev"} for r in atomic_all if r.get("origin") in dev_sites]

    wl_val, _ = _drop_sealed(_clean_list(_filter_weblinx_v5(_load(norm / "weblinx_val.jsonl")), "weblinx_val"))
    wc_val, drop_wc_val = _drop_sealed(_clean_list(_load(norm / "webchain_val.jsonl"), "webchain_val"))
    ub_val = _clean_list(_load(norm / "ubuntu_atspi_clean_val.jsonl"), "ubuntu_val")
    dev_hosts = _web_hosts(atomic_dev) | _web_hosts(wc_val) | _web_hosts(wl_val)

    def _drop_hosts(rows: list[dict[str, Any]], blocked: set[str]) -> tuple[list[dict[str, Any]], int]:
        kept, dropped = [], 0
        for r in rows:
            if host_keys(str(r.get("origin") or "")) & blocked:
                dropped += 1
                continue
            kept.append(r)
        return kept, dropped

    atomic_tr, drop_at_dev = _drop_hosts([r for r in atomic_all if r.get("origin") not in dev_sites], dev_hosts)
    m2w_goal_s, drop_m2w = _drop_sealed(_clean_list(_load(norm / "mind2web_train.jsonl"), "m2w_goal"))
    m2w_goal_tr, drop_m2w_dev = _drop_hosts(m2w_goal_s, dev_hosts)
    wc_s, drop_wc = _drop_sealed(_clean_list(_load(norm / "webchain_train_split.jsonl"), "webchain"))
    wc_tr, drop_wc_dev = _drop_hosts(wc_s, dev_hosts)
    wl_s, drop_wl = _drop_sealed(_clean_list(_filter_weblinx_v5(_load(norm / "weblinx_train.jsonl")), "weblinx"))
    wl_tr, drop_wl_dev = _drop_hosts(wl_s, dev_hosts)
    ub_tr = _clean_list(_load(norm / "ubuntu_atspi_clean_train.jsonl"), "ubuntu")
    he_s, drop_he = _drop_sealed(_clean_list(_load(norm / "helium_distill_clean.jsonl"), "helium"))
    he_tr, drop_he_dev = _drop_hosts(he_s, dev_hosts)

    absent_tr = (
        _make_absent_v5(atomic_tr, 1000, "atomic", rng)
        + _make_absent_v5(m2w_goal_tr, 900, "m2w_goal", rng)
        + _make_absent_v5(wc_tr, 1000, "webchain", rng)
        + _make_absent_v5(wl_tr, 450, "weblinx", rng)
        + _make_absent_v5(ub_tr, 450, "ubuntu", rng)
    )
    train_rows = (
        atomic_tr * 2
        + m2w_goal_tr
        + wc_tr
        + wl_tr
        + ub_tr * 3
        + he_tr * 3
        + absent_tr
    )
    rng.shuffle(train_rows)

    dev_val = (
        atomic_dev
        + _make_absent_v5(atomic_dev, 45, "atomic_dev", rng)
        + wl_val
        + _make_absent_v5(wl_val, 25, "weblinx_val", rng)
        + wc_val
        + _make_absent_v5(wc_val, 40, "webchain_val", rng)
        + ub_val
        + _make_absent_v5(ub_val, 20, "ubuntu_val", rng)
    )
    audit = _audit_leakage(train_rows, dev_val, norm)

    tr_path = norm / "v5_train.jsonl"
    dv_path = norm / "v5_dev_val.jsonl"
    cert_clean_path = norm / "mind2web_atomic_bal_certify_v2_clean.jsonl"
    atomic_write_jsonl(tr_path, train_rows)
    atomic_write_jsonl(dv_path, dev_val)
    cert_stats = _build_certify_v2_clean(norm / "mind2web_atomic_bal_certify.jsonl", cert_clean_path)

    tr_verb = sum(1 for r in train_rows if r.get("verb"))
    manifest = {
        "version": "v5",
        "seed": args.seed,
        "format": "dom_candidate_group_manifest",
        "atomic_dev_sites": sorted(dev_sites),
        "dropped_sealed": {
            "atomic": drop_at,
            "m2w_goal": drop_m2w,
            "webchain_train": drop_wc,
            "weblinx_train": drop_wl,
            "helium_train": drop_he,
            "webchain_val": drop_wc_val,
        },
        "dropped_dev_overlap": {
            "atomic": drop_at_dev,
            "m2w_goal": drop_m2w_dev,
            "webchain_train": drop_wc_dev,
            "weblinx_train": drop_wl_dev,
            "helium_train": drop_he_dev,
        },
        "train_total": len(train_rows),
        "train_absent": sum(1 for r in train_rows if r.get("absent")),
        "train_with_verb": tr_verb,
        "train_verb_pct": round(100.0 * tr_verb / max(1, len(train_rows)), 2),
        "train_by_bench": dict(sorted(Counter(r.get("bench") for r in train_rows).items())),
        "dev_val_total": len(dev_val),
        "dev_val_absent": sum(1 for r in dev_val if r.get("absent")),
        "dev_val_by_bench": dict(sorted(Counter(r.get("bench") for r in dev_val).items())),
        "audit": audit,
        "certify_v2_clean": cert_stats,
        "sha256": {
            tr_path.name: _sha256_file(tr_path),
            dv_path.name: _sha256_file(dv_path),
            cert_clean_path.name: _sha256_file(cert_clean_path),
        },
    }
    man_path = norm / "v5_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
