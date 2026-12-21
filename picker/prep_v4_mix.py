from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candidate_norm import atomic_write_jsonl, default_train_dir
from prep_weblinx import host_keys

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^0-9a-z]+")
_STOP = frozenset({"the", "a", "an", "to", "of", "in", "on", "for", "and", "or", "with", "click", "press", "open", "go", "select", "type", "enter", "fill"})
_INTERACTIVE_ROLES = frozenset({
    "button", "link", "textbox", "searchbox", "combobox", "checkbox", "radio", "switch",
    "tab", "menuitem", "menuitemcheckbox", "menuitemradio", "option", "treeitem", "gridcell",
    "spinbutton", "listbox",
})
_JUNK_NAMES = frozenset({
    "", "div", "span", "svg", "path", "a", "img", "script div", "div div", "a a", "ul", "li",
    "button", "input button", "svg span", "div span", "p", "h1", "h2", "h3", "webtasks",
})
_BAD_ENDINGS = ("titled", "called", "named", "for", "the", "a", "to", "of", "in", "on", ":")


def _filter_weblinx(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for r in rows:
        pp = [x.strip() for x in str(r.get("pos") or "").split("|")]
        role, name = pp[0], (pp[1] if len(pp) > 1 else "")
        if role not in _INTERACTIVE_ROLES or name.lower() in _JUNK_NAMES or len(name) < 2:
            continue
        q = str(r.get("query") or "").strip()
        if len(q.split()) < 3 or q.endswith(_BAD_ENDINGS) or "\\n" in q or "\\t" in q:
            continue
        good_negs: list[str] = []
        for n in r.get("negs") or []:
            np_ = [x.strip() for x in str(n).split("|")]
            nr, nn = np_[0], (np_[1] if len(np_) > 1 else "")
            if nr in _INTERACTIVE_ROLES and nn.lower() not in _JUNK_NAMES:
                good_negs.append(str(n))
        if len(good_negs) < 3:
            continue
        out = dict(r)
        out["negs"] = good_negs
        kept.append(out)
    return kept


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


def _norm_tok(s: str) -> str:
    return _NON_ALNUM_RE.sub(" ", s.lower()).strip()


def _strip_raw_tags(s: str) -> str:
    if "<" not in s:
        return s
    return _WS_RE.sub(" ", _HTML_TAG_RE.sub(" ", s)).strip()


def _clean_atomic_row(r: dict[str, Any]) -> dict[str, Any]:
    out = dict(r)
    out["pos"] = _strip_raw_tags(str(r.get("pos") or ""))
    out["negs"] = [_strip_raw_tags(str(n)) for n in r.get("negs") or [] if _strip_raw_tags(str(n))]
    return out


def _name_of(cand: str) -> str:
    parts = cand.split("|")
    return parts[1].strip() if len(parts) > 1 else ""


def _make_absent(pool: list[dict[str, Any]], count: int, source_tag: str, rng: random.Random) -> list[dict[str, Any]]:
    elig = [r for r in pool if not r.get("absent") and r.get("pos") and len(r.get("negs") or []) >= 4]
    if not elig or count <= 0:
        return []
    sample = rng.sample(elig, min(count * 2, len(elig)))
    out: list[dict[str, Any]] = []
    for r in sample:
        if len(out) >= count:
            break
        gold_name = _norm_tok(_name_of(r["pos"]))
        q_toks = {w for w in _norm_tok(str(r["query"])).split() if len(w) >= 3 and w not in _STOP}
        keep_negs: list[str] = []
        for n in r["negs"]:
            if n == r["pos"]:
                continue
            nn = _norm_tok(_name_of(n))
            if gold_name and nn == gold_name:
                continue
            n_toks = set(nn.split())
            if q_toks and len(q_toks & n_toks) >= max(1, min(2, len(q_toks))):
                continue
            keep_negs.append(n)
        if len(keep_negs) < 3:
            continue
        out.append(
            {
                "query": r["query"],
                "verb": r.get("verb"),
                "within": r.get("within"),
                "pos": "",
                "negs": keep_negs,
                "origin": r.get("origin"),
                "role": r.get("role"),
                "absent": True,
                "label_source": f"absent_{source_tag}",
                "split": r.get("split", "train"),
                "trajectory_id": r.get("trajectory_id", ""),
                "bench": r.get("bench", source_tag),
            }
        )
    return out


def _tag(rows: list[dict[str, Any]], bench: str) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        x = dict(r)
        x["bench"] = bench
        out.append(x)
    return out


def _audit_leakage(train_rows: list[dict[str, Any]], norm: Path) -> dict[str, int]:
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
    # Exclude desktop origins which do not collide with websites
    desktop_origins = {"ubuntu", "os_atlas_linux", "chrome", "libreoffice_calc", "libreoffice_writer", "libreoffice_impress", "gimp", "vscode", "thunderbird", "vlc", "os"}
    train_web_hosts: set[str] = set()
    for r in train_rows:
        orig = str(r.get("origin") or "").lower()
        if orig in desktop_origins or orig.startswith("weblinx:"):
            continue
        if r.get("bench") in ("ubuntu", "os_atlas", "helium"):
            continue
        train_web_hosts.update(host_keys(orig))
    web_overlap = sorted(train_web_hosts & eval_hosts)

    test_trajs = {str(r.get("trajectory_id") or "") for r in _load(norm / "ubuntu_atspi_test.jsonl") if r.get("trajectory_id")}
    train_trajs = {str(r.get("trajectory_id") or "") for r in train_rows if r.get("bench") == "ubuntu" and r.get("trajectory_id")}
    traj_overlap = sorted(train_trajs & test_trajs)

    # Also check mind2web_train against bal_fit/bal_select/bal_certify/test_website directly
    if web_overlap:
        print(f"[audit] WARNING web host overlap found: {web_overlap[:20]}", file=sys.stderr)
        raise RuntimeError(f"Leakage audit failed: {len(web_overlap)} overlapping web origins: {web_overlap[:10]}")
    if traj_overlap:
        raise RuntimeError(f"Leakage audit failed: {len(traj_overlap)} overlapping ubuntu trajectories")
    return {"web_origin_overlap": len(web_overlap), "ubuntu_traj_overlap": len(traj_overlap)}


def main() -> None:
    p = argparse.ArgumentParser(description="Assemble domain-disjoint v4 listwise train and dev_val splits.")
    p.add_argument("--norm-dir", type=Path, default=default_train_dir() / "normalized")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    norm = args.norm_dir
    rng = random.Random(args.seed)

    # Drop any rows whose site overlaps sealed eval splits (strict 0-overlap across all 5 eval files)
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
        kept: list[dict[str, Any]] = []
        dropped = 0
        for r in rows:
            if host_keys(str(r.get("origin") or "")) & sealed_hosts:
                dropped += 1
                continue
            kept.append(r)
        return kept, dropped

    atomic_all_clean, dropped_atomic = _drop_sealed([_clean_atomic_row(r) for r in _load(norm / "mind2web_atomic_train.jsonl")])
    atomic_sites = sorted({str(r.get("origin") or "") for r in atomic_all_clean if r.get("origin")})
    rng.shuffle(atomic_sites)
    dev_sites = set(atomic_sites[:6])
    atomic_tr = _tag([r for r in atomic_all_clean if r.get("origin") not in dev_sites], "atomic")
    atomic_dev = _tag([r for r in atomic_all_clean if r.get("origin") in dev_sites], "atomic_dev")

    m2w_goal_clean, dropped_m2w = _drop_sealed(_tag(_load(norm / "mind2web_train.jsonl"), "m2w_goal"))
    webchain_tr_clean, dropped_wc = _drop_sealed(_tag(_load(norm / "webchain_train_split.jsonl"), "webchain"))
    weblinx_tr_clean, dropped_wl = _drop_sealed(_tag(_filter_weblinx(_load(norm / "weblinx_train.jsonl")), "weblinx"))
    ubuntu_tr = _tag(_load(norm / "ubuntu_atspi_clean_train.jsonl"), "ubuntu")
    helium_tr = _tag(_load(norm / "helium_distill_clean.jsonl"), "helium")

    absent_tr = (
        _make_absent(atomic_tr, 1000, "atomic", rng)
        + _make_absent(m2w_goal_clean, 800, "m2w_goal", rng)
        + _make_absent(webchain_tr_clean, 900, "webchain", rng)
        + _make_absent(weblinx_tr_clean, 300, "weblinx", rng)
        + _make_absent(ubuntu_tr, 400, "ubuntu", rng)
    )
    train_rows = (
        atomic_tr * 2
        + m2w_goal_clean
        + webchain_tr_clean
        + weblinx_tr_clean
        + ubuntu_tr * 3
        + helium_tr * 3
        + absent_tr
    )
    rng.shuffle(train_rows)

    audit = _audit_leakage(train_rows, norm)

    # Assemble 4-bucket dev_val (disjoint from all sealed test/select/certify splits)
    weblinx_val, _ = _drop_sealed(_tag(_filter_weblinx(_load(norm / "weblinx_val.jsonl")), "weblinx_val"))
    webchain_val, dropped_wc_val = _drop_sealed(_tag(_load(norm / "webchain_val.jsonl"), "webchain_val"))
    ubuntu_val = _tag(_load(norm / "ubuntu_atspi_clean_val.jsonl"), "ubuntu_val")
    dev_val = (
        atomic_dev
        + _make_absent(atomic_dev, 45, "atomic_dev", rng)
        + weblinx_val
        + _make_absent(weblinx_val, 20, "weblinx_val", rng)
        + webchain_val
        + _make_absent(webchain_val, 40, "webchain_val", rng)
        + ubuntu_val
        + _make_absent(ubuntu_val, 20, "ubuntu_val", rng)
    )

    atomic_write_jsonl(norm / "v4_train.jsonl", train_rows)
    atomic_write_jsonl(norm / "v4_dev_val.jsonl", dev_val)

    tr_counts = Counter(r.get("bench") for r in train_rows)
    dv_counts = Counter(r.get("bench") for r in dev_val)
    print(
        json.dumps(
            {
                "atomic_dev_sites": sorted(dev_sites),
                "dropped_sealed": {
                    "atomic": dropped_atomic,
                    "m2w_goal": dropped_m2w,
                    "webchain_train": dropped_wc,
                    "weblinx_train": dropped_wl,
                    "webchain_val": dropped_wc_val,
                },
                "train_total": len(train_rows),
                "train_absent": sum(1 for r in train_rows if r.get("absent")),
                "train_by_bench": dict(sorted(tr_counts.items())),
                "dev_val_total": len(dev_val),
                "dev_val_absent": sum(1 for r in dev_val if r.get("absent")),
                "dev_val_by_bench": dict(sorted(dv_counts.items())),
                "audit": audit,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
