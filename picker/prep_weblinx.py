from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candidate_norm import (
    atomic_write_jsonl,
    clean_text,
    default_train_dir,
    format_candidate,
    load_special_tokens,
)

csv.field_size_limit(1 << 24)

_BASE_URL = "https://huggingface.co/datasets/McGill-NLP/WebLINX-full/resolve/main"
_ATTR_RE = re.compile(r"([a-zA-Z_:][a-zA-Z0-9_.:-]*)\s*=\s*'([^']*)'")
_URL_LOAD_RE = re.compile(r'load\s*\(\s*url\s*=\s*"([^"]+)"')
_ACT_RE = re.compile(r"^\s*([a-z_]+)\s*\(")
_SAY_INST_RE = re.compile(r'say\s*\(\s*speaker="instructor"\s*,\s*utterance="((?:[^"\\]|\\.)*)"')
_VERB_MAP = {
    "click": "click",
    "textinput": "fill",
    "change": "select",
    "submit": "click",
}
_TWO_PART_TLDS = frozenset({"co.uk", "org.uk", "ac.uk", "co.jp", "com.au", "com.br", "co.in", "gov.uk"})
_GENERIC_TLDS = frozenset(
    {"com", "org", "net", "edu", "gov", "co", "io", "ai", "me", "uk", "de", "fr", "jp", "cn", "my", "sg", "au", "ca", "in", "br", "ru"}
)
_LANDMARK_TAGS = frozenset({"form", "dialog", "nav", "header", "footer", "main", "aside", "table", "tr", "ul", "ol"})
_WS_RE = re.compile(r"\s+")


def host_keys(raw: str) -> set[str]:
    s = (raw or "").strip().lower()
    if not s:
        return set()
    if "://" in s:
        s = urlparse(s).hostname or ""
    else:
        s = s.split("/", 1)[0].split(":", 1)[0]
    s = s.strip(".")
    if s.startswith("www."):
        s = s[4:]
    if not s or s in ("unknown", "localhost"):
        return set()
    keys = {s}
    parts = s.split(".")
    if len(parts) >= 2:
        tail2 = ".".join(parts[-2:])
        if tail2 in _TWO_PART_TLDS and len(parts) >= 3:
            keys.add(parts[-3])
            keys.add(".".join(parts[-3:]))
        elif len(parts) >= 3 and parts[-2] in _GENERIC_TLDS:
            keys.add(parts[-3])
            keys.add(".".join(parts[-3:]))
        else:
            keys.add(parts[-2])
            keys.add(tail2)
    else:
        keys.add(parts[0])
    return {k for k in keys if len(k) >= 2 and k not in _GENERIC_TLDS}


def build_eval_denylist(norm_dir: Path) -> set[str]:
    deny: set[str] = set()
    files = (
        "mind2web_atomic_bal_fit.jsonl",
        "mind2web_atomic_bal_select.jsonl",
        "mind2web_atomic_bal_certify.jsonl",
        "mind2web_test_website.jsonl",
        "webchain_test.jsonl",
    )
    for name in files:
        p = norm_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing eval split for denylist: {p}")
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                origin = str(rec.get("origin") or "")
                deny.update(host_keys(origin))
    return deny


def load_chat_meta(csv_path: Path) -> tuple[dict[tuple[str, int], str], dict[str, set[str]]]:
    verbs: dict[tuple[str, int], str] = {}
    demo_hosts: dict[str, set[str]] = {}
    with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            demo = (row.get("demo") or "").strip()
            try:
                turn = int(row.get("turn") or -1)
            except ValueError:
                continue
            action = (row.get("action") or "").strip()
            m = _ACT_RE.match(action)
            if m and m.group(1) in _VERB_MAP:
                verbs[(demo, turn)] = _VERB_MAP[m.group(1)]
            hist = row.get("action_history") or ""
            for u in _URL_LOAD_RE.findall(hist):
                demo_hosts.setdefault(demo, set()).update(host_keys(u))
    return verbs, demo_hosts


def _parse_attrs(attr_str: str) -> dict[str, str]:
    return {k.lower(): v for k, v in _ATTR_RE.findall(attr_str or "")}


def _role_for(tag: str, attrs: dict[str, str]) -> str:
    explicit = attrs.get("role", "").strip().lower()
    if explicit:
        return explicit
    t = tag.lower()
    if t == "a":
        return "link"
    if t == "button":
        return "button"
    if t == "select":
        return "combobox"
    if t == "textarea":
        return "textbox"
    if t == "option":
        return "option"
    if t == "li":
        return "listitem"
    if t == "input":
        it = attrs.get("type", "text").strip().lower()
        if it in ("button", "submit", "reset", "image"):
            return "button"
        if it == "search":
            return "searchbox"
        if it in ("checkbox", "radio"):
            return it
        return "textbox"
    return t or "generic"


def _ancestor_from_xpath(xpath: str, attrs: dict[str, str]) -> str:
    segs = [re.sub(r"\[\d+\]", "", p).lower() for p in (xpath or "").split("/") if p]
    marks = [s for s in segs[:-1] if s in _LANDMARK_TAGS]
    if marks:
        return marks[-1]
    name_hint = attrs.get("name", "").strip()
    if name_hint and len(name_hint) <= 24:
        return ""
    return ""


def _state_from_attrs(attrs: dict[str, str]) -> str:
    parts: list[str] = []
    if attrs.get("aria-disabled") == "true" or "disabled" in attrs:
        parts.append("disabled")
    if attrs.get("aria-expanded") in ("true", "false"):
        parts.append(f"expanded={attrs['aria-expanded']}")
    if attrs.get("aria-selected") in ("true", "false"):
        parts.append(f"selected={attrs['aria-selected']}")
    if attrs.get("aria-checked") == "true":
        parts.append("checked")
    return " ".join(parts)


def format_elem(elem: dict[str, Any], specials: tuple[str, ...]) -> tuple[str, str]:
    tag = str(elem.get("tag") or "generic").lower()
    attrs = _parse_attrs(str(elem.get("attributes") or ""))
    role = _role_for(tag, attrs)
    inner = clean_text(elem.get("text") or "", specials)
    attr_name = clean_text(
        " ".join(
            x
            for x in (
                attrs.get("aria-label", ""),
                attrs.get("placeholder", ""),
                attrs.get("title", ""),
                attrs.get("alt", ""),
            )
            if x
        ),
        specials,
    )
    if inner and attr_name and attr_name.lower() not in inner.lower():
        name = _WS_RE.sub(" ", f"{inner} {attr_name}").strip()[:96]
    else:
        name = (inner or attr_name or str(elem.get("children") or "")[:40])[:96]
    value = clean_text(attrs.get("value", ""), specials)[:48]
    if not name and value and role in ("button", "link", "option"):
        name = value
    ancestor = clean_text(_ancestor_from_xpath(str(elem.get("xpath") or ""), attrs), specials)
    state = clean_text(_state_from_attrs(attrs), specials)
    return format_candidate(role, name, ancestor, state, value, specials), role


def build_query(raw_query: str, specials: tuple[str, ...]) -> tuple[str, list[str]]:
    hosts: list[str] = []
    for u in _URL_LOAD_RE.findall(raw_query or ""):
        hosts.extend(sorted(host_keys(u)))
    utts = [clean_text(u.replace('\\"', '"'), specials) for u in _SAY_INST_RE.findall(raw_query or "")]
    utts = [u for u in utts if u and u.lower() not in ("hi", "hello", "hey", "ok", "yes", "thanks", "thank you")]
    if not utts:
        return "", hosts
    latest = utts[-1]
    if len(utts) >= 2 and len(latest.split()) <= 5:
        q = f"{utts[-2]} {latest}"
    else:
        q = latest
    q = clean_text(q, specials)[:220]
    return q, hosts


def finalize_turn(
    rows: list[dict[str, Any]],
    verbs: dict[tuple[str, int], str],
    demo_hosts: dict[str, set[str]],
    denylist: set[str],
    specials: tuple[str, ...],
    max_negs: int,
    split: str,
) -> tuple[dict[str, Any] | None, str]:
    if not rows:
        return None, "empty"
    demo = str(rows[0].get("demo_name") or "")
    turn = int(rows[0].get("turn_index") or -1)
    verb = verbs.get((demo, turn))
    if not verb:
        return None, "no_verb"
    q_str, q_hosts = build_query(str(rows[0].get("query") or ""), specials)
    hosts = set(demo_hosts.get(demo, ())) | set(q_hosts)
    if hosts & denylist:
        return None, "denylist"
    if not q_str:
        return None, "no_query"
    pos_rows = [r for r in rows if int(r.get("label") or 0) == 1]
    if len(pos_rows) != 1:
        return None, "bad_pos"
    pos_str, pos_role = format_elem(pos_rows[0].get("elem_dict") or {}, specials)
    if not pos_str or pos_str.replace("|", "").strip() == pos_role:
        return None, "empty_pos"
    neg_rows = sorted(
        (r for r in rows if int(r.get("label") or 0) == 0),
        key=lambda r: (int(r.get("rank") or 9999), -float(r.get("score") or 0.0)),
    )
    seen = {pos_str}
    negs: list[str] = []
    for nr in neg_rows:
        ns, _ = format_elem(nr.get("elem_dict") or {}, specials)
        if not ns or ns in seen:
            continue
        seen.add(ns)
        negs.append(ns)
        if len(negs) >= max_negs:
            break
    if len(negs) < 3:
        return None, "few_negs"
    origin = sorted(hosts, key=len, reverse=True)[0] if hosts else f"weblinx:{demo}"
    return (
        {
            "query": q_str,
            "verb": verb,
            "within": None,
            "pos": pos_str,
            "negs": negs,
            "origin": origin,
            "role": pos_role,
            "absent": False,
            "label_source": "weblinx_full",
            "split": split,
            "trajectory_id": demo,
        },
        "ok",
    )


def stream_split(
    split_name: str,
    url: str,
    csv_path: Path,
    denylist: set[str],
    specials: tuple[str, ...],
    max_turns: int,
    max_per_demo: int,
    max_negs: int,
    out_path: Path,
) -> dict[str, Any]:
    verbs, demo_hosts = load_chat_meta(csv_path)
    blocked_demos = {d for d, hs in demo_hosts.items() if hs & denylist}
    req = urllib.request.Request(url, headers={"User-Agent": "pertinax-prep/1"})
    kept: list[dict[str, Any]] = []
    demo_counts: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    cur_key: tuple[str, int] | None = None
    cur_rows: list[dict[str, Any]] = []

    def _flush() -> None:
        if not cur_rows or cur_key is None:
            return
        d = cur_key[0]
        if d in blocked_demos or demo_counts[d] >= max_per_demo:
            reasons["demo_capped_or_blocked"] += 1
            return
        rec, st = finalize_turn(cur_rows, verbs, demo_hosts, denylist, specials, max_negs, split_name)
        reasons[st] += 1
        if rec is not None:
            kept.append(rec)
            demo_counts[d] += 1

    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                reasons["bad_json"] += 1
                continue
            key = (str(obj.get("demo_name") or ""), int(obj.get("turn_index") or -1))
            if cur_key is None:
                cur_key = key
            elif key != cur_key:
                _flush()
                cur_rows = []
                cur_key = key
                if len(kept) >= max_turns:
                    break
            cur_rows.append(obj)
    if len(kept) < max_turns:
        _flush()
    random.Random(42).shuffle(kept)
    overlap = sum(1 for r in kept if host_keys(r["origin"]) & denylist)
    if overlap:
        raise RuntimeError(f"Eval domain leakage in {split_name}: {overlap}")
    atomic_write_jsonl(out_path, kept)
    return {
        "split": split_name,
        "rows": len(kept),
        "unique_demos": len(demo_counts),
        "unique_origins": len({r["origin"] for r in kept}),
        "blocked_demos": len(blocked_demos),
        "eval_domain_overlap": overlap,
        "reasons": dict(reasons),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Stream and normalize domain-disjoint WebLINX-full turns.")
    p.add_argument("--raw-dir", type=Path, default=default_train_dir() / "raw" / "weblinx")
    p.add_argument("--out-dir", type=Path, default=default_train_dir() / "normalized")
    p.add_argument("--max-train", type=int, default=20000)
    p.add_argument("--max-val", type=int, default=1000)
    p.add_argument("--max-per-demo", type=int, default=25)
    p.add_argument("--max-negs", type=int, default=23)
    args = p.parse_args()

    specials = load_special_tokens()
    denylist = build_eval_denylist(args.out_dir)
    val_rep = stream_split(
        "val",
        f"{_BASE_URL}/candidates/valid.jsonl",
        args.raw_dir / "valid.csv",
        denylist,
        specials,
        args.max_val,
        args.max_per_demo,
        args.max_negs,
        args.out_dir / "weblinx_val.jsonl",
    )
    train_rep = stream_split(
        "train",
        f"{_BASE_URL}/candidates/train.jsonl",
        args.raw_dir / "train.csv",
        denylist,
        specials,
        args.max_train,
        args.max_per_demo,
        args.max_negs,
        args.out_dir / "weblinx_train.jsonl",
    )
    print(json.dumps({"denylist_size": len(denylist), "val": val_rep, "train": train_rep}, indent=2))


if __name__ == "__main__":
    main()
