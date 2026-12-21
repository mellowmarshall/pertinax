from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from candidate_norm import (
    atomic_write_jsonl,
    clean_text,
    default_train_dir,
    format_candidate,
    load_special_tokens,
    select_negs,
)

_VOID_TAGS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
)
_LANDMARK_TAGS = frozenset(
    {"form", "dialog", "nav", "header", "footer", "main", "aside", "section", "article", "table", "tr", "ul", "ol"}
)
_LANDMARK_ROLES = frozenset(
    {"form", "dialog", "alertdialog", "navigation", "banner", "main", "complementary", "region", "table", "row", "menu"}
)
_ROLE_MAP = {
    "a": "link",
    "button": "button",
    "input": "textbox",
    "textarea": "textbox",
    "select": "combobox",
    "option": "option",
    "li": "listitem",
    "img": "img",
    "label": "label",
    "div": "generic",
    "span": "generic",
}
_MAX_NEGS = 15
_WS = re.compile(r"\s+")


def _role_for(tag: str, attrs: dict[str, str]) -> str:
    explicit = attrs.get("role", "").strip().lower()
    if explicit:
        return explicit
    t = tag.lower()
    if t == "input":
        itype = attrs.get("type", "text").strip().lower()
        if itype in ("button", "submit", "reset", "image"):
            return "button"
        if itype in ("checkbox",):
            return "checkbox"
        if itype in ("radio",):
            return "radio"
        return "textbox"
    return _ROLE_MAP.get(t, t)


def _state_for(attrs: dict[str, str]) -> str:
    parts: list[str] = []
    if "disabled" in attrs or attrs.get("aria-disabled") == "true":
        parts.append("disabled")
    if attrs.get("aria-expanded") in ("true", "false"):
        parts.append(f"expanded={attrs['aria-expanded']}")
    if attrs.get("aria-selected") in ("true", "false"):
        parts.append(f"selected={attrs['aria-selected']}")
    if "checked" in attrs or attrs.get("aria-checked") == "true":
        parts.append("checked")
    return " ".join(parts)


def _short_text(parts: list[str], limit: int = 80) -> str:
    s = _WS.sub(" ", " ".join(parts)).strip()
    return s[:limit].strip()


class _DomExtractor(HTMLParser):
    def __init__(self, target_ids: set[str]) -> None:
        super().__init__(convert_charrefs=True)
        self.target_ids = target_ids
        self.nodes: dict[str, dict[str, str]] = {}
        self._stack: list[tuple[str, str | None, str]] = []
        self._active: list[tuple[str, int, dict[str, str], str, list[str]]] = []

    def _current_ancestor(self) -> str:
        labels = [lbl for _, _, lbl in self._stack if lbl]
        if not labels:
            return ""
        return " / ".join(labels[-2:]) if len(labels) >= 2 else labels[-1]

    def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        attrs = {k.lower(): ("" if v is None else str(v)) for k, v in attrs_list}
        t = tag.lower()
        bid = attrs.get("backend_node_id")
        role_attr = attrs.get("role", "").strip().lower()
        lbl = ""
        if t in _LANDMARK_TAGS or role_attr in _LANDMARK_ROLES:
            raw_lbl = attrs.get("aria-label") or attrs.get("title") or attrs.get("name") or ""
            lbl = _short_text([raw_lbl], 48)
        depth = len(self._stack)
        if t not in _VOID_TAGS:
            self._stack.append((t, bid, lbl))
        if bid and bid in self.target_ids:
            anc = self._current_ancestor()
            meta = {
                "role": _role_for(t, attrs),
                "name_attr": _short_text([attrs.get("aria-label", ""), attrs.get("placeholder", ""), attrs.get("title", ""), attrs.get("alt", "")], 96),
                "value": _short_text([attrs.get("value", "")], 48),
                "state": _state_for(attrs),
                "ancestor": anc,
            }
            if t in _VOID_TAGS:
                self.nodes[bid] = {**meta, "text": ""}
            else:
                self._active.append((bid, depth, meta, t, []))

    def handle_startendtag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs_list)
        t = tag.lower()
        if t not in _VOID_TAGS and self._stack:
            self._stack.pop()
            if self._active and self._active[-1][1] >= len(self._stack):
                bid, _, meta, _, buf = self._active.pop()
                self.nodes[bid] = {**meta, "text": _short_text(buf, 96)}

    def handle_data(self, data: str) -> None:
        if not data or not self._active:
            return
        d = data.strip()
        if not d:
            return
        for _, _, _, _, buf in self._active[-3:]:
            if len(buf) < 12:
                buf.append(d)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _VOID_TAGS:
            return
        for i in range(len(self._stack) - 1, -1, -1):
            if self._stack[i][0] == t:
                del self._stack[i:]
                break
        cur_depth = len(self._stack)
        while self._active and self._active[-1][1] >= cur_depth:
            bid, _, meta, _, buf = self._active.pop()
            self.nodes[bid] = {**meta, "text": _short_text(buf, 96)}

    def finalize(self) -> dict[str, dict[str, str]]:
        while self._active:
            bid, _, meta, _, buf = self._active.pop()
            self.nodes[bid] = {**meta, "text": _short_text(buf, 96)}
        return self.nodes


def _fallback_cand(cand: dict[str, Any], specials: tuple[str, ...]) -> str:
    tag = str(cand.get("tag") or "generic").lower()
    raw_attrs = cand.get("attributes") or "{}"
    attrs = json.loads(raw_attrs) if isinstance(raw_attrs, str) else dict(raw_attrs)
    role = _role_for(tag, {k.lower(): str(v) for k, v in attrs.items()})
    name = _short_text(
        [str(attrs.get("aria-label", "")), str(attrs.get("placeholder", "")), str(attrs.get("title", "")), str(attrs.get("alt", ""))],
        80,
    )
    return format_candidate(role, name, "", _state_for({k.lower(): str(v) for k, v in attrs.items()}), str(attrs.get("value", "")), specials)


def _cand_str(cand: dict[str, Any], parsed: dict[str, dict[str, str]], specials: tuple[str, ...]) -> tuple[str, str]:
    bid = str(cand.get("backend_node_id") or "")
    info = parsed.get(bid)
    if not info:
        s = _fallback_cand(cand, specials)
        return s, s.split(" | ", 1)[0]
    name = info["text"] or info["name_attr"]
    if info["text"] and info["name_attr"] and info["name_attr"].lower() not in info["text"].lower():
        name = _short_text([info["text"], info["name_attr"]], 96)
    s = format_candidate(info["role"], name, info["ancestor"], info["state"], info["value"], specials)
    return s, info["role"]


def _prev_hint(action_reprs: list[str], step_idx: int, specials: tuple[str, ...]) -> str:
    if step_idx <= 0 or step_idx - 1 >= len(action_reprs):
        return ""
    prev = clean_text(action_reprs[step_idx - 1], specials)
    return prev[:80].strip()


def extract_task_rows(
    task: dict[str, Any],
    split: str,
    specials: tuple[str, ...],
    max_negs: int,
) -> tuple[list[dict[str, Any]], int]:
    website = clean_text(task.get("website") or "unknown", specials).lower()
    goal = clean_text(task.get("confirmed_task") or "", specials)
    if not goal:
        return [], len(task.get("actions") or [])
    reprs = list(task.get("action_reprs") or [])
    tid = str(task.get("annotation_id") or hashlib.sha1(f"{website}:{goal}".encode()).hexdigest()[:16])
    rows: list[dict[str, Any]] = []
    skipped = 0
    for idx, act in enumerate(task.get("actions") or []):
        pos_cands = list(act.get("pos_candidates") or [])
        neg_cands = list(act.get("neg_candidates") or [])
        html = act.get("cleaned_html") or act.get("raw_html") or ""
        if not pos_cands or not neg_cands or not html:
            skipped += 1
            continue
        op_raw = str((act.get("operation") or {}).get("op") or "CLICK").upper()
        prev = _prev_hint(reprs, idx, specials)
        q_parts = [goal]
        if prev:
            q_parts.append(f"[prev: {prev}]")
        q_parts.append(f"[op: {op_raw}]")
        query = clean_text(" ".join(q_parts), specials)
        if not query:
            skipped += 1
            continue
        wanted_ids = {str(c.get("backend_node_id") or "") for c in (pos_cands[:1] + neg_cands)}
        wanted_ids.discard("")
        parser = _DomExtractor(wanted_ids)
        try:
            parser.feed(html)
            parsed = parser.finalize()
        except Exception:
            parsed = {}
        pos_str, pos_role = _cand_str(pos_cands[0], parsed, specials)
        if not pos_str or pos_str.replace("|", "").strip() == pos_role:
            skipped += 1
            continue
        raw_negs = []
        for nc in neg_cands:
            ns, _ = _cand_str(nc, parsed, specials)
            if ns and ns != pos_str:
                raw_negs.append(ns)
        negs = select_negs(query, pos_str, raw_negs, limit=max_negs)
        if not negs:
            skipped += 1
            continue
        rows.append(
            {
                "query": query,
                "pos": pos_str,
                "negs": negs,
                "origin": website,
                "role": pos_role,
                "label_source": "mind2web_cc_by_4",
                "split": split,
                "trajectory_id": tid,
            }
        )
    return rows, skipped


def _assert_no_special_leaks(rows: list[dict[str, Any]], specials: tuple[str, ...]) -> None:
    check = tuple(t for t in specials if len(t) >= 4 and (t.startswith("<") or t.startswith("[")))
    for r in rows[:2000]:
        for txt in (r["query"], r["pos"], *r["negs"][:3]):
            for tok in check:
                if tok in txt:
                    raise RuntimeError(f"Special token leak {tok!r} in {txt[:80]!r}")


def main() -> None:
    p = argparse.ArgumentParser(description="Normalize osunlp/Mind2Web into site-disjoint picker JSONL.")
    p.add_argument("--raw-dir", type=Path, default=default_train_dir() / "hf-mind2web")
    p.add_argument("--out-dir", type=Path, default=default_train_dir() / "normalized")
    p.add_argument("--max-negs", type=int, default=_MAX_NEGS)
    p.add_argument("--val-frac", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-tasks", type=int, default=0)
    p.add_argument("--max-test-tasks", type=int, default=0)
    args = p.parse_args()

    specials = load_special_tokens()
    train_files = sorted(args.raw_dir.glob("train_*.json"))
    if not train_files:
        raise FileNotFoundError(f"No train_*.json files in {args.raw_dir}")
    all_train_tasks: list[dict[str, Any]] = []
    for f in train_files:
        all_train_tasks.extend(json.loads(f.read_text(encoding="utf-8")))

    test_files = sorted(p for p in (args.raw_dir / "test_unpacked").rglob("*.json") if "test_website" in str(p))
    if not test_files:
        raise FileNotFoundError(f"No test_website *.json files under {args.raw_dir / 'test_unpacked'}")
    test_tasks: list[dict[str, Any]] = []
    for f in test_files:
        data = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(data, list):
            test_tasks.extend(data)

    rng = random.Random(args.seed)
    test_sites = {clean_text(t.get("website") or "", specials).lower() for t in test_tasks}
    train_pool_tasks = [t for t in all_train_tasks if clean_text(t.get("website") or "", specials).lower() not in test_sites]
    sites = sorted({clean_text(t.get("website") or "", specials).lower() for t in train_pool_tasks if t.get("website")})
    rng.shuffle(sites)
    n_val_sites = max(1, int(round(len(sites) * args.val_frac)))
    val_sites = set(sites[:n_val_sites])
    train_sites = set(sites[n_val_sites:])

    assert not (train_sites & val_sites), "train/val website overlap"
    assert not (train_sites & test_sites), "train/test website overlap"
    assert not (val_sites & test_sites), "val/test website overlap"

    train_tasks = [t for t in train_pool_tasks if clean_text(t.get("website") or "", specials).lower() in train_sites]
    val_tasks = [t for t in train_pool_tasks if clean_text(t.get("website") or "", specials).lower() in val_sites]
    if args.max_train_tasks and len(train_tasks) > args.max_train_tasks:
        rng.shuffle(train_tasks)
        train_tasks = train_tasks[: args.max_train_tasks]
    if args.max_test_tasks and len(test_tasks) > args.max_test_tasks:
        rng.shuffle(test_tasks)
        test_tasks = test_tasks[: args.max_test_tasks]

    buckets: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test_website": []}
    skipped: Counter[str] = Counter()
    for split, tlist in (("train", train_tasks), ("val", val_tasks), ("test_website", test_tasks)):
        for task in tlist:
            rows, sk = extract_task_rows(task, split, specials, args.max_negs)
            buckets[split].extend(rows)
            skipped[split] += sk
        _assert_no_special_leaks(buckets[split], specials)

    out_map = {
        "train": args.out_dir / "mind2web_train.jsonl",
        "val": args.out_dir / "mind2web_val.jsonl",
        "test_website": args.out_dir / "mind2web_test_website.jsonl",
    }
    for k, path in out_map.items():
        atomic_write_jsonl(path, buckets[k])

    summary = {
        "train_sites": len(train_sites),
        "val_sites": len(val_sites),
        "test_website_sites": len(test_sites),
        "train_rows": len(buckets["train"]),
        "val_rows": len(buckets["val"]),
        "test_website_rows": len(buckets["test_website"]),
        "skipped": dict(skipped),
        "site_overlap": 0,
    }
    print(json.dumps(summary, indent=2), file=sys.stdout)


if __name__ == "__main__":
    main()
