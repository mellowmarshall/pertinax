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
from candidate_norm import (
    atomic_write_jsonl,
    clean_text,
    default_train_dir,
    format_candidate,
    load_special_tokens,
)

_WS_RE = re.compile(r"\s+")
_ROLE_MAP = {
    "push-button": "button",
    "toggle-button": "button",
    "radio-button": "radio",
    "check-box": "checkbox",
    "combo-box": "combobox",
    "page-tab": "tab",
    "menu-item": "menuitem",
    "text": "entry",
    "password-text": "entry",
    "tree-item": "treeitem",
    "list-item": "listitem",
    "table-cell": "cell",
    "link": "link",
    "menu": "menu",
    "entry": "entry",
    "icon": "button",
    "label": "label",
}
_FILL_ROLES = frozenset({"entry", "textbox", "searchbox"})


def _norm_key(s: str) -> str:
    return _WS_RE.sub(" ", re.sub(r"[^a-z0-9]+", " ", s.lower())).strip()


def _load_test_queries(test_path: Path) -> set[str]:
    out: set[str] = set()
    if not test_path.is_file():
        return out
    with open(test_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            k = _norm_key(str(rec.get("query") or ""))
            if k:
                out.add(k)
    return out


def _format_el(el: dict[str, Any], specials: tuple[str, ...]) -> tuple[str, str, str]:
    raw_role = str(el.get("data_type") or "element").strip().lower()
    role = _ROLE_MAP.get(raw_role, raw_role or "element")
    name = clean_text(el.get("instruction") or "", specials)[:96]
    if not name:
        return "", role, ""
    return format_candidate(role, name, "linux", "", "", specials), role, name


def main() -> None:
    p = argparse.ArgumentParser(description="Normalize OS-Atlas Linux desktop UI elements for domstep.")
    p.add_argument("--raw-json", type=Path, default=default_train_dir() / "raw" / "os_atlas_linux.json")
    p.add_argument("--out-dir", type=Path, default=default_train_dir() / "normalized")
    p.add_argument("--max-rows", type=int, default=2500)
    p.add_argument("--max-per-screen", type=int, default=3)
    p.add_argument("--max-negs", type=int, default=23)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    specials = load_special_tokens()
    rng = random.Random(args.seed)
    test_queries = _load_test_queries(args.out_dir / "ubuntu_atspi_test.jsonl")
    screens = json.loads(args.raw_json.read_text(encoding="utf-8"))
    rng.shuffle(screens)

    parsed_screens: list[tuple[str, list[tuple[str, str, str]]]] = []
    global_pool: list[tuple[str, str]] = []
    for sc in screens:
        elems = sc.get("elements") or []
        formatted: list[tuple[str, str, str]] = []
        seen_c: set[str] = set()
        for el in elems:
            cs, role, name = _format_el(el, specials)
            if not cs or cs in seen_c:
                continue
            seen_c.add(cs)
            formatted.append((cs, role, name))
            global_pool.append((cs, _norm_key(name)))
        if len(formatted) >= 4:
            parsed_screens.append((str(sc.get("img_filename") or ""), formatted))

    rows: list[dict[str, Any]] = []
    role_counts: Counter[str] = Counter()
    seen_pairs: set[tuple[str, str]] = set()
    used_screens = 0

    for sc_idx, (img_name, formatted) in enumerate(parsed_screens):
        if len(rows) >= args.max_rows:
            break

        # Prefer descriptive multi-word targets for training queries
        candidates_pos = [
            (i, cs, role, name)
            for i, (cs, role, name) in enumerate(formatted)
            if len(name.split()) >= 2 and _norm_key(name) not in test_queries
        ]
        if not candidates_pos:
            candidates_pos = [
                (i, cs, role, name)
                for i, (cs, role, name) in enumerate(formatted)
                if len(name) >= 3 and _norm_key(name) not in test_queries
            ]
        rng.shuffle(candidates_pos)
        added_here = 0
        for pos_i, pos_str, pos_role, pos_name in candidates_pos:
            if added_here >= min(args.max_per_screen, 2) or len(rows) >= args.max_rows:
                break
            verb = "fill" if pos_role in _FILL_ROLES else "click"
            query = clean_text(pos_name, specials)
            q_key = _norm_key(query)
            if not q_key or q_key in test_queries or (q_key, pos_str) in seen_pairs:
                continue
            same_screen = [cs for i, (cs, _, _) in enumerate(formatted) if i != pos_i and cs != pos_str]
            seen_n = {pos_str, *same_screen}
            negs = list(same_screen)
            target_negs = min(args.max_negs, 15)
            tries = 0
            while len(negs) < target_negs and tries < 60:
                tries += 1
                cand_s, cand_k = global_pool[rng.randrange(len(global_pool))]
                if cand_s in seen_n or cand_k == q_key:
                    continue
                seen_n.add(cand_s)
                negs.append(cand_s)
            if len(negs) < 6:
                continue
            seen_pairs.add((q_key, pos_str))
            role_counts[pos_role] += 1
            rows.append(
                {
                    "query": query,
                    "verb": verb,
                    "within": None,
                    "pos": pos_str,
                    "negs": negs,
                    "origin": "os_atlas_linux",
                    "role": pos_role,
                    "absent": False,
                    "label_source": "os_atlas_linux",
                    "split": "train",
                    "trajectory_id": img_name or f"sc_{sc_idx}",
                }
            )
            added_here += 1
        if added_here > 0:
            used_screens += 1

    out_path = args.out_dir / "os_atlas_linux_train.jsonl"
    atomic_write_jsonl(out_path, rows)
    overlap = sum(1 for r in rows if _norm_key(r["query"]) in test_queries)
    assert overlap == 0, f"overlap={overlap}"
    print(
        json.dumps(
            {
                "file": str(out_path),
                "screens_total": len(screens),
                "screens_used": used_screens,
                "rows": len(rows),
                "test_query_overlap": overlap,
                "top_roles": role_counts.most_common(10),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
