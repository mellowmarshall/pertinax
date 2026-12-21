from __future__ import annotations

import random
import re
from collections import Counter
from typing import Any

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^0-9a-z]+")
_OP_SUFFIX_RE = re.compile(r"\s*\[op:\s*([a-zA-Z_]+)\s*\]\s*$", re.IGNORECASE)
_LEAD_VERB_RE = re.compile(r"^\[([a-zA-Z_]+)\]\s+")

_VERB_ALIASES = {
    "click": "click",
    "tap": "click",
    "press": "click",
    "hover": "click",
    "type": "fill",
    "fill": "fill",
    "enter": "fill",
    "input": "fill",
    "select": "select",
    "choose": "select",
}

_STOP_WORDS = frozenset(
    {
        "the", "a", "an", "to", "of", "in", "on", "for", "and", "or", "with", "from", "by", "at", "as",
        "is", "are", "be", "that", "this", "it", "click", "press", "open", "go", "select", "type",
        "enter", "fill", "tap", "button", "link", "tab", "menu", "item", "option", "field", "box",
    }
)


def strip_raw_tags(s: str) -> str:
    if "<" not in s:
        return s.strip()
    return _WS_RE.sub(" ", _HTML_TAG_RE.sub(" ", s)).strip()


def norm_tokens(s: str) -> str:
    return _NON_ALNUM_RE.sub(" ", (s or "").lower()).strip()


def content_tokens(s: str) -> set[str]:
    return {w for w in norm_tokens(s).split() if len(w) >= 3 and w not in _STOP_WORDS}


def normalize_verb(raw: str | None) -> str | None:
    if not raw:
        return None
    v = raw.strip().lower()
    return _VERB_ALIASES.get(v)


def extract_verb_and_clean_query(query: str, verb: str | None = None) -> tuple[str, str | None]:
    q = _WS_RE.sub(" ", str(query or "")).strip()
    eff = normalize_verb(verb)

    m_op = _OP_SUFFIX_RE.search(q)
    if m_op:
        op_verb = normalize_verb(m_op.group(1))
        if eff is None and op_verb is not None:
            eff = op_verb
        q = q[: m_op.start()].strip()

    m_lead = _LEAD_VERB_RE.match(q)
    if m_lead:
        lead_verb = normalize_verb(m_lead.group(1))
        if lead_verb is not None:
            if eff is None:
                eff = lead_verb
            q = q[m_lead.end() :].strip()

    return q, eff


def parse_cand_fields(cand: str) -> list[str]:
    parts = [p.strip() for p in str(cand or "").split("|")]
    while len(parts) < 5:
        parts.append("")
    return parts


def cand_name(cand: str) -> str:
    parts = str(cand or "").split("|")
    return parts[1].strip() if len(parts) > 1 else ""


def cand_role(cand: str) -> str:
    parts = str(cand or "").split("|")
    return parts[0].strip().lower() if parts else ""


def cand_ancestor(cand: str) -> str:
    parts = str(cand or "").split("|")
    return parts[2].strip() if len(parts) > 2 else ""


def replace_cand_ancestor(cand: str, new_anc: str) -> str:
    parts = parse_cand_fields(cand)
    parts[2] = new_anc.strip()
    return " | ".join(parts)


def hoist_shared_ancestor(cands: list[str], threshold: float = 0.80) -> tuple[str, list[str]]:
    if len(cands) < 2:
        return "", list(cands)
    ancs = [cand_ancestor(c) for c in cands]
    non_empty = [a for a in ancs if a]
    if not non_empty:
        return "", list(cands)
    top_anc, top_cnt = Counter(non_empty).most_common(1)[0]
    if top_cnt < len(cands) * threshold:
        return "", list(cands)
    stripped = [
        replace_cand_ancestor(c, "") if a == top_anc else c
        for c, a in zip(cands, ancs)
    ]
    return top_anc, stripped


def format_v5_row(
    query: str,
    cands: list[str],
    within: str | None = None,
    verb: str | None = None,
    verb_drop: float = 0.0,
    rng: random.Random | None = None,
    hoist_title: bool = True,
) -> tuple[str, list[str], str | None]:
    q, eff_verb = extract_verb_and_clean_query(query, verb)
    if eff_verb is not None and verb_drop > 0.0:
        r = rng.random() if rng is not None else random.random()
        if r < verb_drop:
            eff_verb = None

    out_cands = list(cands)
    shared_title = ""
    if hoist_title and len(out_cands) >= 2:
        shared_title, out_cands = hoist_shared_ancestor(out_cands)

    w = (within or "").strip()
    if w and f"| {w}" not in q:
        q = f"{q} | {w}"
    if shared_title and f"title: {shared_title}" not in q and shared_title.lower() != w.lower():
        q = f"{q} | title: {shared_title}"
    if eff_verb:
        q = f"[{eff_verb}] {q}"
    return q, out_cands, eff_verb


def is_absent_leak(query: str, cand: str, gold_name: str = "") -> bool:
    q_norm = norm_tokens(query)
    n_norm = norm_tokens(cand_name(cand))
    g_norm = norm_tokens(gold_name)
    if not n_norm:
        return False
    if g_norm and n_norm == g_norm:
        return True
    if q_norm and n_norm == q_norm:
        return True
    n_toks = content_tokens(cand_name(cand))
    if g_norm and len(g_norm) >= 4:
        if g_norm in n_norm:
            return True
        if len(n_norm) >= 4 and len(n_toks) >= 2 and n_norm in g_norm:
            return True
    if q_norm and len(q_norm) >= 4:
        if q_norm in n_norm:
            return True
        if len(n_norm) >= 4 and len(n_toks) >= 2 and n_norm in q_norm:
            return True
    q_toks = content_tokens(query)
    if q_toks and n_toks:
        overlap = len(q_toks & n_toks)
        if overlap / float(len(q_toks)) >= 0.75:
            return True
        if overlap >= 2 and len(n_toks) >= 2:
            return True
    return False


def compute_auroc(pos_vals: list[float], neg_vals: list[float]) -> float:
    if not pos_vals or not neg_vals:
        return 0.0
    ps, ns = sorted(pos_vals), sorted(neg_vals)
    i = 0
    wins = 0.0
    n_len = len(ns)
    for p in ps:
        while i < n_len and ns[i] < p:
            i += 1
        j = i
        while j < n_len and ns[j] == p:
            j += 1
        wins += i + 0.5 * (j - i)
    return wins / float(len(ps) * n_len)


def symmetric_absent_scores(rel_logits: list[float]) -> tuple[float, float]:
    """Return (max_rel_logit, 1 - p_none) using identical formulas for present and absent candidate lists."""
    if not rel_logits:
        return -1e4, 0.0
    max_rel = max(rel_logits)
    m = max(0.0, max_rel)
    exp_none = pow(2.718281828459045, -m)
    exp_sum = exp_none + sum(pow(2.718281828459045, max(-80.0, x - m)) for x in rel_logits)
    return float(max_rel), float(1.0 - exp_none / exp_sum)
