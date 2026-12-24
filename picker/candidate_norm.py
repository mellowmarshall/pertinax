from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

MAX_CAND_TOKENS = 40
MAX_NEGS = 24
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")


def default_train_dir() -> Path:
    env_dir = os.getenv("PERTINAX_TRAIN_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parent.parent / "train"


def default_model_dir() -> Path:
    env_dir = os.getenv("PERTINAX_MODEL_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parent.parent / "models"


def load_special_tokens() -> tuple[str, ...]:
    tokens: set[str] = {
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "[CLS]",
        "[SEP]",
        "[PAD]",
        "[MASK]",
        "[UNK]",
        "<s>",
        "</s>",
    }
    model_dir = default_model_dir()
    for rel in (
        "gte-reranker-modernbert-base/special_tokens_map.json",
        "gte-reranker-modernbert-base/tokenizer_config.json",
        "laya-browser/tokenizer/special_tokens_map.json",
        "laya-browser/tokenizer/tokenizer_config.json",
    ):
        p = model_dir / rel
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        for v in data.values():
            if isinstance(v, str) and v:
                tokens.add(v)
            elif isinstance(v, dict) and isinstance(v.get("content"), str) and v["content"]:
                tokens.add(v["content"])
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, str) and item:
                        tokens.add(item)
                    elif isinstance(item, dict) and isinstance(item.get("content"), str) and item["content"]:
                        tokens.add(item["content"])
    return tuple(sorted(tokens, key=len, reverse=True))


def clean_text(text: Any, specials: tuple[str, ...]) -> str:
    if text is None:
        return ""
    s = str(text)
    for tok in specials:
        if tok in s:
            s = s.replace(tok, " ")
    s = s.replace("|", " ").replace("\r", " ").replace("\n", " ").replace("\t", " ")
    cleaned = _WS_RE.sub(" ", s).strip()
    return "" if cleaned in ('""', "''") else cleaned


def format_candidate(
    role: str,
    name: str,
    ancestor: str,
    state: str,
    value: str,
    specials: tuple[str, ...] = (),
) -> str:
    budget = max(0, MAX_CAND_TOKENS - 4)
    parts: list[str] = []
    for field in (role, name, ancestor, state, value):
        words = clean_text(field, specials).split()
        take = min(len(words), budget)
        budget -= take
        parts.append(" ".join(words[:take]))
    return " | ".join(parts)


def candidate_token_count(serialized: str) -> int:
    return sum(1 for t in serialized.split() if t != "|") + serialized.count("|")


def atomic_write_jsonl(out_path: Path, records: list[dict[str, Any]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "w", encoding="utf-8") as fout:
            for rec in records:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def select_negs(query: str, pos_str: str, raw_negs: list[str], limit: int = MAX_NEGS) -> list[str]:
    seen = {pos_str}
    dedup: list[str] = []
    for n in raw_negs:
        if n and n not in seen:
            seen.add(n)
            dedup.append(n)
    if len(dedup) <= limit:
        return dedup
    q_words = set(_WORD_RE.findall(query.lower()))
    scored = [(len(q_words & set(_WORD_RE.findall(n.lower()))), idx, n) for idx, n in enumerate(dedup)]
    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen_idx = {idx for _, idx, _ in scored[: limit // 2]}
    rem = [i for i in range(len(dedup)) if i not in chosen_idx]
    step = max(1, len(rem) // max(1, limit - len(chosen_idx)))
    for i in rem[::step]:
        if len(chosen_idx) >= limit:
            break
        chosen_idx.add(i)
    for i in rem:
        if len(chosen_idx) >= limit:
            break
        chosen_idx.add(i)
    return [dedup[i] for i in sorted(chosen_idx)][:limit]
