"""L1 curation wrapper reusing pertinax rsi mine and mrp_rsi curation/plugin primitives."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path
import sys
from typing import Any
from urllib.parse import urlsplit

_MRP_RSI_ROOT = Path.home() / ".local" / "lib" / "mrp-rsi"
if _MRP_RSI_ROOT.is_dir() and str(_MRP_RSI_ROOT) not in sys.path:
    sys.path.insert(0, str(_MRP_RSI_ROOT))

from mrp_rsi.calibration import count_replay_by_task  # noqa: E402
from mrp_rsi.curation import filter_and_split_by_group  # noqa: E402
from mrp_rsi.hashing import sha256_file  # noqa: E402
from mrp_rsi.holdout_ledger import load_holdout_ledger, update_holdout_ledger  # noqa: E402
from mrp_rsi.locks_and_io import atomic_write_json, atomic_write_text, run_json_subprocess  # noqa: E402
from mrp_rsi.plugins import invoke_step_plugin  # noqa: E402

from rsi.pertinax_rsi_config import (
    PertinaxRsiConfig,
    HOLDOUT_LEDGER_SCHEMA,
    build_pinned_env,
    load_pertinax_rsi_manifest,
)

GROUP_SPLIT_KEY = "origin"


def canonicalize_origin(raw: Any) -> str:
    """Canonicalize a URL origin or bare site label for leak-free holdout matching."""
    text = str(raw if raw is not None else "").strip().lower()
    if not text:
        return ""
    if text.startswith("app://"):
        parsed = urlsplit(text)
        host = (parsed.hostname or "").strip().lower().rstrip(".")
        return f"app://{host}" if host else "app://desktop"
    if "://" in text:
        parsed = urlsplit(text)
        host = (parsed.hostname or "").strip().lower().rstrip(".")
    else:
        host = text.split("/", 1)[0].split(":", 1)[0].strip().lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    return host


def _norm_query_hash(query: str) -> str:
    norm = " ".join(query.strip().lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except ValueError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    payload = ("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows) + "\n") if rows else ""
    atomic_write_text(path, payload)


def _row_dedup_key(row: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return (
        canonicalize_origin(row.get(GROUP_SPLIT_KEY) or "unknown"),
        str(row.get("query") or "").strip(),
        str(row.get("pos") or "").strip(),
        str(row.get("label_source") or "").strip(),
    )


def _make_group_key_fn(cfg: PertinaxRsiConfig, holdout_origins: set[str]):
    manifest = load_pertinax_rsi_manifest(cfg.repo_root)
    canon_holdout = {canonicalize_origin(item) for item in holdout_origins if canonicalize_origin(item)}
    bare_holdout = {item for item in canon_holdout if "." not in item}

    def _key(row: Mapping[str, Any]) -> str:
        norm = str(
            invoke_step_plugin(
                cfg.repo_root,
                manifest,
                "group_filter",
                row.get(GROUP_SPLIT_KEY) or "unknown",
            )
        )
        if not norm:
            return "unknown"
        if norm in canon_holdout:
            return norm
        first_label = norm.split(".", 1)[0]
        if first_label in bare_holdout:
            return first_label
        return norm

    return _key


def count_jsonl_rows(path: Path) -> int:
    if not path.is_file():
        return 0
    count = 0
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.strip():
                count += 1
    return count


def seed_holdout_ledger_from_jsonl(
    holdout_jsonl: Path,
    ledger_path: Path,
    *,
    max_holdout_candidates: int = 2,
) -> dict[str, Any]:
    """Append canonical holdout origins and normalized query hashes into `holdout_ledger.json`."""
    origins: set[str] = set()
    query_hashes: set[str] = set()
    for row in _read_jsonl(holdout_jsonl):
        origin = canonicalize_origin(row.get(GROUP_SPLIT_KEY) or "")
        if origin and origin != "unknown":
            origins.add(origin)
        query = str(row.get("query") or "").strip()
        if query:
            query_hashes.add(_norm_query_hash(query))
    return update_holdout_ledger(
        ledger_path,
        origins,
        query_hashes,
        set(),
        max_holdout_candidates=max_holdout_candidates,
        schema=HOLDOUT_LEDGER_SCHEMA,
    )


def curate_cycle_data(
    cfg: PertinaxRsiConfig,
    cycle_dir: Path,
    *,
    import_demos: Sequence[Path] = (),
    timeout_sec: int = 120,
) -> dict[str, Any]:
    """Mine real ledger data (including human_takeover), block holdout leaks, and accumulate."""
    mine_out = cycle_dir / "mined"
    cmd = [
        str(cfg.pertinax_bin),
        "rsi",
        "mine",
        "--ledger",
        str(cfg.ledger_dir),
        "--out",
        str(mine_out),
    ]
    for demo in import_demos:
        cmd.extend(["--import", str(demo)])

    proc_res = run_json_subprocess(cmd, timeout_sec=timeout_sec, env=build_pinned_env(cfg))
    if not proc_res["ok"]:
        return {
            "ok": False,
            "error": str(proc_res.get("error") or "pertinax rsi mine failed"),
            "training_rows": 0,
            "human_takeover_rows": 0,
            "new_real_rows": 0,
            "holdout_leaks_blocked": 0,
            "replay_counts": {"fit": 0, "select": 0},
        }
    mine_payload = proc_res["data"] if isinstance(proc_res["data"], dict) else {}

    if cfg.holdout_eval_jsonl.is_file():
        seed_holdout_ledger_from_jsonl(
            cfg.holdout_eval_jsonl,
            cfg.holdout_ledger_path,
            max_holdout_candidates=cfg.max_holdout_candidates,
        )
    ledger = load_holdout_ledger(
        cfg.holdout_ledger_path,
        max_holdout_candidates=cfg.max_holdout_candidates,
        schema=HOLDOUT_LEDGER_SCHEMA,
    )
    canon_ledger = {
        **ledger,
        "test_session_ids": [canonicalize_origin(x) for x in (ledger.get("test_session_ids") or [])],
    }
    group_key_fn = _make_group_key_fn(cfg, set(ledger.get("test_session_ids") or []))
    query_hash_fn = lambda r: _norm_query_hash(str(r.get("query") or "")) if str(r.get("query") or "").strip() else ""

    mined_rows = _read_jsonl(mine_out / "hard_negatives.jsonl")
    existing_rows = _read_jsonl(cfg.accumulated_real_path)
    split_res = filter_and_split_by_group(
        mined_rows,
        ledger=canon_ledger,
        group_key_fn=group_key_fn,
        existing_rows=existing_rows,
        dedup_key_fn=_row_dedup_key,
        query_hash_fn=query_hash_fn,
    )
    _write_jsonl(cfg.accumulated_real_path, split_res["accumulated"])
    train_path = cycle_dir / "curated_train.jsonl"
    dev_path = cycle_dir / "curated_dev.jsonl"
    _write_jsonl(train_path, split_res["train"])
    _write_jsonl(dev_path, split_res["dev"])

    mined_replay_rows = _read_jsonl(mine_out / "replay.jsonl")
    replay_res = filter_and_split_by_group(
        mined_replay_rows,
        ledger=canon_ledger,
        group_key_fn=group_key_fn,
        query_hash_fn=query_hash_fn,
    )
    fit_n = count_jsonl_rows(cfg.fit_replay_jsonl)
    select_n = count_jsonl_rows(cfg.select_replay_jsonl)
    replay_counts = count_replay_by_task(
        {"fit": fit_n, "select": select_n, "mined_replay": len(replay_res["clean"])},
        None,
    )

    by_source: dict[str, int] = {}
    for row in split_res["clean"]:
        src = str(row.get("label_source") or "unknown")
        by_source[src] = by_source.get(src, 0) + 1

    summary: dict[str, Any] = {
        "ok": True,
        "group_split_key": GROUP_SPLIT_KEY,
        "training_rows": len(split_res["clean"]),
        "human_takeover_rows": by_source.get("human_takeover", 0),
        "brain_override_rows": by_source.get("brain_override", 0),
        "confirmed_rows": by_source.get("confirmed", 0),
        "demonstrate_rows": by_source.get("demonstrate", 0),
        "holdout_leaks_blocked": int(split_res["blocked"]) + int(replay_res["blocked"]),
        "accumulated_total": len(split_res["accumulated"]),
        "new_real_rows": int(split_res["new_count"]),
        "train_split_rows": len(split_res["train"]),
        "dev_split_rows": len(split_res["dev"]),
        "train_path": str(train_path),
        "dev_path": str(dev_path),
        "train_sha256": sha256_file(train_path),
        "replay_counts": replay_counts,
        "by_surface": (mine_payload.get("report") or {}).get("by_surface") or {},
        "mine_report": mine_payload.get("report") or {},
    }
    atomic_write_json(cycle_dir / "curation_summary.json", summary)
    return summary
