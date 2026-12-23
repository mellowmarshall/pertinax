"""L1 curation wrapper reusing domstep rsi mine and mrp_rsi holdout guards."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

_MRP_RSI_ROOT = Path.home() / ".local" / "lib" / "mrp-rsi"
if _MRP_RSI_ROOT.is_dir() and str(_MRP_RSI_ROOT) not in sys.path:
    sys.path.insert(0, str(_MRP_RSI_ROOT))

from mrp_rsi.calibration import count_replay_by_task  # noqa: E402
from mrp_rsi.hashing import sha256_file  # noqa: E402
from mrp_rsi.holdout_ledger import load_holdout_ledger, update_holdout_ledger  # noqa: E402
from mrp_rsi.locks_and_io import atomic_write_json, atomic_write_text  # noqa: E402

from rsi.domstep_rsi_config import DomstepRsiConfig, HOLDOUT_LEDGER_SCHEMA, build_pinned_env

GROUP_SPLIT_KEY = "origin"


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


def _row_dedup_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(row.get(GROUP_SPLIT_KEY) or "unknown").strip(),
        str(row.get("query") or "").strip(),
        str(row.get("pos") or "").strip(),
        str(row.get("label_source") or "").strip(),
    )


def _origin_bucket(origin: str) -> int:
    digest = hashlib.blake2b(origin.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") % 10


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
    """Append holdout origins and normalized query hashes into `holdout_ledger.json`."""
    origins: set[str] = set()
    query_hashes: set[str] = set()
    for row in _read_jsonl(holdout_jsonl):
        origin = str(row.get(GROUP_SPLIT_KEY) or "").strip()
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


def _filter_disjoint_rows(
    rows: Iterable[dict[str, Any]],
    holdout_origins: set[str],
    holdout_query_hashes: set[str],
) -> tuple[list[dict[str, Any]], int]:
    kept: list[dict[str, Any]] = []
    blocked = 0
    for row in rows:
        origin = str(row.get(GROUP_SPLIT_KEY) or "").strip()
        query = str(row.get("query") or "").strip()
        q_hash = _norm_query_hash(query) if query else ""
        if (origin and origin in holdout_origins) or (q_hash and q_hash in holdout_query_hashes):
            blocked += 1
            continue
        kept.append(row)
    return kept, blocked


def _split_by_origin(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    origins = {str(r.get(GROUP_SPLIT_KEY) or "unknown").strip() for r in rows}
    if len(origins) <= 1:
        return list(rows), []
    train: list[dict[str, Any]] = []
    dev: list[dict[str, Any]] = []
    for row in rows:
        origin = str(row.get(GROUP_SPLIT_KEY) or "unknown").strip()
        if _origin_bucket(origin) == 0:
            dev.append(row)
        else:
            train.append(row)
    if not train and dev:
        return dev, []
    return train, dev


def curate_cycle_data(
    cfg: DomstepRsiConfig,
    cycle_dir: Path,
    *,
    import_demos: Sequence[Path] = (),
    timeout_sec: int = 120,
) -> dict[str, Any]:
    """Mine real ledger data (including human_takeover), block holdout leaks, and accumulate."""
    mine_out = cycle_dir / "mined"
    cmd = [
        str(cfg.domstep_bin),
        "rsi",
        "mine",
        "--ledger",
        str(cfg.ledger_dir),
        "--out",
        str(mine_out),
    ]
    for demo in import_demos:
        cmd.extend(["--import", str(demo)])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
            env=build_pinned_env(cfg),
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "error": f"domstep rsi mine timed out after {timeout_sec}s",
            "training_rows": 0,
            "human_takeover_rows": 0,
            "new_real_rows": 0,
            "holdout_leaks_blocked": 0,
            "replay_counts": {"fit": 0, "select": 0},
        }
    if proc.returncode != 0:
        return {
            "ok": False,
            "error": (proc.stderr or proc.stdout).strip()[-400:] or f"mine exited {proc.returncode}",
            "training_rows": 0,
            "human_takeover_rows": 0,
            "new_real_rows": 0,
            "holdout_leaks_blocked": 0,
            "replay_counts": {"fit": 0, "select": 0},
        }

    try:
        mine_payload = json.loads(proc.stdout)
    except ValueError as exc:
        return {
            "ok": False,
            "error": f"invalid JSON from domstep rsi mine: {exc}",
            "training_rows": 0,
            "human_takeover_rows": 0,
            "new_real_rows": 0,
            "holdout_leaks_blocked": 0,
            "replay_counts": {"fit": 0, "select": 0},
        }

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
    holdout_origins = set(ledger.get("test_session_ids") or [])
    holdout_q_hashes = set(ledger.get("test_query_hashes") or [])

    mined_rows = _read_jsonl(mine_out / "hard_negatives.jsonl")
    clean_rows, leaks_blocked = _filter_disjoint_rows(mined_rows, holdout_origins, holdout_q_hashes)

    existing_rows = _read_jsonl(cfg.accumulated_real_path)
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for row in existing_rows:
        key = _row_dedup_key(row)
        if key not in seen:
            seen.add(key)
            merged.append(row)
    new_real_rows = 0
    for row in clean_rows:
        key = _row_dedup_key(row)
        if key not in seen:
            seen.add(key)
            merged.append(row)
            new_real_rows += 1

    _write_jsonl(cfg.accumulated_real_path, merged)
    train_rows, dev_rows = _split_by_origin(merged)
    train_path = cycle_dir / "curated_train.jsonl"
    dev_path = cycle_dir / "curated_dev.jsonl"
    _write_jsonl(train_path, train_rows)
    _write_jsonl(dev_path, dev_rows)

    mined_replay_rows = _read_jsonl(mine_out / "replay.jsonl")
    clean_replay_rows, replay_leaks = _filter_disjoint_rows(
        mined_replay_rows, holdout_origins, holdout_q_hashes
    )
    fit_n = count_jsonl_rows(cfg.fit_replay_jsonl)
    select_n = count_jsonl_rows(cfg.select_replay_jsonl)
    replay_counts = count_replay_by_task(
        {"fit": fit_n, "select": select_n, "mined_replay": len(clean_replay_rows)},
        None,
    )

    by_source: dict[str, int] = {}
    for row in clean_rows:
        src = str(row.get("label_source") or "unknown")
        by_source[src] = by_source.get(src, 0) + 1

    summary: dict[str, Any] = {
        "ok": True,
        "group_split_key": GROUP_SPLIT_KEY,
        "training_rows": len(clean_rows),
        "human_takeover_rows": by_source.get("human_takeover", 0),
        "brain_override_rows": by_source.get("brain_override", 0),
        "confirmed_rows": by_source.get("confirmed", 0),
        "demonstrate_rows": by_source.get("demonstrate", 0),
        "holdout_leaks_blocked": leaks_blocked + replay_leaks,
        "accumulated_total": len(merged),
        "new_real_rows": new_real_rows,
        "train_split_rows": len(train_rows),
        "dev_split_rows": len(dev_rows),
        "train_path": str(train_path),
        "dev_path": str(dev_path),
        "train_sha256": sha256_file(train_path),
        "replay_counts": replay_counts,
        "mine_report": mine_payload.get("report") or {},
    }
    atomic_write_json(cycle_dir / "curation_summary.json", summary)
    return summary
