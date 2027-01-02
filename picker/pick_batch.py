"""Batched multi-query endpoint sharing one GPU pass across SetRunner candidates."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from pick_service import PickRequest, PickerEngine

MAX_BATCH_QUERIES = 32


class BatchQuery(BaseModel):
    query: str = Field(max_length=1024)
    verb: str | None = Field(default=None, max_length=32)


class BatchPickRequest(BaseModel):
    items: list[dict] | None = Field(default=None, max_length=MAX_BATCH_QUERIES)
    candidates: list[dict] = Field(default_factory=list, max_length=256)
    queries: list[BatchQuery] = Field(default_factory=list, max_length=MAX_BATCH_QUERIES)
    mode: Literal["gte", "laya", "auto", "listwise"] = "auto"


def _parse_requests(req: BatchPickRequest) -> tuple[list[tuple[str, list[str], str | None]], list[PickRequest]]:
    from pick_service import Candidate, PickRequest

    if req.items is not None:
        parsed = [PickRequest.model_validate(item) for item in req.items]
        return [(r.query, [c.text for c in r.candidates], r.verb) for r in parsed], parsed
    cands = [Candidate.model_validate(c) for c in req.candidates]
    cand_texts = [c.text for c in cands]
    tuples = [(q.query, cand_texts, q.verb) for q in req.queries]
    parsed = [PickRequest(query=q.query, candidates=cands, mode=req.mode, verb=q.verb) for q in req.queries]
    return tuples, parsed


def pick_batch(engine: PickerEngine, req: BatchPickRequest) -> dict:
    from pick_service import Candidate, PickRequest, PickerBusyError, PickerUnavailableError

    t0 = time.perf_counter()
    use_fast = engine.listwise is not None and hasattr(engine.listwise, "score_batch") and req.mode != "laya"
    if use_fast:
        if req.items is not None:
            parsed = [PickRequest.model_validate(item) for item in req.items]
            tuples = [(r.query, [c.text for c in r.candidates], r.verb) for r in parsed]
        else:
            cand_texts = [Candidate.model_validate(c).text for c in req.candidates]
            tuples = [(q.query, cand_texts, q.verb) for q in req.queries]
        if not tuples:
            return {"results": [], "model": engine.primary_name, "latency_ms": 0.0}
        try:
            scored = engine.listwise.score_batch(tuples, engine._gpu_guard)
        except (PickerBusyError, PickerUnavailableError):
            raise
        except RuntimeError as exc:
            engine.last_error = f"{type(exc).__name__}: {exc}"
            print(f"[picker] batch inference error: {engine.last_error}", file=sys.stderr, flush=True)
            raise PickerUnavailableError("batch inference failed") from exc
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_ms = round(total_ms / len(scored), 3)
        results = [
            {
                "scores": scores,
                "logits": logits,
                "abstention": abstention,
                "model": engine.primary_name,
                "latency_ms": per_ms,
            }
            for scores, logits, abstention in scored
        ]
        return {"results": results, "model": engine.primary_name, "latency_ms": round(total_ms, 3)}

    tuples, parsed_reqs = _parse_requests(req)
    if not tuples:
        return {"results": [], "model": engine.primary_name, "latency_ms": 0.0}
    results = [engine.pick(r) for r in parsed_reqs]
    total_ms = (time.perf_counter() - t0) * 1000.0
    return {"results": results, "model": engine.primary_name, "latency_ms": round(total_ms, 3)}


def register_batch_route(app: FastAPI, engine: PickerEngine) -> None:
    @app.post("/v1/pick_batch")
    def _pick_batch(req: BatchPickRequest) -> dict:
        return pick_batch(engine, req)

    @app.get("/v1/policy")
    def _policy():
        bdir = getattr(engine, "bundle_dir", None)
        if bdir is not None:
            manifest = Path(bdir) / "manifest.json"
            if manifest.is_file():
                try:
                    return json.loads(manifest.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    return JSONResponse(status_code=500, content={"error": f"invalid_manifest: {exc}"})
        return JSONResponse(status_code=404, content={"error": "no_active_bundle"})
