from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import Any, Callable

import torch

from qwen_list_model import (
    MAX_CANDIDATES, QWEN_LIST_MODEL_NAME, encode_prompt, load_qwen_list_bundle, order_key,
)
from v5_format import cand_name, cand_role

Guard = Callable[[], contextlib.AbstractContextManager[Any]]
Result = tuple[list[float], list[float], float]


def is_qwen_list_bundle(bundle_dir: Path | None) -> bool:
    if bundle_dir is None:
        return False
    try:
        manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        return manifest.get("picker_model") == QWEN_LIST_MODEL_NAME
    except (OSError, ValueError, AttributeError):
        return False


class QwenListRunner:
    def __init__(self, bundle_dir: Path, model_root: Path, device: str, use_gpu: bool) -> None:
        self.device = torch.device(device)
        self.use_gpu = use_gpu
        self.model_name = QWEN_LIST_MODEL_NAME
        self.bundle_mode = "qwen_list"
        dtype = torch.float16 if use_gpu and torch.version.hip else None
        self.model, self.tok, self.bundle_id = load_qwen_list_bundle(bundle_dir, self.device, dtype)

    @torch.inference_mode()
    def score(self, query: str, cand_texts: list[str], verb: str | None, guard: Guard) -> Result:
        if not cand_texts:
            return [], [], 1.0
        row = encode_prompt(self.tok, query, cand_texts, verb)
        with guard():
            logits = self.model.score_batch([row])[0].float().cpu()
        rel = logits[1:] - logits[0]
        if not torch.isfinite(rel).all():
            raise RuntimeError("Non-finite Qwen list logits")
        probs = torch.softmax(torch.cat((rel.new_zeros(1), rel)), dim=0)
        return probs[1:].tolist(), rel.tolist(), probs[0].item()

    def score_shortlist(
        self, query: str, cand_texts: list[str], indices: list[int], verb: str | None, guard: Guard,
    ) -> Result:
        if (any(type(i) is not int or not 0 <= i < len(cand_texts) for i in indices)
                or len(indices) != len(set(indices))):
            raise ValueError("Shortlist indices must be distinct, valid candidate positions")
        return self.score(query, [cand_texts[i] for i in indices], verb, guard)


    def score_windows(self, query: str, texts: list[str], verb: str | None, guard: Guard) -> Result:
        if len(texts) <= MAX_CANDIDATES:
            return self.score(query, texts, verb, guard)
        order = sorted(range(len(texts)), key=lambda i: order_key(query, texts[i]))
        windows = math.ceil(len(texts) / MAX_CANDIDATES)
        by_text: dict[str, list[float]] = {}
        for start in range(windows):
            ids = order[start::windows]
            _, rel, _ = self.score_shortlist(query, texts, ids, verb, guard)
            for i, logit in zip(ids, rel, strict=True):
                by_text.setdefault(texts[i], []).append(logit)
        return probabilities([math.fsum(by_text[c]) / len(by_text[c]) for c in texts])


def probabilities(rel: list[float]) -> Result:
    if not all(map(math.isfinite, rel)):
        raise ValueError("Non-finite relative logits")
    probs = torch.softmax(torch.tensor([0.0, *rel], dtype=torch.float32), 0)
    return probs[1:].tolist(), rel, probs[0].item()


def _confidence(features: dict[str, float], heads: dict[str, Any]) -> float:
    probability = 1.0
    for name in ("present", "winner"):
        head = heads[name]
        values = zip(head["columns"], head["center"], head["scale"], head["beta"][1:], strict=True)
        z = head["beta"][0] + sum((features[k] - mean) / scale * beta for k, mean, scale, beta in values)
        if not math.isfinite(z):
            raise ValueError("Invalid router confidence")
        probability /= 1 + math.exp(min(-z, 700))
    return probability


def route(
    query: str, texts: list[str], rel: list[float], spec: dict[str, Any], has_within: bool,
) -> tuple[list[int], float, float, bool]:
    if not rel or len(rel) != len(texts) or not all(map(math.isfinite, rel)):
        raise ValueError("Invalid first-stage scores")
    cal = spec.get("calibration", {})
    temp, floor = cal.get("temperature", 1.0), cal.get("logit_floor", 0.0)
    if temp <= 0 or not math.isfinite(temp + floor) or cal.get("lexical_weight", 0):
        raise ValueError("Routing requires score-only calibration with positive temperature")
    order = sorted(range(len(rel)), key=lambda i: (-rel[i], order_key(query, texts[i])))
    best = order[0]
    runner_up = order[1] if len(order) > 1 else None
    mx = max(rel[best], floor)
    exps = [math.exp((x - mx) / temp) for x in [*rel, floor]]
    denom = math.fsum(exps)
    probs = [x / denom for x in exps]
    weights = [math.exp((rel[i] - rel[best]) / temp) for i in order]
    m6 = math.fsum(weights[:6]) / math.fsum(weights)
    score = probs[best]
    if "heads" in spec:
        features = {
            "max_logit": rel[best], "logit_gap": rel[best] - (rel[runner_up] if runner_up is not None else 0),
            "p_none": probs[-1], "margin": probs[best] - (probs[runner_up] if runner_up is not None else 0),
            "entropy": -math.fsum(p * math.log(p) for p in probs if p),
        }
        score = _confidence(features, spec["heads"])
    keys = [(cand_role(c), cand_name(c).lower()) for c in texts]
    early = (score >= spec["threshold"] and probs[-1] < spec.get("p_none_strict_max", 0.5)
             and probs[best] >= spec.get("p_top_floor", 0.2)
             and (has_within or keys.count(keys[best]) == 1))
    return order, m6, score, early


class Cascade:
    def __init__(self, first: Any, verifier: QwenListRunner, mode: str, spec: dict[str, Any]):
        if mode not in {"k6", "m6", "full"}:
            raise ValueError(f"Unknown verification mode {mode}")
        if not 0 <= spec["threshold"] <= 1 or spec.get("k", 6) != 6 or spec.get("mass_min", 0.95) != 0.95:
            raise ValueError("Expected a probability threshold, K=6 and M6 minimum 0.95")
        self.first = first
        self.verifier = verifier
        self.mode = mode
        self.spec = spec
        self.bundle_id = f"{first.bundle_id}__{verifier.bundle_id}__{mode}"

    def predict(
        self, query: str, texts: list[str], verb: str | None, has_within: bool, guard: Guard,
    ) -> tuple[Result, dict[str, Any]]:
        output = self.first.score(query, texts, verb, guard)
        order, mass, confidence, early = route(query, texts, output[1], self.spec, has_within)
        trace = {"m6": mass, "confidence": confidence, "first_winner": order[0]}
        if early:
            return output, {**trace, "stage": "early"}
        full = self.mode == "full" or (self.mode == "m6" and mass < 0.95) or len(order) <= 6
        if full:
            result = self.verifier.score_windows(query, texts, verb, guard)
            return result, {**trace, "stage": "full"}
        ids = order[:6]
        _, shortlist, _ = self.verifier.score_shortlist(query, texts, ids, verb, guard)
        rel = [min(-1e4, min(shortlist) - 2e3)] * len(texts)
        for i, value in zip(ids, shortlist, strict=True):
            rel[i] = value
        return probabilities(rel), {**trace, "stage": "shortlist", "indices": ids}


@torch.inference_mode()
def teacher_probabilities(
    runner: QwenListRunner,
    inputs: list[tuple[str, list[str], str | None]],
    temperature: float = 1.0,
    batch_tokens: int = 8192,
) -> list[list[float]]:
    if not math.isfinite(temperature) or temperature <= 0 or batch_tokens < 1:
        raise ValueError("Teacher temperature and batch budget must be positive")
    result = [[] for _ in inputs]
    encoded = {}
    for i, (query, cands, verb) in enumerate(inputs):
        if not cands:
            result[i] = [1.0]
        elif len(cands) > MAX_CANDIDATES:
            _, rel, _ = runner.score_windows(query, cands, verb, contextlib.nullcontext)
            result[i] = torch.softmax(torch.tensor([0.0, *rel]) / temperature, dim=0).tolist()
        else:
            encoded[i] = encode_prompt(runner.tok, query, cands, verb)
    ordered = sorted(encoded, key=lambda i: len(encoded[i].ids), reverse=True)
    start = 0
    while start < len(ordered):
        width = len(encoded[ordered[start]].ids)
        indices = ordered[start:start + max(1, batch_tokens // width)]
        batch = [encoded[i] for i in indices]
        logits = runner.model.score_batch(batch).float()
        mask = logits == torch.finfo(logits.dtype).min
        probs = (logits / temperature).masked_fill(mask, -torch.inf).softmax(dim=-1).cpu()
        for i, row, dist in zip(indices, batch, probs, strict=True):
            result[i] = dist[:len(row.slots)].tolist()
        start += len(indices)
    for p, (_, cands, _) in zip(result, inputs, strict=True):
        if len(p) != len(cands) + 1 or not math.isclose(math.fsum(p), 1.0, abs_tol=1e-5):
            raise RuntimeError("Invalid teacher probability distribution")
    return result
