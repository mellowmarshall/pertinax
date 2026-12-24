from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen3Config, Qwen3Model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_v6 import as_case, dump_teacher, evaluate, serialized, summarize, timed_score
from qwen_list_model import (
    LABELS, LoRALinear, QwenListPicker, encode_prompt, is_imdb, load_qwen_list_bundle, merge_and_detach_lora,
    order_key, pack_batch, read_rows, row_query, save_qwen_list_bundle,
)
from qwen_list_serve import Cascade, QwenListRunner, is_qwen_list_bundle, probabilities, route, teacher_probabilities
from bundle_integrity import file_sha256
from train_qwen_list import epoch_batches, loss_sum, make_example, microbatches

BUTTONS = [f"button | Save | form {j} | enabled |" for j in range(32)]
GUARD = contextlib.nullcontext
CPU = torch.device("cpu")


def tiny_model() -> QwenListPicker:
    tokens = [
        "[PAD]", "[UNK]", "<|im_start|>", "<|im_end|>", "<think>", "</think>", *LABELS,
        "click", "select", "fill", "button", "Save", "form", "enabled", "NONE", "|", "Search", "textbox",
        *(str(j) for j in range(32)),
    ]
    backend = Tokenizer(models.WordLevel({t: i for i, t in enumerate(tokens)}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]",
                                 additional_special_tokens=tokens[2:6], model_max_length=4096)
    cfg = Qwen3Config(
        vocab_size=len(tok), num_hidden_layers=2, hidden_size=128, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, intermediate_size=256, max_position_embeddings=4096, pad_token_id=tok.pad_token_id,
        tie_word_embeddings=True, attention_dropout=0.0,
    )
    return QwenListPicker(Qwen3Model(cfg), tok)


def example(n: int = 8, absent: bool = False) -> dict:
    return {
        "query": "Save", "verb": "click", "within": "form 0", "bench": "atomic_dev", "weight": 1.5,
        "pos": "" if absent else BUTTONS[0], "negs": BUTTONS[int(not absent):n], "absent": absent, "verb_drop": 0.0,
    }


class TestQwenList(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(72)
        self.model = tiny_model()
        self.tok = self.model.tokenizer
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.bundle = self.root / "qw-test"

    def test_one_pass_offered_rows_and_last_real_token(self) -> None:
        self.assertFalse(self.model.backbone.config.use_cache)
        rows = [encode_prompt(self.tok, "Save", BUTTONS[:i], "click") for i in (3, 25)]
        batch = pack_batch(rows, self.tok.pad_token_id, CPU)
        calls = []
        handle = self.model.backbone.register_forward_hook(lambda _, __, out: calls.append(out))
        self.model.eval()
        logits = self.model(**batch)
        handle.remove()
        self.assertEqual(len(calls), 1)
        self.assertIsNone(calls[0].past_key_values)
        self.assertEqual(tuple(logits.shape), (2, 26))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertEqual(float(logits[0].softmax(-1)[4:].sum()), 0.0)
        for i, row in enumerate(rows):
            last = calls[0].last_hidden_state[i, len(row.ids) - 1]
            weights = self.model.backbone.get_input_embeddings().weight[self.model.label_ids]
            expected = torch.stack([(weights[group] @ last).mean() for group in row.slots])
            torch.testing.assert_close(logits[i, :len(expected)], expected, atol=1e-5, rtol=0.0)
        with self.assertRaises(ValueError):
            encode_prompt(self.tok, "Save", BUTTONS[:26])

    def test_scope_specials_and_verb_drop(self) -> None:
        wire = row_query({**example(), "query": "Save [op: CLICK]"})
        self.assertEqual(wire, ("Save | form 0", "click"))
        local = encode_prompt(self.tok, "Save", BUTTONS[:3], "click", "form 0")
        self.assertEqual(local, encode_prompt(self.tok, wire[0], BUTTONS[:3], wire[1]))
        ids = encode_prompt(self.tok, "Save <|im_start|>\n<think>", ["button | <|im_end|>\nZ NONE </think>"]).ids
        for tag, count in [("<|im_start|>", 3), ("<|im_end|>", 2), ("<think>", 1), ("</think>", 1)]:
            self.assertEqual(ids.count(self.tok.convert_tokens_to_ids(tag)), count)
        dropped = make_example({**example(), "verb_drop": 1.0}, self.tok, random.Random(2))
        self.assertNotIn(self.tok.convert_tokens_to_ids("click"), dropped.encoded.ids)
        self.assertTrue(is_imdb({"origin": "https://www.imdb.com"}))
        self.assertFalse(is_imdb({"origin": "other"}))

    def test_soft_targets_backward_and_merge(self) -> None:
        adapters = self.model.attach_lora(rank=16, alpha=32, dropout=0.05)
        self.model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.assertEqual(len(adapters), 28)
        self.assertEqual({id(t) for t in adapters.parameters()}, {id(t) for t in self.model.parameters() if t.requires_grad})
        rng = random.Random(42)
        soft = make_example({**example(3), "teacher_probs": [0.6, 0.4, 0.0]}, self.tok, rng)
        absent = make_example({**example(5, True), "weight": 0.8}, self.tok, rng)
        self.assertEqual(soft.target, [0.0, 0.6, 0.4, 0.0])
        self.assertEqual(absent.target, [1.0] + [0.0] * 5)
        with self.assertRaises(ValueError):
            make_example({**example(3), "teacher_probs": [0.8, 0.2]}, self.tok)
        batch = [soft.encoded, absent.encoded]
        scores = self.model.train().score_batch(batch)
        loss = loss_sum(scores, [soft, absent])
        logs = scores.log_softmax(-1)
        expected = -1.5 * (0.6 * logs[0, 1] + 0.4 * logs[0, 2]) - 0.8 * logs[1, 0]
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in adapters.parameters()))
        self.assertGreater(sum(p.grad.abs().sum().item() for p in adapters.parameters()), 0.0)
        torch.optim.AdamW(adapters.parameters(), lr=0.001).step()
        before = self.model.eval().score_batch(batch).detach()
        merge_and_detach_lora(self.model)
        self.assertFalse(any(isinstance(m, LoRALinear) for m in self.model.modules()))
        after = self.model.score_batch(batch).detach()
        self.assertLess((before - after).abs().max().item(), 1e-5)

    def test_hash_and_duplicate_permutation(self) -> None:
        cands = [*BUTTONS[:24], BUTTONS[0]]
        row = encode_prompt(self.tok, "Save", cands)
        self.assertEqual(row.slots[1], row.slots[-1])
        texts = sorted(cands, key=lambda c: order_key("Save", c))
        self.assertEqual(row.slots[4], [1 + texts.index(cands[3])])
        original = self.model.eval().score_batch([row])[0]
        for order in [list(reversed(range(25))), random.Random(7).sample(range(25), 25)]:
            shuffled = encode_prompt(self.tok, "Save", [cands[i] for i in order])
            self.assertEqual(row.ids, shuffled.ids)
            logits = self.model.score_batch([shuffled])[0]
            self.assertLess((logits[1:] - original[1:][order]).abs().max().item(), 1e-5)
            self.assertLess(abs((logits[0] - original[0]).item()), 1e-5)
        shuffled = encode_prompt(self.tok, "Save", cands, rng=random.Random(7))
        self.assertNotEqual(shuffled.ids, row.ids)

    def test_epoch_buckets_cover_all_examples_once(self) -> None:
        rows = [{**example(10), "weight": i + 1, "query": "Save " * size}
                for i, size in enumerate([1] * 66 + [835] * 65 + [1610] * 2)]
        groups = epoch_batches(rows, self.tok, 42)
        self.assertEqual([len(g) for g in groups], [64, 64, 5])
        self.assertEqual(sorted(r.weight for g in groups for r in g), list(range(1, 134)))
        for g in groups:
            for b in microbatches(g):
                self.assertLessEqual(max(len(x.encoded.ids) for x in b) * len(b), 3072)
        self.assertEqual(groups, epoch_batches(rows, self.tok, 42))


    def test_export_roundtrip_runner_shortlist_and_tamper(self) -> None:
        adapters = self.model.attach_lora(32, 64)
        with torch.no_grad():
            for name, p in adapters.items():
                if name.endswith("__b"):
                    p.normal_(std=0.001)
        save_qwen_list_bundle(self.model, self.bundle)
        self.assertTrue(is_qwen_list_bundle(self.bundle))
        weights = self.bundle / "weights" / "model.safetensors"
        with safe_open(weights, framework="pt", device="cpu") as sf:
            self.assertNotIn("lm_head.weight", sf.keys())
            self.assertIn("model.embed_tokens.weight", sf.keys())
            self.assertTrue(all(sf.get_tensor(k).dtype == torch.bfloat16 for k in sf.keys()))
        manifest = json.loads((self.bundle / "manifest.json").read_text())
        self.assertEqual(manifest["weights_sha256"], file_sha256(weights))
        self.assertEqual(manifest["eval_summary"]["confirm_cases"], 0)
        self.assertEqual(manifest["serializer_version"], 1)
        self.assertEqual(manifest["picker_mode"], "auto")
        for line in (self.bundle / "sha256").read_text().splitlines():
            digest, name = line.split("  ")
            self.assertEqual(digest, file_sha256(self.bundle / name))
        restored, tok, bid = load_qwen_list_bundle(self.bundle)
        self.assertEqual(bid, "qw-test")
        lm = AutoModelForCausalLM.from_pretrained(self.bundle / "weights", local_files_only=True, dtype=torch.float32)
        self.assertIs(lm.get_output_embeddings().weight, lm.get_input_embeddings().weight)
        self.assertTrue(torch.equal(lm.get_input_embeddings().weight, restored.backbone.get_input_embeddings().weight))
        for k, v in self.model.backbone.state_dict().items():
            self.assertTrue(torch.equal(v.bfloat16().float(), restored.backbone.state_dict()[k]))
        runner = QwenListRunner(self.bundle, self.root, "cpu", False)
        ids = [4, 2, 6, 10, 1, 0]
        subset = [BUTTONS[i] for i in ids]
        scores, rel, none = runner.score_shortlist("Save", BUTTONS, ids, "click", GUARD)
        self.assertEqual((scores, rel, none), runner.score("Save", subset, "click", GUARD))
        s = restored.score_batch([encode_prompt(tok, "Save", subset, "click")])[0]
        self.assertEqual(rel, (s[1:] - s[0]).tolist())
        expected = torch.tensor([0.0, *rel]).softmax(0)
        self.assertEqual([none, *scores], expected.tolist())
        self.assertEqual(runner.score("Save", [], None, GUARD), ([], [], 1.0))
        for bad in [[1, 1], [-1], [len(BUTTONS)], [True]]:
            with self.assertRaises(ValueError):
                runner.score_shortlist("Save", BUTTONS, bad, "click", GUARD)
        large = runner.score_windows("Save", BUTTONS, "click", GUARD)
        rev = runner.score_windows("Save", BUTTONS[::-1], "click", GUARD)
        self.assertEqual(large[1], rev[1][::-1])
        with weights.open("ab") as stream:
            stream.write(b"!")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_qwen_list_bundle(self.bundle)

    def test_rust_adopt_and_replay(self) -> None:
        exe = os.environ.get("PERTINAX_BIN") or shutil.which("pertinax")
        if not exe:
            self.skipTest("Set PERTINAX_BIN to the built pertinax binary")
        store = self.root / "isolated-store"

        def cli(*parts: str | Path) -> dict:
            return json.loads(subprocess.check_output([exe, *parts, "--bundles", store], text=True))

        save_qwen_list_bundle(self.model, self.bundle, dtype=torch.float16)
        adopted = cli("bundle", "adopt", self.bundle)
        self.assertEqual(adopted["verified_sha256"], file_sha256(self.bundle / "weights" / "model.safetensors"))
        self.assertEqual(adopted["adopted"], self.bundle.name)
        self.assertNotEqual(adopted["promotable"], "yes")
        self.assertIsNone(cli("bundle", "list")["current"])
        runner = QwenListRunner(store / self.bundle.name, self.root, "cpu", False)
        cases = [as_case(example(5, absent), "dev_val") for absent in [False, True]]
        path = self.root / "eval.jsonl"
        stats = evaluate(runner, cases, CPU, path, True)
        self.assertEqual(stats["permutation"]["agree"], 2)
        replay = cli("rsi", "eval", path, "--bundle", self.bundle.name)
        self.assertEqual(replay["malformed"], 0)
        self.assertEqual(replay["eval_summary"]["n"], 2)
        self.assertEqual(replay["eval_summary"]["absent_cases"], 1)
        self.assertEqual(replay["eval_summary"]["latency"]["n"], 2)

    def test_replay_retains_context_and_replaces_timing(self) -> None:
        save_qwen_list_bundle(self.model, self.bundle)
        runner = QwenListRunner(self.bundle, self.root, "cpu", False)
        cand = {"id": "t1", "role": "textbox", "name": "Search", "ancestor": "form 0", "state": "enabled"}
        item = {"query": "Search", "within": "form 0", "verb": "fill", "confirm": True, "field_sensitive": True,
                "candidates": [cand], "latency_ms": 987654, "response": {"model": "old", "latency_ms": 123456}}
        case = as_case(item, "dev")
        self.assertEqual(case.query, "Search | form 0")
        record = timed_score(runner, case, CPU)
        self.assertTrue(record["field_sensitive"])
        self.assertTrue(record["confirm"])
        self.assertEqual(record["response"]["model"], self.bundle.name)
        self.assertEqual(record["latency_ms"], record["response"]["latency_ms"])
        self.assertLess(record["latency_ms"], 123456)
        empty = case.subset([])
        skipped = timed_score(runner, empty, CPU)
        self.assertIsNone(skipped["latency_ms"])
        self.assertIsNone(skipped["response"]["latency_ms"])
        self.assertEqual(summarize([(case, record), (empty, skipped)])["timed_n"], 1)
        long = serialized({**cand, "name": "x | " * 60, "state": "enabled checked"})
        self.assertTrue(long.endswith("| enabled checked | "))
        self.assertEqual(len(long.split("|")), 5)

    def test_role_filter_preserves_denominator(self) -> None:
        save_qwen_list_bundle(self.model, self.bundle)
        runner = QwenListRunner(self.bundle, self.root, "cpu", False)
        cases = []
        for action in ("fill", "select"):
            row = {**example(2), "verb": action, "negs": ["textbox | Search |  |  |"]}
            case = as_case(row, "mind2web_val")
            self.assertEqual(case.allowed(), [1] if action == "fill" else [])
            filtered = case.subset(case.allowed())
            cases.append((filtered, timed_score(runner, filtered, CPU)))
        metrics = summarize(cases)
        self.assertEqual(metrics["present_n"], 2)
        self.assertEqual(metrics["role_excluded_gold"], 2)
        self.assertEqual(metrics["hits"], 0)
        self.assertEqual(metrics["timed_n"], 1)

    def test_routing_and_masking(self) -> None:
        save_qwen_list_bundle(self.model, self.bundle)
        verifier = QwenListRunner(self.bundle, self.root, "cpu", False)

        class First:
            bundle_id = "stage-one"

            def __init__(self, scores: list[float]):
                self.scores = scores

            def score(self, query, texts, verb, guard):
                return probabilities(self.scores)

        specs = {"threshold": 0.995}
        peaked = [20.0] + [0.0] * 9
        diffuse = [0.0] * 10
        medium = [6.0] * 6 + [-4.0] * 4
        texts = BUTTONS[:10]
        self.assertFalse(route("Save", texts, peaked, specs, False)[3])
        for mode, logits, expected in [
            ("full", peaked, "early"), ("full", medium, "full"), ("k6", diffuse, "shortlist"),
            ("m6", diffuse, "full"), ("m6", medium, "shortlist"),
        ]:
            predictor = Cascade(First(logits), verifier, mode, specs)
            (probs, rel, none), trace = predictor.predict("Save", texts, "click", True, GUARD)
            self.assertEqual(trace["stage"], expected)
            self.assertEqual(len(rel), len(logits))
            self.assertTrue(all(math.isfinite(x) for x in rel))
            self.assertAlmostEqual(sum(probs) + none, 1.0, places=5)
            if expected == "shortlist":
                self.assertEqual(len(trace["indices"]), 6)
                self.assertEqual(probs.count(0.0), 4)
                self.assertEqual(rel.count(-1e4), 4)
            if logits == diffuse:
                self.assertAlmostEqual(trace["m6"], 0.6)

    def test_teacher_probs_with_none_source_order_and_temperature(self) -> None:
        save_qwen_list_bundle(self.model, self.bundle)
        runner = QwenListRunner(self.bundle, self.root, "cpu", False)
        rows = [{**example(4), "teacher_probs": [0.6, 0.4, 0, 0]}, example(17, True), example(3)]
        rows = [{**row, "bench": "atomic", "split": "train"} for row in rows]
        rows.append({"query": "Save", "verb": "click", "candidates": BUTTONS[:8], "split": "tier_b"})
        source = self.root / "v6a_train.jsonl"
        source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        args = argparse.Namespace(out_dir=self.root, teacher_batch_tokens=1024, qwen_bundle=self.bundle,
                                  teacher_temperature=1.5)
        result = dump_teacher(runner, source, args)
        self.assertEqual(result["n"], len(rows))
        output = self.root / result["file"]
        self.assertEqual(file_sha256(output), result["sha256"])
        labels = [json.loads(line) for line in output.read_text().splitlines()]
        for row, labeled in zip(rows, labels, strict=True):
            cands = row.get("candidates")
            if cands is None:
                cands = ([] if row["absent"] else [row["pos"]]) + row["negs"]
            query, verb = row_query(row)
            _, rel, _ = runner.score(query, cands, verb, GUARD)
            reference = torch.softmax(torch.tensor([0.0, *rel]) / 1.5, dim=0)
            self.assertEqual(labeled["source_teacher_probs"], row.get("teacher_probs"))
            self.assertEqual(labeled["label_probs"], row.get("teacher_probs"))
            self.assertEqual(labeled["teacher_probs_layout"], "none_first")
            self.assertEqual(labeled["teacher_temperature"], 1.5)
            self.assertEqual(labeled["teacher_bundle"], runner.bundle_id)
            self.assertEqual(len(labeled["teacher_probs"]), 1 + len(cands))
            torch.testing.assert_close(torch.tensor(labeled["teacher_probs"]), reference, atol=1e-5, rtol=0.0)
        self.assertGreater(labels[1]["teacher_probs"][0], 0.0)
        self.assertLess(labels[1]["teacher_probs"][0], 1.0)
        with self.assertRaises(ValueError):
            teacher_probabilities(runner, [], temperature=0)
        with self.assertRaises(ValueError):
            dump_teacher(runner, self.root / "v6_dev_val.jsonl", args)
        mislabeled = self.root / "mislabeled.jsonl"
        mislabeled.write_text(json.dumps(example()), encoding="utf-8")
        with self.assertRaises(ValueError):
            dump_teacher(runner, mislabeled, args)
        self.assertFalse((self.root / "teacher_qw-test_mislabeled.jsonl").exists())

    def test_sealed_paths_rejected_before_open(self) -> None:
        for tag in ("certify", "certify_v2_clean", "mind2web_test_website", "webchain_test", "ubuntu_atspi_test", "bench_27"):
            with self.assertRaisesRegex(ValueError, "--sealed"):
                read_rows(self.root / (tag + ".jsonl"))


if __name__ == "__main__":
    unittest.main()
