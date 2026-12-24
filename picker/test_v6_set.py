from __future__ import annotations

import contextlib
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import safetensors.torch as st
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForSequenceClassification, ModernBertConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prep_v5_mix
import prep_v6_data
import set_eval_dev
import train_v6_set as trainer
from candidate_norm import default_model_dir, default_train_dir
from prep_weblinx import host_keys
from set_model import build_set_model, collate_pairs, format_pairs, is_set_bundle, load_set_bundle, load_tokenizer, save_set_bundle, score_set, special_tokens
from set_serve import SetRunner, relative_scores
from v5_ckpt import load_checkpoint

ETTIN, GTE = "ettin-reranker-400m-v1", "gte-reranker-modernbert-base"
CPU = torch.device("cpu")
CANDS = ["button | Save | Shop |  | ", "button | Cancel | Shop |  | ", "link | Help | Shop |  | ", "textbox | Email | Shop |  | ", "link | Save draft | Shop |  | "]


def _tokenizer_dir() -> Path:
    return default_model_dir() / ETTIN


def _tiny_cfg(tok: Any) -> ModernBertConfig:
    return ModernBertConfig(
        vocab_size=50368, num_hidden_layers=3, hidden_size=64, intermediate_size=128, num_attention_heads=4, max_position_embeddings=512,
        global_attn_every_n_layers=3, local_attention=32, pad_token_id=int(tok.pad_token_id), cls_token_id=int(tok.cls_token_id),
        sep_token_id=int(tok.sep_token_id), bos_token_id=int(tok.cls_token_id), eos_token_id=int(tok.sep_token_id), classifier_pooling="mean", num_labels=1,
    )


def _write_models(root: Path) -> Path:
    tok = load_tokenizer(str(_tokenizer_dir()))
    torch.manual_seed(3)
    ettin, gte = root / ETTIN, root / GTE
    AutoModel.from_config(_tiny_cfg(tok)).save_pretrained(str(ettin))
    heads = {
        "2_Dense": {"linear.weight": torch.randn(64, 64) * 0.1},
        "3_LayerNorm": {"norm.weight": torch.rand(64) + 0.5, "norm.bias": torch.randn(64) * 0.1},
        "4_Dense": {"linear.weight": torch.randn(1, 64), "linear.bias": torch.tensor([0.3])},
    }
    for name, tensors in heads.items():
        (ettin / name).mkdir()
        st.save_file(tensors, str(ettin / name / "model.safetensors"))
    (ettin / "1_Pooling").mkdir()
    (ettin / "1_Pooling" / "config.json").write_text(json.dumps({"pooling_mode": "cls"}), encoding="utf-8")
    AutoModelForSequenceClassification.from_config(_tiny_cfg(tok)).save_pretrained(str(gte))
    for d in (ettin, gte):
        tok.save_pretrained(str(d))
    return root


def _row(i: int, absent: bool, bench: str = "atomic_dev", **extra: Any) -> dict[str, Any]:
    names = [f"Item {i} {w}" for w in ("Alpha", "Beta", "Gamma", "Delta", "Omega")]
    cands = [f"button | {n} |  |  | " for n in names]
    row = {
        "query": names[0], "verb": "click", "within": None, "pos": "" if absent else cands[0], "negs": cands[1:], "absent": absent, "origin": f"site{i}",
        "bench": bench, "weight": 1.0, "verb_drop": 0.1, "teacher_probs": None, "label_flag": None, "trajectory_id": f"t{i}",
    }
    return {**row, **extra}


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


@unittest.skipUnless(_tokenizer_dir().is_dir(), "tokenizer directory unavailable")
class TestV6Set(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = _write_models(Path(cls._tmp.name) / "models")
        data = Path(cls._tmp.name) / "data"
        data.mkdir()
        ties, full = [0.5, 0.5, 0.0, 0.0, 0.0], [0.1, 0.6, 0.1, 0.1, 0.05, 0.05]
        probs = lambda i: ([0.7, 0.1, 0.1, 0.05, 0.05] if i % 5 == 0 else full) if i % 3 == 0 else ties if i % 7 == 1 else None
        train = [_row(i, i % 5 == 0, "atomic", teacher_probs=probs(i), weight=2.0 if i % 2 else 0.8) for i in range(24)]
        dev = [_row(100 + i, i % 4 == 0) for i in range(8)] + [_row(200 + i, False, "mind2web_val", verb="fill") for i in range(3)]
        cls.train, cls.dev = _write_rows(data / "train.jsonl", train), _write_rows(data / "dev.jsonl", dev)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _model(self, base: str, live_head: bool = False) -> tuple[Any, Any, tuple[str, ...]]:
        torch.manual_seed(5)
        model, tok = build_set_model(str(self.root / base), base)
        if live_head:
            torch.nn.init.normal_(model.delta.weight, std=0.5)
        return model.eval(), tok, special_tokens(tok)

    def _train(self, out: Path, base: str = ETTIN, *extra: str) -> dict[str, Any]:
        args = ["--base-model", str(self.root / base), "--train-data", str(self.train), "--val-data", str(self.dev), "--out-dir", str(out), "--device", "cpu",
                "--rows-per-step", "6", "--max-batch-tokens", "400", "--logging-steps", "1", *extra]
        with contextlib.redirect_stdout(None):
            return trainer.main(args)

    def test_pretrained_heads_are_kept(self) -> None:
        model, tok, sp = self._model(GTE)
        pairs = format_pairs("Save", CANDS, sp, model.cfg)
        ref = AutoModelForSequenceClassification.from_pretrained(str(self.root / GTE), local_files_only=True).float().eval()
        enc = tok(pairs, padding=True, truncation=True, max_length=256, split_special_tokens=True, return_tensors="pt")
        chunks, restore = collate_pairs(pairs, tok, 256, pairs_per_chunk=2)
        with torch.inference_mode():
            logits, _, base = model(chunks, restore, [len(CANDS)])
            self.assertLess(float((base - ref(**enc).logits.view(-1)).abs().max()), 1e-5)
        self.assertEqual(model.cfg.pooling, "mean")
        self.assertTrue(torch.equal(logits[0, 1:], base))

        model, tok, sp = self._model(ETTIN)
        d2, ln, d4 = (st.load_file(str(self.root / ETTIN / n / "model.safetensors")) for n in ("2_Dense", "3_LayerNorm", "4_Dense"))
        with torch.inference_mode():
            cls_vec = model.encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state[:, 0]
            want = F.linear(F.layer_norm(F.gelu(F.linear(cls_vec, d2["linear.weight"])), (64,), ln["norm.weight"], ln["norm.bias"]), d4["linear.weight"], d4["linear.bias"])
            base = model(chunks, restore, [len(CANDS)])[2]
        self.assertEqual(model.cfg.pooling, "cls")
        self.assertLess(float((base - want.view(-1)).abs().max()), 1e-5)

    def test_missing_pretrained_head_fails_closed(self) -> None:
        bare = self.root.parent / "bare"
        shutil.copytree(self.root / ETTIN, bare, ignore=shutil.ignore_patterns("*_Dense", "3_LayerNorm", "1_Pooling"))
        with self.assertRaises(FileNotFoundError):
            build_set_model(str(bare), ETTIN)
        model, _ = build_set_model(str(bare), ETTIN, head_dir=self.root / ETTIN)
        self.assertEqual(model.cfg.pooling, "cls")

    def test_base_resolution_never_swaps_models(self) -> None:
        old = trainer.default_model_dir
        trainer.default_model_dir = lambda: self.root
        try:
            self.assertEqual(trainer.resolve_base(None, f"org/{GTE}"), (str(self.root / GTE), GTE, f"org/{GTE}"))
            self.assertEqual(trainer.resolve_base(None, None)[1], ETTIN)
            self.assertEqual(trainer.resolve_base(None, "org/not-local"), ("org/not-local", "not-local", "org/not-local"))
            self.assertEqual(trainer.resolve_base(self.root / GTE, None), (str(self.root / GTE), GTE, None))
            with self.assertRaises(ValueError):
                trainer.resolve_base(self.root / ETTIN, f"org/{GTE}")
            with self.assertRaises(FileNotFoundError):
                trainer.resolve_base(self.root / "missing", None)
        finally:
            trainer.default_model_dir = old

    def test_permutation_equivariance(self) -> None:
        for base in (ETTIN, GTE):
            model, tok, sp = self._model(base, live_head=True)
            ref = score_set(model, "Save", CANDS, tok, sp, CPU, verb="click")
            self.assertGreater(max(ref) - min(ref), 1e-2)
            for seed in range(4):
                perm = random.Random(seed).sample(range(len(CANDS)), len(CANDS))
                got = score_set(model, "Save", [CANDS[i] for i in perm], tok, sp, CPU, verb="click")
                self.assertLess(max(abs(got[k] - ref[i]) for k, i in enumerate(perm)), 1e-4)

    def test_batched_rows_match_single_rows(self) -> None:
        model, tok, sp = self._model(ETTIN, live_head=True)
        items = [("Save", CANDS, None, "click"), ("Email", CANDS[2:], "Shop", "fill"), ("Help", CANDS[:3], None, None)]
        with torch.inference_mode():
            logits, _, sizes, _ = trainer.forward_rows(model, items, tok, sp, CPU, 4)
        for i, (q, c, w, v) in enumerate(items):
            one = score_set(model, q, c, tok, sp, CPU, within=w, verb=v)
            many = [float(x) for x in logits[i, 1 : sizes[i] + 1] - logits[i, 0]]
            self.assertLess(max(abs(a - b) for a, b in zip(one, many)), 1e-4)

    def test_loss_matches_manual_soft_cross_entropy(self) -> None:
        logits = torch.tensor([[0.2, 2.0, -1.0, 0.5], [1.5, 0.3, -1e4, -1e4]])
        base = torch.tensor([1.0, -2.0, 0.5, 0.7])
        got = trainer.set_loss(logits, base, [3, 1], [[0.0, 0.5, 0.0, 0.5], [1.0, 0.0]], [None, None], [2.0, 1.0], 0.15)
        lp0, lp1 = torch.log_softmax(logits[0], 0), torch.log_softmax(logits[1, :2], 0)
        bce0 = (F.softplus(-base[[0, 2]]).mean() + F.softplus(base[[1]]).mean()) / 2
        want = 2.0 * (-(0.5 * lp0[1] + 0.5 * lp0[3]) + 0.15 * bce0) + (-lp1[0] + 0.15 * F.softplus(base[3]))
        self.assertAlmostEqual(float(got), float(want), places=5)

    def test_loss_for_a_list_of_one(self) -> None:
        for teacher, share in ((None, 0.0), ([0.3, 0.7], 0.7)):
            logits = torch.tensor([[0.4, 1.1]], requires_grad=True)
            base = torch.tensor([0.6], requires_grad=True)
            got = trainer.set_loss(logits, base, [1], [[0.0, 1.0]], [teacher], [1.5], 0.15, teacher_weight=0.7)
            lp = torch.log_softmax(logits[0], 0)
            soft = -(0.3 * lp[0] + 0.7 * lp[1])
            want = 1.5 * (-(1.0 - share) * lp[1] + share * soft + 0.15 * F.softplus(-base[0]))
            self.assertAlmostEqual(got.item(), want.item(), places=5)
            got.backward()
            self.assertTrue(float(logits.grad[0, 1]) < 0.0 < float(logits.grad[0, 0]) and float(base.grad[0]) < 0.0)
        long = (torch.tensor([[0.2, 2.0, -1.0, 0.5]]), torch.tensor([1.0, -2.0, 0.5]), [3], [[0.0, 1.0, 0.0, 0.0]], [None], [2.0], 0.15)
        lone = (torch.tensor([[0.4, 1.1]]), torch.tensor([0.6]), [1], [[0.0, 1.0]], [None], [1.5], 0.15)
        padded = torch.cat([long[0], torch.tensor([[0.4, 1.1, -1e4, -1e4]])])
        both = trainer.set_loss(padded, torch.cat([long[1], lone[1]]), [3, 1], [*long[3], *lone[3]], [None, None], [2.0, 1.5], 0.15)
        self.assertAlmostEqual(float(both), float(trainer.set_loss(*long)) + float(trainer.set_loss(*lone)), places=5)

    def test_training_on_lists_of_one(self) -> None:
        lone = [_row(300 + i, False, "atomic", negs=[], teacher_probs=[0.2, 0.8] if i % 2 else None) for i in range(6)]
        mixed = [*lone, *(_row(320 + i, i % 2 == 0, "atomic") for i in range(4)), _row(330, True, "atomic", negs=["button | Other |  |  | "])]
        for row in lone:
            cands, label, teacher, _ = trainer.augment(row, random.Random(0), 0.9)
            self.assertEqual((cands, label, teacher), ([row["pos"]], [0.0, 1.0], row["teacher_probs"]))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dev = _write_rows(root / "dev.jsonl", [_row(340, False, negs=[]), _row(341, True, negs=["link | Other |  |  | "]), _row(342, False)])
            sizes: list[list[int]] = []
            real = trainer.set_loss

            def spy(logits: Any, base: Any, sizes_: list[int], *a: Any, **k: Any) -> Any:
                sizes.append(list(sizes_))
                return real(logits, base, sizes_, *a, **k)

            trainer.set_loss = spy
            try:
                for name, rows in (("mixed", mixed), ("lone", lone)):
                    path = _write_rows(root / f"{name}.jsonl", rows)
                    summary = self._train(root / name, ETTIN, "--full-ft", "--epochs", "1", "--train-data", str(path), "--val-data", str(dev))
                    self.assertEqual((summary["opt_steps"], summary["teacher_rows"]), (math.ceil(len(rows) / 6), 3))
                    self.assertEqual((summary["buckets"]["atomic_dev"]["present_n"], summary["buckets"]["atomic_dev"]["absent_n"]), (2, 1))
            finally:
                trainer.set_loss = real
            self.assertTrue(any(set(x) == {1} for x in sizes) and any({1, 5} <= set(x) for x in sizes))
            loaded, tok, sp, _ = load_set_bundle(root / "mixed" / "bundle", self.root)
            one = score_set(loaded, "Save", CANDS[:1], tok, sp, CPU, verb="click")
            scores, rel, p_none = SetRunner(root / "mixed" / "bundle", self.root, "cpu", use_gpu=False).score("Save", CANDS[:1], "click", contextlib.nullcontext)
            self.assertEqual((len(one), len(scores), len(rel)), (1, 1, 1))
            self.assertAlmostEqual(one[0], rel[0], places=4)
            self.assertAlmostEqual(scores[0] + p_none, 1.0, places=5)
            bad = _write_rows(root / "bad.jsonl", [*mixed, _row(350, True, "atomic", negs=[])])
            with self.assertRaises(ValueError):
                self._train(root / "bad", ETTIN, "--full-ft", "--max-steps", "1", "--train-data", str(bad))

    def test_teacher_probs_contract(self) -> None:
        present, absent = _row(1, False), _row(2, True)
        full = [0.2, 0.5, 0.1, 0.1, 0.05, 0.05]
        self.assertEqual(trainer.row_targets(present), ([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], None))
        self.assertEqual(trainer.row_targets(absent), ([1.0, 0.0, 0.0, 0.0, 0.0], None))
        label, teacher = trainer.row_targets({**present, "teacher_probs": full})
        self.assertEqual(label[1], 1.0)
        self.assertAlmostEqual(teacher[0], 0.2)
        label, teacher = trainer.row_targets({**present, "teacher_probs": [0.5, 0.5, 0.0, 0.0, 0.0]})
        self.assertEqual((label[:3], teacher), ([0.0, 0.5, 0.5], None))
        label, teacher = trainer.row_targets({**present, "teacher_probs": full, "label_probs": [0.5, 0.5, 0.0, 0.0, 0.0]})
        self.assertEqual((label[1:3], round(sum(teacher), 6)), ([0.5, 0.5], 1.0))
        self.assertEqual(trainer.row_targets({**absent, "teacher_probs": [0.9, 0.1, 0.0, 0.0, 0.0]})[0][0], 1.0)
        for bad in ([0.5, 0.5], [0.2] * 7, [0.0] * 6, [-0.1, 0.5, 0.2, 0.2, 0.1, 0.1], [float("nan"), 0.5, 0.2, 0.1, 0.1, 0.1]):
            with self.assertRaises(ValueError):
                trainer.row_targets({**present, "teacher_probs": bad})
        with self.assertRaises(ValueError):
            trainer.row_targets({**absent, "teacher_probs": [0.5, 0.5, 0.0, 0.0]})

    def test_distillation_targets_the_teacher_and_keeps_label_positives(self) -> None:
        teacher = [0.2, 0.5, 0.1, 0.2]
        for temp in (1.0, 2.0):
            logits = torch.log(torch.tensor([teacher])).requires_grad_(True)
            base = torch.zeros(3, requires_grad=True)
            loss = trainer.set_loss(logits, base, [3], [[0.0, 1.0, 0.0, 0.0]], [teacher], [1.0], 0.15, teacher_weight=1.0, temp=temp)
            loss.backward()
            self.assertLess(float(logits.grad.abs().max()), 1e-6)
            self.assertLess(float(base.grad[0]), 0.0)
            self.assertGreater(float(base.grad[1:].min()), 0.0)
        row = _row(1, False, teacher_probs=[0.2, 0.5, 0.1, 0.1, 0.05, 0.05])
        row["negs"] = row["negs"] + [f"link | Extra {k} |  |  | " for k in range(8)]
        row["teacher_probs"] = [0.2, 0.5, *([0.3 / 12] * 12)]
        sizes = set()
        for seed in range(12):
            cands, label, soft, _ = trainer.augment(row, random.Random(seed), 0.5)
            sizes.add(len(cands))
            self.assertEqual((len(label), len(soft)), (len(cands) + 1, len(cands) + 1))
            self.assertAlmostEqual(sum(soft), 1.0, places=6)
            self.assertEqual(label.index(1.0), 1 + cands.index(row["pos"]))
            self.assertAlmostEqual(soft[label.index(1.0)] / soft[0], 2.5, places=5)
        self.assertGreater(len(sizes), 1)

    def test_train_save_reload_parity(self) -> None:
        for base in (ETTIN, GTE):
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "run"
                summary = self._train(out, base, "--full-ft", "--max-steps", "1")
                self.assertEqual((summary["opt_steps"], summary["teacher_rows"], summary["fp32_fallbacks"]), (1, 8, 0))
                loaded, tok, sp, _ = load_set_bundle(out / "bundle", self.root)
                live, _, _ = self._model(base)
                before = score_set(live, "Save", CANDS, tok, sp, CPU, verb="click")
                load_checkpoint(out / "checkpoint-best", live)
                a = score_set(live.eval(), "Save", CANDS, tok, sp, CPU, verb="click")
                b = score_set(loaded, "Save", CANDS, tok, sp, CPU, verb="click")
                self.assertLess(max(abs(x - y) for x, y in zip(a, b)), 1e-5)
                self.assertGreater(max(abs(x - y) for x, y in zip(before, a)), 1e-6)
                self.assertTrue((out / "DONE").is_file())

    def test_resume_reproduces_uninterrupted_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            full, part = Path(td) / "full", Path(td) / "part"
            common = ("--full-ft", "--max-steps", "6", "--eval-frac", "0.5", "--patience", "99")
            self._train(full, ETTIN, *common)
            shutil.copytree(full, part, ignore=lambda d, names: [n for n in names if n in ("bundle", "DONE", "checkpoint-6")])
            self._train(part, ETTIN, *common, "--resume-from", str(part / "checkpoint-4"))
            a, b = (torch.load(d / "checkpoint-6" / "state.pt", map_location="cpu", weights_only=False) for d in (full, part))
            self.assertEqual(a["step"], b["step"])
            self.assertLess(max(float((a["model"][k] - b["model"][k]).abs().max()) for k in a["model"]), 1e-7)
            shadows = a["extra"]["ema"]["shadow"], b["extra"]["ema"]["shadow"]
            self.assertLess(max(float((shadows[0][k] - shadows[1][k]).abs().max()) for k in shadows[0]), 1e-7)

    def test_lora_merge_parity(self) -> None:
        model, tok, sp = self._model(ETTIN, live_head=True)
        trainer.attach_lora(model, r=4, alpha=8.0)
        for name, p in model.named_parameters():
            if name.endswith("lora_B"):
                torch.nn.init.normal_(p, std=0.05)
        self.assertFalse(any(p.requires_grad for n, p in model.named_parameters() if n.startswith("encoder.") and ".lora_" not in n))
        a = score_set(model, "Save", CANDS, tok, sp, CPU, verb="click")
        trainer.merge_lora(model)
        self.assertFalse(any(".lora_" in k or ".base." in k for k in model.state_dict()))
        b = score_set(model, "Save", CANDS, tok, sp, CPU, verb="click")
        self.assertLess(max(abs(x - y) for x, y in zip(a, b)), 1e-4)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "lora"
            self._train(out, ETTIN, "--lora-r", "4", "--max-steps", "1")
            loaded, _, _, _ = load_set_bundle(out / "bundle", self.root)
            self.assertEqual(len(score_set(loaded, "Save", CANDS, tok, sp, CPU)), len(CANDS))

    def test_dev_scoring_is_full_list_and_rejects_excluded_origin(self) -> None:
        model, tok, sp = self._model(ETTIN)
        dev = trainer.load_rows(self.dev)
        lens = trainer.pair_lengths(dev, tok, sp, model.cfg)
        seen: list[int] = []
        real = set_eval_dev.forward_rows

        def spy(m: Any, items: Any, *a: Any) -> Any:
            seen.extend(len(c) for _, c, _, _ in items)
            return real(m, items, *a)

        set_eval_dev.forward_rows = spy
        try:
            vm = trainer.evaluate_dev(model, dev, lens, tok, sp, CPU, contextlib.nullcontext, 400, 8)
        finally:
            set_eval_dev.forward_rows = real
        self.assertEqual(sorted(seen), sorted(len(trainer.row_cands(r)) for r in dev))
        self.assertEqual(set(vm["buckets"]), {"atomic_dev", "mind2web_val"})
        self.assertEqual(vm["buckets"]["mind2web_val"]["top1_role_filtered"], 0.0)
        with self.assertRaises(ValueError):
            trainer.evaluate_dev(model, [*dev, _row(9, False, "mind2web_val", origin="imdb")], lens, tok, sp, CPU, contextlib.nullcontext, 400, 8)

    def test_dev_eval_retries_nonfinite_batch_in_fp32(self) -> None:
        model, tok, sp = self._model(ETTIN)
        dev = trainer.load_rows(self.dev)[:2]
        lens = trainer.pair_lengths(dev, tok, sp, model.cfg)
        calls: list[bool] = []
        real = set_eval_dev.forward_rows

        def flaky(m: Any, items: Any, t: Any, s: Any, d: Any, p: Any, use_triton: bool = False, *rest: Any) -> Any:
            calls.append(use_triton)
            logits, base, sizes, n_tok = real(m, items, t, s, d, p, False, *rest)
            if len(calls) == 1:
                bad = logits.clone()
                bad[0, 0] = float("nan")
                return bad, base, sizes, n_tok
            return logits, base, sizes, n_tok

        set_eval_dev.forward_rows = flaky
        try:
            vm = trainer.evaluate_dev(model, dev, lens, tok, sp, CPU, contextlib.nullcontext, 400, 8, use_triton=True)
        finally:
            set_eval_dev.forward_rows = real
        self.assertEqual(calls, [True, False])
        self.assertEqual(vm["val_n"], 2)

    def test_dev_eval_fails_closed_when_fp32_retry_is_nonfinite(self) -> None:
        model, tok, sp = self._model(ETTIN)
        dev = trainer.load_rows(self.dev)[:2]
        lens = trainer.pair_lengths(dev, tok, sp, model.cfg)
        calls: list[bool] = []
        real = set_eval_dev.forward_rows

        def always_bad(m: Any, items: Any, t: Any, s: Any, d: Any, p: Any, use_triton: bool = False, *rest: Any) -> Any:
            calls.append(use_triton)
            logits, base, sizes, n_tok = real(m, items, t, s, d, p, False, *rest)
            bad = logits.clone()
            bad[0, 0] = float("inf")
            return bad, base, sizes, n_tok

        set_eval_dev.forward_rows = always_bad
        try:
            with self.assertRaisesRegex(RuntimeError, "non-finite logits during dev evaluation"):
                trainer.evaluate_dev(model, dev, lens, tok, sp, CPU, contextlib.nullcontext, 400, 8, use_triton=True)
        finally:
            set_eval_dev.forward_rows = real
        self.assertEqual(calls, [True, False])

    def test_micro_batches_respect_the_token_ceiling(self) -> None:
        rng = random.Random(0)
        lens = [sorted(rng.randint(8, 250) for _ in range(rng.randint(3, 25))) for _ in range(300)]
        plan = trainer.plan_epoch(lens, 32, 7000, 16, seed=1, epoch=0)
        self.assertEqual(sorted(i for step in plan for micro in step for i in micro), list(range(300)))
        self.assertEqual([sum(map(len, step)) for step in plan[:-1]], [32] * (len(plan) - 1))
        for micro in (m for step in plan for m in step):
            pairs = sorted(x for i in micro for x in lens[i])
            real = sum(len(pairs[s : s + 16]) * pairs[s : s + 16][-1] for s in range(0, len(pairs), 16))
            self.assertLessEqual(real, 7000)

    def test_runner_logit_contract(self) -> None:
        model, _, _ = self._model(GTE, live_head=True)
        with tempfile.TemporaryDirectory() as td:
            bdir = save_set_bundle(Path(td) / "gte-set-b", model, {"val_n": 2})
            self.assertTrue(is_set_bundle(bdir))
            runner = SetRunner(bdir, self.root, "cpu", use_gpu=False)
            self.assertEqual((runner.bundle_id, runner.model_name, runner.bundle_mode), ("gte-set-b", "gte-149m-set", "set"))
            scores, rel, p_none = runner.score("Save", CANDS, "click", contextlib.nullcontext)
            denom = 1.0 + sum(math.exp(x) for x in rel)
            self.assertAlmostEqual(p_none, 1.0 / denom, places=5)
            for s, x in zip(scores, rel):
                self.assertAlmostEqual(s, math.exp(x) / denom, places=5)
            split = SetRunner(bdir, self.root, "cpu", use_gpu=False, pairs_per_chunk=2).score("Save", CANDS, "click", contextlib.nullcontext)
            self.assertLess(max(abs(a - b) for a, b in zip(rel, split[1])), 1e-4)
            self.assertEqual(runner.score("Save", [], "click", contextlib.nullcontext), ([], [], 1.0))
        self.assertEqual(relative_scores([1.0, 3.0, 0.5])[1], [2.0, -0.5])

    def test_rust_adopt_and_tamper(self) -> None:
        binary = shutil.which("pertinax")
        if binary is None:
            self.skipTest("pertinax binary unavailable")
        model, _, _ = self._model(ETTIN)
        with tempfile.TemporaryDirectory() as td:
            bdir = save_set_bundle(Path(td) / "ettin-set-b", model, {"val_n": 3, "val_macro_top1": 0.5})
            cmd = [binary, "bundle", "adopt", str(bdir), "--bundles"]
            good = subprocess.run([*cmd, str(Path(td) / "store")], capture_output=True, text=True, timeout=60)
            self.assertEqual(good.returncode, 0, good.stderr)
            out = json.loads(good.stdout)
            self.assertEqual(out["adopted"], "ettin-set-b")
            self.assertEqual(out["verified_sha256"], hashlib.sha256((bdir / "weights" / "model.safetensors").read_bytes()).hexdigest())
            with open(bdir / "weights" / "model.safetensors", "ab") as f:
                f.write(b"\0")
            bad = subprocess.run([*cmd, str(Path(td) / "store2")], capture_output=True, text=True, timeout=60)
            self.assertNotEqual(bad.returncode, 0)
            with self.assertRaises(ValueError):
                load_set_bundle(bdir, self.root)


class TestV6Data(unittest.TestCase):
    def test_loader_accepts_a_list_of_one_and_rejects_broken_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "rows.jsonl"
            good = [_row(1, False, negs=[]), _row(2, False), _row(3, True), _row(4, True, negs=["link | Help |  |  | "])]
            rows = prep_v6_data.load_rows(_write_rows(path, good))
            self.assertEqual(rows, good)
            self.assertEqual(prep_v6_data.row_cands(rows[0]), [good[0]["pos"]])
            self.assertEqual(prep_v6_data.row_targets(rows[0]), ([0.0, 1.0], None))
            self.assertEqual(prep_v6_data.row_targets({**rows[0], "teacher_probs": [0.25, 0.75]}), ([0.0, 1.0], [0.25, 0.75]))
            no_negs, no_flag = _row(5, False), _row(6, False)
            del no_negs["negs"], no_flag["absent"]
            broken = {
                "absent row without candidates": _row(7, True, negs=[]), "present row without a gold": _row(8, False, pos=""),
                "present row without a gold or negatives": _row(9, False, pos="", negs=[]), "null negatives": _row(10, False, negs=None),
                "missing negatives": no_negs, "missing absent flag": no_flag, "null absent flag": {**_row(11, False), "absent": None},
            }
            for name, row in broken.items():
                with self.subTest(name), self.assertRaises(ValueError):
                    prep_v6_data.load_rows(_write_rows(path, [*good, row]))
            with self.assertRaises(ValueError):
                prep_v6_data.load_rows(_write_rows(path, []))

    def test_clean_filter_is_the_certify_filter(self) -> None:
        self.assertIs(prep_v6_data.clean_atomic_split, prep_v5_mix._build_certify_v2_clean)

    def test_desktop_label_rule(self) -> None:
        cell = "table-cell | {} | libreoffice_calc |  | "
        flag = lambda q, pos, origin="libreoffice_calc": prep_v6_data.desktop_label_flag({"query": q, "pos": pos, "origin": origin})
        self.assertEqual(flag("Click the OK button to apply the validation.", cell.format("N24")), "grid_cell_for_other_target")
        self.assertEqual(flag("Click cell C11 to select it.", cell.format("C12")), "grid_cell_address_conflict")
        self.assertIsNone(flag("Click on cell A1 to start entering data.", cell.format("A1")))
        self.assertIsNone(flag("Click on the column B header to select the entire column.", cell.format("B1")))
        self.assertEqual(flag('Click the "Export As..." menu item.', "check-box | Sample average | gimp |  | ", "gimp"), "named_control_not_in_gold")
        self.assertIsNone(flag('Click the search box and type "environment".', "entry | Search | vs_code |  | ", "vs_code"))
        self.assertIsNone(flag('Click the "Comments: Use Relative Time" checkbox.', "check-box | comments.useRelativeTime | vs_code |  | ", "vs_code"))

    def test_canonical_files_are_leak_free(self) -> None:
        norm = default_train_dir() / "normalized"
        path = norm / "v6a_manifest.json"
        if not path.is_file():
            self.skipTest("v6a_manifest.json not generated")
        m = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(set(m["audit"].values()), {0})
        for name, sha in m["sha256"].items():
            self.assertEqual(hashlib.sha256((norm / name).read_bytes()).hexdigest(), sha, name)
        train, dev = trainer.load_rows(norm / "v6a_train.jsonl"), trainer.load_rows(norm / "v6_dev_val.jsonl")
        self.assertEqual((len(train), len(dev)), (m["train_total"], m["dev_total"]))
        self.assertEqual({r["bench"] for r in dev}, set(prep_v6_data.DEV_BUCKETS))
        self.assertFalse(any(r["origin"] == "imdb" for r in dev))
        web = lambda rows: {h for r in rows if r["bench"] not in ("ubuntu", "ubuntu_val") for h in host_keys(str(r["origin"] or ""))}
        traj = lambda rows: {r["trajectory_id"] for r in rows if r["trajectory_id"]}
        self.assertFalse(web(train) & web(dev))
        self.assertFalse(traj(train) & traj(dev))
        for r in train:
            self.assertEqual(list(r), m["row_keys"])
            label, teacher = trainer.row_targets(r)
            self.assertAlmostEqual(sum(label), 1.0, places=6)
            self.assertIsNone(teacher)
        for audit in m["train_absent_audit"].values():
            self.assertLess(abs(audit["length_auroc"] - 0.5), 0.05)
            self.assertEqual(audit["absent_rows_with_role_unseen_for_verb"], 0)

    def test_fp16_safe_modernbert_preserves_padding_and_sliding_masks(self) -> None:
        from transformers import ModernBertModel
        from transformers.masking_utils import create_bidirectional_mask, create_bidirectional_sliding_window_mask
        from rocm_guard import patch_modernbert_fp16_safe

        torch.manual_seed(0)
        cfg = ModernBertConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, local_attention=4, layer_types=["full_attention", "sliding_attention"],
            pad_token_id=0, attention_dropout=0.0, mlp_dropout=0.0, embedding_dropout=0.0,
        )
        ref = ModernBertModel(cfg).eval()
        ref.config._attn_implementation = "eager"
        patched = ModernBertModel(cfg).eval()
        patched.load_state_dict(ref.state_dict())
        patch_modernbert_fp16_safe(patched)

        ids_a = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        ids_b = torch.tensor([[1, 2, 3, 4, 9, 10, 11, 12]])
        mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]])
        embeds = torch.zeros(1, 8, 32)
        self.assertIsNotNone(create_bidirectional_mask(config=patched.config, inputs_embeds=embeds, attention_mask=mask))
        self.assertIsNotNone(create_bidirectional_sliding_window_mask(config=patched.config, inputs_embeds=embeds, attention_mask=mask))

        with torch.no_grad():
            y_ref = ref(input_ids=ids_a, attention_mask=mask).last_hidden_state[:, :4]
            y_pa = patched(input_ids=ids_a, attention_mask=mask).last_hidden_state[:, :4]
            y_pb = patched(input_ids=ids_b, attention_mask=mask).last_hidden_state[:, :4]
        self.assertLess((y_pa - y_ref).abs().max().item(), 1e-4)
        self.assertLess((y_pa - y_pb).abs().max().item(), 1e-5)

        # Sliding-window-only layer with local_attention=4 (half-span=2): pos 0 must not see pos 7
        slid_cfg = ModernBertConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, local_attention=4, layer_types=["sliding_attention"],
            pad_token_id=0, attention_dropout=0.0, mlp_dropout=0.0, embedding_dropout=0.0,
        )
        slid = ModernBertModel(slid_cfg).eval()
        patch_modernbert_fp16_safe(slid)
        full_mask = torch.ones(1, 8, dtype=torch.long)
        ids_c = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 13]])
        with torch.no_grad():
            s_a = slid(input_ids=ids_a, attention_mask=full_mask).last_hidden_state[:, 0]
            s_c = slid(input_ids=ids_c, attention_mask=full_mask).last_hidden_state[:, 0]
        self.assertLess((s_a - s_c).abs().max().item(), 1e-5)

    def test_fp16_safe_qwen3_preserves_causal_mask(self) -> None:
        from transformers import Qwen3Config, Qwen3Model
        from rocm_guard import patch_qwen3_fp16_safe

        torch.manual_seed(0)
        cfg = Qwen3Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, attention_dropout=0.0,
        )
        ref = Qwen3Model(cfg).eval()
        ref.config._attn_implementation = "eager"
        patched = Qwen3Model(cfg).eval()
        patched.load_state_dict(ref.state_dict())
        patch_qwen3_fp16_safe(patched)

        ids_a = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        ids_b = torch.tensor([[1, 2, 3, 4, 9, 10, 11, 12]])
        with torch.no_grad():
            y_ref = ref(input_ids=ids_a).last_hidden_state[:, :4]
            y_pa = patched(input_ids=ids_a).last_hidden_state[:, :4]
            y_pb = patched(input_ids=ids_b).last_hidden_state[:, :4]
        self.assertLess((y_pa - y_ref).abs().max().item(), 1e-4)
        self.assertLess((y_pa - y_pb).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
