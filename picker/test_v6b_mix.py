from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest import mock

import safetensors
import safetensors.torch as st
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v6
import prep_v6b_mix as mix
import train_v6_set as trainer
from candidate_norm import default_train_dir
from prep_v6_data import DEV_BUCKETS, RIVAL_FLAG, ROW_KEYS, _read_field, load_rows, norm_name, rival_label_flag, row_cands, row_targets, sealed_web_hosts, zero_leak_audit
from prep_weblinx import host_keys
from set_eval_dev import coverage_at_risk, dev_metrics
from set_model import build_set_model, save_set_bundle
from set_serve import SetRunner
from test_v6_set import ETTIN, _tokenizer_dir, _write_models, _write_rows
from v5_format import compute_auroc

NORM = default_train_dir() / "normalized"
WAVE1 = default_train_dir() / "runs-v6"
GTE_RUN = "gte149m-set-v6a-full-s42"
CPU = torch.device("cpu")


def _src(bench: str, cands: list[str], ties: list[float] | None = None, verb: str = "click", **extra: Any) -> dict[str, Any]:
    row = {**dict.fromkeys(ROW_KEYS), "query": "Save", "verb": verb, "pos": cands[0], "negs": cands[1:], "absent": False, "origin": "shop", "bench": bench, "weight": 9.0, "verb_drop": 0.1, "split": "train"}
    return {**row, "teacher_probs": ties, "role": cands[0].split("|")[0].strip(), **extra}


def _name(cand: str) -> str:
    return norm_name(cand.split("|")[1])


def _role(cand: str) -> str:
    return cand.split("|")[0].strip().lower()


def _expected_weight(source: str, row: dict[str, Any]) -> float:
    form = row["verb"] in ("fill", "select")
    if source == "actions":
        return 0.3
    if source == "tierb":
        return 1.0 if form else 0.25
    if row["bench"] == "atomic":
        return 2.0 if form else 1.5
    return {"m2w_goal": 0.7, "webchain": 1.0, "ubuntu": 2.0, "weblinx": 1.5, "helium": 2.0}[row["bench"]]


class TestMixRules(unittest.TestCase):
    def test_weight_table(self) -> None:
        save, other = "button | Save |  |  |", "link | Help |  |  |"
        for bench in ("atomic", "m2w_goal", "webchain", "ubuntu", "weblinx", "helium"):
            for verb in ("click", "fill", "select"):
                self.assertEqual(mix.mix_row("v6a", _src(bench, [save, other], verb=verb))["weight"], _expected_weight("v6a", {"bench": bench, "verb": verb}))
        for source in ("tierb", "actions"):
            for verb in ("click", "fill", "select"):
                self.assertEqual(mix.mix_row(source, _src("tierb_atomic", [save, other], verb=verb))["weight"], _expected_weight(source, {"verb": verb}))
        with self.assertRaises(KeyError):
            mix.mix_row("v6a", _src("unknown", [save, other]))

    def test_nameless_golds_are_removed(self) -> None:
        bare, save, link = "textbox |  | form |  | x", "button | Save |  |  |", "link | Save |  |  |"
        self.assertIsNone(mix.mix_row("v6a", _src("atomic", [bare, save])))
        self.assertIsNone(mix.mix_row("actions", _src("tierb_action_goal", ["button | > |  |  |", save])))
        row = mix.mix_row("actions", _src("tierb_action_goal", [save, bare, link, "link | Help |  |  |"], label_probs=[0.333333, 0.333333, 0.333333, 0.0]))
        self.assertEqual((row["pos"], row["negs"], row["teacher_probs"]), (save, [link, "link | Help |  |  |"], [0.65, 0.35, 0.0]))
        kept = mix.mix_row("v6a", _src("atomic", [save, bare]))
        self.assertEqual((kept["negs"], kept["teacher_probs"]), ([bare], None))
        absent = mix.mix_row("v6a", _src("atomic", ["", bare, save], absent=True) | {"pos": "", "negs": [bare, save]})
        self.assertEqual((absent["absent"], absent["negs"]), (True, [bare, save]))

    def test_other_role_mass_is_a_quarter_for_v6a_atomic_only(self) -> None:
        cands = ["button | Save |  |  |", "link | Save |  |  |", "button | Save | Menu |  |", "link | Help |  |  |"]
        ties = [1 / 2.4, 0.4 / 2.4, 1 / 2.4, 0.0]
        self.assertEqual(mix.mix_row("v6a", _src("atomic", cands, ties))["teacher_probs"], [round(x / 2.25, 6) for x in (1.0, 0.25, 1.0, 0.0)])
        for bench in ("ubuntu", "helium", "webchain"):
            self.assertEqual(mix.mix_row("v6a", _src(bench, cands, ties))["teacher_probs"], [round(x, 6) for x in ties])
        nested = mix.mix_row("v6a", _src("atomic", ["button | Save draft |  |  |", "link | Save |  |  |"], [0.5, 0.5]))
        self.assertEqual(nested["teacher_probs"], [0.5, 0.5])

    def test_two_gold_role_shares(self) -> None:
        table = {("button", "tab"): 0.87, ("button", "menuitem"): 0.86, ("button", "option"): 0.73, ("button", "link"): 0.65, ("link", "tab"): 0.76, ("link", "option"): 0.73, ("link", "menuitem"): 0.63, ("checkbox", "gridcell"): 0.89}
        self.assertEqual(mix.ROLE_SHARE, table)
        for source in ("tierb", "actions"):
            for (strong, weak), share in table.items():
                a, b, c = (f"{r} | Save |  |  |" for r in (strong, weak, "row"))
                for golds in ([a, b], [b, a]):
                    row = mix.mix_row(source, _src("tierb_atomic", [*golds, c], label_probs=[0.5, 0.5, 0.0]))
                    self.assertEqual((row["pos"], row["negs"], row["role"]), (a, [b, c], strong))
                    self.assertEqual(row["teacher_probs"], [share, round(1 - share, 6), 0.0])
                    self.assertEqual(row_targets(row), ([0.0, share, row["teacher_probs"][1], 0.0], None))
        for golds, probs in ((["button | Save |  |  |", "checkbox | Save |  |  |"], [0.5, 0.5]), (["link | Save | A |  |", "link | Save | B |  |"], [0.5, 0.5]), (["button | Save |  |  |", "tab | Save |  |  |", "link | Save |  |  |"], [0.333333] * 3)):
            self.assertEqual(mix.mix_row("tierb", _src("tierb_atomic", golds, label_probs=probs))["teacher_probs"], probs)

    def test_rival_flag(self) -> None:
        flag = lambda query, *cands, **extra: rival_label_flag({"query": query, "pos": cands[0], "negs": list(cands[1:]), "absent": False, **extra})
        self.assertEqual(flag("Search", "searchbox | Where to? Search |  |  |", "searchbox | search |  |  |"), RIVAL_FLAG)
        self.assertIsNone(flag("Search", "searchbox | Search |  |  |", "button | Search |  |  |"))
        self.assertIsNone(flag("Search", "searchbox | Where to? |  |  |", "button | Search all |  |  |"))
        self.assertIsNone(flag("\u2605", "option | 4.5 and up |  |  |", "button |  |  |  |"))
        self.assertIsNone(flag("Search", "", "button | Search |  |  |", absent=True))


class TestDevMetrics(unittest.TestCase):
    def _rows(self) -> tuple[list[dict[str, Any]], list[list[float]]]:
        rows, rel = [], []

        def add(bench: str, n: int, scores: list[float], absent: bool = False, flag: str | None = None) -> None:
            cands = ["button | Save |  |  |", "link | Help |  |  |"]
            rows.extend({"bench": bench, "query": "Save", "verb": "click", "pos": "" if absent else cands[0], "negs": cands if absent else cands[1:], "absent": absent, "label_flag": flag, "origin": "shop"} for _ in range(n))
            rel.extend([list(scores)] * n)

        add("atomic_dev", 60, [6.0, 0.0])
        add("atomic_dev", 2, [0.0, 9.0], flag=RIVAL_FLAG)
        add("atomic_dev", 10, [-3.0, -4.0], absent=True)
        add("atomic_fit", 37, [5.0, 0.0])
        add("atomic_fit", 3, [0.0, 7.0])
        add("atomic_fit", 10, [1.0, 0.0], absent=True)
        add("ubuntu_val", 8, [3.0, 0.0])
        add("ubuntu_val", 4, [0.0, 3.0], flag="grid_cell_for_other_target")
        add("ubuntu_val", 4, [4.0, 0.0], absent=True)
        add("mind2web_val", 3, [2.0, 0.0])
        add("mind2web_val", 1, [0.0, 2.0])
        return rows, rel

    def test_s_is_macro_plus_coverage_plus_auroc(self) -> None:
        rows, rel = self._rows()
        m = dev_metrics(rows, rel)
        self.assertEqual({b: (d["hits"], d["present_n"]) for b, d in m["buckets"].items()}, {"atomic_dev": (60, 62), "atomic_fit": (37, 40), "ubuntu_val": (8, 8), "mind2web_val": (3, 4)})
        self.assertEqual(m["val_macro_top1"], round((round(60 / 62, 4) + 1.0 + 0.75) / 3, 4))
        clean = [(r, s) for r, s in zip(rows, rel) if r["bench"].startswith("atomic") and not r["label_flag"]]
        conf = lambda s: torch.softmax(torch.tensor([0.0, *s]), 0)[1:].max().item()
        items = [(conf(s), not r["absent"] and s[0] > s[1], not r["absent"]) for r, s in clean]
        by_hand = [coverage_at_risk(items, cap) for cap in (0.01, 0.02, 0.03, 0.05)]
        self.assertEqual(by_hand, [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(m["atomic_cov_mean"], round(sum(by_hand) / 4, 4))
        atomic = compute_auroc([max(s) for r, s in clean if not r["absent"]], [max(s) for r, s in clean if r["absent"]])
        self.assertEqual(m["absent_auroc_mean"], round((atomic + 0.0) / 2, 4))
        self.assertAlmostEqual(m["val_select_s"], m["val_macro_top1"] + 0.5 * m["atomic_cov_mean"] + 0.25 * m["absent_auroc_mean"], places=9)
        self.assertEqual(m["buckets"]["ubuntu_val"]["top1_with_flagged_labels"], round(8 / 12, 4))

    def test_fallbacks(self) -> None:
        rows, rel = self._rows()
        full = dev_metrics(rows, rel)
        old = [i for i, r in enumerate(rows) if r["bench"] != "atomic_fit"]
        m = dev_metrics([rows[i] for i in old], [rel[i] for i in old])
        for key in ("val_macro_top1", "val_macro_top1_role_filtered", "atomic_coverage_at_2pct_wrong"):
            self.assertEqual(m[key], full[key])
        self.assertEqual({b: full["buckets"][b] for b in m["buckets"]}, m["buckets"])
        self.assertEqual((m["atomic_cov_mean"], m["atomic_coverage_at_2pct_wrong"]), (1.0, 0.0))
        only = [i for i, r in enumerate(rows) if r["bench"] == "mind2web_val"]
        m = dev_metrics([rows[i] for i in only], [rel[i] for i in only])
        self.assertEqual((m["atomic_cov_mean"], m["absent_auroc_mean"], m["val_select_s"]), (0.0, 0.0, 0.75))
        fit = [i for i, r in enumerate(rows) if r["bench"] == "atomic_fit"]
        with self.assertRaises(ValueError):
            dev_metrics([rows[i] for i in fit], [rel[i] for i in fit])


@unittest.skipUnless((NORM / mix.MANIFEST_OUT).is_file(), "v6b mix not published")
class TestPublishedMix(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads((NORM / mix.MANIFEST_OUT).read_text(encoding="utf-8"))
        cls.train, cls.dev = load_rows(NORM / mix.TRAIN_OUT), load_rows(NORM / mix.DEV_OUT)

    def test_hashes(self) -> None:
        for name, digest in {**self.manifest["sha256"], **self.manifest["input_sha256"]}.items():
            self.assertEqual(hashlib.sha256((NORM / name).read_bytes()).hexdigest(), digest, name)

    def test_every_row_follows_the_recipe(self) -> None:
        def ident(r: dict[str, Any], cands: list[str]) -> str:
            return json.dumps([r["bench"], r["query"], r["verb"], r["within"], r["origin"], r["trajectory_id"], r["absent"], r["label_source"], sorted(cands)])

        self.assertEqual({tuple(r) for r in self.train}, {mix.MIX_KEYS})
        pairs, quarter = Counter(), 0
        for source, name in mix.SOURCES.items():
            want: dict[str, list[list[tuple[str, float]]]] = {}
            for r in load_rows(NORM / name):
                cands, mass = row_cands(r), row_targets(r)[0][1:]
                if r["absent"]:
                    want.setdefault(ident(r, cands), []).append([])
                    continue
                if not _name(r["pos"]):
                    continue
                golds = [(c, m) for c, m in zip(cands, mass) if m > 0 and _name(c)]
                roles = tuple(_role(c) for c, _ in golds)
                if source == "v6a" and r["bench"] == "atomic":
                    softer = [m > 0 and _role(c) != roles[0] and _name(c) == _name(r["pos"]) for c, m in golds]
                    quarter += any(softer)
                    golds = [(c, 0.25 * mass[0] if x else m) for (c, m), x in zip(golds, softer)]
                elif source != "v6a" and len(golds) == 2 and (roles in mix.ROLE_SHARE or roles[::-1] in mix.ROLE_SHARE):
                    share = mix.ROLE_SHARE.get(roles) or 1 - mix.ROLE_SHARE[roles[::-1]]
                    golds = [(golds[0][0], share), (golds[1][0], 1 - share)]
                    pairs[source] += 1
                total = sum(m for _, m in golds)
                kept = [c for c, m in zip(cands, mass) if not m or _name(c)]
                want.setdefault(ident(r, kept), []).append(sorted((c, m / total) for c, m in golds))
            rows = [r for r in self.train if r["source"] == source]
            self.assertEqual(Counter(ident(r, row_cands(r)) for r in rows), Counter({k: len(v) for k, v in want.items()}))
            for r in rows:
                self.assertEqual(r["weight"], _expected_weight(source, r))
                label, teacher = row_targets(r)
                got = sorted((c, p) for c, p in zip(row_cands(r), label[1:]) if p > 0)
                self.assertIsNone(teacher)
                self.assertTrue(r["absent"] or label[1] == max(label) and all(_name(c) for c, _ in got))
                same = lambda w: [c for c, _ in w] == [c for c, _ in got] and all(abs(x - y) < 1e-5 for (_, x), (_, y) in zip(w, got))
                self.assertTrue(any(map(same, want[ident(r, row_cands(r))])))
        self.assertTrue(pairs["tierb"] > 2000 and pairs["actions"] > 80 and quarter > 150)

    def test_shares_match_the_recipe(self) -> None:
        total = sum(r["weight"] for r in self.train)
        share = Counter()
        for r in self.train:
            share[r["source"] if r["source"] != "v6a" else r["bench"]] += 100 * r["weight"] / total
        want = {"atomic": 20.5, "m2w_goal": 9.0, "webchain": 18.7, "ubuntu": 7.5, "weblinx": 2.5, "helium": 1.9, "tierb": 33.7, "actions": 6.3}
        self.assertEqual(set(share), set(want))
        for k, v in want.items():
            self.assertAlmostEqual(share[k], v, delta=0.1)
        self.assertEqual(self.manifest["dropped_nameless_gold_rows"], {"v6a": 355, "tierb": 13, "actions": 169})
        self.assertEqual(len(self.train), sum(self.manifest["input_rows"].values()) - 537)
        self.assertAlmostEqual(sum(g["share"] for g in self.manifest["train"]["groups"].values()), 1.0, places=3)

    def test_dev_file_keeps_the_old_buckets(self) -> None:
        old = (NORM / mix.DEV_SOURCE).read_text(encoding="utf-8").splitlines()
        new = (NORM / mix.DEV_OUT).read_text(encoding="utf-8").splitlines()
        changed = [(json.loads(a), json.loads(b)) for a, b in zip(old, new) if a != b]
        self.assertEqual([{**b, "label_flag": None} for _, b in changed], [a for a, _ in changed])
        self.assertTrue(all(b["bench"] == "atomic_dev" and b["label_flag"] == RIVAL_FLAG for _, b in changed))
        fit = [json.loads(x) for x in new[len(old) :]]
        shared = set(self.manifest["fit_rows_excluded_for_sealed_hosts"])
        source = [r for r in load_rows(NORM / mix.FIT_SOURCE) if r["origin"] not in shared]
        keys = ("query", "verb", "within", "pos", "negs", "absent", "origin", "trajectory_id")
        self.assertEqual([[r[k] for k in keys] for r in fit], [[r[k] for k in keys] for r in source])
        self.assertEqual({(r["bench"], r["split"]) for r in fit}, {("atomic_fit", "fit")})
        for r in self.dev:
            exact = [n for n in r["negs"] if norm_name(r["query"]) and _name(n) == norm_name(r["query"])]
            rival = not r["absent"] and bool(exact) and _name(r["pos"]) != norm_name(r["query"])
            if r["bench"].startswith("atomic"):
                self.assertEqual(r["label_flag"], RIVAL_FLAG if rival else None)
        self.assertEqual(Counter(r["label_flag"] for r in self.dev)[RIVAL_FLAG], len(changed) + 21)
        self.assertEqual(len(list(eval_v6.iter_rows(NORM / mix.DEV_OUT))), len(self.dev))

    def test_zero_leakage(self) -> None:
        sealed = sealed_web_hosts(NORM)
        self.assertFalse(any(zero_leak_audit(self.train, self.dev, NORM, sealed).values()))
        self.assertFalse(any(self.manifest["audit"].values()))
        hosts = lambda rows: {h for r in rows if not r["bench"].startswith("ubuntu") for h in host_keys(str(r["origin"] or ""))}
        select = {h for n in mix.SELECT_SPLITS for o in _read_field(NORM / n, "origin") for h in host_keys(o)}
        fit = hosts([r for r in self.dev if r["bench"] == "atomic_fit"])
        self.assertFalse(hosts(self.train) & (select | hosts(self.dev)) or fit & (select | sealed))
        old = {b: sorted(hosts([r for r in self.dev if r["bench"] == b]) & select) for b in DEV_BUCKETS}
        self.assertEqual({b: h for b, h in old.items() if h}, self.manifest["old_dev_hosts_shared_with_select"])

    def test_rebuild_is_identical_for_other_hash_seeds(self) -> None:
        def build(seed: int) -> dict[str, str]:
            with tempfile.TemporaryDirectory() as tmp:
                cmd = [sys.executable, "-B", str(Path(mix.__file__)), "--norm-dir", str(NORM), "--out-dir", tmp]
                subprocess.run(cmd, check=True, capture_output=True, env={**os.environ, "PYTHONHASHSEED": str(seed)})
                return {n: hashlib.sha256((Path(tmp) / n).read_bytes()).hexdigest() for n in (mix.TRAIN_OUT, mix.DEV_OUT, mix.MANIFEST_OUT)}

        with ThreadPoolExecutor(2) as pool:
            first, second = pool.map(build, (0, 77))
        self.assertEqual(first, second)
        self.assertEqual({n: first[n] for n in self.manifest["sha256"]}, self.manifest["sha256"])

    @unittest.skipUnless((WAVE1 / "eval-wave1-set" / f"eval_v6_{GTE_RUN}_clean_fit.jsonl").is_file(), "Wave 1 eval files unavailable")
    def test_wave1_gte_training_and_eval_hits_agree(self) -> None:
        lines = lambda path: [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        logits = lambda split: [r["response"]["logits"] for r in lines(WAVE1 / "eval-wave1-set" / f"eval_v6_{GTE_RUN}_{split}.jsonl")]
        source = load_rows(NORM / mix.FIT_SOURCE)
        shared = set(self.manifest["fit_rows_excluded_for_sealed_hosts"])
        fit = [s for r, s in zip(source, logits("clean_fit"), strict=True) if r["origin"] not in shared]
        got = dev_metrics(self.dev, logits("dev_val") + fit)
        log = next(r for r in lines(WAVE1 / GTE_RUN / "metrics.jsonl") if r.get("kind") == "val" and r["step"] == 792)
        for key in ("val_macro_top1", "val_macro_top1_role_filtered", "atomic_coverage_at_2pct_wrong"):
            self.assertEqual(got[key], log[key])
        for b, d in log["buckets"].items():
            self.assertEqual({k: got["buckets"][b][k] for k in d}, d)


@unittest.skipUnless((NORM / mix.MANIFEST_OUT).is_file() and _tokenizer_dir().is_dir(), "v6b mix or tokenizer unavailable")
class TestTrainerSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(3)
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.models = _write_models(cls.root / "models")
        train, dev = load_rows(NORM / mix.TRAIN_OUT), load_rows(NORM / mix.DEV_OUT)
        rows = [r for s in mix.SOURCES for r in [x for x in train if x["source"] == s][:6]] + [r for r in train if r["teacher_probs"]][:6]
        picks = [r for b in (*DEV_BUCKETS, "atomic_fit") for a in (False, True) for r in [x for x in dev if x["bench"] == b and x["absent"] is a][:4]]
        picks += [r for r in dev if r["label_flag"]][:3]
        cls.dev = picks
        cls.train_file, cls.dev_file = _write_rows(cls.root / "train.jsonl", rows), _write_rows(cls.root / "dev.jsonl", picks)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _run(self, name: str, *extra: str) -> tuple[Path, dict[str, Any]]:
        out = self.root / name
        args = ["--base-model", str(self.models / ETTIN), "--train-data", str(self.train_file), "--val-data", str(self.dev_file), "--out-dir", str(out), "--device", "cpu", "--full-ft",
                "--rows-per-step", "6", "--max-batch-tokens", "3000", "--epochs", "1", "--eval-frac", "0.25", "--patience", "99", "--teacher-weight", "0", *extra]
        with contextlib.redirect_stdout(None):
            return out, trainer.main(args)

    def test_select_s_and_ema_files_in_a_real_run(self) -> None:
        out, summary = self._run("real", "--select-metric", "s", "--save-eval-ema")
        log = [r for r in map(json.loads, (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()) if r["kind"] == "val"]
        steps = [r["step"] for r in log]
        self.assertEqual((len(log), set(log[0]["buckets"])), (4, {*DEV_BUCKETS, "atomic_fit"}))
        best = max(log, key=lambda r: r["val_select_s"])
        meta = json.loads((out / "checkpoint-best" / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual((meta["step"], meta["select_metric"], meta["best_metric"], summary["step"]), (best["step"], "s", best["val_select_s"], best["step"]))
        self.assertEqual(sorted(p.name for p in out.glob("ema-step-*")), sorted(f"ema-step-{s}.safetensors" for s in steps))
        self.assertEqual(len([p for p in out.glob("checkpoint-*") if p.name != "checkpoint-best"]), 2)

        ema = out / f"ema-step-{best['step']}.safetensors"
        weights = st.load_file(str(ema))
        state = torch.load(out / "checkpoint-best" / "state.pt", map_location="cpu", weights_only=False)["model"]
        self.assertEqual(set(weights), set(state))
        for k, t in weights.items():
            self.assertEqual(t.dtype, torch.float16 if k.startswith("encoder.") else torch.float32)
            self.assertTrue(torch.equal(t, state[k].to(t.dtype)), k)
        self.assertLess(ema.stat().st_size, 0.3 * (out / "checkpoint-best" / "state.pt").stat().st_size)
        with safetensors.safe_open(str(ema), framework="pt") as f:
            self.assertEqual((f.metadata()["step"], float(f.metadata()["val_select_s"])), (str(best["step"]), best["val_select_s"]))

        plain = [{**r, "label_flag": None if r["label_flag"] == RIVAL_FLAG else r["label_flag"]} for r in self.dev]
        cases = [eval_v6.as_case(r, "dev") for r in plain]
        model, _ = build_set_model(str(self.models / ETTIN), ETTIN)
        model.load_state_dict(weights, strict=True)
        rebuilt = save_set_bundle(self.root / "from-ema", model, {})
        for bundle in (out / "bundle", rebuilt):
            with contextlib.redirect_stdout(None):
                stats = eval_v6.evaluate(SetRunner(bundle, self.models, "cpu", use_gpu=False), cases, CPU, self.root / f"{bundle.name}.jsonl", False)
            self.assertEqual({b: (d["hits"], d["present_n"]) for b, d in stats["buckets"].items()}, {b: (d["hits"], d["present_n"]) for b, d in best["buckets"].items()})

    def test_selection_metric_and_resume_guard(self) -> None:
        script = [(0.5, 1.0), (0.4, 1.3), (0.6, 1.2), (0.55, 1.1)]
        base = {"atomic_cov_mean": 0.0, "absent_auroc_mean": 0.0, "val_n": 1, "val_present_n": 1, "buckets": {}}
        for extra, index in (((), 2), (("--select-metric", "macro"), 2), (("--select-metric", "s"), 1)):
            calls = iter(script)
            fake = lambda *a, **k: dict(zip(("val_macro_top1", "val_select_s"), next(calls)), **base)
            with self.subTest(extra), mock.patch.object(trainer, "evaluate_dev", fake):
                out, summary = self._run(f"pick{'-'.join(extra)}", *extra)
                steps = [r["step"] for r in map(json.loads, (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()) if r["kind"] == "val"]
                self.assertEqual((summary["step"], summary["select_metric"]), (steps[index], extra[-1] if extra else "macro"))
                self.assertFalse(list(out.glob("ema-step-*")))
        last = self.root / "pick" / (self.root / "pick" / "latest_checkpoint.txt").read_text(encoding="utf-8").strip()
        with self.assertRaises(ValueError):
            self._run("pick", "--select-metric", "s", "--resume-from", str(last))


if __name__ == "__main__":
    unittest.main()
