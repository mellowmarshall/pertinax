from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v6
import prep_v6_tierb as tierb
import train_v6_set as trainer
from candidate_norm import default_train_dir, load_special_tokens
from mind2web_dom import serialize
from prep_v6_data import ROW_KEYS, desktop_label_flag, load_rows, norm_name, row_cands, row_targets, same_when_squashed, sealed_web_hosts, zero_leak_audit
from prep_weblinx import host_keys
from qwen_list_model import MAX_CANDIDATES, candidates_for, iter_rows, row_query
from test_v6_set import ETTIN, _tokenizer_dir, _write_models
from v5_format import is_absent_leak

NORM, RAW = default_train_dir() / "normalized", default_train_dir() / "hf-mind2web"
TIERB, ACTIONS, FOLDS, MANIFEST = "v6b_tierb_train.jsonl", "v6b_actions_train.jsonl", "v6a_folds.json", "v6b_manifest.json"
SEALED_LISTS = (
    "mind2web_atomic_bal_fit.jsonl", "mind2web_atomic_bal_select.jsonl", "mind2web_atomic_bal_certify.jsonl", "mind2web_test_website.jsonl",
    "webchain_test.jsonl", "ubuntu_atspi_test.jsonl",
)
SHOWN, HIDDEN = 'bounding_box_rect="10,10,50,20"', 'bounding_box_rect="-1,-1,-1,-1"'
SHOP = f"""<html><body><nav aria_label="Main menu"><a backend_node_id="11" {SHOWN}>Pricing</a><a backend_node_id="12" {SHOWN}>Careers at the shop</a></nav>
<main><section><h2>Team plans</h2><a backend_node_id="21" {SHOWN}>Compare plans</a><button backend_node_id="22" {SHOWN}>Choose plan</button></section>
<section><h2>Personal plans</h2><a backend_node_id="23" {SHOWN}>Compare plans</a><button backend_node_id="24" {SHOWN}>Choose plan</button></section>
<form><label>Full name <input backend_node_id="31" type="text" input_value="Ada" {SHOWN}></label>
<div><label>Email address</label><input backend_node_id="32" type="email" placeholder="name at host" {SHOWN}></div>
<div><input backend_node_id="33" type="text" placeholder="Search products" {SHOWN}></div>
<div><label>Country</label><select backend_node_id="34" {SHOWN}><option>France</option><option option_selected="true">Canada</option><option>Japan</option></select></div>
<div><label>Currency</label><select backend_node_id="37" {SHOWN}><option>Euro</option><option>Yen</option></select></div>
<div><input backend_node_id="35" type="checkbox" input_checked="true" {SHOWN}><label>Accept terms</label></div>
<button backend_node_id="36" aria_label="Close dialog" {SHOWN}>x</button>
<button backend_node_id="41" {SHOWN}>Add to cart</button><a backend_node_id="42" title="Buy" {SHOWN}>Add to cart now</a></form>
<a backend_node_id="50" {HIDDEN}>Hidden promotion</a><a backend_node_id="53" title="Shop home" {SHOWN}></a><a backend_node_id="51" {SHOWN}>promo-banner-item-3</a><a backend_node_id="52" {SHOWN}>Pricing table</a></main></body></html>"""
HELP = f"""<html><body><main><h1>Help centre</h1><a backend_node_id="61" {SHOWN}>Shipping Times</a><a backend_node_id="62" {SHOWN}>Return Policy</a>
<button backend_node_id="63" {SHOWN}>Track Parcel</button><button backend_node_id="64" {SHOWN}>Start Live Chat</button><a backend_node_id="65" {SHOWN}>Warranty Claims</a>
<div><input backend_node_id="66" type="search" placeholder="Search Help Topics" {SHOWN}></div><div><input backend_node_id="67" type="text" placeholder="Order Number" {SHOWN}></div></main></body></html>"""
TRACK = f"""<html><body><main><h1>Track an order</h1><a backend_node_id="71" {SHOWN}>Delivery Partners</a><button backend_node_id="72" {SHOWN}>Show Parcel Map</button>
<div><input backend_node_id="73" type="text" placeholder="Parcel Code" {SHOWN}></div></main></body></html>"""


def _action(page: str, golds: tuple[str, ...], op: str = "CLICK") -> dict[str, Any]:
    tags = {m.group(2): m.group(1) for m in re.finditer(r'<(\w+) backend_node_id="(\d+)"', page)}
    cand = lambda b: {"tag": tags[b], "attributes": json.dumps({"backend_node_id": b}), "backend_node_id": b}
    return {
        "operation": {"op": op, "original_op": op, "value": ""}, "raw_html": page, "cleaned_html": page,
        "pos_candidates": [cand(b) for b in golds], "neg_candidates": [cand(b) for b in tags if b not in golds],
    }


def _task(site: str, tid: str) -> str:
    return json.dumps({
        "website": site, "domain": "Shopping", "subdomain": "General", "annotation_id": tid, "confirmed_task": f"Buy the plan from {site}",
        "action_reprs": ["[button]  Add to cart -> CLICK", "[link]  Return Policy -> CLICK", "[button]  Show Parcel Map -> CLICK"],
        "actions": [_action(SHOP, ("41", "42")), _action(HELP, ("62",)), _action(TRACK, ("72",))],
    })


def _row(bench: str, origin: str, tid: str | None, query: str) -> dict[str, Any]:
    return {**dict.fromkeys(ROW_KEYS), "query": query, "pos": f"button | {query} |  |  | ", "negs": ["link | Home |  |  | "], "absent": False, "origin": origin, "bench": bench, "trajectory_id": tid}


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _fixture(root: Path) -> tuple[Path, Path]:
    norm, raw = root / "normalized", root / "raw"
    norm.mkdir()
    raw.mkdir()
    train = [_row("atomic", "shopone", "t1", "Add to cart"), _row("m2w_goal", "shoptwo", "t2", "Buy the plan"), _row("atomic", "shopthree", "t3", "Return Policy")]
    train += [_row("webchain", o, None, f"Step {o}") for o in ("https://www.shopone.com/a", "https://store.shopone.com/b", *(f"https://site{i}.org/" for i in range(12)))]
    train += [_row("ubuntu", "libreoffice_calc", f"u{i % 7}", f"Cell {i}") for i in range(28)]
    _write(norm / tierb.SOURCE, train)
    _write(norm / "v6_dev_val.jsonl", [_row("atomic_dev", "devsite", "d1", "Dev"), _row("ubuntu_val", "gedit", "d2", "Dev")])
    for name in SEALED_LISTS:
        _write(norm / name, [_row("sealed", "gedit" if name.startswith("ubuntu") else "sealedsite", "s1", "Sealed")])
    broken = '{"website": "sealedsite", "domain": "Shopping", "annotation_id": "t9", "confirmed_task": "SEALED SENTINEL", "actions": [{"raw_html": broken'
    (raw / "train_0.json").write_text(f"[{_task('shopone', 't1')}, {broken}, {_task('shoptwo', 't2')}]", encoding="utf-8")
    (raw / "train_1.json").write_text(f"[{_task('shopthree', 't3')}]", encoding="utf-8")
    return norm, raw


def _build(norm: Path, raw: Path, out: Path, workers: int, hash_seed: int, scale: float = 1.0) -> dict[str, str]:
    cmd = [sys.executable, "-B", str(Path(tierb.__file__)), "--norm-dir", norm, "--raw-dir", raw, "--out-dir", out, "--workers", workers, "--quota-scale", scale]
    subprocess.run([str(x) for x in cmd], check=True, capture_output=True, env={**os.environ, "PYTHONHASHSEED": str(hash_seed)})
    return {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in (TIERB, ACTIONS, FOLDS, MANIFEST)}


def _build_twice(norm: Path, raw: Path, root: Path, scale: float = 1.0) -> list[dict[str, str]]:
    with ThreadPoolExecutor(2) as pool:
        return list(pool.map(lambda x: _build(norm, raw, root / f"rebuild{x[0]}", x[0], x[1], scale), ((1, 0), (3, 77))))


def _name(cand: str) -> str:
    return cand.split("|")[1].strip()


def _trained(rows: list[dict[str, Any]]) -> set[tuple[str, str]]:
    return {(r["origin"], norm_name(r["query"])) for r in rows} | {(r["origin"], norm_name(_name(r["pos"]))) for r in rows if r["pos"] and norm_name(_name(r["pos"]))}


class RowContract(unittest.TestCase):
    def check_rows(self, rows: list[dict[str, Any]], tier_b: bool) -> None:
        for r in rows:
            self.assertEqual(tuple(r), tierb.TIERB_KEYS)
            query, _ = row_query(r)
            cands = candidates_for(r)
            self.assertEqual(cands, row_cands(r))
            self.assertTrue(query and (1 if tier_b else 2) <= len(cands) <= min(tierb.TOP_K, MAX_CANDIDATES))
            self.assertEqual(len(cands), len(set(cands)))
            self.assertEqual((r["split"], r["label_flag"], r["teacher_probs"]), ("tier_b", None, None))
            self.assertFalse(re.search(r"_(dev|val|test)$", r["bench"]))
            label, teacher = row_targets(r)
            self.assertIsNone(teacher)
            self.assertEqual({c for c, p in zip(cands, label[1:]) if p > 0.0}, set(r["pos_list"]))
            self.assertEqual((label[0], r["pos_list"][:1]), (1.0, []) if r["absent"] else (0.0, [r["pos"]]))
            self.assertEqual(bool(r["label_probs"]), len(r["pos_list"]) > 1)
            if r["absent"]:
                self.assertFalse([c for c in cands if is_absent_leak(r["query"], c) or same_when_squashed(r["query"], _name(c))])
            elif tier_b and r["view"] == "live":
                same = {c for c in cands if norm_name(tierb.query_label(_name(c))) == norm_name(r["query"])}
                self.assertTrue(r["pos"] in same and (r["within"] or same <= set(r["pos_list"])))
        inputs = Counter(json.dumps([r["query"], r["verb"], r["within"], sorted(row_cands(r))]) for r in rows)
        self.assertEqual(max(inputs.values()), 1)
        key = lambda r: (r["origin"], r["query"], r["verb"], r["within"], r["view"])
        golds = {(*key(r), p) for r in rows for p in r["pos_list"]}
        self.assertFalse([r for r in rows if r["absent"] and any((*key(r), c) in golds for c in r["negs"])])

    def check_lists_of_one(self, rows: list[dict[str, Any]], manifest: dict[str, Any]) -> None:
        lone = [r for r in rows if len(row_cands(r)) == 1]
        self.assertEqual(manifest["tierb"]["single_candidate_rows"], dict(Counter("absent" if r["absent"] else "present" for r in lone)))
        self.assertEqual({r["view"] for r in lone if not r["absent"]}, {"live", "sealed_format"})
        for r in lone:
            if r["absent"]:
                self.assertEqual((r["pos"], len(r["negs"]), row_targets(r)), ("", 1, ([1.0, 0.0], None)))
            else:
                self.assertEqual((r["negs"], r["pos_list"], r["label_probs"], row_targets(r)), ([], [r["pos"]], None, ([0.0, 1.0], None)))


class TestTierBFixture(RowContract):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.norm, cls.raw = _fixture(cls.root)
        cls.out = cls.root / "out"
        cls.manifest = tierb.main(["--norm-dir", str(cls.norm), "--raw-dir", str(cls.raw), "--out-dir", str(cls.out), "--workers", "2"])
        cls.rows, cls.actions = load_rows(cls.out / TIERB), load_rows(cls.out / ACTIONS)
        cls.act = _action(SHOP, ("41", "42"))
        cls.cands = {c.bid: c for c in tierb.page_cands(cls.act, load_special_tokens())}

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_only_allowed_tasks_are_decoded(self) -> None:
        self.assertEqual(self.manifest["raw_scan"]["tasks_decoded"], 3)
        self.assertEqual({(r["trajectory_id"], r["origin"]) for r in self.rows + self.actions}, {("t1", "shopone"), ("t2", "shoptwo"), ("t3", "shopthree")})
        self.assertNotIn("SENTINEL", (self.out / TIERB).read_text() + (self.out / ACTIONS).read_text())
        self.assertFalse([v for a in self.manifest["audit"].values() for v in a.values() if v])
        known = _trained(load_rows(self.norm / tierb.SOURCE))
        self.assertFalse([r for r in self.rows for x in (r["query"], *map(_name, r["pos_list"])) if (r["origin"], norm_name(x)) in known])
        with self.assertRaises(json.JSONDecodeError):
            list(tierb.iter_allowed(self.raw / "train_0.json", {"t9": "sealedsite"}))

    def test_a_missing_task_or_a_sealed_host_stops_the_build(self) -> None:
        for name, row in (("absent_task", _row("atomic", "shopfour", "t4", "Go")), ("sealed_host", _row("atomic", "sealedsite", "t3", "Go"))):
            norm = self.root / name
            norm.mkdir()
            for f in self.norm.iterdir():
                (norm / f.name).write_bytes(f.read_bytes())
            _write(norm / tierb.SOURCE, [*load_rows(self.norm / tierb.SOURCE), row])
            with self.assertRaises(RuntimeError):
                tierb.main(["--norm-dir", str(norm), "--raw-dir", str(self.raw), "--workers", "1"])
            self.assertFalse((norm / TIERB).exists())

    def test_rows_follow_the_contract(self) -> None:
        self.check_rows(self.rows, True)
        self.check_rows(self.actions, False)
        self.assertTrue({"live", "sealed_format"} <= {r["view"] for r in self.rows})
        self.assertTrue({True, False} == {r["absent"] for r in self.rows})
        self.assertEqual({r["view"] for r in self.rows if r["verb"] == "select" and not r["absent"]}, {"live", "sealed_format"})

    def test_lists_of_one_are_kept(self) -> None:
        self.check_lists_of_one(self.rows, self.manifest)
        lone = next(r for r in self.rows if r["query"] == "Parcel Code" and r["view"] == "live" and not r["absent"])
        self.assertEqual((lone["pos"], lone["negs"]), ("textbox | Parcel Code | Track an order |  |", []))
        act = _action(TRACK, ("72",))
        cands, old = tierb.page_cands(act, load_special_tokens()), tierb.legacy_strings(act, load_special_tokens())
        for i in range(20):
            row = tierb.absent_row(lone, ["Parcel Code", "Order Number"], cands, old, tierb.random.Random(i))
            self.assertEqual((row["query"], row["absent"], row["negs"], row["label_source"]), ("Order Number", True, [lone["pos"]], "absent_other_page_live"))
        make = lambda golds, others, bench: tierb.make_row("t1", "shopone", "Go", "click", None, golds, others, "live", bench, "link")
        self.assertEqual(make(["link | Go"], ["link | Go"], "tierb_atomic")["negs"], [])
        self.assertIsNone(make(["link | Go"], ["link | Go"], "tierb_action_atomic"))
        self.assertIsNone(make(["link | Go", "button | Go"], [], "tierb_atomic"))
        self.assertIsNone(make([], [], "tierb_atomic"))

    def test_loader_rejects_an_absent_row_without_candidates(self) -> None:
        lone = [r for r in self.rows if not r["negs"]]
        path = self.root / "loader.jsonl"
        _write(path, lone)
        self.assertTrue(lone and load_rows(path) == lone)
        for broken in ({**next(r for r in self.rows if r["absent"]), "negs": []}, {**lone[0], "pos": ""}):
            _write(path, [*lone, broken])
            with self.assertRaises(ValueError):
                load_rows(path)

    def test_accessible_names_and_select_value(self) -> None:
        text = {b: c.live() for b, c in self.cands.items()}
        self.assertEqual(text["31"], "textbox | Full name | form |  | Ada")
        self.assertEqual([_name(text[b]) for b in ("32", "33", "35", "36", "42", "53")], ["Email address", "Search products", "Accept terms", "Close dialog", "Add to cart now", "Shop home"])
        self.assertEqual(text["34"], "combobox | Country | form | 3 options | Canada")
        self.assertEqual(self.cands["34"].verb, "select")
        self.assertEqual(text["35"], "checkbox | Accept terms | form | checked |")
        long = serialize("combobox", "word " * 50, "context", "3 options", "Canada")
        self.assertEqual((len(long.replace("|", " ").split()), long.split(" | ")[3]), (35, "3 options"))

    def test_sealed_format_uses_the_old_serializer(self) -> None:
        old = tierb.legacy_strings(self.act, load_special_tokens())
        row = tierb.legacy_target_row("t1", "shopone", self.cands["34"], list(self.cands.values()), old)
        self.assertEqual((row["query"], row["verb"], row["pos"], row["negs"]), ("Country", "select", "combobox | France Canada Japan |  |  |", ["combobox | Euro Yen |  |  |"]))
        pages = [set(s for s, _ in tierb.legacy_strings(_action(p, ()), load_special_tokens()).values()) for p in (SHOP, HELP, TRACK)]
        for r in self.rows:
            if r["view"] == "sealed_format":
                self.assertTrue(any(set(row_cands(r)) <= page for page in pages))

    def test_equal_targets_share_the_label_unless_scoped(self) -> None:
        cands = list(self.cands.values())
        row = tierb.live_target_row("t1", "shopone", self.cands["21"], cands, False)
        self.assertEqual((row["within"], len(row["pos_list"]), row["label_probs"][:3]), (None, 2, [0.5, 0.5, 0.0]))
        row = tierb.live_target_row("t1", "shopone", self.cands["21"], cands, True)
        self.assertEqual((row["within"], row["pos_list"]), ("Team plans", ["link | Compare plans | Team plans |  |"]))
        self.assertIn("link | Compare plans | Personal plans |  |", row["negs"])
        crowd = [tierb.Cand(str(i), "link", "click", "Open", "Open", f"Card {i}", "", "", True, False, i) for i in range(40)]
        self.assertIsNone(tierb.live_target_row("t1", "shopone", crowd[0], crowd, False))

    def test_every_positive_candidate_is_a_gold(self) -> None:
        for r in self.actions:
            if r["query"] == "Add to cart" or r["query"].endswith("shopone"):
                self.assertEqual({_name(p) for p in r["pos_list"]}, {"Add to cart", "Add to cart now"})
        golds = [tierb.Cand(str(i), "link", "click", f"Deal {i}", "", "", "", "", True, True, i) for i in range(20)]
        rest = [tierb.Cand(str(i), "link", "click", f"Other {i}", "", "", "", "", True, False, i) for i in range(20, 60)]
        listed = tierb.live_list("Other 30", None, "click", [*golds, *rest], golds)
        self.assertTrue(len(listed) == tierb.TOP_K and all(g in listed for g in golds))

    def test_queries_skip_hidden_private_and_machine_names(self) -> None:
        queries = {r["query"] for r in self.rows}
        self.assertFalse(queries & {"Hidden promotion", "promo-banner-item-3"})
        self.assertTrue({"Shipping Times", "Track Parcel"} <= queries)
        self.assertFalse(tierb.eligible(tierb.Cand("1", "link", "click", "write to ada@host", "", "", "", "", True, False, 1)))

    def test_absent_queries_are_real_labels_of_the_same_site(self) -> None:
        labels = {_name(c.live()) for p in (SHOP, HELP, TRACK) for c in tierb.page_cands(_action(p, ()), load_special_tokens())}
        self.assertFalse([r["query"] for r in self.rows if r["absent"] and r["query"] not in labels])
        cands, old = list(self.cands.values()), tierb.legacy_strings(self.act, load_special_tokens())
        present, made = tierb.live_target_row("t1", "shopone", self.cands["21"], cands, False), {}
        for i in range(20):
            row = tierb.absent_row(present, ["Return Policy", "Choose plan", "Warranty Claims"], cands, old, tierb.random.Random(i))
            made[row["label_source"]] = row
        self.assertEqual(set(made), {"absent_gold_removed_live", "absent_other_page_live"})
        self.assertEqual(made["absent_gold_removed_live"]["query"], "Compare plans")
        self.assertIn(made["absent_other_page_live"]["query"], ("Return Policy", "Warranty Claims"))
        self.assertFalse([c for r in made.values() for c in row_cands(r) if _name(c) == "Compare plans" and r["query"] == "Compare plans"])

    def test_repeated_inputs_are_merged_and_conflicts_are_dropped(self) -> None:
        base = tierb.make_row("t1", "shopone", "Go", "click", None, ["link | Go |  |  | "], ["link | Stop |  |  | "], "live", "tierb_atomic", "link")
        other = tierb.make_row("t1", "shopone", "Go", "click", None, ["link | Stop |  |  | "], ["link | Go |  |  | "], "live", "tierb_atomic", "link")
        scoped = {**base, "within": "Menu"}
        self.assertEqual(tierb.unique_rows([base, dict(base), scoped]), [base, scoped])
        self.assertEqual(tierb.unique_rows([base, other, scoped]), [scoped])

    def test_absent_rows_with_an_answer_are_dropped(self) -> None:
        make = lambda query, golds, others: tierb.make_row("t1", "shopone", query, "click", None, golds, others, "sealed_format", "tierb_atomic", "link")
        present = make("5 May 2023", ["gridcell | 5 |  |  |"], ["gridcell | 6 |  |  |"])
        wrong = [make("5 May 2023", [], ["gridcell | 5 |  |  |", "gridcell | 7 |  |  |"]), make("Enter your email", [], ["textbox | Enter Email Here |  |  |"])]
        right = [make("Show 3 more", [], ["button | Show 5 more |  |  |"]), make("First name", [], ["textbox | Last name |  |  |"]), make("Open", [], ["button | Go to |  |  |"])]
        self.assertEqual(tierb.drop_answered([present, *wrong, *right]), [present, *right])

    def test_desktop_calc_rule_and_no_desktop_rows(self) -> None:
        calc = {"bench": "ubuntu", "origin": "libreoffice_calc"}
        flag = lambda q, pos: desktop_label_flag({**calc, "query": q, "pos": pos})
        self.assertEqual(flag("Click on cell B2", "table-cell | A1 |  |  | "), "grid_cell_address_conflict")
        self.assertEqual(flag("Open the Insert menu", "table-cell | A1 |  |  | "), "grid_cell_for_other_target")
        self.assertIsNone(flag("Click on cell A1", "table-cell | A1 |  |  | "))
        self.assertFalse([r for r in self.rows + self.actions if r["bench"].startswith("ubuntu") or r["origin"] == "libreoffice_calc"])

    def test_folds_never_split_a_host_or_a_trajectory(self) -> None:
        source = load_rows(self.norm / tierb.SOURCE)
        folds = json.loads((self.out / FOLDS).read_text())
        self.assertEqual((len(folds["row_fold"]), sum(folds["fold_sizes"]), set(folds["row_fold"])), (len(source), len(source), set(range(5))))
        self.assertEqual(len({f for r, f in zip(source, folds["row_fold"]) if "shopone" in r["origin"]}), 1)
        self.assertEqual({k: v for k, v in tierb.build_folds(source, 5, 42).items()}, {k: v for k, v in folds.items() if not k.startswith("source")})
        self.assertNotEqual(tierb.build_folds(source, 5, 43)["row_fold"], folds["row_fold"])

    def test_rebuild_is_identical(self) -> None:
        first, second = _build_twice(self.norm, self.raw, self.root)
        self.assertEqual(first, second)
        self.assertEqual(first[TIERB], self.manifest["sha256"][TIERB])


@unittest.skipUnless((NORM / MANIFEST).is_file() and (NORM / tierb.SOURCE).is_file(), "Tier B data unavailable")
class TestTierBData(RowContract):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads((NORM / MANIFEST).read_text())
        cls.source, cls.dev = load_rows(NORM / tierb.SOURCE), load_rows(NORM / "v6_dev_val.jsonl")
        cls.rows, cls.actions = load_rows(NORM / TIERB), load_rows(NORM / ACTIONS)

    def test_files_match_the_manifest(self) -> None:
        for name, digest in self.manifest["sha256"].items():
            self.assertEqual(hashlib.sha256((NORM / name).read_bytes()).hexdigest(), digest)
        self.assertEqual(hashlib.sha256((NORM / tierb.SOURCE).read_bytes()).hexdigest(), self.manifest["source_sha256"])
        self.assertEqual((len(self.rows), len(self.actions)), (self.manifest["tierb"]["rows"], self.manifest["actions"]["rows"]))
        self.assertTrue(30000 <= len(self.rows) <= 45000)

    def test_zero_leakage(self) -> None:
        tasks = {(r["trajectory_id"], r["origin"]) for r in self.source if r["trajectory_id"]}
        hosts = {h for r in self.source for h in host_keys(str(r["origin"]))}
        known = _trained(self.source)
        blocked = {h for r in self.dev if r["bench"] != "ubuntu_val" for h in host_keys(str(r["origin"]))}
        for name in ("mind2web_atomic_bal_fit.jsonl", "mind2web_atomic_bal_select.jsonl"):
            blocked |= {h for r in load_rows(NORM / name) for h in host_keys(str(r["origin"]))}
        sealed = sealed_web_hosts(NORM)
        for rows in (self.rows, self.actions):
            self.assertFalse(any(zero_leak_audit(rows, self.dev, NORM, sealed).values()))
            self.assertFalse({(r["trajectory_id"], r["origin"]) for r in rows} - tasks)
            seen = {h for r in rows for h in host_keys(r["origin"])}
            self.assertTrue(seen <= hosts and not seen & blocked)
        self.assertFalse([r for r in self.rows for x in (r["query"], *map(_name, r["pos_list"])) if (r["origin"], norm_name(x)) in known])
        self.assertFalse([v for a in self.manifest["audit"].values() for v in a.values() if v])

    def test_rows_follow_the_contract(self) -> None:
        self.assertEqual(len(list(iter_rows(NORM / TIERB))), len(self.rows))
        self.check_lists_of_one(self.rows, self.manifest)
        self.check_rows(self.rows, True)
        self.check_rows(self.actions, False)

    def test_folds(self) -> None:
        folds = json.loads((NORM / FOLDS).read_text())
        self.assertEqual((folds["source_sha256"], len(folds["row_fold"])), (self.manifest["source_sha256"], len(self.source)))
        spread: dict[str, set[int]] = defaultdict(set)
        for r, f in zip(self.source, folds["row_fold"]):
            for key in [r["trajectory_id"]] if r["bench"] == "ubuntu" else host_keys(str(r["origin"])):
                spread[f"{r['bench'] == 'ubuntu'}:{key}"].add(f)
        self.assertFalse([k for k, f in spread.items() if len(f) != 1])
        sizes = Counter(folds["row_fold"])
        self.assertTrue(max(sizes.values()) <= 1.25 * min(sizes.values()))

    @unittest.skipUnless((RAW / "train_10.json").is_file(), "raw Mind2Web file unavailable")
    def test_sealed_format_equals_the_existing_rows(self) -> None:
        specials, checked = load_special_tokens(), 0
        for task in tierb.iter_allowed(RAW / "train_10.json", tierb.allowed_tasks(self.source)):
            pages = [{s for s, _ in tierb.legacy_strings(act, specials).values()} for act in task["actions"]]
            for r in self.source:
                if r["bench"] == "atomic" and not r["absent"] and r["trajectory_id"] == task["annotation_id"]:
                    self.assertTrue(any(set(row_cands(r)) <= page for page in pages))
                    checked += 1
        self.assertGreater(checked, 10)

    @unittest.skipUnless((RAW / "train_10.json").is_file(), "raw Mind2Web file unavailable")
    def test_rebuild_from_real_pages_is_identical(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "raw").mkdir()
            (root / "norm").mkdir()
            (root / "raw" / "train_10.json").symlink_to(RAW / "train_10.json")
            for name in (*SEALED_LISTS, "v6_dev_val.jsonl"):
                (root / "norm" / name).symlink_to(NORM / name)
            allow = tierb.allowed_tasks(self.source)
            found = {t["annotation_id"] for t in tierb.iter_allowed(RAW / "train_10.json", allow)}
            _write(root / "norm" / tierb.SOURCE, [r for r in self.source if r["trajectory_id"] not in set(allow) - found])
            first, second = _build_twice(root / "norm", root / "raw", root, 0.1)
            self.assertEqual(first, second)
            self.check_rows(load_rows(root / "rebuild1" / TIERB), True)

    @unittest.skipUnless(_tokenizer_dir().is_dir(), "tokenizer directory unavailable")
    def test_teacher_export_feeds_the_trainer(self) -> None:
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bundle" / "weights").mkdir(parents=True)
            (root / "bundle" / "weights" / "model.safetensors").write_bytes(b"stub")
            picks = [r for r in self.rows if r["absent"]][:3] + [r for r in self.rows if r["label_probs"]][:3] + [r for r in self.rows if r["pos"] and r["negs"] and not r["label_probs"]][:6]
            picks += [r for r in self.rows if not r["negs"]][:4] + [r for r in self.rows if r["absent"] and len(r["negs"]) == 1][:2]
            _write(root / "v6b_tierb_train.jsonl", picks)
            args = SimpleNamespace(out_dir=root, qwen_bundle=root / "bundle", teacher_temperature=1.0, teacher_batch_tokens=4096)
            uniform = lambda model, inputs, temperature, tokens: [[1.0 / (len(c) + 1)] * (len(c) + 1) for _, c, _ in inputs]
            with mock.patch.object(eval_v6, "teacher_probabilities", uniform):
                info = eval_v6.dump_teacher(SimpleNamespace(bundle_id="stub"), root / "v6b_tierb_train.jsonl", args)
            labeled = load_rows(root / info["file"])
            self.assertEqual((len(labeled), sum(len(r["teacher_probs"]) == 2 for r in labeled)), (18, 6))
            for r in labeled:
                label, teacher = row_targets(r)
                self.assertEqual((len(label), len(teacher)), (1 + len(row_cands(r)),) * 2)
                self.assertEqual(sum(p > 0 for p in label), max(1, len(r["pos_list"])))
            _write(root / "dev.jsonl", [r for r in self.dev if r["bench"] == "atomic_dev"][:4])
            models = _write_models(root / "models")
            with contextlib.redirect_stdout(None):
                result = trainer.main([
                    "--base-model", str(models / ETTIN), "--train-data", str(root / info["file"]), "--val-data", str(root / "dev.jsonl"), "--out-dir", str(root / "run"),
                    "--device", "cpu", "--rows-per-step", "6", "--max-batch-tokens", "4000", "--epochs", "1", "--eval-frac", "1.0", "--full-ft",
                ])
            self.assertTrue(result)


if __name__ == "__main__":
    unittest.main()
