from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candidate_norm import atomic_write_jsonl, clean_text, default_train_dir, load_special_tokens, select_negs
from mind2web_dom import accessible_name, live_context, live_role, live_state_value, parse_page, rendered, serialize, text_of
from prep_mind2web import _cand_str, _DomExtractor, _prev_hint
from prep_mind2web_atomic import _CLICKABLE, _FILLABLE, _SELECTABLE, _atomic_query, _role_allowed
from bundle_integrity import file_sha256
from prep_v6_data import (
    ROW_KEYS, absent_audit, load_rows, norm_name, row_cands, same_when_squashed, sealed_web_hosts, similarity, web_host_unknown, words, zero_leak_audit,
)
from prep_weblinx import host_keys
from v5_format import _STOP_WORDS, is_absent_leak, strip_raw_tags

SOURCE = "v6a_train.jsonl"
TIERB_KEYS = (*ROW_KEYS, "label_probs", "pos_list", "view")
TOP_K = 24
LEGACY_NEGS = 15
WEIGHT = 0.3
MAX_TIES = 8
ABSENT_PER_PRESENT = 0.12
ABSENT_TRIES = 3
SWAP_SHARE = 0.5
LEGACY_TRIES = 0.64
ROLE_QUOTA = {
    "link": 16500, "button": 10000, "checkbox": 1500, "textbox": 2000, "option": 1800, "tab": 1400, "combobox": 1200, "menuitem": 1200,
    "gridcell": 500, "radio": 500, "searchbox": 190, "spinbutton": 80, "summary": 80, "menuitemradio": 20, "switch": 20, "listbox": 20,
}
QUERY_MIX = ((1, 0.39), (2, 0.27), (4, 0.23), (8, 0.09), (12, 0.02))
ROLE_CAP = {"link": 1, "button": 1, "checkbox": 1}
DEFAULT_CAP = 4
HARD_RIVAL = 0.5
LIVE_ROLES = frozenset(_CLICKABLE | _FILLABLE | _SELECTABLE) - {"row", "cell"}
_FILLER = _STOP_WORDS | {"your", "here", "please"}
_MARK = b'{"website"'
_TASK_ID = re.compile(rb'"annotation_id":\s*"([^"]{1,64})"')
_GLYPHS = re.compile(r"[\uf000-\uf8ff\ue000-\uefff]+")
_PRIVATE = re.compile(r"@|\d{7,}")
_MACHINE = re.compile(r"^\[object |^(?=.*[a-z])\S*?(?:[-_]\w+){2,}$|\.(?:png|jpe?g|svg|gif|webp)\b", re.IGNORECASE)


@dataclass(slots=True)
class Cand:
    bid: str
    role: str
    verb: str
    name: str
    text: str
    context: str
    state: str
    value: str
    shown: bool
    gold: bool
    order: int

    def live(self) -> str:
        return strip_raw_tags(serialize(self.role, self.name, self.context, self.state, self.value))


class Target(NamedTuple):
    site: str
    role: str
    label: str
    task: str
    step: int
    bid: str
    verb: str
    hard: bool
    scopable: bool
    shown_as: str


def stable(*parts: Any) -> int:
    return int.from_bytes(hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()[:8], "big")


def allowed_tasks(rows: list[dict[str, Any]]) -> dict[str, str]:
    return {r["trajectory_id"]: r["origin"] for r in rows if r["bench"] in ("atomic", "m2w_goal") and r["trajectory_id"]}


def iter_allowed(path: Path, allow: dict[str, str]) -> Iterator[dict[str, Any]]:
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        pos = mm.find(_MARK)
        while pos >= 0:
            nxt = mm.find(_MARK, pos + 1)
            end = nxt if nxt >= 0 else len(mm)
            m = _TASK_ID.search(mm, pos, min(end, pos + 4096))
            if m is None:
                raise ValueError(f"{path.name}: task header without an id")
            if m.group(1).decode() in allow:
                yield json.loads(mm[pos:end].rstrip(b", \r\n\t]"))
            pos = nxt


def query_label(name: str) -> str:
    return " ".join(_GLYPHS.sub(" ", name).split()).strip(" .:")[:90].strip()


def query_size(query: str) -> int:
    return next(i for i, (top, _) in enumerate(QUERY_MIX) if len(words(query)) <= top)


def verb_for(role: str, tag: str) -> str:
    if role in ("textbox", "searchbox", "spinbutton") or role == "combobox" and tag in ("input", "textarea"):
        return "fill"
    return "select" if tag == "select" else "click"


def page_cands(act: dict[str, Any], specials: tuple[str, ...]) -> list[Cand]:
    nodes = parse_page(act["raw_html"])
    gold = {str(c["backend_node_id"]) for c in act["pos_candidates"]}
    out: list[Cand] = []
    for c in (*act["pos_candidates"], *act["neg_candidates"]):
        bid = str(c["backend_node_id"])
        node = nodes.get(bid)
        role = live_role(node) if node is not None else ""
        if role not in LIVE_ROLES or node.tag == "option" and any(a.tag == "select" for a in node.ancestors(3)):
            continue
        state, value = live_state_value(node)
        fields = [clean_text(x, specials) for x in (accessible_name(node), text_of(node), live_context(node), state, value)]
        out.append(Cand(bid, role, verb_for(role, node.tag), *fields, rendered(node), bid in gold, node.order))
    return sorted(out, key=lambda c: c.order)


def eligible(c: Cand) -> bool:
    q = query_label(c.name)
    return c.shown and not c.gold and 0 < len(words(q)) <= 12 and len(q) >= 2 and not _PRIVATE.search(q) and not _MACHINE.search(q)


def role_fits(verb: str, role: str) -> bool:
    return _role_allowed(verb, role) or verb == "fill" and role == "spinbutton"


def scan_file(job: tuple[Path, dict[str, str]]) -> tuple[Counter, list[Target]]:
    path, allow = job
    specials, stats, seen = load_special_tokens(), Counter(), Counter()
    found: list[Target] = []
    for task in iter_allowed(path, allow):
        tid = task["annotation_id"]
        stats["tasks_decoded"] += 1
        for step, act in enumerate(task["actions"]):
            cands = [c for c in page_cands(act, specials) if c.shown]
            stats["pages"] += 1
            stats["page_candidates"] += len(act["neg_candidates"]) + len(act["pos_candidates"])
            by_word: dict[str, set[int]] = defaultdict(set)
            for i, c in enumerate(cands):
                for w in words(c.name):
                    by_word[w].add(i)
            same = Counter((c.role, norm_name(c.name)) for c in cands)
            placed = Counter((c.role, norm_name(c.name), norm_name(c.context)) for c in cands)
            for i, c in enumerate(cands):
                label = norm_name(query_label(c.name))
                key = (allow[tid], c.role, label)
                if not eligible(c) or seen[key] >= DEFAULT_CAP:
                    continue
                seen[key] += 1
                near = {j for w in words(c.name) for j in by_word[w]} - {i}
                hard = any(HARD_RIVAL <= similarity(label, cands[j].name) < 0.999 for j in sorted(near)[:200])
                spot = (c.role, norm_name(c.name), norm_name(c.context))
                scopable = bool(spot[2]) and placed[spot] == 1 and same[spot[:2]] > 1
                found.append(Target(*key, tid, step, c.bid, c.verb, hard, scopable, query_label(c.name)))
    return stats, found


def site_rotation(sites: dict[str, dict[str, list[Target]]], cap: int, seed: int) -> list[Target]:
    lanes: list[list[Target]] = []
    for site in sorted(sites):
        hard, easy = [], []
        for places in sites[site].values():
            places = sorted(places, key=lambda t: (not t.scopable, stable(seed, *t[:6])))[: max(cap, 2 * any(t.scopable for t in places))]
            for depth, t in enumerate(places):
                (hard if t.hard else easy).append((depth, stable(seed, "order", *t[:6]), t))
        hard, easy = sorted(hard, reverse=True), sorted(easy, reverse=True)
        lane = []
        while hard or easy:
            for bucket in (hard, hard, easy):
                if bucket:
                    lane.append(bucket.pop()[2])
        lanes.append(lane)
    return [lane[i] for i in range(max(map(len, lanes), default=0)) for lane in lanes if i < len(lane)]


def choose(found: list[Target], known: set[tuple[str, str]], seed: int, scale: float) -> list[Target]:
    groups: dict[str, dict[int, dict[str, dict[str, list[Target]]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for t in found:
        if (t.site, t.label) not in known:
            groups[t.role][query_size(t.shown_as)][t.site][t.label].append(t)
    picked: list[Target] = []
    for role in sorted(groups):
        queues = {size: site_rotation(sites, ROLE_CAP.get(role, DEFAULT_CAP), seed) for size, sites in sorted(groups[role].items())}
        taken = dict.fromkeys(queues, 0)
        for _ in range(min(int(round(ROLE_QUOTA.get(role, 0) * scale)), sum(map(len, queues.values())))):
            size = min((i for i in queues if taken[i] < len(queues[i])), key=lambda i: taken[i] / QUERY_MIX[i][1])
            picked.append(queues[size][taken[size]])
            taken[size] += 1
    return picked


def live_list(query: str, within: str | None, verb: str, cands: list[Cand], must: list[Cand]) -> list[Cand]:
    uniq: dict[tuple[str, ...], Cand] = {}
    for c in [*must, *cands]:
        if c.shown and role_fits(verb, c.role) or c in must:
            uniq.setdefault((c.role, c.name.lower(), c.context.lower(), c.state.lower()), c)

    def score(c: Cand) -> float:
        scope = 1.0 if not within or similarity(within, c.context) >= 0.5 else 0.3
        return similarity(query, c.name) * scope

    ranked = sorted(uniq.values(), key=lambda c: (-score(c), c.order))
    held = [c for c in ranked if c in must]
    rest = [c for c in ranked if c not in must][: max(0, TOP_K - len(held))]
    return sorted([*held, *rest], key=lambda c: (-score(c), c.order))


def make_row(tid: str, site: str, query: str, verb: str, within: str | None, golds: list[str], others: list[str], view: str, bench: str, role: str) -> dict[str, Any] | None:
    golds = list(dict.fromkeys(golds))
    rivals = [s for s in dict.fromkeys(others) if s not in golds]
    lone_target = bench == "tierb_atomic" and len(golds) == 1
    if not rivals and not lone_target or bench == "tierb_atomic" and len(golds) > MAX_TIES:
        return None
    negs = [*golds[1:], *rivals]
    share = round(1.0 / max(1, len(golds)), 6)
    row = dict.fromkeys(TIERB_KEYS)
    row.update(
        query=query, verb=verb, within=within, pos=golds[0] if golds else "", negs=negs, absent=not golds, origin=site, bench=bench, weight=WEIGHT,
        verb_drop=0.1 if bench != "tierb_action_goal" else 0.0, role=role, label_source=f"{bench}_{view}", split="tier_b", trajectory_id=tid,
        label_probs=[share if i < len(golds) else 0.0 for i in range(1 + len(negs))] if len(golds) > 1 else None, pos_list=golds, view=view,
    )
    return row


def answers(query: str, c: Cand) -> bool:
    return norm_name(query) in (norm_name(query_label(c.name)), norm_name(c.text))


def live_target_row(tid: str, site: str, target: Cand, cands: list[Cand], scoped: bool) -> dict[str, Any] | None:
    query = query_label(target.name)
    twins = [c for c in cands if c.shown and role_fits(target.verb, c.role) and answers(query, c) and c is not target]
    within = target.context if scoped and all(norm_name(c.context) != norm_name(target.context) for c in twins) else None
    listed = live_list(query, within, target.verb, cands, [target])
    golds = [target.live()] + ([] if within else [c.live() for c in listed if c in twins])
    return make_row(tid, site, query, target.verb, within, golds, [c.live() for c in listed], "live", "tierb_atomic", target.role)


def legacy_strings(act: dict[str, Any], specials: tuple[str, ...]) -> dict[str, tuple[str, str]]:
    pool = [*act["pos_candidates"], *act["neg_candidates"]]
    parser = _DomExtractor({str(c.get("backend_node_id") or "") for c in pool} - {""})
    parser.feed(act.get("cleaned_html") or act.get("raw_html") or "")
    parsed = parser.finalize()
    texts = {str(c["backend_node_id"]): _cand_str(c, parsed, specials) for c in pool}
    return {bid: (strip_raw_tags(s), role) for bid, (s, role) in texts.items()}


def legacy_target_row(tid: str, site: str, target: Cand, cands: list[Cand], old: dict[str, tuple[str, str]]) -> dict[str, Any] | None:
    query, (gold, role) = query_label(target.name), old[target.bid]
    if not gold.split("|")[1].strip() or not _role_allowed(target.verb, role):
        return None
    twins = {old[c.bid][0] for c in cands if c is not target and answers(query, c) and _role_allowed(target.verb, old[c.bid][1])}
    nameless = {s for s in twins if s and not s.split("|")[1].strip()}
    pool = [s for bid, (s, r) in old.items() if bid != target.bid and s and s != gold and s not in nameless and _role_allowed(target.verb, r)]
    negs = select_negs(query, gold, pool, limit=LEGACY_NEGS)
    ties = [s for s in negs if s in twins or norm_name(s.split("|")[1]) == norm_name(query)]
    return make_row(tid, site, query, target.verb, None, [gold, *ties], negs, "sealed_format", "tierb_atomic", role)


def clashes(query: str, names: Iterable[str]) -> bool:
    return any(is_absent_leak(query, f"| {n}") or same_when_squashed(query, n) or similarity(query, n) >= 0.75 for n in names)


def other_page_query(present: dict[str, Any], labels: list[str], names: list[str], rivals: list[str], rng: random.Random) -> str | None:
    alike = [q for q in labels if query_size(q) == query_size(present["query"])]
    valid: list[tuple[float, str]] = []
    for query in rng.sample(alike, min(40, len(alike))):
        if not clashes(query, names):
            valid.append((max((similarity(query, n) for n in rivals), default=0.0), query))
        if len(valid) == ABSENT_TRIES:
            break
    return max(valid)[1] if valid else None


def absent_row(present: dict[str, Any], labels: list[str], cands: list[Cand], old: dict[str, tuple[str, str]], rng: random.Random) -> dict[str, Any] | None:
    verb, within, view, query = present["verb"], present["within"], present["view"], present["query"]
    names = {bid: {s.split("|")[1].strip()} for bid, (s, _) in old.items() if s}
    for c in cands:
        names.setdefault(c.bid, set()).update((c.name, c.text))
    swap = bool(present["negs"]) and rng.random() < SWAP_SHARE
    if swap:
        names = {bid: ns for bid, ns in names.items() if not clashes(query, ns - {""})}
    else:
        rivals = sorted({c.name for c in cands if c.shown and role_fits(verb, c.role)})
        query = other_page_query(present, labels, sorted(set().union(*names.values()) - {""}), rivals, rng)
    if not query:
        return None
    if view == "live":
        listed = [c.live() for c in live_list(query, within, verb, [c for c in cands if c.bid in names], [])]
    else:
        listed = select_negs(query, "", [s for bid, (s, r) in old.items() if s and bid in names and _role_allowed(verb, r)], limit=LEGACY_NEGS + 1)
    if any(is_absent_leak(query, s) for s in listed):
        return None
    row = make_row(present["trajectory_id"], present["origin"], query, verb, within, [], listed, view, "tierb_atomic", "")
    return row and {**row, "label_source": f"absent_{'gold_removed' if swap else 'other_page'}_{view}"}


def action_rows(task: dict[str, Any], step: int, act: dict[str, Any], site: str, cands: list[Cand], specials: tuple[str, ...]) -> list[dict[str, Any]]:
    tid, reprs = task["annotation_id"], list(task.get("action_reprs") or [])
    label, verb = _atomic_query(reprs[step] if step < len(reprs) else "", str(act["operation"]["op"]), specials)
    golds = [c for c in cands if c.gold and role_fits(verb, c.role)]
    if not 0 < len(golds) < TOP_K:
        return []
    goal, prev = clean_text(task.get("confirmed_task") or "", specials), _prev_hint(reprs, step, specials)
    wanted = [("tierb_action_goal", f"{goal} [prev: {prev}]" if prev else goal)] + ([("tierb_action_atomic", label)] if label and len(label.split()) <= 12 and not _MACHINE.search(label) else [])
    out = []
    for bench, query in wanted:
        listed = live_list(query, None, verb, cands, golds)
        same = [c for c in listed if bench == "tierb_action_atomic" and c not in golds and answers(query, c)]
        out.append(make_row(tid, site, query, verb, None, [c.live() for c in (*golds, *same)], [c.live() for c in listed], "live", bench, golds[0].role))
    return [r for r in out if r]


def build_file(job: tuple[Path, dict[str, str], dict[tuple[str, int], list[tuple[str, bool]]], dict[tuple[str, str], list[str]], int]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    path, allow, chosen, labels, seed = job
    specials = load_special_tokens()
    rows: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    for task in iter_allowed(path, allow):
        tid = task["annotation_id"]
        site = allow[tid]
        for step, act in enumerate(task["actions"]):
            cands = page_cands(act, specials)
            actions += action_rows(task, step, act, site, cands, specials)
            old = legacy_strings(act, specials)
            by_id = {c.bid: c for c in cands}
            for bid, scoped in chosen.get((tid, step), []):
                share = lambda purpose: stable(seed, purpose, tid, step, bid) % 10000 / 10000
                target, both = by_id[bid], by_id[bid].verb != "click"
                made = [legacy_target_row(tid, site, target, cands, old)] if not scoped and (both or share("view") < LEGACY_TRIES) else [None]
                made += [live_target_row(tid, site, target, cands, scoped)] if both or made[0] is None else []
                for row in filter(None, made):
                    rows.append(row)
                    if share(f"absent_{row['view']}") < ABSENT_PER_PRESENT:
                        rng = random.Random(stable(seed, "query", row["view"], tid, step, bid))
                        absent = absent_row(row, labels[(site, row["verb"])], cands, old, rng)
                        rows += [absent] if absent else []
    return rows, actions


def target_names(row: dict[str, Any]) -> set[tuple[str, str]]:
    names = {norm_name(row["query"]), *(norm_name(c.split("|")[1]) for c in row.get("pos_list") or [row["pos"]] if c)}
    return {(str(row["origin"]), n) for n in names if n}


def unique_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[json.dumps([r["query"], r["verb"], r["within"], sorted(row_cands(r))], ensure_ascii=False)].append(r)
    return [g[0] for g in groups.values() if len({frozenset(r["pos_list"]) for r in g}) == 1]


def drop_answered(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    key = lambda r: (r["origin"], r["query"], r["verb"], r["within"], r["view"])
    core = lambda text: frozenset(words(text)) - _FILLER
    golds: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    for r in rows:
        golds[key(r)].update(r["pos_list"])

    def answered(r: dict[str, Any]) -> bool:
        asked = core(r["query"])
        return not golds[key(r)].isdisjoint(r["negs"]) or bool(asked) and any(core(c.split("|")[1]) == asked for c in r["negs"])

    return [r for r in rows if not r["absent"] or not answered(r)]


def build_folds(rows: list[dict[str, Any]], k: int, seed: int) -> dict[str, Any]:
    parent: dict[str, str] = {}

    def root(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x

    keys = [[f"desktop:{r['trajectory_id']}"] if r["bench"] == "ubuntu" else sorted(f"web:{h}" for h in host_keys(str(r["origin"]))) for r in rows]
    for ks in keys:
        for other in ks[1:]:
            a, b = sorted((root(ks[0]), root(other)))
            parent[b] = a
    groups: dict[str, Counter] = defaultdict(Counter)
    for r, ks in zip(rows, keys):
        groups[root(ks[0])][r["bench"]] += 1
    total = Counter(r["bench"] for r in rows)
    load = [Counter() for _ in range(k)]
    fold_of: dict[str, int] = {}
    for g in sorted(groups, key=lambda g: (-max(n / total[b] for b, n in groups[g].items()), stable(seed, g))):
        cost = [sum(((load[f][b] + n) / total[b]) ** 2 - (load[f][b] / total[b]) ** 2 for b, n in groups[g].items()) for f in range(k)]
        fold_of[g] = min(range(k), key=lambda f: (cost[f], sum(load[f].values()), f))
        load[fold_of[g]].update(groups[g])
    row_fold = [fold_of[root(ks[0])] for ks in keys]
    members = {x: fold_of[root(x)] for x in sorted(parent)} | {ks[0]: f for ks, f in zip(keys, row_fold)}
    return {
        "version": "v6a_folds", "k": k, "seed": seed, "group_rule": "web rows by connected host keys, ubuntu rows by trajectory", "rows": len(rows), "groups": len(groups),
        "fold_sizes": [sum(c.values()) for c in load], "fold_by_bench": [dict(sorted(c.items())) for c in load], "group_fold": dict(sorted(members.items())), "row_fold": row_fold,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pres = [r for r in rows if not r["absent"]]
    count = lambda key, rs: dict(sorted(Counter(str(r[key]) for r in rs).items()))
    return {
        "rows": len(rows), "present": len(pres), "absent": len(rows) - len(pres), "by_bench": count("bench", rows), "by_view": count("view", rows), "by_verb": count("verb", rows),
        "by_label_source": count("label_source", rows),
        "present_by_role": dict(Counter(r["role"] for r in pres).most_common()), "multi_positive_rows": sum(len(r["pos_list"]) > 1 for r in pres),
        "single_candidate_rows": dict(Counter("absent" if r["absent"] else "present" for r in rows if len(row_cands(r)) == 1)),
        "scoped_rows": sum(bool(r["within"]) for r in rows), "sites": len({r["origin"] for r in rows}), "tasks": len({r["trajectory_id"] for r in rows}),
        "candidates_max": max(len(r["negs"]) + (not r["absent"]) for r in rows), "candidates_mean": round(sum(len(r["negs"]) + (not r["absent"]) for r in rows) / len(rows), 2),
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description="Build Tier B training rows from allowed Mind2Web tasks and 5-fold splits for v6a.")
    p.add_argument("--norm-dir", type=Path, default=default_train_dir() / "normalized")
    p.add_argument("--raw-dir", type=Path, default=default_train_dir() / "hf-mind2web")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    p.add_argument("--quota-scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    norm, out = args.norm_dir, args.out_dir or args.norm_dir
    out.mkdir(parents=True, exist_ok=True)
    source, dev = load_rows(norm / SOURCE), load_rows(norm / "v6_dev_val.jsonl")
    allow = allowed_tasks(source)
    files = sorted(args.raw_dir.glob("train_*.json"))
    known = {pair for r in source for pair in target_names(r)}
    with ProcessPoolExecutor(args.workers) as pool:
        scans = list(pool.map(scan_file, [(f, allow) for f in files]))
        stats, found = sum((s for s, _ in scans), Counter()), [t for _, part in scans for t in part]
        picked = choose(found, known, args.seed, args.quota_scale)
        labels: dict[tuple[str, str], set[str]] = defaultdict(set)
        chosen: dict[tuple[str, int], list[tuple[str, bool]]] = defaultdict(list)
        for t in picked:
            chosen[(t.task, t.step)].append((t.bid, t.scopable and stable(args.seed, "scope", *t[:6]) % 2 == 0))
            labels[(t.site, t.verb)].add(t.shown_as)
        fixed = {k: sorted(v) for k, v in labels.items()}
        built = list(pool.map(build_file, [(f, allow, dict(chosen), fixed, args.seed) for f in files]))
    rows = [r for r in drop_answered(unique_rows([r for part, _ in built for r in part])) if not target_names(r) & known]
    actions = unique_rows([r for _, part in built for r in part])
    for part in (rows, actions):
        random.Random(args.seed).shuffle(part)

    sealed = sealed_web_hosts(norm)
    audits = {}
    for name, part in (("v6b_tierb_train.jsonl", rows), ("v6b_actions_train.jsonl", actions)):
        audits[name] = {
            **zero_leak_audit(part, dev, norm, sealed), "new_tasks": len({r["trajectory_id"] for r in part} - set(allow)), "new_origins": len({r["origin"] for r in part} - set(allow.values())),
            "unknown_hosts": sum(web_host_unknown(r) for r in part),
        }
    audits["v6b_tierb_train.jsonl"]["targets_seen_in_v6a"] = sum(bool(target_names(r) & known) for r in rows)
    if stats["tasks_decoded"] != len(allow) or any(v for a in audits.values() for v in a.values()):
        raise RuntimeError(f"Tier B audit failed: decoded {stats['tasks_decoded']} of {len(allow)} tasks, {audits}")
    atomic_write_jsonl(out / "v6b_tierb_train.jsonl", rows)
    atomic_write_jsonl(out / "v6b_actions_train.jsonl", actions)
    folds = {**build_folds(source, 5, args.seed), "source": SOURCE, "source_sha256": file_sha256(norm / SOURCE)}
    (out / "v6a_folds.json").write_text(json.dumps(folds) + "\n", encoding="utf-8")
    manifest = {
        "version": "v6b", "seed": args.seed, "row_keys": list(TIERB_KEYS), "source": SOURCE, "source_sha256": folds["source_sha256"], "raw_files": {f.name: f.stat().st_size for f in files},
        "allowed_tasks": len(allow), "raw_scan": dict(stats), "distinct_targets_found": len({t[:3] for t in found}), "tierb": summarize(rows), "tierb_absent_audit": absent_audit(rows),
        "actions": summarize(actions), "teacher_out_of_sample": {"v6b_tierb_train.jsonl": True, "v6b_actions_train.jsonl": False}, "audit": audits,
        "sha256": {n: file_sha256(out / n) for n in ("v6b_tierb_train.jsonl", "v6b_actions_train.jsonl", "v6a_folds.json")},
    }
    (out / "v6b_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
