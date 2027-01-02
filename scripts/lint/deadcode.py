#!/usr/bin/env python3
"""Static unused-definition check across tracked Pertinax source files."""

from __future__ import annotations

import ast
import fnmatch
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IGNORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deadcode.ignore")
SHEBANG = re.compile(rb"^#!\S*(/|\s)(env\s+)?(ba|da|k|z)?sh\b")
TOKEN = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
TEST_CLASS = re.compile(r"^\s*class\s+Test[A-Za-z0-9_]*\b")
TEST_METHOD = re.compile(r"^test_")
KEYWORDS = frozenset(
    (
        "if",
        "for",
        "while",
        "switch",
        "catch",
        "return",
        "sizeof",
        "typeof",
        "else",
        "do",
        "case",
        "default",
        "main",
        "setUp",
        "tearDown",
        "setUpClass",
        "tearDownClass",
        "do_GET",
        "do_POST",
        "log_message",
    )
)
DEFS = {
    "python": (
        re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("),
        re.compile(r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)\b"),
    ),
    "shell": (
        re.compile(r"^\s*(?:function\s+)?([A-Za-z_][A-Za-z0-9_.:-]*)\s*\(\s*\)"),
        re.compile(r"^\s*function\s+([A-Za-z_][A-Za-z0-9_.:-]*)\s*\{"),
    ),
    "js": (
        re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\("),
        re.compile(r"^\s*(?:export\s+)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)\b"),
    ),
}
COMMENT_LINE = {
    "python": re.compile(r"^\s*#"),
    "shell": re.compile(r"^\s*#"),
    "js": re.compile(r"^\s*//"),
    "c": re.compile(r"^\s*//"),
}
C_HEAD = re.compile(
    r"^(?:(?:static|inline|extern|const|unsigned|signed|struct|enum|__device__|__host__|__global__|__forceinline__)\s+)*"
    r"[A-Za-z_][A-Za-z0-9_:*&<>\s]*?\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
)


def tracked() -> list[str]:
    raw = subprocess.check_output(["git", "-C", ROOT, "ls-files", "-z"])
    return [p.decode("utf-8", "surrogateescape") for p in raw.split(b"\0") if p]


def language(rel: str, head: bytes) -> str | None:
    _, ext = os.path.splitext(rel)
    if ext == ".py":
        return "python"
    if ext in (".sh", ".bash") or (ext == "" and SHEBANG.match(head)):
        return "shell"
    if ext in (".js", ".jsx", ".mjs", ".cjs"):
        return "js"
    if ext in (".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx"):
        return "c"
    return None


def ignored() -> list[tuple[str, str]]:
    """(path glob, name glob) pairs: each line of deadcode.ignore is `PATH NAME  # why`."""
    pairs: list[tuple[str, str]] = []
    if not os.path.isfile(IGNORE):
        return pairs
    with open(IGNORE, encoding="utf-8") as fh:
        for line in fh:
            words = line.split("#", 1)[0].split()
            if len(words) == 2:
                pairs.append((words[0], words[1]))
            elif words:
                sys.exit(f"deadcode.ignore: want `PATH NAME  # why`, got {line.strip()!r}")
    return pairs


def docstring_lines(text: str) -> set[int]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return set()
    out: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                out.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    return out


def c_heads(lines: list[str]) -> list[tuple[int, int, str, bool]]:
    out: list[tuple[int, int, str, bool]] = []
    for i, line in enumerate(lines):
        m = C_HEAD.match(line)
        if not m or m.group(1) in KEYWORDS or m.group(1).isupper():
            continue
        depth, j, rest = 0, i, ""
        while j < len(lines) and j < i + 30:
            seg = lines[j] if j > i else line[m.start(1) :]
            for k, ch in enumerate(seg):
                depth += (ch == "(") - (ch == ")")
                if depth == 0 and ch == ")":
                    rest = seg[k + 1 :]
                    break
            if rest or depth == 0:
                break
            j += 1
        rest = rest.strip()
        if depth == 0 and rest.endswith(";"):
            out.append((i + 1, j + 1, m.group(1), False))
        elif depth == 0 and (rest == "" or rest.startswith("{")):
            out.append((i + 1, j + 1, m.group(1), True))
    return out


def code_of(lang: str | None, text: str) -> str:
    if lang is None:
        return text
    lines = text.splitlines()
    drop = docstring_lines(text) if lang == "python" else set()
    if lang == "c":
        for first, last, _, is_def in c_heads(lines):
            if not is_def:
                drop.update(range(first, last + 1))
    return "\n".join(
        line
        for n, line in enumerate(lines, 1)
        if n not in drop and not COMMENT_LINE[lang].match(line)
    )


def definitions(lang: str, text: str) -> list[tuple[int, str]]:
    lines = text.splitlines()
    if lang == "c":
        return [(first, name) for first, _, name, is_def in c_heads(lines) if is_def]
    found: list[tuple[int, str]] = []
    for n, line in enumerate(lines, 1):
        if lang == "python" and TEST_CLASS.match(line):
            continue
        for pat in DEFS[lang]:
            m = pat.match(line)
            if not m:
                continue
            name = m.group(1)
            if name not in KEYWORDS and not (
                lang == "python"
                and (name.startswith("__") and name.endswith("__") or TEST_METHOD.match(name))
            ):
                found.append((n, name))
            break
    return found


def main() -> int:
    skip = ignored()
    uses: dict[str, Counter[str]] = {}
    texts: dict[str, str] = {}
    defs: list[tuple[str, int, str, str]] = []
    unreadable: list[str] = []
    for rel in tracked():
        path = os.path.join(ROOT, rel)
        if not os.path.isfile(path) or os.path.islink(path):
            continue
        try:
            with open(path, "rb") as fh:
                raw = fh.read()
        except OSError as err:
            unreadable.append(f"{rel}: {err.strerror}")
            continue
        if b"\0" in raw[:8192]:
            continue
        text = raw.decode("utf-8", "replace")
        lang = language(rel, raw[:128])
        if lang:
            defs.extend((rel, n, name, lang) for n, name in definitions(lang, text))
        if not rel.endswith(".md") and path != IGNORE:
            texts[rel] = code_of(lang, text)
            uses[rel] = Counter(TOKEN.findall(texts[rel]))
    if unreadable:
        print(
            "deadcode: cannot judge the tree; unreadable tracked files:\n  "
            + "\n  ".join(unreadable)
        )
        return 1
    defined_in: dict[str, Counter[str]] = defaultdict(Counter)
    for rel, _, name, _ in defs:
        defined_in[name][rel] += 1
    for name in (n for n in defined_in if not TOKEN.fullmatch(n)):
        pat = re.compile(rf"(?<![\w.:-]){re.escape(name)}(?![\w:-])")
        for rel, text in texts.items():
            uses[rel][name] = len(pat.findall(text))
    total: Counter[str] = Counter()
    for counts in uses.values():
        total.update(counts)
    dead: list[tuple[str, int, str]] = []
    for rel, n, name, lang in defs:
        here = uses.get(rel, Counter())[name] > defined_in[name][rel]
        if lang == "shell":
            elsewhere = total[name] > sum(defined_in[name].values())
        else:
            elsewhere = (
                total[name] - sum(uses.get(f, Counter())[name] for f in defined_in[name]) > 0
            )
        if not here and not elsewhere and not any(
            fnmatch.fnmatch(rel, p) and fnmatch.fnmatchcase(name, g) for p, g in skip
        ):
            dead.append((rel, n, name))
    for rel, n, name in sorted(dead):
        print(f"{rel}:{n}: {name} is defined and named nowhere else")
    if dead:
        print(
            f"deadcode: {len(dead)} unused definition(s). Delete each, or when invoked "
            "by convention/framework, document it in scripts/lint/deadcode.ignore."
        )
    return 1 if dead else 0


if __name__ == "__main__":
    sys.exit(main())
