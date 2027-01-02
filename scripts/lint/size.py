#!/usr/bin/env python3
"""Pertinax source code line counter for Playbook §2 size evidence.

Prints {"<file>": <code lines>} for every tracked source file:
  py              lines carrying a token outside comments, newlines, and docstrings.
  shell           non-blank lines that are not `#` comments.
  rust            non-blank lines outside `//` and nested `/* */` comments.
  c / cpp / hip   non-blank lines outside `//` and `/* */` comments.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import tokenize

SKIP = {
    tokenize.COMMENT,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENDMARKER,
}
SHEBANG = re.compile(rb"^#!\S*(/|\s)(env\s+)?(ba|da|k|z)?sh\b")
RUST_RAW_STR = re.compile(r'b?r(#*)"')
CHAR_LIT = re.compile(r"'(\\.[^']*|[^'\\])'")


def python_lines(text: str) -> int:
    """Count Python lines containing non-comment, non-docstring tokens."""
    lines: set[int] = set()
    prev = tokenize.NEWLINE
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        is_docstring = tok.type == tokenize.STRING and prev in (
            tokenize.NEWLINE,
            tokenize.INDENT,
            tokenize.DEDENT,
        )
        if tok.type not in SKIP and not is_docstring:
            lines.update(range(tok.start[0], tok.end[0] + 1))
        if tok.type not in (tokenize.NL, tokenize.COMMENT):
            prev = tok.type
    return len(lines)


def shell_lines(text: str) -> int:
    """Count non-blank, non-comment shell lines."""
    return sum(
        1
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )


def _c_family_lines(text: str, *, nested_block_comments: bool, rust_raw_strings: bool) -> int:
    count, depth, i, n = 0, 0, 0, len(text)
    line_has_code = False
    in_str, raw_hashes = False, -1
    while i < n:
        c = text[i]
        if c == "\n":
            count += line_has_code
            line_has_code = False
            i += 1
            continue
        if in_str:
            line_has_code = True
            if raw_hashes >= 0:
                end = '"' + "#" * raw_hashes
                if text.startswith(end, i):
                    in_str, raw_hashes, i = False, -1, i + len(end)
                    continue
            elif c == "\\":
                i += 2
                continue
            elif c == '"':
                in_str = False
            i += 1
            continue
        if depth:
            if nested_block_comments and text.startswith("/*", i):
                depth, i = depth + 1, i + 2
            elif text.startswith("*/", i):
                depth, i = depth - 1, i + 2
            else:
                i += 1
            continue
        if text.startswith("//", i):
            while i < n and text[i] != "\n":
                i += 1
            continue
        if text.startswith("/*", i):
            depth, i = 1, i + 2
            continue
        if rust_raw_strings:
            raw = (
                RUST_RAW_STR.match(text, i)
                if c in "rb" and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))
                else None
            )
            if raw:
                in_str, raw_hashes, line_has_code, i = True, len(raw.group(1)), True, raw.end()
                continue
        if c == '"':
            in_str, line_has_code, i = True, True, i + 1
            continue
        char = CHAR_LIT.match(text, i) if c == "'" else None
        if char:
            line_has_code, i = True, char.end()
            continue
        if not c.isspace():
            line_has_code = True
        i += 1
    return count + line_has_code


def rust_lines(text: str) -> int:
    """Count non-comment Rust code lines."""
    return _c_family_lines(text, nested_block_comments=True, rust_raw_strings=True)


def c_lines(text: str) -> int:
    """Count non-comment C/C++/HIP/CSS code lines."""
    return _c_family_lines(text, nested_block_comments=False, rust_raw_strings=False)


COUNTERS = {
    ".py": python_lines,
    ".sh": shell_lines,
    ".bash": shell_lines,
    ".rs": rust_lines,
    ".c": c_lines,
    ".h": c_lines,
    ".cc": c_lines,
    ".cpp": c_lines,
    ".cxx": c_lines,
    ".hpp": c_lines,
    ".hh": c_lines,
    ".hxx": c_lines,
    ".hip": c_lines,
    ".css": c_lines,
    ".js": c_lines,
    ".jsx": c_lines,
    ".mjs": c_lines,
    ".cjs": c_lines,
    ".ts": c_lines,
    ".tsx": c_lines,
}


def counter_for(path: str, head: bytes):
    _, ext = os.path.splitext(path)
    if ext in COUNTERS:
        return COUNTERS[ext]
    if ext == "" and SHEBANG.match(head):
        return shell_lines
    return None


def main() -> int:
    raw = subprocess.check_output(["git", "ls-files", "-z"])
    out: dict[str, int] = {}
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        rel = entry.decode("utf-8", "surrogateescape")
        if not os.path.isfile(rel) or os.path.islink(rel):
            continue
        with open(rel, "rb") as fh:
            data = fh.read()
        fn = counter_for(rel, data[:128])
        if fn is None:
            continue
        out[rel] = fn(data.decode("utf-8", "replace"))
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
