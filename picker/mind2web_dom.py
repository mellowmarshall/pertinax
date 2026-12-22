from __future__ import annotations

import html
import re
from typing import Iterator

from v5_format import strip_raw_tags

NAME_LIMIT = 96
CONTEXT_LIMIT = 48
SERIALIZED_WORDS = 36
STATE_RESERVE = 4

_TAG = re.compile(r"<(/?)([a-zA-Z][\w:-]*)((?:[^>\"']|\"[^\"]*\"|'[^']*')*)>")
_ATTR = re.compile(r"([^\s=\"'>/]+)\s*=\s*(\"[^\"]*\"|'[^']*')")
_WS = re.compile(r"\s+")
_VOID = frozenset("area base br col embed hr img input link meta param source track wbr".split())
_RAW_TEXT = frozenset({"script", "style", "noscript", "template"})
_HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_CONTROLS = frozenset({"input", "select", "textarea"})
_LABEL_SCOPE_END = frozenset({"#root", "html", "body", "form", "fieldset", "table"})
_BUTTON_TYPES = frozenset({"submit", "button", "reset", "image"})
_TAG_ROLE = {
    "a": "link", "button": "button", "textarea": "textbox", "option": "option", "summary": "summary", "td": "cell", "tr": "row", "img": "img",
}
_INPUT_ROLE = {"checkbox": "checkbox", "radio": "radio", "search": "searchbox", "number": "spinbutton", "range": "slider", "hidden": "", "file": "", "color": ""}
_LANDMARK = {
    "nav": "navigation", "header": "banner", "footer": "contentinfo", "main": "main", "aside": "complementary", "form": "form", "dialog": "dialog",
    "section": "region", "article": "article", "table": "table", "fieldset": "group",
}
_CONTEXT_ROLES = frozenset(
    {"region", "navigation", "main", "form", "dialog", "alertdialog", "group", "banner", "contentinfo", "complementary", "tabpanel", "menu", "table", "search", "article"}
)
_NAMED_ONLY = frozenset({"region", "group", "article", "table", "tabpanel", "menu"})
_GUARDS = frozenset({"dialog", "alertdialog", "form"})


class Node:
    __slots__ = ("tag", "attrs", "parent", "kids", "order", "heading")

    def __init__(self, tag: str, attrs: dict[str, str], parent: Node | None, order: int) -> None:
        self.tag, self.attrs, self.parent, self.order = tag, attrs, parent, order
        self.kids: list[Node | str] = []
        self.heading = ""

    def get(self, key: str) -> str:
        return _WS.sub(" ", self.attrs.get(key, "")).strip()

    def ancestors(self, limit: int = 64) -> list[Node]:
        out: list[Node] = []
        cur = self.parent
        while cur is not None and len(out) < limit:
            out.append(cur)
            cur = cur.parent
        return out

    def walk(self) -> Iterator[Node]:
        stack = [self]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(k for k in reversed(node.kids) if isinstance(k, Node))


def parse_page(source: str) -> dict[str, Node]:
    root = cur = Node("#root", {}, None, 0)
    by_id: dict[str, Node] = {}
    pos = count = 0
    skip = ""
    for m in _TAG.finditer(source):
        tag = m.group(2).lower()
        if skip:
            skip = "" if m.group(1) and tag == skip else skip
            pos = m.end()
            continue
        text = source[pos : m.start()].strip()
        if text:
            cur.kids.append(html.unescape(text))
        pos = m.end()
        if m.group(1):
            node = cur
            while node is not root and node.tag != tag:
                node = node.parent
            if node is not root:
                if tag in _HEADINGS or node.get("role") == "heading":
                    label = text_of(node, limit=CONTEXT_LIMIT)
                    for anc in node.ancestors(3):
                        anc.heading = label or anc.heading
                cur = node.parent
            continue
        count += 1
        closed = m.group(3).rstrip().endswith("/")
        node = Node(tag, {a.group(1).lower(): html.unescape(a.group(2)[1:-1]) for a in _ATTR.finditer(m.group(3))}, cur, count)
        cur.kids.append(node)
        if node.attrs.get("backend_node_id"):
            by_id[node.attrs["backend_node_id"]] = node
        if tag in _RAW_TEXT and not closed:
            skip = tag
        elif tag not in _VOID and not closed:
            cur = node
    return by_id


def rendered(node: Node) -> bool:
    return not node.attrs.get("bounding_box_rect", "").startswith("-1,-1,-1,-1")


def text_of(node: Node, exclude: Node | None = None, limit: int = NAME_LIMIT) -> str:
    parts: list[str] = []

    def visit(n: Node, top: bool) -> None:
        if n is exclude or len(parts) > 24:
            return
        if not top:
            if n.get("aria_label"):
                parts.append(strip_raw_tags(n.get("aria_label")))
                return
            if n.tag in _CONTROLS or not rendered(n):
                return
            if n.tag == "img" and n.get("alt"):
                parts.append(n.get("alt"))
        for k in n.kids:
            if isinstance(k, Node):
                visit(k, False)
            else:
                parts.append(k)

    visit(node, True)
    return _WS.sub(" ", " ".join(parts)).strip()[:limit].strip()


def input_type(node: Node) -> str:
    return node.get("type").lower() or "text"


def label_for(node: Node) -> str:
    for anc in node.ancestors(4):
        if anc.tag == "label":
            return text_of(anc, exclude=node)
    if node.parent is None:
        return ""
    siblings = [k for k in node.parent.kids if isinstance(k, Node)]
    i = next(k for k, s in enumerate(siblings) if s is node)
    before, after = siblings[max(0, i - 1) : i], siblings[i + 1 : i + 2]
    for s in after + before if input_type(node) in ("checkbox", "radio") else before + after:
        if s.tag == "label" and text_of(s):
            return text_of(s)
    for anc in node.ancestors(3):
        if anc.tag in _LABEL_SCOPE_END:
            break
        inner = list(anc.walk())
        if sum(n.tag in _CONTROLS and input_type(n) != "hidden" for n in inner) > 1:
            break
        label = next((text_of(n) for n in inner if n.tag == "label" and text_of(n)), "")
        if label:
            return label
    return ""


def accessible_name(node: Node) -> str:
    kind = input_type(node) if node.tag == "input" else ""
    if node.get("aria_label"):
        name = node.get("aria_label")
    elif kind in _BUTTON_TYPES:
        name = node.get("value") or node.get("alt") or node.get("title") or ("Submit" if kind == "submit" else "")
    elif node.tag in _CONTROLS:
        name = label_for(node) or node.get("placeholder") or node.get("title")
    else:
        name = text_of(node) or node.get("title") or node.get("alt") or node.get("placeholder")
    return strip_raw_tags(name)[:NAME_LIMIT].strip()


def live_role(node: Node) -> str:
    role = node.get("role").lower()
    if role:
        return role
    if node.tag == "input":
        kind = input_type(node)
        return "button" if kind in _BUTTON_TYPES else _INPUT_ROLE.get(kind, "textbox")
    if node.tag == "select":
        return "listbox" if "multiple" in node.attrs else "combobox"
    return _TAG_ROLE.get(node.tag, "generic")


def live_context(node: Node) -> str:
    near = ""
    near_guard = False
    for anc in node.ancestors():
        role = anc.get("role").lower() or _LANDMARK.get(anc.tag, "")
        named = strip_raw_tags(anc.get("aria_label"))[:CONTEXT_LIMIT].strip()
        label = anc.heading or named
        if not label and role in _CONTEXT_ROLES - _NAMED_ONLY:
            label = role
        if not label:
            continue
        guard = role in _GUARDS
        if not near:
            near, near_guard = label, guard
        elif guard and not near_guard and label != near:
            return f"{near} / {label}"
    return near


def live_state_value(node: Node) -> tuple[str, str]:
    if node.tag == "select":
        options = [n for n in node.walk() if n.tag == "option"]
        chosen = next((o for o in options if o.get("option_selected") == "true"), options[0] if options else None)
        value = (text_of(chosen, limit=CONTEXT_LIMIT) or chosen.get("label")) if chosen is not None else ""
        return f"{len(options)} options" if options else "", value
    state = "checked" if node.get("input_checked") == "true" else ""
    if live_role(node) in ("textbox", "searchbox", "combobox", "spinbutton") and input_type(node) != "password":
        return state, (node.get("input_value") or node.get("text_value"))[:CONTEXT_LIMIT].strip()
    return state, ""


def serialize(role: str, name: str, context: str, state: str, value: str) -> str:
    budget = SERIALIZED_WORDS
    reserve = STATE_RESERVE if state.strip() else 0
    out: list[str] = []
    for i, field in enumerate((role, name, context, state, value)):
        words = field.replace("|", " ").split()
        take = words[: max(0, budget - (reserve if i < 3 else 0))]
        budget -= len(take)
        out.append(" ".join(take))
    return " | ".join(out)
