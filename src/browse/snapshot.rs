use crate::grammar::roles::is_context_role;

#[derive(Debug, Clone, PartialEq)]
pub struct Element {
    pub ref_id: String,
    pub role: String,
    pub name: String,
    pub ancestor: String,
    pub state: String,
    pub value: Option<String>,
    pub order: usize,
}

#[derive(Debug, Clone, Default)]
pub struct Snapshot {
    pub note: Option<String>,
    pub lines: Vec<String>,
    pub elements: Vec<Element>,
}

struct Parsed {
    normalized: String,
    indent: usize,
    role: String,
    name: String,
    ref_id: Option<String>,
    state: Vec<String>,
    value: Option<String>,
}

impl Snapshot {
    pub fn parse(text: &str) -> Snapshot {
        let mut snap = Snapshot::default();
        let mut stack: Vec<Frame> = Vec::new();
        for raw in text.lines() {
            let Some(p) = parse_line(raw) else {
                let t = raw.trim();
                if !t.is_empty() && snap.lines.is_empty() && snap.note.is_none() {
                    snap.note = Some(t.to_string());
                }
                continue;
            };
            snap.lines.push(p.normalized.clone());
            while stack.last().is_some_and(|f| f.indent >= p.indent) {
                stack.pop();
            }
            let ancestor = ancestor_of(&stack);
            let label = if p.name.is_empty() { p.role.clone() } else { p.name.clone() };
            let named = !p.name.is_empty();
            let guard = named && GUARD.contains(&p.role.as_str());
            let context = is_context_role(&p.role) && !(!named && WEAK.contains(&p.role.as_str()) && stack.iter().any(|f| f.named));
            if let Some(ref_id) = p.ref_id {
                snap.elements.push(Element {
                    order: snap.elements.len(),
                    ref_id,
                    role: p.role,
                    name: p.name,
                    ancestor,
                    state: p.state.join(","),
                    value: p.value,
                });
            }
            if context {
                stack.push(Frame { indent: p.indent, guard, named, label });
            }
        }
        snap
    }

    pub fn by_ref(&self, ref_id: &str) -> Option<&Element> {
        self.elements.iter().find(|e| e.ref_id == ref_id)
    }

    pub fn contains_text(&self, needle: &str) -> bool {
        let n = needle.to_lowercase();
        self.lines.iter().any(|l| l.to_lowercase().contains(&n))
    }

    pub fn has_exact_name(&self, needle: &str) -> bool {
        let n = needle.trim();
        !n.is_empty() && self.elements.iter().any(|e| e.name.eq_ignore_ascii_case(n))
    }

    pub fn merge_elements(&mut self, extra: Snapshot) {
        for mut el in extra.elements {
            if !self.elements.iter().any(|e| e.ref_id == el.ref_id) {
                el.order = self.elements.len();
                self.elements.push(el);
            }
        }
        for line in extra.lines {
            if !self.lines.iter().any(|l| l == &line) {
                self.lines.push(line);
            }
        }
    }

    pub fn interactive_count(&self) -> usize {
        self.elements.len()
    }
}

struct Frame {
    indent: usize,
    label: String,
    named: bool,
    guard: bool,
}

const GUARD: &[&str] = &["dialog", "alertdialog", "form"];
const WEAK: &[&str] = &["row", "table"];

fn ancestor_of(stack: &[Frame]) -> String {
    let Some(near) = stack.last() else { return String::new() };
    match stack.iter().rev().skip(1).find(|f| f.guard) {
        Some(g) if !near.guard => format!("{} / {}", near.label, g.label),
        _ => near.label.clone(),
    }
}

fn parse_line(raw: &str) -> Option<Parsed> {
    let spaces = raw.len() - raw.trim_start_matches(' ').len();
    let body = raw[spaces..].strip_prefix("- ")?;
    let (role, mut rest) = match body.find([' ', ':']) {
        Some(i) => (&body[..i], &body[i..]),
        None => (body, ""),
    };
    if role.is_empty() || !role.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
        return None;
    }
    rest = rest.trim_start();
    let mut name = String::new();
    let mut name_raw = "";
    if rest.starts_with('"') {
        let (n, after) = take_quoted(rest)?;
        name_raw = &rest[..rest.len() - after.len()];
        name = n;
        rest = after.trim_start();
    }
    let mut kept: Vec<String> = Vec::new();
    let mut ref_id = None;
    let mut state = Vec::new();
    let mut value = None;
    if rest.starts_with('[') {
        let end = find_bracket_end(rest)?;
        let inner = &rest[1..end];
        rest = rest[end + 1..].trim_start();
        let mut loose = Vec::new();
        for tok in split_attrs(inner) {
            if let Some(r) = tok.strip_prefix("ref=") {
                ref_id = Some(r.to_string());
                continue;
            }
            kept.push(tok.clone());
            if let Some((k, v)) = tok.split_once('=') {
                let v = v.trim_matches('"').to_string();
                if matches!(k, "selected" | "value") {
                    value = Some(v);
                } else {
                    state.push(format!("{k}={v}"));
                }
            } else {
                loose.push(tok);
            }
        }
        if !loose.is_empty() {
            state.push(loose.join(" "));
        }
    }
    if let Some(v) = rest.strip_prefix(':') {
        let v = v.trim();
        if !v.is_empty() && value.is_none() {
            value = Some(v.trim_matches('"').to_string());
        }
    }
    let mut normalized = format!("{}- {role}", &raw[..spaces]);
    if !name_raw.is_empty() {
        normalized.push(' ');
        normalized.push_str(name_raw);
    }
    if !kept.is_empty() {
        normalized.push_str(&format!(" [{}]", kept.join(" ")));
    }
    let tail = rest.trim_end();
    if !tail.is_empty() {
        if !tail.starts_with(':') {
            normalized.push(' ');
        }
        normalized.push_str(tail);
    }
    Some(Parsed { normalized, indent: spaces, role: role.to_string(), name, ref_id, state, value })
}

fn take_quoted(s: &str) -> Option<(String, &str)> {
    let mut out = String::new();
    let mut chars = s.char_indices().skip(1);
    while let Some((i, c)) = chars.next() {
        match c {
            '\\' => {
                if let Some((_, n)) = chars.next() {
                    out.push(n);
                }
            }
            '"' => return Some((out, &s[i + 1..])),
            _ => out.push(c),
        }
    }
    None
}

fn find_bracket_end(s: &str) -> Option<usize> {
    let mut in_q = false;
    let mut esc = false;
    for (i, c) in s.char_indices() {
        if esc {
            esc = false;
            continue;
        }
        match c {
            '\\' => esc = true,
            '"' => in_q = !in_q,
            ']' if !in_q => return Some(i),
            _ => {}
        }
    }
    None
}

fn split_attrs(inner: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_q = false;
    let mut esc = false;
    for c in inner.chars() {
        if esc {
            esc = false;
            cur.push(c);
            continue;
        }
        match c {
            '\\' if in_q => {
                esc = true;
                cur.push(c);
            }
            '"' => {
                in_q = !in_q;
                cur.push(c);
            }
            ' ' if !in_q => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_keep_enclosing_dialog_and_unnamed_rows_never_shadow() {
        let text = "- dialog \"Delete workspace?\"\n  - table \"Members\"\n    - row \"Ada\"\n      - button \"Confirm\" [ref=e1]\n- heading \"Billing\" [level=2]\n  - table\n    - row\n      - button \"Save\" [ref=e2]\n- table \"Users\"\n  - row \"User 057\"\n    - button \"Edit\" [ref=e3]\n";
        let s = Snapshot::parse(text);
        let anc = |r: &str| s.by_ref(r).unwrap().ancestor.clone();
        assert_eq!(anc("e1"), "Ada / Delete workspace?");
        assert_eq!(anc("e2"), "Billing");
        assert_eq!(anc("e3"), "User 057");
        let t = crate::safety::confirm::Target { name: "Confirm", role: "button", ancestor: &anc("e1"), state: "" };
        assert!(crate::safety::confirm::check(crate::grammar::step::Verb::Click, crate::safety::confirm::Ask::default(), Some(t)).is_some());
    }

    const REAL: &str = include_str!("../../tests/fixtures/fixture_snapshot.txt");

    #[test]
    fn parses_real_browse_snapshot() {
        let s = Snapshot::parse(REAL);
        assert_eq!(s.interactive_count(), 9);
        let e2 = s.by_ref("e2").unwrap();
        assert_eq!((e2.role.as_str(), e2.name.as_str(), e2.ancestor.as_str()), ("button", "Save", "Shipping"));
        let e5 = s.by_ref("e5").unwrap();
        assert_eq!(e5.ancestor, "Billing");
        let e4 = s.by_ref("e4").unwrap();
        assert_eq!(e4.value.as_deref(), Some("Mexico"));
        assert_eq!(e4.state, "2 options");
        assert!(s.contains_text("status \"Idle\""));
    }

    #[test]
    fn scoped_note_and_escapes() {
        let s = Snapshot::parse("scoped to <main>; note\n- button \"Say \\\"hi\\\"\" [ref=e1 disabled]\n");
        assert_eq!(s.note.as_deref(), Some("scoped to <main>; note"));
        let e = s.by_ref("e1").unwrap();
        assert_eq!(e.name, "Say \"hi\"");
        assert_eq!(e.state, "disabled");
    }

    #[test]
    fn ref_text_inside_name_and_escaped_quotes_survive() {
        let s = Snapshot::parse("- button \"Go [ref=e1] now\" [ref=e7 value=\"a\\\" b\"]\n");
        let e = s.by_ref("e7").unwrap();
        assert_eq!(e.name, "Go [ref=e1] now");
        assert_eq!(e.value.as_deref(), Some("a\\\" b"));
        assert_eq!(s.lines[0], "- button \"Go [ref=e1] now\" [value=\"a\\\" b\"]");
    }

    #[test]
    fn context_roles_with_refs_become_ancestors() {
        let s = Snapshot::parse("- dialog \"Delete account?\" [ref=e1]\n  - button \"Confirm\" [ref=e2]\n");
        assert_eq!(s.by_ref("e2").unwrap().ancestor, "Delete account?");
        let v2 = Snapshot::parse(include_str!("../../tests/fixtures/fixture_snapshot_v2.txt"));
        let confirm = v2.elements.iter().find(|e| e.name == "Confirm").unwrap();
        assert_eq!(confirm.ancestor, "Delete account?");
    }

    #[test]
    fn normalized_lines_drop_ref_ids() {
        let s = Snapshot::parse("- combobox \"C\" [ref=e4 selected=\"A\"]\n- button \"B\" [ref=e9]\n");
        assert_eq!(s.lines, vec!["- combobox \"C\" [selected=\"A\"]", "- button \"B\""]);
    }
}
