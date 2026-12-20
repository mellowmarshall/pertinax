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
        let mut stack: Vec<(usize, String)> = Vec::new();
        for raw in text.lines() {
            let Some(p) = parse_line(raw) else {
                let t = raw.trim();
                if !t.is_empty() && snap.lines.is_empty() && snap.note.is_none() {
                    snap.note = Some(t.to_string());
                }
                continue;
            };
            snap.lines.push(normalize(raw));
            while stack.last().is_some_and(|(i, _)| *i >= p.indent) {
                stack.pop();
            }
            let ancestor = stack.last().map(|(_, l)| l.clone()).unwrap_or_default();
            match p.ref_id {
                Some(ref_id) => snap.elements.push(Element {
                    order: snap.elements.len(),
                    ref_id,
                    role: p.role,
                    name: p.name,
                    ancestor,
                    state: p.state.join(","),
                    value: p.value,
                }),
                None if is_context_role(&p.role) => {
                    let label = if p.name.is_empty() { p.role } else { p.name };
                    stack.push((p.indent, label));
                }
                None => {}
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

    pub fn interactive_count(&self) -> usize {
        self.elements.len()
    }
}

fn normalize(raw: &str) -> String {
    let trimmed = raw.trim_end();
    match (trimmed.find("[ref="), trimmed.find("[ref=").and_then(|s| trimmed[s..].find([' ', ']']).map(|e| s + e))) {
        (Some(s), Some(e)) => {
            let rest = &trimmed[e..];
            let rest = rest.strip_prefix(' ').map(|r| format!("[{r}")).unwrap_or_else(|| rest[1..].to_string());
            format!("{}{}", &trimmed[..s], rest).trim_end().to_string()
        }
        _ => trimmed.to_string(),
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
    if rest.starts_with('"') {
        let (n, after) = take_quoted(rest)?;
        name = n;
        rest = after.trim_start();
    }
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
            } else if let Some((k, v)) = tok.split_once('=') {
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
    Some(Parsed { indent: spaces, role: role.to_string(), name, ref_id, state, value })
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
    for c in inner.chars() {
        match c {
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
    fn normalized_lines_drop_ref_ids() {
        let s = Snapshot::parse("- combobox \"C\" [ref=e4 selected=\"A\"]\n- button \"B\" [ref=e9]\n");
        assert_eq!(s.lines, vec!["- combobox \"C\" [selected=\"A\"]", "- button \"B\""]);
    }
}
