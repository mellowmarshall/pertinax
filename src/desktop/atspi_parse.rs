use crate::dom::candidates::Candidate;
use crate::ledger::redact::looks_secret;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AtspiNode {
    pub id: String,
    pub role: String,
    pub name: String,
    pub value: Option<String>,
    pub has_actions: bool,
    pub path: Vec<u32>,
    pub ancestor: String,
}

struct ParsedLine {
    node: AtspiNode,
    is_password: bool,
    coords: Option<(i64, i64)>,
    labeled_by: Option<String>,
    description: Option<String>,
    state_text: String,
}

fn normalize_node_role(role: &str) -> String {
    match role.trim().to_ascii_lowercase().as_str() {
        "push button" | "push-button" => "button".into(),
        "text" | "entry" => "textbox".into(),
        "check box" | "check-box" => "checkbox".into(),
        "radio button" | "radio-button" => "radio".into(),
        other => other.into(),
    }
}

fn normalize_candidate_role(role: &str) -> String {
    match role.trim().to_ascii_lowercase().as_str() {
        "push button" | "push-button" | "toggle button" | "toggle-button" => "button".into(),
        "text" | "entry" | "password text" | "password-text" => "textbox".into(),
        "check box" | "check-box" => "checkbox".into(),
        "radio button" | "radio-button" => "radio".into(),
        "spin button" | "spin-button" => "spinbutton".into(),
        "combo box" | "combo-box" => "combobox".into(),
        "menu item" | "menu-item" => "menuitem".into(),
        "check menu item" | "check-menu-item" => "menuitemcheckbox".into(),
        "radio menu item" | "radio-menu-item" => "menuitemradio".into(),
        "page tab" | "page-tab" => "tab".into(),
        "tree item" | "tree-item" => "treeitem".into(),
        "list box" | "list-box" => "listbox".into(),
        "list item" | "list-item" => "listitem".into(),
        "table cell" | "table-cell" => "cell".into(),
        "table row" | "table-row" => "row".into(),
        other => other.into(),
    }
}

fn is_password_role(raw_role: &str) -> bool {
    raw_role.to_ascii_lowercase().contains("password")
}

fn is_secret_field_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [
        "password",
        "passcode",
        "passphrase",
        "one-time",
        "one time",
        "verification code",
        "security code",
        "otp",
        "totp",
        "pin",
        "cvv",
        "cvc",
        "api key",
        "access token",
        "secret",
        "recovery code",
    ]
    .iter()
    .any(|t| lower.contains(t))
}

fn redact_field_value(is_password: bool, name: &str, value: Option<String>) -> Option<String> {
    let v = value?;
    if is_password || is_secret_field_name(name) || looks_secret(&v) {
        None
    } else {
        Some(v)
    }
}

fn redact_node_name(name: String) -> String {
    if looks_secret(&name) {
        "[redacted]".into()
    } else {
        name
    }
}

fn take_quoted(s: &str) -> Option<(String, &str)> {
    let rest = s.strip_prefix('"')?;
    let mut out = String::new();
    let mut escaped = false;
    for (i, ch) in rest.char_indices() {
        if escaped {
            out.push(ch);
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some((out, &rest[i + 1..]));
        } else {
            out.push(ch);
        }
    }
    None
}

fn parse_coords_prefix(s: &str) -> Option<((i64, i64), &str)> {
    let rest = s.strip_prefix("@(")?;
    let (inner, after) = rest.split_once(')')?;
    let (xs, ys) = inner.split_once(',')?;
    Some(((xs.trim().parse::<i64>().ok()?, ys.trim().parse::<i64>().ok()?), after))
}

fn parse_path_prefix(s: &str) -> Option<(Vec<u32>, &str)> {
    let rest = s.strip_prefix("path=[")?;
    let (inner, after) = rest.split_once(']')?;
    let path = inner.split(',').filter_map(|p| p.trim().parse::<u32>().ok()).collect();
    Some((path, after))
}

fn is_control_role(role: &str) -> bool {
    matches!(
        role,
        "button" | "checkbox" | "radio" | "switch" | "menuitem" | "menuitemcheckbox" | "menuitemradio" | "tab" | "link" | "treeitem"
    )
}

fn is_value_input_role(role: &str) -> bool {
    matches!(role, "textbox" | "spinbutton" | "combobox" | "slider")
}

fn is_toggle_role(role: &str) -> bool {
    matches!(role, "checkbox" | "switch" | "radio")
}

fn is_uninformative_name(name: &str) -> bool {
    let t = name.trim();
    if t.is_empty() {
        return true;
    }
    let stripped = t.trim_end_matches(['%', '°']).trim();
    let stripped = stripped.strip_suffix("px").or_else(|| stripped.strip_suffix("pt")).unwrap_or(stripped).trim();
    !stripped.is_empty()
        && stripped.chars().any(|c| c.is_ascii_digit())
        && stripped.chars().all(|c| c.is_ascii_digit() || matches!(c, '.' | ',' | '-' | '+'))
}

fn clean_label_text(s: &str) -> String {
    s.trim().trim_end_matches([':', '*', ' ']).trim().to_string()
}

struct LabelItem {
    path: Vec<u32>,
    coords: Option<(i64, i64)>,
    text: String,
    claimed: bool,
}

fn find_preceding_label(labels: &mut [LabelItem], path: &[u32], coords: Option<(i64, i64)>) -> Option<String> {
    if path.len() >= 2 {
        let parent = &path[..path.len() - 1];
        let idx = path[path.len() - 1];
        let found = labels.iter().enumerate().rev().find_map(|(i, l)| {
            if l.claimed || l.path.len() != path.len() || l.path[..l.path.len() - 1] != *parent {
                return None;
            }
            let l_idx = l.path[l.path.len() - 1];
            if l_idx >= idx {
                return None;
            }
            let dist = idx - l_idx;
            match (l.coords, coords) {
                (Some((lx, ly)), Some((cx, cy))) => {
                    (dist <= 2 && (cy - ly).abs() <= 24 && (0..=420).contains(&(cx - lx))).then_some(i)
                }
                _ => (dist == 1).then_some(i),
            }
        });
        if let Some(i) = found {
            labels[i].claimed = true;
            return Some(labels[i].text.clone());
        }
    }
    if let Some((cx, cy)) = coords {
        let mut best: Option<(i64, usize)> = None;
        let start = labels.len().saturating_sub(24);
        for (i, l) in labels.iter().enumerate().skip(start).rev() {
            if l.claimed {
                continue;
            }
            let Some((lx, ly)) = l.coords else { continue };
            let dy = (cy - ly).abs();
            let dx = cx - lx;
            if dy <= 24 && (0..=420).contains(&dx) {
                let score = dy * 8 + dx;
                if best.is_none_or(|(bs, _)| score < bs) {
                    best = Some((score, i));
                }
            }
        }
        if let Some((_, i)) = best {
            labels[i].claimed = true;
            return Some(labels[i].text.clone());
        }
    }
    None
}

fn parse_lines(tree_md: &str) -> Vec<ParsedLine> {
    let mut parsed = Vec::new();
    let mut named_nodes: Vec<(Vec<u32>, String)> = Vec::new();
    for line in tree_md.lines() {
        let trimmed = line.trim_start();
        let Some(after_br) = trimmed.strip_prefix('[') else { continue };
        let Some((idx_str, after_idx)) = after_br.split_once(']') else { continue };
        if idx_str.is_empty() || !idx_str.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let after_idx = after_idx.trim_start();
        let Some(quote_pos) = after_idx.find('"') else { continue };
        let raw_role = after_idx[..quote_pos].trim();
        let is_password = is_password_role(raw_role);
        let role = normalize_node_role(raw_role);
        let Some((name, mut tail)) = take_quoted(&after_idx[quote_pos..]) else { continue };
        let mut path = Vec::new();
        let mut coords = None;
        let mut value: Option<String> = None;
        let mut labeled_by: Option<String> = None;
        let mut description: Option<String> = None;
        let mut state_text = String::new();
        let mut has_actions = false;
        while !tail.is_empty() {
            tail = tail.trim_start();
            if tail.is_empty() {
                break;
            }
            if let Some(v_rest) = tail.strip_prefix("value=")
                && let Some((val, next)) = take_quoted(v_rest)
            {
                value = Some(val);
                tail = next;
                continue;
            }
            if let Some(l_rest) = tail.strip_prefix("labeled_by=")
                && let Some((val, next)) = take_quoted(l_rest)
            {
                labeled_by = Some(clean_label_text(&val)).filter(|s| !s.is_empty());
                tail = next;
                continue;
            }
            if let Some(d_rest) = tail.strip_prefix("description=")
                && let Some((val, next)) = take_quoted(d_rest)
            {
                description = Some(clean_label_text(&val)).filter(|s| !s.is_empty());
                tail = next;
                continue;
            }
            if let Some(s_rest) = tail.strip_prefix("states=[")
                && let Some((inner, next)) = s_rest.split_once(']')
            {
                let kept: Vec<&str> = inner
                    .split(',')
                    .map(|s| s.trim().trim_matches(|c| matches!(c, '\'' | '"')))
                    .filter(|s| matches!(*s, "checked" | "selected" | "expanded" | "focused" | "disabled"))
                    .collect();
                if !kept.is_empty() {
                    state_text = kept.join(",");
                }
                tail = next;
                continue;
            }
            if let Some(a_rest) = tail.strip_prefix("actions=[")
                && let Some((inner, next)) = a_rest.split_once(']')
            {
                has_actions = !inner.trim().is_empty();
                tail = next;
                continue;
            }
            if let Some((xy, next)) = parse_coords_prefix(tail) {
                coords = Some(xy);
                tail = next;
                continue;
            }
            if let Some((p, next)) = parse_path_prefix(tail) {
                path = p;
                tail = next;
                continue;
            }
            if let Some(eq) = tail.find('=') {
                let sp = tail.find(' ').unwrap_or(tail.len());
                if eq < sp && tail[eq + 1..].starts_with('"')
                    && let Some((_, next)) = take_quoted(&tail[eq + 1..])
                {
                    tail = next;
                    continue;
                }
            }
            match tail.find(' ') {
                Some(sp) => tail = &tail[sp + 1..],
                None => break,
            }
        }
        let raw_name = name.trim().to_string();
        let value = redact_field_value(is_password, &raw_name, value);
        let clean_name = redact_node_name(raw_name);
        let ancestor = named_nodes
            .iter()
            .rev()
            .find(|(p, _)| !p.is_empty() && p.len() < path.len() && path.starts_with(p))
            .map(|(_, lbl)| lbl.clone())
            .unwrap_or_default();
        if !clean_name.is_empty() && !path.is_empty() {
            named_nodes.push((path.clone(), clean_name.clone()));
        }
        parsed.push(ParsedLine {
            node: AtspiNode {
                id: idx_str.to_string(),
                role,
                name: clean_name,
                value,
                has_actions,
                path,
                ancestor,
            },
            is_password,
            coords,
            labeled_by,
            description,
            state_text,
        });
    }
    parsed
}

pub fn parse_tree_nodes(tree_md: &str) -> Vec<AtspiNode> {
    parse_lines(tree_md).into_iter().map(|p| p.node).collect()
}

pub fn parse_tree_markdown_with_coords(tree_md: &str) -> Vec<(Candidate, Option<(i64, i64)>)> {
    let mut out = Vec::new();
    let mut controls: Vec<(Vec<u32>, String)> = Vec::new();
    let mut labels: Vec<LabelItem> = Vec::new();
    for item in parse_lines(tree_md) {
        let role = normalize_candidate_role(&item.node.role);
        let mut clean_name = item.node.name;
        let mut value = item.node.value;
        let mut state_text = item.state_text;
        if item.is_password {
            if state_text.is_empty() {
                state_text = "password".into();
            } else if !state_text.contains("password") {
                state_text.push_str(",password");
            }
        }
        if matches!(role.as_str(), "application" | "frame" | "dialog") {
            continue;
        }
        if role == "panel" && clean_name.is_empty() && value.is_none() {
            continue;
        }
        if role == "label" {
            let dup_child = !clean_name.is_empty()
                && controls.iter().any(|(cp, cn)| {
                    !cp.is_empty() && cp.len() < item.node.path.len() && item.node.path.starts_with(cp) && *cn == clean_name
                });
            if dup_child {
                continue;
            }
            let lbl = clean_label_text(&clean_name);
            if !lbl.is_empty() && !is_uninformative_name(&lbl) {
                labels.push(LabelItem {
                    path: item.node.path.clone(),
                    coords: item.coords,
                    text: lbl,
                    claimed: false,
                });
            }
        }
        let needs_label = (is_value_input_role(&role) && is_uninformative_name(&clean_name))
            || (is_toggle_role(&role) && clean_name.is_empty());
        if needs_label {
            let inferred = item
                .labeled_by
                .or_else(|| find_preceding_label(&mut labels, &item.node.path, item.coords))
                .or(item.description);
            if let Some(lbl) = inferred {
                let lbl = redact_node_name(lbl);
                if is_value_input_role(&role) && value.is_none() && !clean_name.is_empty() {
                    value = Some(clean_name);
                }
                clean_name = lbl;
                value = redact_field_value(item.is_password, &clean_name, value);
            }
        }
        if is_control_role(&role) && !clean_name.is_empty() && !item.node.path.is_empty() {
            controls.push((item.node.path, clean_name.clone()));
        }
        if clean_name.is_empty() && value.is_none() && !item.node.has_actions {
            continue;
        }
        let order = out.len();
        out.push((
            Candidate {
                id: item.node.id,
                role,
                name: clean_name,
                ancestor: item.node.ancestor,
                state: state_text,
                value,
                lexical: 0.0,
                order,
            },
            item.coords,
        ));
    }
    out
}

#[cfg(test)]
pub fn parse_tree_markdown(tree_md: &str) -> Vec<Candidate> {
    parse_tree_markdown_with_coords(tree_md).into_iter().map(|(c, _)| c).collect()
}
