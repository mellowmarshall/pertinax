use crate::dom::candidates::Candidate;

fn normalize_role(role: &str) -> String {
    match role.trim().to_ascii_lowercase().as_str() {
        "push button" => "button".into(),
        "text" | "entry" => "textbox".into(),
        "check box" => "checkbox".into(),
        "radio button" => "radio".into(),
        other => other.into(),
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

fn parse_path(tail: &str) -> Vec<u32> {
    let Some(pos) = tail.find("path=[") else { return Vec::new() };
    let rest = &tail[pos + 6..];
    let Some((inner, _)) = rest.split_once(']') else { return Vec::new() };
    inner.split(',').filter_map(|p| p.trim().parse::<u32>().ok()).collect()
}

fn is_control_role(role: &str) -> bool {
    matches!(role, "button" | "toggle button" | "checkbox" | "radio" | "menu item" | "tab" | "link")
}

pub fn parse_tree_markdown(tree_md: &str) -> Vec<Candidate> {
    let mut cands = Vec::new();
    let mut controls: Vec<(Vec<u32>, String)> = Vec::new();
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
        let role = normalize_role(raw_role);
        let Some((name, full_tail)) = take_quoted(&after_idx[quote_pos..]) else { continue };
        let path = parse_path(full_tail);
        let mut tail = full_tail;
        let mut value: Option<String> = None;
        let mut has_actions = false;
        while !tail.is_empty() {
            tail = tail.trim_start();
            if let Some(v_rest) = tail.strip_prefix("value=") {
                if let Some((val, next)) = take_quoted(v_rest) {
                    value = Some(val);
                    tail = next;
                    continue;
                }
            }
            if let Some(a_rest) = tail.strip_prefix("actions=[") {
                if let Some((inner, next)) = a_rest.split_once(']') {
                    has_actions = !inner.trim().is_empty();
                    tail = next;
                    continue;
                }
            }
            if tail.starts_with("path=") {
                break;
            }
            match tail.find(' ') {
                Some(sp) => tail = &tail[sp + 1..],
                None => break,
            }
        }
        let clean_name = name.trim().to_string();
        let ancestor = named_nodes
            .iter()
            .rev()
            .find(|(p, _)| !p.is_empty() && p.len() < path.len() && path.starts_with(p))
            .map(|(_, lbl)| lbl.clone())
            .unwrap_or_default();
        if !clean_name.is_empty() && !path.is_empty() {
            named_nodes.push((path.clone(), clean_name.clone()));
        }
        if matches!(role.as_str(), "application" | "frame" | "dialog") {
            continue;
        }
        if role == "panel" && clean_name.is_empty() && value.is_none() {
            continue;
        }
        if role == "label"
            && !clean_name.is_empty()
            && controls.iter().any(|(cp, cn)| !cp.is_empty() && cp.len() < path.len() && path.starts_with(cp) && *cn == clean_name)
        {
            continue;
        }
        if is_control_role(&role) && !clean_name.is_empty() && !path.is_empty() {
            controls.push((path, clean_name.clone()));
        }
        if clean_name.is_empty() && value.is_none() && !has_actions {
            continue;
        }
        let order = cands.len();
        let value = (!role.contains("password")).then_some(value).flatten();
        cands.push(Candidate {
            id: idx_str.to_string(),
            role,
            name: clean_name,
            ancestor,
            state: String::new(),
            value,
            lexical: 0.0,
            order,
        });
    }
    cands
}
