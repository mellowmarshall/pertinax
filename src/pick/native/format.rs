use super::SetConfig;
use std::collections::HashMap;

pub const PAIRS_PER_CHUNK: usize = 64;

fn collapse_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_ws = false;
    for ch in s.trim().chars() {
        if ch.is_whitespace() {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            out.push(ch);
            in_ws = false;
        }
    }
    out
}

pub fn normalize_verb(raw: Option<&str>) -> Option<&'static str> {
    let v = raw?.trim().to_ascii_lowercase();
    match v.as_str() {
        "click" | "tap" | "press" | "hover" => Some("click"),
        "type" | "fill" | "enter" | "input" => Some("fill"),
        "select" | "choose" => Some("select"),
        _ => None,
    }
}

fn strip_op_suffix(q: &str) -> (&str, Option<&'static str>) {
    let trimmed = q.trim_end();
    if !trimmed.ends_with(']') {
        return (q, None);
    }
    let Some(open) = trimmed.rfind('[') else {
        return (q, None);
    };
    let inside = &trimmed[open + 1..trimmed.len() - 1];
    let Some(rest) = inside.get(..3).filter(|p| p.eq_ignore_ascii_case("op:")).map(|_| &inside[3..]) else {
        return (q, None);
    };
    let token = rest.trim();
    if token.is_empty() || !token.bytes().all(|b| b.is_ascii_alphabetic() || b == b'_') {
        return (q, None);
    }
    (trimmed[..open].trim_end(), normalize_verb(Some(token)))
}

fn strip_lead_verb(q: &str) -> (&str, Option<&'static str>) {
    let Some(rest) = q.strip_prefix('[') else {
        return (q, None);
    };
    let Some(close) = rest.find(']') else {
        return (q, None);
    };
    let token = &rest[..close];
    if token.is_empty() || !token.bytes().all(|b| b.is_ascii_alphabetic() || b == b'_') {
        return (q, None);
    }
    let after = &rest[close + 1..];
    if after.is_empty() || !after.chars().next().is_some_and(char::is_whitespace) {
        return (q, None);
    }
    let Some(verb) = normalize_verb(Some(token)) else {
        return (q, None);
    };
    (after.trim_start(), Some(verb))
}

pub fn extract_verb_and_clean_query(query: &str, verb: Option<&str>) -> (String, Option<&'static str>) {
    let collapsed = collapse_ws(query);
    let mut eff = normalize_verb(verb);
    let (q1, op_v) = strip_op_suffix(&collapsed);
    if eff.is_none() && op_v.is_some() {
        eff = op_v;
    }
    let (q2, lead_v) = strip_lead_verb(q1);
    if let Some(lv) = lead_v {
        if eff.is_none() {
            eff = Some(lv);
        }
        return (q2.to_string(), eff);
    }
    (q1.to_string(), eff)
}

fn cand_ancestor(cand: &str) -> &str {
    cand.split('|').nth(2).map(str::trim).unwrap_or("")
}

fn replace_cand_ancestor(cand: &str, new_anc: &str) -> String {
    let mut parts: Vec<String> = cand.split('|').map(|p| p.trim().to_string()).collect();
    while parts.len() < 5 {
        parts.push(String::new());
    }
    parts[2] = new_anc.trim().to_string();
    parts.join(" | ")
}

pub fn hoist_shared_ancestor(cands: &[String]) -> (String, Vec<String>) {
    if cands.len() < 2 {
        return (String::new(), cands.to_vec());
    }
    let ancs: Vec<&str> = cands.iter().map(|c| cand_ancestor(c)).collect();
    let mut counts: HashMap<&str, (usize, usize)> = HashMap::new();
    for (idx, &a) in ancs.iter().enumerate() {
        if !a.is_empty() {
            counts.entry(a).and_modify(|e| e.0 += 1).or_insert((1, idx));
        }
    }
    let Some((&top_anc, &(top_cnt, _))) = counts.iter().max_by(|a, b| a.1.0.cmp(&b.1.0).then(b.1.1.cmp(&a.1.1))) else {
        return (String::new(), cands.to_vec());
    };
    if (top_cnt as f64) < (cands.len() as f64) * 0.80 {
        return (String::new(), cands.to_vec());
    }
    let stripped = cands
        .iter()
        .zip(ancs.iter())
        .map(|(c, &a)| if a == top_anc { replace_cand_ancestor(c, "") } else { c.clone() })
        .collect();
    (top_anc.to_string(), stripped)
}

pub fn strip_specials(text: &str, specials: &[String]) -> String {
    let mut out = text.to_string();
    for tok in specials {
        if !tok.is_empty() && out.contains(tok.as_str()) {
            out = out.replace(tok.as_str(), " ");
        }
    }
    out
}

pub fn format_pairs(query: &str, cands: &[String], specials: &[String], cfg: &SetConfig, within: Option<&str>, verb: Option<&str>) -> Vec<(String, String)> {
    let (mut q, eff_verb) = extract_verb_and_clean_query(query, verb);
    let (shared_title, out_cands) = if cfg.title_hoist && cands.len() >= 2 { hoist_shared_ancestor(cands) } else { (String::new(), cands.to_vec()) };
    let w = within.unwrap_or("").trim();
    if !w.is_empty() && !q.contains(&format!("| {w}")) {
        q = format!("{q} | {w}");
    }
    if !shared_title.is_empty() && !q.contains(&format!("title: {shared_title}")) && !shared_title.eq_ignore_ascii_case(w) {
        q = format!("{q} | title: {shared_title}");
    }
    if let Some(v) = eff_verb {
        q = format!("[{v}] {q}");
    }
    let clean_q = strip_specials(&q, specials);
    out_cands.into_iter().map(|c| (clean_q.clone(), strip_specials(&c, specials))).collect()
}

pub fn expand_batch_pairs(items: &[(String, Vec<String>, Option<String>)], specials: &[String], cfg: &SetConfig) -> (Vec<(String, String)>, Vec<usize>) {
    let mut pairs = Vec::new();
    let mut sizes = Vec::with_capacity(items.len());
    if items.is_empty() {
        return (pairs, sizes);
    }
    let first = &items[0].1;
    let shared = items.len() > 1 && items[1..].iter().all(|(_, c, _)| c == first);
    if shared {
        let (shared_title, out_cands) = if cfg.title_hoist && first.len() >= 2 { hoist_shared_ancestor(first) } else { (String::new(), first.clone()) };
        let clean_cands: Vec<String> = out_cands.iter().map(|c| strip_specials(c, specials)).collect();
        for (q, cands, verb) in items {
            let (mut q_clean, eff_verb) = extract_verb_and_clean_query(q, verb.as_deref());
            if !shared_title.is_empty() && !q_clean.contains(&format!("title: {shared_title}")) {
                q_clean = format!("{q_clean} | title: {shared_title}");
            }
            if let Some(v) = eff_verb {
                q_clean = format!("[{v}] {q_clean}");
            }
            let clean_q = strip_specials(&q_clean, specials);
            for c in &clean_cands {
                pairs.push((clean_q.clone(), c.clone()));
            }
            sizes.push(cands.len());
        }
        return (pairs, sizes);
    }
    for (q, cands, verb) in items {
        pairs.extend(format_pairs(q, cands, specials, cfg, None, verb.as_deref()));
        sizes.push(cands.len());
    }
    (pairs, sizes)
}

pub fn chunk_ends(lengths: &[usize], chunk: usize, budget: Option<usize>, tight: bool) -> Result<Vec<usize>, String> {
    if chunk == 0 {
        return Err("chunk size must be positive".into());
    }
    let n = lengths.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if let Some(b) = budget
        && (b == 0 || lengths[n - 1] > b)
    {
        return Err("sequence exceeds chunk token budget".into());
    }
    let sum_len: usize = lengths.iter().sum();
    let fits_budget = budget.is_none_or(|b| n * lengths[n - 1] <= b);
    if n <= chunk && fits_budget && (!tight || n * lengths[n - 1] - sum_len < 256) {
        return Ok(vec![n]);
    }
    if !tight {
        let mut ends = Vec::new();
        let mut start = 0;
        for (end_idx, &width) in lengths.iter().enumerate() {
            let end = end_idx + 1;
            let over_budget = budget.is_some_and(|b| (end - start) * width > b);
            if end - start > chunk || over_budget {
                ends.push(end - 1);
                start = end - 1;
            }
        }
        ends.push(n);
        return Ok(ends);
    }
    let launch_cost = 256usize;
    let mut costs = vec![0usize; n + 1];
    let mut prev = vec![0usize; n + 1];
    for end in 1..=n {
        let width = lengths[end - 1];
        let cap = budget.map_or(chunk, |b| chunk.min(b / width)).max(1);
        let lo = end.saturating_sub(cap);
        let mut best_cost = usize::MAX;
        let mut best_start = lo;
        for (i, &prev_cost) in costs.iter().enumerate().take(end).skip(lo) {
            let c = prev_cost + (end - i) * width;
            if c < best_cost {
                best_cost = c;
                best_start = i;
            }
        }
        costs[end] = best_cost + launch_cost;
        prev[end] = best_start;
    }
    let mut ends = Vec::new();
    let mut cur = n;
    while cur > 0 {
        ends.push(cur);
        cur = prev[cur];
    }
    ends.reverse();
    Ok(ends)
}

pub fn relative_scores(logits: &[f32]) -> Result<(Vec<f64>, Vec<f64>, f64), String> {
    if logits.is_empty() {
        return Ok((Vec::new(), Vec::new(), 1.0));
    }
    if logits.iter().any(|x| !x.is_finite()) {
        return Err("non-finite logits from set model".into());
    }
    let none = f64::from(logits[0]);
    let rel: Vec<f64> = logits[1..].iter().map(|&x| f64::from(x) - none).collect();
    let max_v = rel.iter().copied().fold(0.0f64, f64::max);
    let mut exps = Vec::with_capacity(rel.len() + 1);
    exps.push((-max_v).exp());
    for &r in &rel {
        exps.push((r - max_v).exp());
    }
    let sum: f64 = exps.iter().sum();
    let abst = exps[0] / sum;
    let scores = exps[1..].iter().map(|&e| e / sum).collect();
    Ok((scores, rel, abst))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_verbs_hoists_ancestors_and_computes_scores() {
        let cfg = SetConfig::default();
        let specials = vec!["[CLS]".into(), "[SEP]".into()];
        let cands = vec![
            "button | Save | Settings |  | ".into(),
            "button | Cancel | Settings |  | ".into(),
            "link | Help | Settings |  | ".into(),
        ];
        let pairs = format_pairs("Save changes [op: click]", &cands, &specials, &cfg, None, None);
        assert_eq!(pairs.len(), 3);
        assert_eq!(pairs[0].0, "[click] Save changes | title: Settings");
        assert_eq!(pairs[0].1, "button | Save |  |  | ");
        let (scores, rel, abst) = relative_scores(&[0.0, 2.0, -1.0]).unwrap();
        assert_eq!(rel, vec![2.0, -1.0]);
        assert!((scores.iter().sum::<f64>() + abst - 1.0).abs() < 1e-12);
        assert!(scores[0] > 0.8);
    }

    #[test]
    fn tight_chunk_ends_matches_expected_splits() {
        assert_eq!(chunk_ends(&[10, 12, 14, 200], 64, Some(8192), true).unwrap(), vec![3, 4]);
        assert_eq!(chunk_ends(&[10, 11, 12], 64, Some(8192), true).unwrap(), vec![3]);
        assert_eq!(chunk_ends(&[256; 40], 64, Some(8192), true).unwrap(), vec![8, 40]);
        assert_eq!(chunk_ends(&[], 64, Some(8192), true).unwrap(), Vec::<usize>::new());
        assert!(chunk_ends(&[10], 0, Some(8192), true).is_err());
    }

    #[test]
    fn non_ascii_bracketed_queries_do_not_panic() {
        for q in ["Select language [niño]", "Open [abé]", "Pick [x日本]", "Click [€]"] {
            let (clean, verb) = extract_verb_and_clean_query(q, None);
            assert_eq!(clean, q);
            assert_eq!(verb, None);
        }
        assert_eq!(extract_verb_and_clean_query("Save [OP: click]", None), ("Save".into(), Some("click")));
    }
}
