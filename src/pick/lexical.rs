pub fn tokens(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| t.to_lowercase())
        .collect()
}

fn norm(s: &str) -> String {
    tokens(s).join(" ")
}

pub fn similarity(query: &str, name: &str) -> f64 {
    let q = norm(query);
    let n = norm(name);
    if q.is_empty() || n.is_empty() {
        return 0.0;
    }
    if q == n {
        return 1.0;
    }
    let qt = tokens(&q);
    let nt = tokens(&n);
    let hits = qt.iter().filter(|t| nt.contains(t)).count() as f64;
    let union = (qt.len() + nt.len()) as f64 - hits;
    let jaccard = if union > 0.0 { hits / union } else { 0.0 };
    let contain = if n.contains(&q) || q.contains(&n) {
        let (a, b) = (q.len().min(n.len()) as f64, q.len().max(n.len()) as f64);
        0.5 + 0.4 * a / b
    } else {
        0.0
    };
    let prefix = qt.iter().filter(|t| t.len() >= 3 && nt.iter().any(|w| w.starts_with(t.as_str()))).count() as f64
        / qt.len() as f64;
    jaccard.max(contain).max(0.6 * prefix).min(0.95)
}

pub fn score(query: &str, role_hint: Option<&str>, within: Option<&str>, role: &str, name: &str, ancestor: &str) -> f64 {
    let mut s = similarity(query, name);
    if let Some(r) = role_hint {
        s *= if r.eq_ignore_ascii_case(role) { 1.0 } else { 0.6 };
    }
    if let Some(w) = within {
        s *= if similarity(w, ancestor) >= 0.5 { 1.0 } else { 0.3 };
    }
    s.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_beats_partial_beats_unrelated() {
        let exact = similarity("Save", "save");
        let part = similarity("Save", "Save draft");
        let none = similarity("Save", "Delete account");
        assert_eq!(exact, 1.0);
        assert!(part > 0.5 && part < exact);
        assert_eq!(none, 0.0);
    }

    #[test]
    fn within_penalizes_wrong_region() {
        let a = score("Save", None, Some("Billing"), "button", "Save", "Billing");
        let b = score("Save", None, Some("Billing"), "button", "Save", "Shipping");
        assert!(a > b);
        assert_eq!(a, 1.0);
    }
}
