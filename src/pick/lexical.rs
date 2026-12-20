pub fn invisible(c: char) -> bool {
    matches!(c as u32,
        0x00AD | 0x034F | 0x061C | 0x115F | 0x1160 | 0x17B4 | 0x17B5 | 0x180B..=0x180F
        | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x206F | 0x3164 | 0xFE00..=0xFE0F
        | 0xFEFF | 0xFFA0 | 0xFFF0..=0xFFFB | 0x1BCA0..=0x1BCA3 | 0x1D173..=0x1D17A
        | 0xE0000..=0xE0FFF
        | 0x0300..=0x036F | 0x0483..=0x0489 | 0x0591..=0x05BD | 0x0610..=0x061A | 0x064B..=0x065F
        | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F)
}

pub fn clean(s: &str) -> String {
    s.chars().filter(|c| !invisible(*c)).collect()
}

pub fn tokens(s: &str) -> Vec<String> {
    clean(s)
        .split(|c: char| !c.is_alphanumeric())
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
    fn zero_width_and_combining_marks_are_stripped() {
        assert_eq!(tokens("De\u{200B}lete"), vec!["delete"]);
        assert_eq!(tokens("Re\u{0301}move\u{FEFF} all"), vec!["remove", "all"]);
        assert_eq!(tokens("P\u{00AD}ay\u{E0041}"), vec!["pay"]);
    }

    #[test]
    fn within_penalizes_wrong_region() {
        let a = score("Save", None, Some("Billing"), "button", "Save", "Billing");
        let b = score("Save", None, Some("Billing"), "button", "Save", "Shipping");
        assert!(a > b);
        assert_eq!(a, 1.0);
    }
}
