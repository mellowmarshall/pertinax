const TOKEN_PREFIXES: &[&str] = &["sk-", "sk_live_", "pk_live_", "ghp_", "gho_", "ghs_", "github_pat_", "xoxb-", "xoxp-", "akia", "aiza", "glpat-", "-----begin"];

fn digit_run(text: &str) -> usize {
    let mut best = 0;
    let mut cur = 0;
    for c in text.chars() {
        if c.is_ascii_digit() {
            cur += 1;
            best = best.max(cur);
        } else if !matches!(c, ' ' | '-' | '.') {
            cur = 0;
        }
    }
    best
}

fn jwt_like(word: &str) -> bool {
    let parts: Vec<&str> = word.split('.').collect();
    parts.len() == 3 && word.starts_with("eyJ") && parts.iter().all(|p| p.len() >= 8)
}

fn high_entropy(word: &str) -> bool {
    let w = word.trim_matches(|c: char| !c.is_ascii_alphanumeric());
    w.len() >= 32
        && w.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '+' | '/' | '='))
        && w.chars().any(|c| c.is_ascii_digit())
        && w.chars().any(|c| c.is_ascii_alphabetic())
}

pub fn looks_secret(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    digit_run(text) >= 12
        || text.split_whitespace().any(|w| {
            let lw = w.to_ascii_lowercase();
            TOKEN_PREFIXES.iter().any(|p| lw.starts_with(p) && w.len() >= p.len() + 12) || jwt_like(w) || high_entropy(w)
        })
        || lower.contains("-----begin")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_cards_tokens_and_keys_but_not_ui_text() {
        for s in ["4111 1111 1111 1111", "token ghp_abcdefghijklmnopqrstuvwxyz0123", "eyJhbGciOi.eyJzdWIiOiIx.c2lnbmF0dXJlXw", "AKIAABCDEFGHIJKLMNOP", "k=3f9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d", "-----BEGIN PRIVATE KEY-----"] {
            assert!(looks_secret(s), "{s}");
        }
        for s in ["button | Save | Billing | ", "textbox | Card number | Billing | ", "combobox | Country | 2 options", "Order 2026-12-20", "Call 555-0100"] {
            assert!(!looks_secret(s), "{s}");
        }
    }
}
