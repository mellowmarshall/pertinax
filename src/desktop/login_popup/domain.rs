use crate::ledger::redact::{parse_origin, site_key};

const NON_DOMAIN_EXTS: &[&str] = &[
    "js", "ts", "tsx", "jsx", "mjs", "cjs", "py", "rs", "go", "rb", "css", "scss", "html", "htm",
    "json", "yaml", "yml", "toml", "xml", "md", "txt", "pdf", "png", "jpg", "jpeg", "svg", "gif",
    "webp", "mp4", "mov", "zip", "tar", "gz", "exe", "dmg", "apk", "csv", "sql", "log",
];

const HONORIFICS: &[&str] = &["dr", "mr", "mrs", "ms", "st", "vs", "eg", "ie", "prof"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DomainHints {
    pub hosts: Vec<String>,
    pub suspicious_homograph: bool,
}

fn is_ipv4(tok: &str) -> bool {
    let parts: Vec<&str> = tok.split('.').collect();
    parts.len() == 4
        && parts.iter().all(|p| !p.is_empty() && p.len() <= 3 && p.parse::<u8>().is_ok())
}

fn strip_optional_port(hostport: &str) -> &str {
    match hostport.rsplit_once(':') {
        Some((h, p)) if !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) => h,
        _ => hostport,
    }
}

fn is_valid_host_token(raw_tok: &str) -> bool {
    let tok = raw_tok.trim_end_matches('.');
    if is_ipv4(tok) {
        return true;
    }
    let labels: Vec<&str> = tok.split('.').collect();
    if labels.len() < 2 {
        return false;
    }
    let tld = labels[labels.len() - 1];
    let tld_low = tld.to_ascii_lowercase();
    if tld.len() < 2
        || !tld.bytes().all(|b| b.is_ascii_alphabetic())
        || NON_DOMAIN_EXTS.contains(&tld_low.as_str())
    {
        return false;
    }
    labels.iter().all(|l| {
        !l.is_empty()
            && !l.starts_with('-')
            && !l.ends_with('-')
            && l.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
    })
}

fn looks_homograph_host(tok: &str) -> bool {
    let cut = tok.split(['/', '?', '#']).next().unwrap_or(tok);
    let cut = strip_optional_port(cut);
    let Some((left, right)) = cut.rsplit_once('.') else { return false };
    !left.is_empty()
        && !right.is_empty()
        && !cut.is_ascii()
        && cut.chars().any(|c| c.is_ascii_alphabetic())
        && cut.chars().any(|c| !c.is_ascii() && c.is_alphabetic())
}

fn is_honorific_or_mixed_prose(orig: &str) -> bool {
    let Some((left, right)) = orig.split_once('.') else { return false };
    if HONORIFICS.contains(&left.to_ascii_lowercase().as_str()) && !right.contains('.') {
        return true;
    }
    !right.contains('.')
        && right.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        && right.chars().skip(1).any(|c| c.is_ascii_lowercase())
        && left.chars().next().is_some_and(|c| c.is_ascii_uppercase())
}

pub fn extract_domain_hints(text: &str) -> DomainHints {
    let mut hosts = Vec::new();
    let mut suspicious_homograph = false;
    for raw in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '(' | ')' | '[' | ']' | ',' | ';' | '"' | '\'' | '—' | '–' | '|' | '<' | '>' | '{' | '}'
            )
    }) {
        let trimmed = raw.trim_matches(|c: char| matches!(c, ':' | '.'));
        if trimmed.is_empty() {
            continue;
        }
        let low = trimmed.to_ascii_lowercase();
        let has_scheme = low.starts_with("http://") || low.starts_with("https://");
        if has_scheme {
            if let Some(o) = parse_origin(trimmed) {
                let h = o.host.trim_end_matches('.').to_string();
                if h.contains("xn--") || !h.is_ascii() {
                    suspicious_homograph = true;
                } else if is_valid_host_token(&h) {
                    hosts.push(h);
                } else {
                    suspicious_homograph = true;
                }
            } else {
                suspicious_homograph = true;
            }
            continue;
        }
        if trimmed.contains('@') && !trimmed.contains('/') && !trimmed.contains('?') {
            continue;
        }
        if looks_homograph_host(trimmed) {
            suspicious_homograph = true;
            continue;
        }
        let before_path = trimmed.split(['/', '?', '#']).next().unwrap_or(trimmed);
        let had_path_or_port = before_path.len() < trimmed.len() || before_path.contains(':');
        let host_raw = strip_optional_port(before_path);
        if !had_path_or_port && is_honorific_or_mixed_prose(host_raw) {
            continue;
        }
        let candidate = host_raw.trim_end_matches('.').to_ascii_lowercase();
        if candidate.contains("xn--") {
            suspicious_homograph = true;
        } else if is_valid_host_token(&candidate) {
            hosts.push(candidate);
        }
    }
    DomainHints {
        hosts,
        suspicious_homograph,
    }
}

#[cfg(test)]
pub fn extract_domain_hint(text: &str) -> Option<String> {
    extract_domain_hints(text).hosts.into_iter().next()
}

pub fn host_matches_site(hint: &str, page_host: &str) -> bool {
    let h = hint.trim().trim_end_matches('.').to_ascii_lowercase();
    let p = page_host.trim().trim_end_matches('.').to_ascii_lowercase();
    if h.is_empty() || p.is_empty() || !h.is_ascii() || !p.is_ascii() {
        return false;
    }
    if h == p {
        return true;
    }
    matches!((site_key(&h), site_key(&p)), (Some(ka), Some(kb)) if ka == kb)
}

pub fn site_labels(page_url: Option<&str>) -> Vec<String> {
    let Some(host) = page_url.and_then(parse_origin).map(|o| o.host) else {
        return Vec::new();
    };
    let key = site_key(&host).unwrap_or(host.as_str());
    key.split('.')
        .next()
        .filter(|s| s.len() >= 3)
        .map(|s| vec![s.to_ascii_lowercase()])
        .unwrap_or_default()
}
