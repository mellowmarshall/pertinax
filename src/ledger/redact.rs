use serde::Serialize;

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ValueShape {
    pub class: &'static str,
    pub len: &'static str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Origin {
    pub scheme: String,
    pub host: String,
    pub port: Option<u16>,
}

impl Origin {
    pub fn serialize(&self) -> String {
        match self.port {
            Some(p) => format!("{}://{}:{p}", self.scheme, self.host),
            None => format!("{}://{}", self.scheme, self.host),
        }
    }

    pub fn is_web(&self) -> bool {
        matches!(self.scheme.as_str(), "http" | "https")
    }
}

const AUTH_END: [char; 4] = ['/', '\\', '?', '#'];

fn split_scheme(url: &str) -> Option<(String, &str)> {
    let (scheme, rest) = url.trim().split_once("://")?;
    let ok = !scheme.is_empty()
        && scheme.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
        && scheme.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'));
    ok.then(|| (scheme.to_ascii_lowercase(), rest))
}

pub fn parse_origin(url: &str) -> Option<Origin> {
    let (scheme, rest) = split_scheme(url)?;
    let auth = &rest[..rest.find(AUTH_END).unwrap_or(rest.len())];
    let hostport = auth.rsplit('@').next().unwrap_or(auth);
    let (host, port) = if let Some(v6) = hostport.strip_prefix('[') {
        let end = v6.find(']')?;
        let after = &v6[end + 1..];
        let port = match after.strip_prefix(':') {
            Some(p) => Some(p.parse::<u16>().ok()?),
            None if after.is_empty() => None,
            None => return None,
        };
        (format!("[{}]", &v6[..end]), port)
    } else {
        match hostport.rsplit_once(':') {
            Some((h, p)) => (h.to_string(), Some(p.parse::<u16>().ok()?)),
            None => (hostport.to_string(), None),
        }
    };
    let host = host.to_ascii_lowercase();
    if host.is_empty() || host.contains(['\\', ' ', '@']) {
        return None;
    }
    let port = match (scheme.as_str(), port) {
        ("http", Some(80)) | ("https", Some(443)) => None,
        (_, p) => p,
    };
    Some(Origin { scheme, host, port })
}

pub fn origin(url: &str) -> Option<String> {
    parse_origin(url).map(|o| o.serialize())
}

const MULTI_LABEL_SUFFIXES: &[&str] = &[
    "co.uk", "org.uk", "gov.uk", "ac.uk", "com.au", "net.au", "org.au", "edu.au", "gov.au",
    "co.nz", "co.jp", "ne.jp", "or.jp", "ac.jp", "co.kr", "co.il", "com.br", "com.mx",
    "co.in", "com.cn", "co.za", "com.sg", "com.hk", "com.tw",
    "github.io", "gitlab.io", "vercel.app", "netlify.app", "pages.dev", "web.app",
    "firebaseapp.com", "azurewebsites.net", "cloudfront.net", "herokuapp.com",
    "blogspot.com", "wordpress.com",
];

pub fn site_key(host: &str) -> Option<&str> {
    if host.is_empty()
        || host.starts_with('[')
        || host == "localhost"
        || host.bytes().all(|c| c.is_ascii_digit() || c == b'.')
    {
        return None;
    }
    let labels: Vec<&str> = host.split('.').collect();
    if labels.len() < 2 {
        return None;
    }
    let last2 = format!("{}.{}", labels[labels.len() - 2], labels[labels.len() - 1]);
    let take = if labels.len() >= 3 && MULTI_LABEL_SUFFIXES.contains(&last2.as_str()) { 3 } else { 2 };
    let start = labels.len() - take;
    let prefix_len: usize = labels[..start].iter().map(|l| l.len() + 1).sum();
    Some(&host[prefix_len..])
}

pub fn same_site(a: &str, b: &str) -> bool {
    let (Some(oa), Some(ob)) = (parse_origin(a), parse_origin(b)) else {
        return false;
    };
    if !oa.is_web() || !ob.is_web() || oa.scheme != ob.scheme || oa.port != ob.port {
        return false;
    }
    if oa.host == ob.host {
        return true;
    }
    matches!((site_key(&oa.host), site_key(&ob.host)), (Some(ka), Some(kb)) if ka == kb)
}

pub fn strip_url(url: &str) -> String {
    let url = url.trim();
    let Some((scheme, rest)) = split_scheme(url) else {
        return match url.split_once(':') {
            Some((s, r)) if s.eq_ignore_ascii_case("about") => format!("about:{}", &r[..r.find(['?', '#']).unwrap_or(r.len())]),
            Some((s, _)) if !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric()) => format!("{}:[redacted]", s.to_ascii_lowercase()),
            _ => "[redacted]".into(),
        };
    };
    let auth_end = rest.find(AUTH_END).unwrap_or(rest.len());
    let auth = &rest[..auth_end];
    let host = auth.rsplit('@').next().unwrap_or(auth).to_ascii_lowercase();
    let tail = &rest[auth_end..];
    let path = &tail[..tail.find(['?', '#']).unwrap_or(tail.len())];
    format!("{scheme}://{host}{path}")
}

pub fn path_of(url: &str) -> String {
    let stripped = strip_url(url);
    match split_scheme(&stripped) {
        Some((_, rest)) => {
            let i = rest.find(AUTH_END).unwrap_or(rest.len());
            let p = &rest[i..];
            if p.is_empty() { "/".into() } else { p.to_string() }
        }
        None => stripped,
    }
}

pub fn scrub_urls(text: &str) -> String {
    text.split(' ')
        .map(|w| {
            let lw = w.to_ascii_lowercase();
            match ["http://", "https://", "ws://", "wss://", "file://"].iter().find_map(|p| lw.find(p)) {
                Some(i) => format!("{}{}", &w[..i], strip_url(&w[i..])),
                None => w.to_string(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn redact_lines(lines: &mut [String], value: &str) {
    if value.is_empty() {
        return;
    }
    for l in lines.iter_mut() {
        if l.contains(value) {
            *l = "[redacted]".into();
        }
    }
}

pub fn len_bucket(n: usize) -> &'static str {
    match n {
        0 => "0",
        1..=8 => "1-8",
        9..=32 => "9-32",
        33..=128 => "33-128",
        _ => "129+",
    }
}

pub fn value_shape(class: &'static str, value: Option<&str>) -> ValueShape {
    ValueShape { class, len: len_bucket(value.map(|v| v.chars().count()).unwrap_or(0)) }
}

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
    fn strips_query_fragment_userinfo_and_case() {
        assert_eq!(strip_url("https://u:pw@Ex.COM/a/b?tok=1#f"), "https://ex.com/a/b");
        assert_eq!(strip_url("http://127.0.0.1:18731/index.html?x=1"), "http://127.0.0.1:18731/index.html");
        assert_eq!(strip_url("about:blank"), "about:blank");
        assert_eq!(strip_url("https://ex.com?q=secret"), "https://ex.com");
        assert_eq!(strip_url("data:text/html,<b>secret</b>"), "data:[redacted]");
        assert_eq!(strip_url("javascript:alert(document.cookie)"), "javascript:[redacted]");
    }

    #[test]
    fn origin_parsing_is_structured() {
        assert_eq!(origin("http://127.0.0.1:18731/x?y").as_deref(), Some("http://127.0.0.1:18731"));
        assert_eq!(origin("HTTPS://Example.COM:443/"), Some("https://example.com".into()));
        assert_eq!(origin("http://[::1]:8080/p").as_deref(), Some("http://[::1]:8080"));
        assert_eq!(origin("https://evil.test\\@good.test/").as_deref(), Some("https://evil.test"));
        assert_eq!(origin("https://good.test@evil.test/").as_deref(), Some("https://evil.test"));
        assert_eq!(origin("https://a.test:99999/"), None);
        assert_eq!(origin("about:blank"), None);
        assert_eq!(origin("javascript://good.test/%0aalert(1)").map(|o| o.starts_with("javascript")), Some(true));
    }

    #[test]
    fn same_site_allows_subdomains_and_blocks_lookalikes() {
        assert!(same_site("https://auth.shop.test/oauth2", "https://shop.test/"));
        assert!(same_site("https://shop.test/", "https://order.shop.test/en-us/"));
        assert!(same_site("https://shop.a.co.uk/", "https://auth.a.co.uk/"));
        assert!(!same_site("https://a.co.uk/", "https://b.co.uk/"));
        assert!(!same_site("https://shop.test/", "https://evil-shop.test/"));
        assert!(!same_site("https://shop.test:443/", "https://order.shop.test:8443/"));
        assert!(!same_site("http://shop.test/", "https://order.shop.test/"));
    }

    #[test]
    fn scrubs_urls_in_text_and_redacts_values() {
        assert_eq!(scrub_urls("navigated to https://h/p?token=abc now"), "navigated to https://h/p now");
        let mut lines = vec!["- textbox \"Pw\": hunter2".to_string(), "- button \"Go\"".to_string()];
        redact_lines(&mut lines, "hunter2");
        assert_eq!(lines, vec!["[redacted]", "- button \"Go\""]);
        assert_eq!(path_of("http://h:1/a/b?x"), "/a/b");
        assert_eq!(path_of("http://h"), "/");
    }

    #[test]
    fn buckets() {
        assert_eq!(len_bucket(0), "0");
        assert_eq!(len_bucket(7), "1-8");
        assert_eq!(len_bucket(200), "129+");
        assert_eq!(value_shape("literal", Some("hunter2")), ValueShape { class: "literal", len: "1-8" });
    }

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
