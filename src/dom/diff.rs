use crate::browse::act::Readback;
use crate::browse::snapshot::Snapshot;
use crate::grammar::step::{Expect, Verb};
use crate::ledger::redact::{Origin, origin, parse_origin, path_of, strip_url};
use serde::Serialize;
use std::collections::HashMap;

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct SnapshotDiff {
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub url_changed: bool,
}

impl SnapshotDiff {
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.removed.is_empty() && !self.url_changed
    }
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Confirmed,
    Changed,
    NoEffect,
    Contradicted,
}

impl Outcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Outcome::Confirmed => "confirmed",
            Outcome::Changed => "changed",
            Outcome::NoEffect => "no_effect",
            Outcome::Contradicted => "contradicted",
        }
    }
}

pub fn diff(before: &Snapshot, after: &Snapshot, before_url: Option<&str>, after_url: Option<&str>) -> SnapshotDiff {
    let mut counts: HashMap<&str, i64> = HashMap::new();
    for l in &before.lines {
        *counts.entry(l.as_str()).or_default() -= 1;
    }
    for l in &after.lines {
        *counts.entry(l.as_str()).or_default() += 1;
    }
    let mut added = Vec::new();
    let mut removed = Vec::new();
    for l in &after.lines {
        if let Some(c) = counts.get_mut(l.as_str()).filter(|c| **c > 0) {
            *c -= 1;
            added.push(l.clone());
        }
    }
    for l in &before.lines {
        if let Some(c) = counts.get_mut(l.as_str()).filter(|c| **c < 0) {
            *c += 1;
            removed.push(l.clone());
        }
    }
    let url_changed = matches!((before_url, after_url), (Some(a), Some(b)) if a != b);
    SnapshotDiff { added, removed, url_changed }
}

const FILE_EXTS: &[&str] = &[
    "html", "htm", "xhtml", "shtml", "php", "asp", "aspx", "jsp", "jspx", "cfm", "cgi", "json", "xml", "txt", "pdf", "csv", "svg", "png", "jpg", "jpeg", "webp",
];

fn looks_like_file(s: &str) -> bool {
    s.rsplit_once('.')
        .is_some_and(|(stem, ext)| !stem.is_empty() && FILE_EXTS.iter().any(|e| e.eq_ignore_ascii_case(ext)))
}

fn path_has_segment(path: &str, seg: &str) -> bool {
    let trimmed = seg.trim_matches('/').to_ascii_lowercase();
    if trimmed.is_empty() {
        return path == "/";
    }
    let path_low = path.to_ascii_lowercase();
    let needle = format!("/{trimmed}");
    let mut start = 0;
    while let Some(rel) = path_low[start..].find(&needle) {
        let end = start + rel + needle.len();
        if end == path_low.len() || matches!(path_low.as_bytes()[end], b'/' | b'_' | b'-') {
            return true;
        }
        start += rel + 1;
    }
    false
}

pub fn url_matches(url: &str, want: &str) -> bool {
    let want = want.trim();
    let Some(live) = parse_origin(url).filter(Origin::is_web) else {
        return false;
    };
    if want.is_empty() {
        return false;
    }
    if let Some((rest, frag)) = want.split_once('#') {
        let live_frag = url.split_once('#').map(|(_, f)| f);
        return live_frag == Some(frag) && (rest.is_empty() || url_matches(url, rest));
    }
    if want.contains("://") {
        let (u, w) = (strip_url(url), strip_url(want));
        let w = w.trim_end_matches('/');
        return origin(url) == origin(want) && (u == w || u.trim_end_matches('/') == w || u.starts_with(&format!("{w}/")));
    }
    let path = path_of(url);
    if want.starts_with('/') {
        return path.starts_with(want) || path_has_segment(&path, want);
    }
    let (host, rest) = want.split_once('/').unwrap_or((want, ""));
    if host.contains('.') && !(rest.is_empty() && looks_like_file(host)) {
        let host = host.to_ascii_lowercase();
        let on_host = live.host == host || live.host.ends_with(&format!(".{host}"));
        return on_host && (rest.is_empty() || path_prefix(&path, &format!("/{}", rest.trim_end_matches('/'))));
    }
    if want.contains('/') || looks_like_file(want) {
        return path_has_segment(&path, want);
    }
    path.contains(want)
}

fn path_prefix(path: &str, prefix: &str) -> bool {
    let p = path.to_ascii_lowercase();
    let pre = prefix.to_ascii_lowercase();
    p == pre || p.starts_with(&format!("{pre}/"))
}

pub fn expect_holds(expect: &Expect, after: &Snapshot, url: Option<&str>) -> Option<bool> {
    if expect.is_empty() {
        return None;
    }
    let url_ok = expect.url.as_deref().is_none_or(|w| url.is_some_and(|u| url_matches(u, w)));
    let text_ok = expect.text.as_deref().is_none_or(|t| after.contains_text(t));
    let gone_ok = expect.gone.as_deref().is_none_or(|t| !after.contains_text(t));
    Some(url_ok && text_ok && gone_ok)
}

#[cfg(test)]
pub fn classify(verb: Verb, expect: &Expect, d: &SnapshotDiff, rb: &Readback, after: &Snapshot, url: Option<&str>) -> Outcome {
    classify_with_before(verb, expect, false, d, rb, after, url)
}

pub fn classify_with_before(verb: Verb, expect: &Expect, before_held: bool, d: &SnapshotDiff, rb: &Readback, after: &Snapshot, url: Option<&str>) -> Outcome {
    let effect = !d.is_empty() || rb.url_changed || match verb {
        Verb::Fill => rb.filled,
        Verb::Select => !rb.selected.is_empty(),
        Verb::Scroll | Verb::Press => rb.ok,
        _ => false,
    };
    match expect_holds(expect, after, url) {
        Some(true) if effect || !before_held => Outcome::Confirmed,
        Some(true) => Outcome::NoEffect,
        Some(false) if effect => Outcome::Contradicted,
        Some(false) => Outcome::NoEffect,
        None if effect => Outcome::Changed,
        None => Outcome::NoEffect,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REAL: &str = include_str!("../../tests/fixtures/fixture_snapshot.txt");

    fn after_status(s: &str) -> Snapshot {
        Snapshot::parse(&REAL.replace("status \"Idle\"", &format!("status \"{s}\"")))
    }

    #[test]
    fn identical_snapshots_are_no_effect() {
        let a = Snapshot::parse(REAL);
        let d = diff(&a, &a, Some("u"), Some("u"));
        assert!(d.is_empty());
        let rb = Readback { ok: true, ..Readback::default() };
        assert_eq!(classify(Verb::Click, &Expect::default(), &d, &rb, &a, Some("u")), Outcome::NoEffect);
    }

    #[test]
    fn url_matches_slug_case_insensitively() {
        assert!(url_matches("https://en.wikipedia.org/wiki/Analytical_engine", "en.wikipedia.org/wiki/Analytical_Engine"));
        assert!(url_matches("https://en.wikipedia.org/wiki/Analytical_engine", "/wiki/Analytical_Engine"));
        assert!(url_matches("https://en.wikipedia.org/wiki/Analytical_engine", "wiki/Analytical_Engine"));
    }

    #[test]
    fn pre_satisfied_expect_without_effect_is_no_effect() {
        let a = Snapshot::parse(REAL);
        let d = diff(&a, &a, Some("u"), Some("u"));
        let rb = Readback { ok: true, ..Readback::default() };
        let e = Expect { text: Some("Idle".into()), ..Expect::default() };
        assert_eq!(classify_with_before(Verb::Click, &e, true, &d, &rb, &a, Some("u")), Outcome::NoEffect);
    }

    #[test]
    fn status_change_confirmed_or_contradicted() {
        let a = Snapshot::parse(REAL);
        let b = after_status("Shipping saved");
        let d = diff(&a, &b, None, None);
        assert_eq!(d.added, vec!["    - status \"Shipping saved\""]);
        assert_eq!(d.removed, vec!["    - status \"Idle\""]);
        let rb = Readback { ok: true, ..Readback::default() };
        let want_billing = Expect { text: Some("Billing saved".into()), ..Expect::default() };
        assert_eq!(classify(Verb::Click, &want_billing, &d, &rb, &b, None), Outcome::Contradicted);
        let want_ship = Expect { text: Some("Shipping saved".into()), ..Expect::default() };
        assert_eq!(classify(Verb::Click, &want_ship, &d, &rb, &b, None), Outcome::Confirmed);
        assert_eq!(classify(Verb::Click, &Expect::default(), &d, &rb, &b, None), Outcome::Changed);
    }

    #[test]
    fn duplicate_lines_counted_as_multiset() {
        let a = Snapshot::parse("- button \"Save\" [ref=e1]\n- button \"Save\" [ref=e2]\n");
        let b = Snapshot::parse("- button \"Save\" [ref=e1]\n");
        let d = diff(&a, &b, None, None);
        assert_eq!(d.removed.len(), 1);
        assert!(d.added.is_empty());
    }

    #[test]
    fn url_matching_is_structured() {
        assert!(url_matches("http://h/next.html?x=1", "/next"));
        assert!(!url_matches("http://h/index.html?next=/next", "/next"));
        assert!(!url_matches("http://h/index.html?q=checkout", "checkout"));
        assert!(url_matches("https://a.com/app/x", "https://a.com/app"));
        assert!(!url_matches("https://a.com.evil.test/app", "https://a.com"));
        assert!(!url_matches("https://a.com/application", "https://a.com/app"));
        assert!(!url_matches("http://h/x", ""));
    }

    #[test]
    fn url_matching_reads_live_fragment_and_host() {
        let wiki = "https://en.wikipedia.org/wiki/Rust_(programming_language)#History";
        assert!(url_matches(wiki, "#History"));
        assert!(url_matches(wiki, "/wiki/Rust_(programming_language)#History"));
        assert!(!url_matches(wiki, "#Syntax"));
        assert!(!url_matches("https://en.wikipedia.org/wiki/Rust_(programming_language)", "#History"));
        assert!(!url_matches("https://h/x?next=%23History", "#History"));
        assert!(url_matches("https://www.iana.org/help/example-domains", "iana.org"));
        assert!(url_matches("https://www.iana.org/help/example-domains", "iana.org/help"));
        assert!(!url_matches("https://www.iana.org/domains", "iana.org/help"));
        assert!(!url_matches("https://iana.org.evil.test/", "iana.org"));
        assert!(!url_matches("https://example.com/?r=iana.org", "iana.org"));
        assert!(url_matches("https://doc.rust-lang.org/std/collections/index.html", "collections"));
        assert!(!url_matches("https://doc.rust-lang.org/std/", "collections"));
    }

    #[test]
    fn url_matching_rejects_spoofed_hosts_and_non_web_schemes() {
        for (url, want) in [
            ("http://evil.test/iana.org", "iana.org"),
            ("https://evil.test/iana.org/help", "iana.org/help"),
            ("https://evil.test\\@iana.org/", "iana.org"),
            ("javascript://iana.org/%0aalert(1)", "iana.org"),
            ("javascript://evil.test/next", "/next"),
            ("javascript://evil.test/next", "next"),
            ("javascript://evil.test/next#x", "#x"),
            ("data:text/html,iana.org", "iana.org"),
            ("file:///tmp/iana.org/help", "iana.org"),
            ("https://www.iana.org/helpful", "iana.org/help"),
        ] {
            assert!(!url_matches(url, want), "{url} ~ {want}");
        }
        assert!(url_matches("https://www.iana.org/help", "iana.org/help/"));
    }

    #[test]
    fn url_expectation() {
        let a = Snapshot::parse(REAL);
        let d = diff(&a, &a, Some("http://h/index.html"), Some("http://h/next.html"));
        assert!(d.url_changed);
        let rb = Readback { ok: true, url_changed: true, ..Readback::default() };
        let e = Expect { url: Some("/next".into()), ..Expect::default() };
        assert_eq!(classify(Verb::Click, &e, &d, &rb, &a, Some("http://h/next.html")), Outcome::Confirmed);
    }

    #[test]
    fn url_matching_handles_nested_segments_and_filenames() {
        assert!(url_matches("https://github.com/encode/httpx/issues", "/issues"));
        assert!(url_matches("https://github.com/encode/httpx/issues/", "/issues/"));
        assert!(url_matches("https://github.com/encode/httpx/issues/42", "/issues"));
        assert!(url_matches("https://github.com/encode/httpx/issues", "encode/httpx/issues"));
        assert!(!url_matches("https://github.com/encode/httpx/myissues", "/issues"));
        assert!(url_matches("https://docs.python.org/3/search.html?q=dataclass", "search.html"));
        assert!(!url_matches("https://docs.python.org/3/index.html?q=search.html", "search.html"));
        assert!(url_matches("https://books.toscrape.com/catalogue/book_1/index.html", "catalogue/"));
        assert!(url_matches("https://books.toscrape.com/catalogue/book_1/index.html", "catalogue/book_1"));
        assert!(!url_matches("https://books.toscrape.com/mycatalogue/book_1/index.html", "catalogue/"));
        assert!(url_matches("https://books.toscrape.com/catalogue/category/books/travel_2/index.html", "category/books/travel"));
        assert!(url_matches("https://books.toscrape.com/catalogue/category/books/mystery_3/index.html", "category/books/mystery"));
        assert!(!url_matches("https://books.toscrape.com/catalogue/category/books/traveling/index.html", "category/books/travel"));
    }
}
