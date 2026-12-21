use crate::browse::act::Readback;
use crate::browse::snapshot::Snapshot;
use crate::grammar::step::{Expect, Verb};
use crate::ledger::redact::{origin, parse_origin, path_of, strip_url};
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

pub fn url_matches(url: &str, want: &str) -> bool {
    let want = want.trim();
    if want.is_empty() {
        return false;
    }
    if let Some((rest, frag)) = want.split_once('#') {
        let live = url.split_once('#').map(|(_, f)| f);
        return live == Some(frag) && (rest.is_empty() || url_matches(url, rest));
    }
    if want.contains("://") {
        let (u, w) = (strip_url(url), strip_url(want));
        let w = w.trim_end_matches('/');
        return origin(url) == origin(want) && (u == w || u.trim_end_matches('/') == w || u.starts_with(&format!("{w}/")));
    }
    let path = path_of(url);
    if want.starts_with('/') {
        return path.starts_with(want);
    }
    let (host, rest) = want.split_once('/').map_or((want, ""), |(h, r)| (h, r));
    let on_host = host.contains('.') && parse_origin(url).is_some_and(|o| o.host == host.to_ascii_lowercase() || o.host.ends_with(&format!(".{}", host.to_ascii_lowercase())));
    (on_host && (rest.is_empty() || path.starts_with(&format!("/{rest}")))) || path.contains(want)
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

pub fn classify(verb: Verb, expect: &Expect, d: &SnapshotDiff, rb: &Readback, after: &Snapshot, url: Option<&str>) -> Outcome {
    let effect = !d.is_empty() || rb.url_changed || match verb {
        Verb::Fill => rb.filled,
        Verb::Select => !rb.selected.is_empty(),
        Verb::Scroll | Verb::Press => rb.ok,
        _ => false,
    };
    match expect_holds(expect, after, url) {
        Some(true) => Outcome::Confirmed,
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
    fn url_expectation() {
        let a = Snapshot::parse(REAL);
        let d = diff(&a, &a, Some("http://h/index.html"), Some("http://h/next.html"));
        assert!(d.url_changed);
        let rb = Readback { ok: true, url_changed: true, ..Readback::default() };
        let e = Expect { url: Some("/next".into()), ..Expect::default() };
        assert_eq!(classify(Verb::Click, &e, &d, &rb, &a, Some("http://h/next.html")), Outcome::Confirmed);
    }
}
