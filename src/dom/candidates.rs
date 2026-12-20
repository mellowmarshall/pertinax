use crate::browse::snapshot::{Element, Snapshot};
use crate::grammar::roles::role_allowed;
use crate::grammar::step::{TargetSpec, Verb};
use crate::pick::lexical;
use serde::Serialize;

pub const TOP_K: usize = 16;
pub const MAX_TOKENS: usize = 40;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Candidate {
    pub id: String,
    pub role: String,
    pub name: String,
    pub ancestor: String,
    pub state: String,
    pub value: Option<String>,
    pub lexical: f64,
    pub order: usize,
}

pub fn sanitize(s: &str) -> String {
    s.replace(['|', '\r', '\n', '\t'], " ")
}

pub fn picker_query(query: &str, within: Option<&str>) -> String {
    let q = sanitize(query);
    let q = q.trim();
    match within.map(sanitize).as_deref().map(str::trim).filter(|w| !w.is_empty()) {
        Some(w) => format!("{q} | {w}"),
        None => q.to_string(),
    }
}

impl Candidate {
    fn from_element(e: &Element, lexical: f64) -> Candidate {
        Candidate {
            id: e.ref_id.clone(),
            role: e.role.clone(),
            name: e.name.clone(),
            ancestor: e.ancestor.clone(),
            state: e.state.clone(),
            value: e.value.clone(),
            lexical,
            order: e.order,
        }
    }

    pub fn serialized(&self) -> String {
        let fields = [
            self.role.as_str(),
            self.name.as_str(),
            self.ancestor.as_str(),
            self.state.as_str(),
            self.value.as_deref().unwrap_or(""),
        ];
        let mut budget = MAX_TOKENS.saturating_sub(4);
        let mut out = Vec::with_capacity(5);
        for f in fields {
            let clean = sanitize(f);
            let words: Vec<&str> = clean.split_whitespace().collect();
            let take = words.len().min(budget);
            budget -= take;
            out.push(words[..take].join(" "));
        }
        out.join(" | ")
    }

    pub fn key(&self) -> (String, String) {
        (self.role.to_lowercase(), self.name.to_lowercase())
    }
}

#[cfg(test)]
pub fn token_count(s: &str) -> usize {
    s.split_whitespace().filter(|t| *t != "|").count() + s.matches('|').count()
}

fn visible(e: &Element) -> bool {
    let st = e.state.to_lowercase();
    !(st.contains("hidden") || st.contains("disabled") || st.contains("inert"))
}

pub fn prune(snap: &Snapshot, verb: Verb, target: &TargetSpec) -> Vec<Candidate> {
    let (query, role_hint, within) = match target {
        TargetSpec::Ref(r) => {
            return snap
                .by_ref(r)
                .filter(|e| role_allowed(verb, &e.role))
                .map(|e| vec![Candidate::from_element(e, 1.0)])
                .unwrap_or_default();
        }
        TargetSpec::Query { text, role, within } => (text.as_str(), role.as_deref(), within.as_deref()),
    };
    let mut out: Vec<Candidate> = snap
        .elements
        .iter()
        .filter(|e| role_allowed(verb, &e.role) && visible(e))
        .map(|e| Candidate::from_element(e, lexical::score(query, role_hint, within, &e.role, &e.name, &e.ancestor)))
        .filter(|c| c.lexical > 0.0)
        .collect();
    out.sort_by(|a, b| b.lexical.total_cmp(&a.lexical).then(a.order.cmp(&b.order)));
    out.truncate(TOP_K);
    out
}

pub fn duplicates(cands: &[Candidate], top: &Candidate) -> usize {
    cands.iter().filter(|c| c.key() == top.key()).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    const REAL: &str = include_str!("../../tests/fixtures/fixture_snapshot.txt");

    fn q(text: &str, within: Option<&str>) -> TargetSpec {
        TargetSpec::Query { text: text.into(), role: None, within: within.map(String::from) }
    }

    #[test]
    fn role_filter_and_within_on_real_snapshot() {
        let snap = Snapshot::parse(REAL);
        let c = prune(&snap, Verb::Click, &q("Save", Some("Billing")));
        assert_eq!(c[0].id, "e5");
        assert!(c[0].lexical > c[1].lexical);
        let c = prune(&snap, Verb::Fill, &q("Save", None));
        assert!(c.iter().all(|x| x.role != "button"));
        let c = prune(&snap, Verb::Fill, &q("Card holder", None));
        assert_eq!(c[0].id, "e3");
    }

    #[test]
    fn duplicate_save_detected_without_within() {
        let snap = Snapshot::parse(REAL);
        let c = prune(&snap, Verb::Click, &q("Save", None));
        assert_eq!(duplicates(&c, &c[0]), 2);
    }

    #[test]
    fn ref_target_respects_verb_allowlist() {
        let snap = Snapshot::parse(REAL);
        assert_eq!(prune(&snap, Verb::Click, &TargetSpec::Ref("e5".into())).len(), 1);
        assert!(prune(&snap, Verb::Fill, &TargetSpec::Ref("e5".into())).is_empty());
        assert!(prune(&snap, Verb::Click, &TargetSpec::Ref("e99".into())).is_empty());
    }

    #[test]
    fn serialization_is_capped_at_40_tokens() {
        let long = "word ".repeat(80);
        let c = Candidate {
            id: "e1".into(),
            role: "button".into(),
            name: long.clone(),
            ancestor: long,
            state: "checked".into(),
            value: None,
            lexical: 0.0,
            order: 0,
        };
        assert!(token_count(&c.serialized()) <= MAX_TOKENS);
        let snap = Snapshot::parse(REAL);
        let real = prune(&snap, Verb::Select, &q("Country", None));
        assert_eq!(real[0].serialized(), "combobox | Country | Billing | 2 options | Mexico");
        assert!(prune(&snap, Verb::Click, &q("e", None)).len() <= TOP_K);
    }

    #[test]
    fn picker_query_includes_sanitized_within() {
        assert_eq!(picker_query("Save", None), "Save");
        assert_eq!(picker_query("Save", Some("Billing")), "Save | Billing");
        assert_eq!(picker_query("Save", Some("  ")), "Save");
        assert_eq!(picker_query("Save|x", Some("Billing\nRow")), "Save x | Billing Row");
    }
}
