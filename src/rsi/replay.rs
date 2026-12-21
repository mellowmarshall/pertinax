use crate::dom::candidates::Candidate;
use crate::grammar::step::Verb;
use crate::ledger::fsguard::read_private;
use crate::pick::gate::{self, Verdict};
use crate::pick::lexical;
use crate::pick::policy::Policy;
use crate::pick::wire::PickResponse;
use crate::run::escalate::Reason;
use crate::safety::confirm::{self, Ask, Target};
use serde::{Deserialize, Serialize};
use std::path::Path;

const CONFIRM_LEXICAL_FLOOR: f64 = 0.5;
const MAX_FILE: u64 = 512 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ReplayCand {
    pub id: String,
    pub role: String,
    pub name: String,
    #[serde(default)]
    pub ancestor: String,
    #[serde(default)]
    pub state: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ReplayItem {
    pub query: String,
    pub verb: Verb,
    #[serde(default)]
    pub within: Option<String>,
    pub candidates: Vec<ReplayCand>,
    pub response: PickResponse,
    #[serde(default)]
    pub correct: Option<String>,
    #[serde(default)]
    pub confirm: bool,
    #[serde(default)]
    pub latency_ms: Option<f64>,
    #[serde(default)]
    pub origin: Option<String>,
    #[serde(default)]
    pub key: Option<String>,
    #[serde(default)]
    pub field_sensitive: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Accepted(String),
    Escalated(Reason),
}

pub struct Prepared<'a> {
    pub item: &'a ReplayItem,
    pub cands: Vec<Candidate>,
    pub confirm_pre: bool,
    pub confirm_on: Vec<bool>,
}

fn ask(item: &ReplayItem) -> Ask<'_> {
    Ask { query: Some(&item.query), within: item.within.as_deref(), key: item.key.as_deref(), explicit_ref: false, secret: false }
}

fn target(c: &Candidate) -> Target<'_> {
    Target { name: &c.name, role: &c.role, ancestor: &c.ancestor, state: &c.state }
}

pub fn prepare(item: &ReplayItem) -> Prepared<'_> {
    let within = item.within.as_deref();
    let cands: Vec<Candidate> = item
        .candidates
        .iter()
        .enumerate()
        .map(|(order, c)| Candidate {
            id: c.id.clone(),
            role: c.role.clone(),
            name: c.name.clone(),
            ancestor: c.ancestor.clone(),
            state: c.state.clone(),
            value: None,
            lexical: lexical::score(&item.query, None, within, &c.role, &c.name, &c.ancestor),
            order,
        })
        .collect();
    let a = ask(item);
    let field = item.verb == Verb::Fill && item.field_sensitive;
    let confirm_on: Vec<bool> = cands.iter().map(|c| field || confirm::check(item.verb, a, Some(target(c))).is_some()).collect();
    let pre = if item.verb == Verb::Press { Ask { key: None, ..a } } else { a };
    let confirm_pre = confirm::check(item.verb, pre, None).is_some()
        || cands.iter().zip(&confirm_on).any(|(c, hit)| *hit && c.lexical >= CONFIRM_LEXICAL_FLOOR && confirm::check(item.verb, a, Some(target(c))).is_some());
    Prepared { item, cands, confirm_pre, confirm_on }
}

impl Prepared<'_> {
    pub fn decide(&self, policy: &Policy) -> (Outcome, Option<Verdict>) {
        if self.confirm_pre {
            return (Outcome::Escalated(Reason::ConfirmRequired), None);
        }
        if self.cands.is_empty() {
            return (Outcome::Escalated(Reason::NoCandidate), None);
        }
        let v = gate::decide(&self.cands, &self.item.response, self.item.within.is_some(), policy);
        if !v.accept {
            return (Outcome::Escalated(v.reason.unwrap_or(Reason::NoCandidate)), Some(v));
        }
        let id = v.would_pick.as_ref().map(|p| p.id.clone()).unwrap_or_default();
        let idx = self.cands.iter().position(|c| c.id == id);
        let outcome = match idx {
            Some(i) if self.confirm_on[i] => Outcome::Escalated(Reason::ConfirmRequired),
            Some(_) => Outcome::Accepted(id),
            None => Outcome::Escalated(Reason::ToolError),
        };
        (outcome, Some(v))
    }

    pub fn top1(&self, policy: &Policy) -> Option<String> {
        let probs = if gate::Family::of(&self.item.response.model) == gate::Family::Gte && let Some(cal) = policy.listwise {
            gate::listwise_probs(&self.cands, gate::raw_values(&self.item.response), cal).0
        } else {
            gate::probabilities(&self.item.response, self.cands.len(), policy.platt).ok()?
        };
        let mut idx: Vec<usize> = (0..probs.len()).collect();
        idx.sort_by(|a, b| probs[*b].total_cmp(&probs[*a]).then(a.cmp(b)));
        idx.first().map(|i| self.cands[*i].id.clone())
    }
}

fn consistent(i: &ReplayItem) -> bool {
    let n = gate::raw_values(&i.response).len();
    n == i.candidates.len() || (i.confirm && n == 0)
}

pub fn parse_jsonl(text: &str) -> (Vec<ReplayItem>, usize) {
    let mut bad = 0;
    let items = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| match serde_json::from_str::<ReplayItem>(l) {
            Ok(i) if consistent(&i) => Some(i),
            _ => {
                bad += 1;
                None
            }
        })
        .collect();
    (items, bad)
}

pub fn load(path: &Path) -> Result<(Vec<ReplayItem>, usize), String> {
    let raw = read_private(path, MAX_FILE).map_err(|e| e.to_string())?;
    Ok(parse_jsonl(&String::from_utf8_lossy(&raw)))
}

#[cfg(test)]
pub fn item(query: &str, names: &[&str], logits: &[f64], correct: Option<usize>) -> ReplayItem {
    ReplayItem {
        query: query.into(),
        verb: Verb::Click,
        within: None,
        candidates: names.iter().enumerate().map(|(i, n)| ReplayCand { id: format!("e{i}"), role: "button".into(), name: (*n).into(), ancestor: format!("Section {i}"), state: String::new() }).collect(),
        response: PickResponse { scores: Vec::new(), logits: logits.to_vec(), abstention: None, model: "gte-reranker-modernbert-base".into(), latency_ms: Some(20.0) },
        correct: correct.map(|i| format!("e{i}")),
        confirm: false,
        latency_ms: Some(25.0),
        origin: Some("http://127.0.0.1:1".into()),
        key: None,
        field_sensitive: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_mirrors_runtime_gate_and_confirm() {
        let p = Policy::builtin();
        let ok = item("Save shipping", &["Save shipping", "Cancel"], &[4.0, -3.0], Some(0));
        assert_eq!(prepare(&ok).decide(&p).0, Outcome::Accepted("e0".into()));
        let low = item("Save", &["Save", "Store"], &[0.5, 0.2], Some(0));
        assert_eq!(prepare(&low).decide(&p).0, Outcome::Escalated(Reason::LowScore));
        let mut risky = item("Delete account", &["Delete account", "Cancel"], &[5.0, -4.0], Some(0));
        risky.confirm = true;
        assert_eq!(prepare(&risky).decide(&p).0, Outcome::Escalated(Reason::ConfirmRequired));
        let hidden = item("Continue", &["Pay now", "Back"], &[5.0, -4.0], Some(0));
        assert_eq!(prepare(&hidden).decide(&p).0, Outcome::Escalated(Reason::ConfirmRequired));
        assert_eq!(prepare(&low).top1(&p).as_deref(), Some("e0"));
        let mut card = item("Holder", &["Holder", "Notes"], &[5.0, -4.0], Some(0));
        card.verb = Verb::Fill;
        assert_eq!(prepare(&card).decide(&p).0, Outcome::Accepted("e0".into()));
        card.field_sensitive = true;
        assert_eq!(prepare(&card).decide(&p).0, Outcome::Escalated(Reason::ConfirmRequired));
        let mut empty = item("Delete account", &[], &[], None);
        empty.confirm = true;
        assert_eq!(prepare(&empty).decide(&p).0, Outcome::Escalated(Reason::ConfirmRequired));
    }

    #[test]
    fn jsonl_rejects_length_mismatch() {
        let good = serde_json::to_string(&item("a", &["a"], &[1.0], Some(0))).unwrap();
        let mut bad = item("a", &["a", "b"], &[1.0], Some(0));
        bad.response.logits = vec![1.0];
        let mut wrong_family = item("a", &["a", "b"], &[1.0, 2.0], Some(0));
        wrong_family.response.scores = vec![0.1, 0.9];
        wrong_family.response.logits = vec![1.0];
        let text = format!("{good}\n{}\n{}\nnot json\n", serde_json::to_string(&bad).unwrap(), serde_json::to_string(&wrong_family).unwrap());
        let (items, n_bad) = parse_jsonl(&text);
        assert_eq!((items.len(), n_bad), (1, 3));
    }
}
