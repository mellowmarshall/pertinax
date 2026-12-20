use super::hygiene::looks_secret;
use super::replay::{ReplayCand, ReplayItem};
use crate::dom::candidates::Candidate;
use crate::grammar::step::Verb;
use crate::ledger::fsguard::read_private;
use crate::ledger::read::{LedgerFeedback, LedgerLog, LedgerStep, LoggedCandidate};
use crate::ledger::redact::origin;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct TrainRow {
    pub query: String,
    pub pos: String,
    pub negs: Vec<String>,
    pub origin: String,
    pub role: String,
    pub label_source: &'static str,
    pub bundle_id: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Demo {
    pub query: String,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub origin: Option<String>,
    pub target: String,
    pub candidates: Vec<ReplayCand>,
}

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct LabelStats {
    pub confirmed: usize,
    pub brain_override: usize,
    pub demonstrate: usize,
    pub replay_items: usize,
    pub confirm_cases: usize,
    pub rejected_weak: usize,
    pub rejected_unverified: usize,
    pub rejected_conflict: usize,
    pub rejected_secret: usize,
    pub unverified_overrides: usize,
    pub skipped_no_query: usize,
    pub skipped_no_candidates: usize,
}

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct FailureReport {
    pub files: usize,
    pub steps: usize,
    pub feedback: usize,
    pub malformed_lines: usize,
    pub failures: usize,
    pub by_reason: BTreeMap<String, usize>,
    pub by_origin: BTreeMap<String, BTreeMap<String, usize>>,
    pub by_role: BTreeMap<String, BTreeMap<String, usize>>,
    pub labels: LabelStats,
}

#[derive(Debug, Default)]
pub struct Mined {
    pub rows: Vec<TrainRow>,
    pub replay: Vec<ReplayItem>,
    pub report: FailureReport,
}

fn serialized(c: &ReplayCand) -> String {
    Candidate { id: c.id.clone(), role: c.role.clone(), name: c.name.clone(), ancestor: c.ancestor.clone(), state: c.state.clone(), value: None, lexical: 0.0, order: 0 }.serialized()
}

fn to_replay(c: LoggedCandidate) -> ReplayCand {
    ReplayCand { id: c.id, role: c.role, name: c.name, ancestor: c.ancestor, state: c.state }
}

struct Example<'a> {
    query: &'a str,
    cands: &'a [ReplayCand],
    pos: &'a str,
    hard: Option<&'a str>,
}

fn bump(map: &mut BTreeMap<String, BTreeMap<String, usize>>, key: String, reason: &str) {
    *map.entry(key).or_default().entry(reason.to_string()).or_default() += 1;
}

impl Mined {
    fn failure(&mut self, reason: &str, s: &LedgerStep) {
        let r = &mut self.report;
        r.failures += 1;
        *r.by_reason.entry(reason.to_string()).or_default() += 1;
        bump(&mut r.by_origin, s.origin(), reason);
        bump(&mut r.by_role, s.picked_role(), reason);
    }

    fn emit(&mut self, ex: Example<'_>, origin: String, source: &'static str, bundle_id: Option<String>) -> bool {
        let Example { query, cands, pos, hard } = ex;
        let Some(p) = cands.iter().find(|c| c.id == pos) else {
            self.report.labels.skipped_no_candidates += 1;
            return false;
        };
        let mut negs: Vec<&ReplayCand> = cands.iter().filter(|c| c.id != pos).collect();
        negs.sort_by_key(|c| Some(c.id.as_str()) != hard);
        let row = TrainRow { query: query.to_string(), pos: serialized(p), negs: negs.iter().map(|c| serialized(c)).collect(), origin, role: p.role.clone(), label_source: source, bundle_id };
        if [&row.query, &row.pos].into_iter().chain(&row.negs).any(|t| looks_secret(t)) {
            self.report.labels.rejected_secret += 1;
            return false;
        }
        match source {
            "confirmed" => self.report.labels.confirmed += 1,
            "brain_override" => self.report.labels.brain_override += 1,
            _ => self.report.labels.demonstrate += 1,
        }
        self.rows.push(row);
        true
    }

    fn replay(&mut self, s: &LedgerStep, query: &str, cands: &[ReplayCand], correct: Option<&str>, confirm: bool) {
        let Ok(verb) = serde_json::from_value::<Verb>(Value::String(s.verb.clone())) else {
            return;
        };
        let response = s.pick.clone().unwrap_or_default();
        let n = cands.len();
        if !(confirm || response.logits.len() == n || response.scores.len() == n) {
            return;
        }
        self.replay.push(ReplayItem {
            query: query.to_string(),
            verb,
            within: s.within.clone(),
            candidates: cands.to_vec(),
            response,
            correct: correct.map(String::from),
            confirm,
            latency_ms: s.pick_ms,
            origin: Some(s.origin()),
        });
        self.report.labels.replay_items += 1;
        if confirm {
            self.report.labels.confirm_cases += 1;
        }
    }
}

fn verified_override(log: &LedgerLog, s: &LedgerStep, correct: &str) -> bool {
    log.steps.iter().any(|o| {
        o.key() != s.key() && o.ts_ms >= s.ts_ms && o.url.is_some() && o.url == s.url && o.outcome.as_deref() == Some("confirmed") && o.accepted_ref.as_deref() == Some(correct)
    })
}

fn weak(s: &LedgerStep) -> bool {
    matches!(s.outcome.as_deref(), Some("changed")) || matches!(s.reason.as_deref(), Some("no_effect" | "contradicted"))
}

fn label_step(m: &mut Mined, log: &LedgerLog, s: &LedgerStep, fb: Option<&LedgerFeedback>) {
    let overriding = fb.filter(|f| matches!(f.label.as_str(), "wrong_target" | "should_not_escalate") && f.correct_ref.is_some());
    let confirmed = s.outcome.as_deref() == Some("confirmed") && s.accepted_ref.is_some() && s.target_kind == "query";
    let confirm_case = s.reason.as_deref() == Some("confirm_required");
    if overriding.is_none() && !confirmed && !confirm_case {
        if weak(s) {
            m.report.labels.rejected_weak += 1;
        } else if s.would_pick.is_some() {
            m.report.labels.rejected_unverified += 1;
        }
        return;
    }
    if s.secret_value() {
        m.report.labels.rejected_secret += 1;
        return;
    }
    let Some(query) = s.query.clone() else {
        m.report.labels.skipped_no_query += 1;
        return;
    };
    let Some(cands) = s.candidates().map(|cs| cs.into_iter().map(to_replay).collect::<Vec<_>>()).filter(|c| !c.is_empty()) else {
        m.report.labels.skipped_no_candidates += 1;
        return;
    };
    if let Some(f) = overriding {
        let correct = f.correct_ref.as_deref().unwrap_or_default();
        if !verified_override(log, s, correct) {
            m.report.labels.unverified_overrides += 1;
            return;
        }
        if m.emit(Example { query: &query, cands: &cands, pos: correct, hard: s.picked() }, s.origin(), "brain_override", s.bundle_id.clone()) {
            m.replay(s, &query, &cands, Some(correct), false);
        }
    } else if confirmed {
        if fb.is_some_and(|f| f.label == "wrong_target") {
            m.report.labels.rejected_conflict += 1;
            return;
        }
        let pos = s.accepted_ref.as_deref().unwrap_or_default();
        if m.emit(Example { query: &query, cands: &cands, pos, hard: None }, s.origin(), "confirmed", s.bundle_id.clone()) {
            m.replay(s, &query, &cands, Some(pos), false);
        }
    } else if !looks_secret(&query) && !cands.iter().any(|c| looks_secret(&serialized(c))) {
        m.replay(s, &query, &cands, None, true);
    }
}

pub fn mine(log: &LedgerLog, demos: &[Demo]) -> Mined {
    let mut m = Mined::default();
    m.report.files = log.files;
    m.report.steps = log.steps.len();
    m.report.feedback = log.feedback.len();
    m.report.malformed_lines = log.malformed;
    let fb = log.latest_feedback();
    for s in &log.steps {
        let f = fb.get(&s.key()).copied();
        if let Some(r) = &s.reason {
            m.failure(r, s);
        }
        if let Some(f) = f.filter(|f| matches!(f.label.as_str(), "wrong_target" | "should_escalate")) {
            m.failure(&f.label, s);
        }
        label_step(&mut m, log, s, f);
    }
    for d in demos {
        let o = d.origin.clone().or_else(|| d.url.as_deref().and_then(origin)).unwrap_or_else(|| "unknown".into());
        m.emit(Example { query: &d.query, cands: &d.candidates, pos: &d.target, hard: None }, o, "demonstrate", None);
    }
    m
}

pub fn load_demos(path: &Path) -> Result<Vec<Demo>, String> {
    let raw = read_private(path, 64 * 1024 * 1024).map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&raw);
    let v: Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(_) => Value::Array(text.lines().filter(|l| !l.trim().is_empty()).map(serde_json::from_str).collect::<Result<_, _>>().map_err(|e| format!("demonstrate import: {e}"))?),
    };
    let list = match v {
        Value::Array(a) => a,
        Value::Object(mut o) => match o.remove("steps") {
            Some(Value::Array(a)) => a,
            _ => vec![Value::Object(o)],
        },
        _ => return Err("demonstrate import must be an object, array or JSONL".into()),
    };
    list.into_iter().map(|d| serde_json::from_value(d).map_err(|e| format!("demonstrate record: {e}"))).collect()
}

#[cfg(test)]
mod tests;
