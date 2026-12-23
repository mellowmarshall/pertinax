use super::replay::{ReplayCand, ReplayItem};
use crate::dom::candidates::Candidate;
use crate::grammar::step::Verb;
use crate::ledger::fsguard::read_private;
use crate::ledger::read::{LedgerFeedback, LedgerLog, LedgerStep, LedgerTakeover, LoggedCandidate};
use crate::ledger::redact::{looks_secret, origin};
use crate::pick::gate::raw_values;
use crate::safety::confirm;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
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
    pub human_takeover: usize,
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
    pub skipped_no_negatives: usize,
    pub skipped_takeover_mismatch: usize,
}

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct FailureReport {
    pub files: usize,
    pub steps: usize,
    pub feedback: usize,
    pub malformed_lines: usize,
    pub failures: usize,
    pub by_reason: BTreeMap<String, usize>,
    pub by_surface: BTreeMap<String, usize>,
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
        let query = query.trim();
        if query.is_empty() {
            self.report.labels.skipped_no_query += 1;
            return false;
        }
        let Some(p) = cands.iter().find(|c| c.id == pos) else {
            self.report.labels.skipped_no_candidates += 1;
            return false;
        };
        let pos_text = serialized(p);
        let mut ordered: Vec<&ReplayCand> = cands.iter().filter(|c| c.id != pos).collect();
        ordered.sort_by_key(|c| Some(c.id.as_str()) != hard);
        let mut negs: Vec<String> = Vec::new();
        for t in ordered.iter().map(|c| serialized(c)) {
            if t != pos_text && !negs.contains(&t) {
                negs.push(t);
            }
        }
        if negs.is_empty() {
            self.report.labels.skipped_no_negatives += 1;
            return false;
        }
        let row = TrainRow { query: query.to_string(), pos: pos_text, negs, origin, role: p.role.clone(), label_source: source, bundle_id };
        if [&row.query, &row.pos].into_iter().chain(&row.negs).any(|t| looks_secret(t)) {
            self.report.labels.rejected_secret += 1;
            return false;
        }
        match source {
            "confirmed" => self.report.labels.confirmed += 1,
            "brain_override" => self.report.labels.brain_override += 1,
            "human_takeover" => self.report.labels.human_takeover += 1,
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
        let n = raw_values(&response).len();
        if n != cands.len() && !(confirm && n == 0) {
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
            key: s.key.clone().filter(|_| verb == Verb::Press),
            field_sensitive: verb == Verb::Fill && s.confirm_source.as_deref().is_some_and(|c| c.starts_with("field")),
        });
        self.report.labels.replay_items += 1;
        if confirm {
            self.report.labels.confirm_cases += 1;
        }
    }
}

pub const OVERRIDE_WINDOW_MS: u64 = 10 * 60 * 1000;

type Identity = (String, String, String);

fn identity(s: &LedgerStep, id: &str) -> Option<Identity> {
    s.candidates()?.into_iter().find(|c| c.id == id).map(|c| (c.role, c.name, c.ancestor))
}

struct Confirmations<'a> {
    by_url: HashMap<&'a str, Vec<&'a LedgerStep>>,
}

impl<'a> Confirmations<'a> {
    fn index(log: &'a LedgerLog) -> Confirmations<'a> {
        let mut by_url: HashMap<&str, Vec<&LedgerStep>> = HashMap::new();
        for s in log.steps.iter().filter(|s| s.outcome.as_deref() == Some("confirmed") && s.accepted_ref.is_some()) {
            if let Some(u) = s.url.as_deref() {
                by_url.entry(u).or_default().push(s);
            }
        }
        Confirmations { by_url }
    }

    fn verifies(&self, s: &LedgerStep, correct: &str) -> bool {
        let (Some(url), Some(want)) = (s.url.as_deref(), identity(s, correct)) else {
            return false;
        };
        let Some(list) = self.by_url.get(url) else {
            return false;
        };
        let start = list.partition_point(|o| o.ts_ms < s.ts_ms);
        list[start..]
            .iter()
            .take_while(|o| o.ts_ms <= s.ts_ms.saturating_add(OVERRIDE_WINDOW_MS))
            .any(|o| o.key() != s.key() && o.accepted_ref.as_deref().and_then(|r| identity(o, r)).as_ref() == Some(&want))
    }
}

fn weak(s: &LedgerStep) -> bool {
    matches!(s.outcome.as_deref(), Some("changed")) || matches!(s.reason.as_deref(), Some("no_effect" | "contradicted"))
}

fn label_step(m: &mut Mined, idx: &Confirmations<'_>, s: &LedgerStep, fb: Option<&LedgerFeedback>) {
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
    if s.secret_value() || [&s.query, &s.within].into_iter().flatten().any(|t| looks_secret(t)) {
        m.report.labels.rejected_secret += 1;
        return;
    }
    let Some(query) = s.query.clone().filter(|q| !q.trim().is_empty()) else {
        m.report.labels.skipped_no_query += 1;
        return;
    };
    let cands: Vec<ReplayCand> = s.candidates().map(|cs| cs.into_iter().map(to_replay).collect()).unwrap_or_default();
    if cands.is_empty() && !confirm_case {
        m.report.labels.skipped_no_candidates += 1;
        return;
    }
    let train_query = crate::dom::candidates::picker_query(&query, s.within.as_deref());
    if let Some(f) = overriding {
        let correct = f.correct_ref.as_deref().unwrap_or_default();
        if !idx.verifies(s, correct) {
            m.report.labels.unverified_overrides += 1;
            return;
        }
        if m.emit(Example { query: &train_query, cands: &cands, pos: correct, hard: s.picked() }, s.origin(), "brain_override", s.bundle_id.clone()) {
            m.replay(s, &query, &cands, Some(correct), false);
        }
    } else if confirmed {
        if fb.is_some_and(|f| matches!(f.label.as_str(), "wrong_target" | "should_escalate")) {
            m.report.labels.rejected_conflict += 1;
            return;
        }
        let pos = s.accepted_ref.as_deref().unwrap_or_default();
        if m.emit(Example { query: &train_query, cands: &cands, pos, hard: None }, s.origin(), "confirmed", s.bundle_id.clone()) {
            m.replay(s, &query, &cands, Some(pos), false);
        }
    } else if !cands.iter().any(|c| looks_secret(&serialized(c))) {
        m.replay(s, &query, &cands, None, true);
    } else {
        m.report.labels.rejected_secret += 1;
    }
}

fn label_takeover(m: &mut Mined, t: &LedgerTakeover) {
    if t.actions_count != 1 || t.human_verb != t.planned_verb {
        m.report.labels.skipped_takeover_mismatch += 1;
        return;
    }
    let Some(query) = t.planned_query.as_deref().map(str::trim).filter(|q| !q.is_empty()) else {
        m.report.labels.skipped_no_query += 1;
        return;
    };
    let risky = [Some(query), t.planned_within.as_deref(), t.target_name.as_deref(), t.target_ancestor.as_deref()]
        .into_iter()
        .flatten()
        .any(|s| looks_secret(s) || confirm::detect_sensitive(s).is_some());
    if risky {
        m.report.labels.rejected_secret += 1;
        return;
    }
    let Some(target_ref) = t.target_ref.as_deref().filter(|r| !r.is_empty()) else {
        m.report.labels.skipped_no_candidates += 1;
        return;
    };
    let cands: Vec<ReplayCand> = t.candidates().map(|cs| cs.into_iter().map(to_replay).collect()).unwrap_or_default();
    if cands.is_empty() {
        m.report.labels.skipped_no_candidates += 1;
        return;
    }
    let train_query = crate::dom::candidates::picker_query(query, t.planned_within.as_deref());
    m.emit(Example { query: &train_query, cands: &cands, pos: target_ref, hard: None }, t.origin(), "human_takeover", t.bundle_id.clone());
}

pub fn mine(log: &LedgerLog, demos: &[Demo]) -> Mined {
    let mut m = Mined::default();
    m.report.files = log.files;
    m.report.steps = log.steps.len();
    m.report.feedback = log.feedback.len();
    m.report.malformed_lines = log.malformed;
    let fb = log.latest_feedback();
    let idx = Confirmations::index(log);
    for s in &log.steps {
        let f = fb.get(&s.key()).copied();
        let surf = s.surface.as_deref().unwrap_or("web_dom").to_string();
        *m.report.by_surface.entry(surf).or_default() += 1;
        if let Some(r) = &s.reason {
            m.failure(r, s);
        }
        if let Some(f) = f.filter(|f| matches!(f.label.as_str(), "wrong_target" | "should_escalate")) {
            m.failure(&f.label, s);
        }
        label_step(&mut m, &idx, s, f);
    }
    for t in &log.takeovers {
        label_takeover(&mut m, t);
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
