use super::redact::{ValueShape, looks_secret, strip_url};
use crate::dom::candidates::{Candidate, sanitize};
use crate::pick::gate::Mode;
use crate::pick::wire::PickResponse;
use serde::Serialize;

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(untagged)]
pub enum CandidateLog {
    Text(Vec<String>),
    Metrics { count: usize, top_p: Option<f64> },
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct StepRecord {
    pub kind: &'static str,
    pub ts_ms: u128,
    pub run_id: String,
    pub step_index: usize,
    pub verb: &'static str,
    pub target_kind: &'static str,
    pub url: Option<String>,
    pub mode: Mode,
    pub picker: String,
    pub outcome: Option<&'static str>,
    pub reason: Option<&'static str>,
    pub accepted_ref: Option<String>,
    pub would_pick: Option<String>,
    pub top_p: Option<f64>,
    pub margin: Option<f64>,
    pub pick_ms: Option<f64>,
    pub model_ms: Option<f64>,
    pub value: Option<ValueShape>,
    pub candidates: CandidateLog,
    pub latency_ms: u64,
    pub bundle_id: Option<String>,
    pub auto_accepted: bool,
    pub query: Option<String>,
    pub within: Option<String>,
    pub pick: Option<PickResponse>,
    pub key: Option<String>,
    pub confirm_source: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub activation: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visual_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visual_status: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub surface: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snap_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub probe_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub act_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub post_snap_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct FeedbackRecord {
    pub kind: &'static str,
    pub ts_ms: u128,
    pub run_id: String,
    pub step_index: usize,
    pub label: String,
    pub correct_ref: Option<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct HumanTakeoverRecord {
    pub kind: &'static str,
    pub ts_ms: u128,
    pub run_id: String,
    pub step_index: usize,
    pub planned_verb: &'static str,
    pub planned_query: Option<String>,
    pub planned_within: Option<String>,
    pub human_verb: String,
    pub actions_count: usize,
    pub url: Option<String>,
    pub after_url: Option<String>,
    pub target_ref: Option<String>,
    pub target_role: String,
    pub target_name: Option<String>,
    pub target_ancestor: Option<String>,
    pub candidates: CandidateLog,
    pub bundle_id: Option<String>,
}

const ANCESTOR_MAX: usize = 200;

pub fn now_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

pub fn candidate_log(cands: &[Candidate], top_p: Option<f64>, text_allowed: bool) -> CandidateLog {
    let lines: Vec<String> = cands
        .iter()
        .map(|c| format!("{} {} | {} | {} | {}", sanitize(&c.id).replace(' ', ""), sanitize(&c.role), sanitize(&c.name), sanitize(&c.ancestor).chars().take(ANCESTOR_MAX).collect::<String>(), sanitize(&c.state)))
        .collect();
    if text_allowed && !lines.iter().any(|l| looks_secret(l)) {
        CandidateLog::Text(lines)
    } else {
        CandidateLog::Metrics { count: cands.len(), top_p }
    }
}

pub fn clean_url(url: Option<&str>) -> Option<String> {
    url.map(strip_url)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidate_text_only_when_allowed() {
        let c = Candidate { id: "e1".into(), role: "button".into(), name: "Save".into(), ancestor: "Billing".into(), state: String::new(), value: Some("v".into()), lexical: 1.0, order: 0 };
        let shown = serde_json::to_string(&candidate_log(std::slice::from_ref(&c), Some(0.9), true)).unwrap();
        assert!(shown.contains("Save") && !shown.contains("\"v\"") && !shown.contains("| v"));
        let hidden = serde_json::to_string(&candidate_log(&[c], Some(0.9), false)).unwrap();
        assert_eq!(hidden, r#"{"count":1,"top_p":0.9}"#);
    }

    #[test]
    fn long_ancestor_is_capped_on_char_boundary() {
        let c = Candidate { id: "e1".into(), role: "button".into(), name: "Edit".into(), ancestor: "é".repeat(500), state: String::new(), value: None, lexical: 1.0, order: 0 };
        let CandidateLog::Text(lines) = candidate_log(&[c], None, true) else { panic!() };
        assert_eq!(lines[0].matches('é').count(), ANCESTOR_MAX);
    }

    #[test]
    fn pipes_and_newlines_cannot_forge_candidate_fields() {
        let c = Candidate { id: "e1".into(), role: "button".into(), name: "Save | evil\nrole".into(), ancestor: "A|B".into(), state: String::new(), value: None, lexical: 1.0, order: 0 };
        assert_eq!(c.serialized(), "button | Save evil role | A B |  | ");
        let CandidateLog::Text(lines) = candidate_log(&[c], None, true) else { panic!() };
        let parsed = crate::ledger::read::LoggedCandidate::parse(&lines[0]).unwrap();
        assert_eq!((parsed.name.as_str(), parsed.ancestor.as_str()), ("Save   evil role", "A B"));
    }
}
