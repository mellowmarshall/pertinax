use super::redact::{ValueShape, strip_url};
use crate::dom::candidates::Candidate;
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

pub fn now_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

pub fn candidate_log(cands: &[Candidate], top_p: Option<f64>, text_allowed: bool) -> CandidateLog {
    if text_allowed {
        CandidateLog::Text(cands.iter().map(|c| format!("{} {} | {} | {} | {}", c.id, c.role, c.name, c.ancestor, c.state)).collect())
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
}
