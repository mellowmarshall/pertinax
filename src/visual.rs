pub mod deskdive;

use crate::grammar::step::Verb;
use crate::run::escalate::Reason;
use crate::safety::confirm;
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VisualStatus {
    Confirmed,
    Escalated,
    Busy,
    Unavailable,
}

impl VisualStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            VisualStatus::Confirmed => "confirmed",
            VisualStatus::Escalated => "escalated",
            VisualStatus::Busy => "busy",
            VisualStatus::Unavailable => "unavailable",
        }
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct VisualOutcome {
    pub status: VisualStatus,
    pub confirm_required: bool,
    pub detail: Option<String>,
    pub ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gated_step: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resume_after_confirm: Option<u64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub timed_out_steps: Vec<u64>,
}

impl VisualOutcome {
    pub fn new(status: VisualStatus, confirm_required: bool, detail: Option<String>, ms: u64) -> VisualOutcome {
        VisualOutcome { status, confirm_required, detail: detail.map(|d| d.chars().take(80).collect()), ms, gated_step: None, resume_after_confirm: None, timed_out_steps: Vec::new() }
    }
}

pub struct VisualRequest<'a> {
    pub reason: Reason,
    pub verb: Verb,
    pub query: Option<&'a str>,
    pub within: Option<&'a str>,
    pub expect: Option<&'a str>,
    pub surfaces: &'a [String],
    pub budget_ms: u64,
}

pub fn confirm_blocked(req: &VisualRequest<'_>) -> bool {
    if req.reason == Reason::ConfirmRequired || req.query.is_some_and(confirm::is_approval) {
        return true;
    }
    let ask = confirm::Ask { query: req.query, within: req.within, ..confirm::Ask::default() };
    if confirm::check(req.verb, ask, None).is_some() {
        return true;
    }
    [req.query, req.within, req.expect]
        .into_iter()
        .flatten()
        .chain(req.surfaces.iter().map(String::as_str))
        .any(|t| confirm::detect_text(t).is_some() || confirm::detect_sensitive(t).is_some())
}

pub trait VisualTier {
    fn attempt(&mut self, req: &VisualRequest<'_>) -> VisualOutcome;
}

pub fn tier_from_env() -> Option<deskdive::DeskDiveVisual> {
    deskdive::DeskDiveVisual::from_env().unwrap_or_else(|e| {
        eprintln!("pertinax: visual tier disabled: {e}");
        None
    })
}
