pub mod deskdive;

use crate::grammar::step::Verb;
use crate::run::escalate::Reason;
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
}

pub struct VisualRequest<'a> {
    pub reason: Reason,
    pub verb: Verb,
    pub query: Option<&'a str>,
    pub expect: Option<&'a str>,
    pub budget_ms: u64,
}

pub trait VisualTier {
    fn attempt(&mut self, req: &VisualRequest<'_>) -> VisualOutcome;
}

pub fn tier_from_env() -> Option<deskdive::DeskDiveVisual> {
    deskdive::DeskDiveVisual::from_env().unwrap_or_else(|e| {
        eprintln!("domstep: visual tier disabled: {e}");
        None
    })
}
