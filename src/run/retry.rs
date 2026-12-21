use super::escalate::Reason;
use super::resolve::Halt;
use crate::pick::gate::Mode;

pub const TRANSIENT_MAX_RETRIES: u8 = 1;
pub const SETTLE_MS: u64 = 150;

pub fn is_transient(reason: Reason, halt: &Halt) -> bool {
    if reason != Reason::ToolError {
        return false;
    }
    let detail = halt.detail.as_deref().unwrap_or_default().to_ascii_lowercase();
    let page = halt.page_text.as_deref().unwrap_or_default().to_ascii_lowercase();
    ["not actionable", "stale", "detached", "moving"]
        .iter()
        .any(|needle| detail.contains(needle) || page.contains(needle))
}

pub fn should_retry(reason: Reason, halt: &Halt, mode: Mode, attempt: u8, plan_retries: u8) -> bool {
    if matches!(
        reason,
        Reason::ConfirmRequired
            | Reason::JsDialog
            | Reason::Challenge
            | Reason::UnexpectedNav
            | Reason::NeedsValue
            | Reason::LowScore
            | Reason::LowMargin
            | Reason::ShadowHold
            | Reason::OpaqueSurface
            | Reason::Timeout
    ) {
        return false;
    }
    if is_transient(reason, halt) {
        return attempt < TRANSIENT_MAX_RETRIES;
    }
    matches!(reason, Reason::NoEffect | Reason::Contradicted)
        && mode == Mode::AutoAccept
        && attempt < plan_retries
}
