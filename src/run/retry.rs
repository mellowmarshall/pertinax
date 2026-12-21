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
    matches!(reason, Reason::NoEffect)
        && mode == Mode::AutoAccept
        && attempt < plan_retries
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contradicted_never_retries_while_no_effect_does() {
        let h = Halt::new(Reason::Contradicted, "changed".to_string());
        assert!(!should_retry(Reason::Contradicted, &h, Mode::AutoAccept, 0, 3));
        let h2 = Halt::new(Reason::NoEffect, "none".to_string());
        assert!(should_retry(Reason::NoEffect, &h2, Mode::AutoAccept, 0, 1));
    }
}
