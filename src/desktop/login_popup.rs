use super::gnome::GnomeDesktop;
use crate::browse::act::{self, Driver};
use crate::browse::overlay;
use crate::desktop::session_env;
use crate::ledger::redact::parse_origin;
use crate::run::escalate::Reason;
use classify::{
    PopupKind, PopupProvider, classify_popup, eligible_credentials, find_popup_window,
    select_credential,
};
use std::time::{Duration, Instant};

mod classify;

const CLEAR_WAIT_MS: u64 = 1_200;
const CLEAR_POLL_MS: u64 = 120;
const CONFIRM_WAIT_SECS: u64 = 120;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PopupOutcome {
    Cleared,
    Stopped,
    Handoff(Reason, String),
    NotHandled,
}

fn wait_popup_cleared(d: &mut dyn Driver, tab: &str) -> Result<bool, ()> {
    let deadline = Instant::now() + Duration::from_millis(CLEAR_WAIT_MS);
    loop {
        if overlay::panel::is_stopped() {
            return Err(());
        }
        match act::current_url_result(d, tab) {
            Ok(_) => return Ok(true),
            Err(e) if !session_env::is_extension_popup_err(&e) => return Ok(true),
            Err(_) => {}
        }
        if cfg!(test) || Instant::now() >= deadline {
            return Ok(false);
        }
        std::thread::sleep(Duration::from_millis(CLEAR_POLL_MS));
    }
}

enum PromptDecision {
    Approve,
    Stop,
    Decline,
}

fn prompt_credential_confirm(
    provider: PopupProvider,
    label: &str,
    page_url: Option<&str>,
) -> PromptDecision {
    if !overlay::panel::enabled() {
        return PromptDecision::Decline;
    }
    let host = page_url
        .and_then(parse_origin)
        .map(|o| o.host)
        .unwrap_or_else(|| "this site".into());
    let detail = format!("{}: {label} on {host}", provider.label());
    if !overlay::panel::prompt_confirm(&format!("Sign in via {}?", provider.label()), &detail) {
        return PromptDecision::Decline;
    }
    let deadline = Instant::now() + Duration::from_secs(CONFIRM_WAIT_SECS);
    while Instant::now() < deadline {
        if let Some(p) = overlay::panel::peek() {
            if p.stopped {
                return PromptDecision::Stop;
            }
            if p.steer.is_some() {
                return PromptDecision::Decline;
            }
            if p.full_auto == Some(true) {
                let _ = overlay::panel::clear_pause(Some("Switched to Full Auto"));
                return PromptDecision::Approve;
            }
            if let Some(allow) = p.confirm_decision {
                let _ = overlay::panel::poll_consume_confirm();
                return if allow {
                    PromptDecision::Approve
                } else {
                    PromptDecision::Decline
                };
            }
        }
        std::thread::sleep(Duration::from_millis(150));
    }
    PromptDecision::Decline
}

fn dismiss_fallback(
    d: &mut dyn Driver,
    tab: &str,
    desk: &GnomeDesktop,
    web_window_id: Option<u64>,
) -> PopupOutcome {
    if act::dismiss_extension_popup(d, tab, Some(desk), web_window_id, true) {
        PopupOutcome::Cleared
    } else {
        PopupOutcome::NotHandled
    }
}

#[allow(clippy::too_many_arguments)]
pub fn handle_popup(
    d: &mut dyn Driver,
    tab: &str,
    desktop: Option<&GnomeDesktop>,
    web_window_id: Option<u64>,
    page_url: Option<&str>,
    preferred_hint: Option<&str>,
    foreground: bool,
    full_auto: bool,
) -> PopupOutcome {
    if !foreground {
        if act::dismiss_extension_popup(d, tab, None, None, false) {
            return PopupOutcome::Cleared;
        }
        return PopupOutcome::Handoff(
            Reason::ConfirmRequired,
            "Password manager or extension popup is covering the tab — switch to foreground or complete it to continue".into(),
        );
    }

    let Some(desk) = desktop else {
        if act::dismiss_extension_popup(d, tab, None, None, false) {
            return PopupOutcome::Cleared;
        }
        return PopupOutcome::Handoff(
            Reason::Challenge,
            "Extension popup is covering the tab — dismiss or complete it to continue".into(),
        );
    };

    let Ok(wins) = desk.list_windows() else {
        return dismiss_fallback(d, tab, desk, web_window_id);
    };
    let Some(win) = find_popup_window(&wins, web_window_id) else {
        return dismiss_fallback(d, tab, desk, web_window_id);
    };
    let Ok(snap) = desk.snapshot_window(win) else {
        return dismiss_fallback(d, tab, desk, web_window_id);
    };

    match classify_popup(win, &snap.candidates, page_url) {
        PopupKind::HumanGate { detail, .. } => PopupOutcome::Handoff(Reason::Challenge, detail),
        PopupKind::Unwanted { dismiss, .. } => {
            if let Some(btn) = dismiss {
                let _ = desk.click_index(btn.index);
            } else {
                let _ = desk.dismiss_extension_popup(web_window_id);
            }
            match wait_popup_cleared(d, tab) {
                Ok(true) => PopupOutcome::Cleared,
                Ok(false) => PopupOutcome::Handoff(
                    Reason::Challenge,
                    "Password manager popup is still covering the tab — dismiss it to continue".into(),
                ),
                Err(()) => PopupOutcome::Stopped,
            }
        }
        PopupKind::CredentialChoice {
            provider,
            options,
            popup_has_domain_mismatch,
        } => {
            let eligible = eligible_credentials(&options, page_url, popup_has_domain_mismatch);
            if let Some((chosen, auto_known)) = select_credential(&eligible, preferred_hint) {
                let approved = if auto_known || full_auto {
                    true
                } else {
                    match prompt_credential_confirm(provider, &chosen.label, page_url) {
                        PromptDecision::Approve => true,
                        PromptDecision::Stop => return PopupOutcome::Stopped,
                        PromptDecision::Decline => false,
                    }
                };
                if approved && desk.click_index(chosen.index).is_ok() {
                    return match wait_popup_cleared(d, tab) {
                        Ok(true) => PopupOutcome::Cleared,
                        Ok(false) => PopupOutcome::Handoff(
                            Reason::Challenge,
                            format!(
                                "{} prompt stayed open after selecting {} — complete sign-in to continue",
                                provider.label(),
                                chosen.label
                            ),
                        ),
                        Err(()) => PopupOutcome::Stopped,
                    };
                }
            }
            let summary: String = eligible
                .iter()
                .take(3)
                .map(|o| o.label.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            let msg = if popup_has_domain_mismatch {
                format!(
                    "{} popup domain does not match the active page — complete manually",
                    provider.label()
                )
            } else if summary.is_empty() {
                format!(
                    "{} login prompt is open — choose a credential to continue",
                    provider.label()
                )
            } else {
                format!(
                    "{} login prompt is open ({summary}) — confirm or choose a credential to continue",
                    provider.label()
                )
            };
            PopupOutcome::Handoff(Reason::ConfirmRequired, msg)
        }
        PopupKind::Unknown => {
            if act::dismiss_extension_popup(d, tab, Some(desk), web_window_id, true) {
                PopupOutcome::Cleared
            } else {
                PopupOutcome::Handoff(
                    Reason::Challenge,
                    "Extension popup is covering the tab — dismiss or complete it to continue".into(),
                )
            }
        }
    }
}

#[cfg(test)]
mod tests;
