use super::gnome::GnomeDesktop;
use crate::browse::act::{self, Driver};
use crate::browse::overlay;
use crate::desktop::session_env;
use crate::ledger::redact::parse_origin;
use crate::run::escalate::Reason;
use classify::{
    PopupAction, PopupKind, PopupProvider, classify_popup_nodes, eligible_credentials,
    popup_window_candidates, sanitize_label, select_credential,
};
use std::time::{Duration, Instant};

mod catalog;
mod classify;
mod domain;

const CLEAR_WAIT_MS: u64 = 1_200;
const CLEAR_POLL_MS: u64 = 120;
const CONFIRM_WAIT_SECS: u64 = 120;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PopupOutcome {
    Dismissed,
    CredentialSelected,
    Stopped,
    Handoff(Reason, String),
    NotHandled,
}

fn wait_popup_cleared(d: &mut dyn Driver, tab: &str) -> Result<bool, Option<String>> {
    let deadline = Instant::now() + Duration::from_millis(CLEAR_WAIT_MS);
    loop {
        if overlay::panel::is_stopped() {
            return Err(None);
        }
        match act::current_url_result(d, tab) {
            Ok(_) => return Ok(true),
            Err(e) if !session_env::is_extension_popup_err(&e) => {
                return Err(Some(sanitize_label(&e)));
            }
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
    ApproveAndFullAuto,
    Stop,
    Decline,
}

fn prompt_credential_confirm(
    provider: PopupProvider,
    label: &str,
    page_url: Option<&str>,
    overlay_enabled: bool,
) -> PromptDecision {
    if !overlay_enabled || !overlay::panel::enabled() {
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
                return PromptDecision::ApproveAndFullAuto;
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
    let _ = overlay::panel::clear_pause(Some("Confirmation timed out"));
    PromptDecision::Decline
}

fn re_resolve_approved_option(
    desk: &GnomeDesktop,
    web_window_id: Option<u64>,
    page_url: Option<&str>,
    expected_provider: PopupProvider,
    expected: &PopupAction,
) -> Option<u64> {
    let wins = desk.list_windows().ok()?;
    for win in popup_window_candidates(&wins, web_window_id) {
        let Ok(nodes) = desk.snapshot_popup_nodes(win) else {
            continue;
        };
        let PopupKind::CredentialChoice {
            provider,
            options,
            popup_has_domain_mismatch,
        } = classify_popup_nodes(win, &nodes, page_url)
        else {
            continue;
        };
        if provider != expected_provider || popup_has_domain_mismatch {
            return None;
        }
        let eligible = eligible_credentials(&options, page_url, false);
        let matches: Vec<&&PopupAction> = eligible
            .iter()
            .filter(|o| {
                o.label == expected.label
                    && o.role == expected.role
                    && o.domain_hints == expected.domain_hints
            })
            .collect();
        return (matches.len() == 1).then(|| matches[0].index);
    }
    None
}

fn finish_clear_wait(
    d: &mut dyn Driver,
    tab: &str,
    ok_outcome: PopupOutcome,
    still_open_msg: String,
) -> PopupOutcome {
    match wait_popup_cleared(d, tab) {
        Ok(true) => ok_outcome,
        Ok(false) => PopupOutcome::Handoff(Reason::Challenge, still_open_msg),
        Err(None) => PopupOutcome::Stopped,
        Err(Some(err)) => PopupOutcome::Handoff(
            Reason::ToolError,
            format!("Tab became unavailable while waiting for popup to close: {err}"),
        ),
    }
}

fn dismiss_fallback(
    d: &mut dyn Driver,
    tab: &str,
    desk: &GnomeDesktop,
    web_window_id: Option<u64>,
) -> PopupOutcome {
    if act::popup_guard::dismiss_extension_popup(d, tab, Some(desk), web_window_id, true) {
        PopupOutcome::Dismissed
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
    overlay_enabled: bool,
    full_auto: &mut bool,
) -> PopupOutcome {
    if !foreground {
        if act::popup_guard::dismiss_extension_popup(d, tab, None, None, false) {
            return PopupOutcome::Dismissed;
        }
        return PopupOutcome::Handoff(
            Reason::ConfirmRequired,
            "Password manager or extension popup is covering the tab — switch to foreground or complete it to continue".into(),
        );
    }

    let Some(desk) = desktop else {
        if act::popup_guard::dismiss_extension_popup(d, tab, None, None, false) {
            return PopupOutcome::Dismissed;
        }
        return PopupOutcome::Handoff(
            Reason::Challenge,
            "Extension popup is covering the tab — dismiss or complete it to continue".into(),
        );
    };

    let Ok(wins) = desk.list_windows() else {
        return dismiss_fallback(d, tab, desk, web_window_id);
    };
    let candidates = popup_window_candidates(&wins, web_window_id);
    if candidates.is_empty() {
        return dismiss_fallback(d, tab, desk, web_window_id);
    }

    let mut matched = PopupKind::Unknown;
    for win in candidates {
        let Ok(nodes) = desk.snapshot_popup_nodes(win) else {
            continue;
        };
        let kind = classify_popup_nodes(win, &nodes, page_url);
        if !matches!(kind, PopupKind::Unknown) {
            matched = kind;
            break;
        }
    }

    match matched {
        PopupKind::HumanGate { detail, .. } => PopupOutcome::Handoff(Reason::Challenge, detail),
        PopupKind::Unwanted { dismiss, .. } => {
            if let Some(btn) = dismiss {
                let _ = desk.click_index_once(btn.index);
            } else {
                let _ = desk.dismiss_extension_popup(web_window_id);
            }
            finish_clear_wait(
                d,
                tab,
                PopupOutcome::Dismissed,
                "Password manager popup is still covering the tab — dismiss it to continue".into(),
            )
        }
        PopupKind::CredentialChoice {
            provider,
            options,
            popup_has_domain_mismatch,
        } => {
            let eligible = eligible_credentials(&options, page_url, popup_has_domain_mismatch);
            if let Some(chosen) = select_credential(&eligible, preferred_hint, page_url) {
                let (approved, re_snapshot) = if *full_auto {
                    (true, false)
                } else {
                    match prompt_credential_confirm(
                        provider,
                        &chosen.label,
                        page_url,
                        overlay_enabled,
                    ) {
                        PromptDecision::Approve => (true, true),
                        PromptDecision::ApproveAndFullAuto => {
                            *full_auto = true;
                            (true, true)
                        }
                        PromptDecision::Stop => return PopupOutcome::Stopped,
                        PromptDecision::Decline => (false, false),
                    }
                };
                if approved {
                    let target_idx = if re_snapshot {
                        re_resolve_approved_option(desk, web_window_id, page_url, provider, chosen)
                    } else {
                        Some(chosen.index)
                    };
                    if let Some(idx) = target_idx
                        && desk.click_index_once(idx).is_ok()
                    {
                        return finish_clear_wait(
                            d,
                            tab,
                            PopupOutcome::CredentialSelected,
                            format!(
                                "{} prompt stayed open after selecting {} — complete sign-in to continue",
                                provider.label(),
                                chosen.label
                            ),
                        );
                    }
                    return PopupOutcome::Handoff(
                        Reason::ConfirmRequired,
                        format!(
                            "{} popup changed before confirmation completed — select the credential manually",
                            provider.label()
                        ),
                    );
                }
            }
            let summary: String = eligible
                .iter()
                .take(3)
                .map(|o| o.label.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            let page_known = page_url.and_then(parse_origin).is_some();
            let msg = if popup_has_domain_mismatch {
                format!(
                    "{} popup domain does not match the active page — complete manually",
                    provider.label()
                )
            } else if !page_known {
                format!(
                    "{} login prompt is open and the active page origin is unknown — complete manually",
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
            if act::popup_guard::dismiss_extension_popup(d, tab, Some(desk), web_window_id, true) {
                PopupOutcome::Dismissed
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
