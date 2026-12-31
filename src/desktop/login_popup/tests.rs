use super::classify::*;
use super::*;
use crate::browse::client::{ClientError, ToolOutput};
use crate::desktop::gnome::DesktopWindow;
use crate::dom::candidates::Candidate;
use serde_json::json;

fn win(id: u64, app: &str, wm: &str, title: &str, focused: bool) -> DesktopWindow {
    DesktopWindow {
        pid: 42,
        window_id: id,
        app_name: app.into(),
        wm_class: wm.into(),
        title: title.into(),
        x: 0,
        y: 0,
        w: 400,
        h: 300,
        focused,
        minimized: false,
    }
}

fn cand(id: &str, role: &str, name: &str, ancestor: &str, value: Option<&str>) -> Candidate {
    Candidate {
        id: id.into(),
        role: role.into(),
        name: name.into(),
        ancestor: ancestor.into(),
        state: String::new(),
        value: value.map(String::from),
        lexical: 0.0,
        order: 0,
    }
}

#[test]
fn finds_dedicated_password_manager_window_before_chrome() {
    let wins = [
        win(1, "Google Chrome", "google-chrome", "Sign in - Google Chrome", true),
        win(2, "1Password", "1password", "1Password — accounts.google.com", false),
    ];
    assert_eq!(find_popup_window(&wins, Some(1)).unwrap().window_id, 2);
}

#[test]
fn classifies_1password_credential_choice_and_ignores_email_domain_and_password_values() {
    let w = win(2, "1Password", "1password", "1Password — accounts.google.com", true);
    let cands = [
        cand("1", "label", "1Password", "", None),
        cand("2", "button", "alice@gmail.com", "accounts.google.com", None),
        cand("3", "password text", "Password", "", Some("hunter2-secret")),
        cand("4", "button", "Manage passwords", "", None),
        cand("5", "button", "Lock", "", None),
    ];
    let kind = classify_popup(&w, &cands, Some("https://accounts.google.com/v3/signin"));
    let PopupKind::CredentialChoice { provider, options, popup_has_domain_mismatch } = kind else {
        panic!("expected CredentialChoice, got {kind:?}");
    };
    assert_eq!(provider, PopupProvider::OnePassword);
    assert!(!popup_has_domain_mismatch);
    assert_eq!(options.len(), 1);
    assert_eq!(options[0].label, "alice@gmail.com");
    assert_eq!(options[0].domain_hint.as_deref(), Some("accounts.google.com"));
    let eligible = eligible_credentials(&options, Some("https://accounts.google.com/v3/signin"), false);
    assert_eq!(eligible.len(), 1);
    assert_eq!(select_credential(&eligible, None).map(|(a, auto)| (a.index, auto)), Some((2, true)));
}

#[test]
fn selects_multiple_credentials_only_when_instructions_match_uniquely() {
    let opts = [
        PopupAction { index: 10, label: "alice@work.example".into(), role: "button".into(), domain_hint: None },
        PopupAction { index: 11, label: "alice@personal.example".into(), role: "button".into(), domain_hint: None },
    ];
    let eligible: Vec<&PopupAction> = opts.iter().collect();
    assert_eq!(select_credential(&eligible, None), None);
    assert_eq!(select_credential(&eligible, Some("sign in with my Google account")), None);
    assert_eq!(
        select_credential(&eligible, Some("Log in using alice@work.example")).map(|(a, auto)| (a.index, auto)),
        Some((10, true))
    );
    assert_eq!(
        select_credential(&eligible, Some("Use personal login")).map(|(a, auto)| (a.index, auto)),
        None
    );
    let tagged = [
        PopupAction { index: 10, label: "Work - alice@example.com".into(), role: "button".into(), domain_hint: None },
        PopupAction { index: 11, label: "Personal - bob@example.com".into(), role: "button".into(), domain_hint: None },
    ];
    let eligible_tagged: Vec<&PopupAction> = tagged.iter().collect();
    assert_eq!(
        select_credential(&eligible_tagged, Some("open console with work account")).map(|(a, auto)| (a.index, auto)),
        Some((10, true))
    );
}

#[test]
fn rejects_domain_mismatch_and_blocks_evil_suffix() {
    assert!(host_matches_site("accounts.google.com", "play.google.com"));
    assert!(!host_matches_site("evil-google.com", "google.com"));
    assert_eq!(extract_domain_hint("alice@gmail.com"), None);
    assert_eq!(extract_domain_hint("Sign in to github.com"), Some("github.com".into()));

    let w = win(2, "1Password", "1password", "1Password — github.com", true);
    let cands = [cand("2", "button", "alice@example.com", "", None)];
    let kind = classify_popup(&w, &cands, Some("https://accounts.google.com/signin"));
    let PopupKind::CredentialChoice { options, popup_has_domain_mismatch, .. } = kind else {
        panic!("expected CredentialChoice, got {kind:?}");
    };
    assert!(popup_has_domain_mismatch);
    assert!(eligible_credentials(&options, Some("https://accounts.google.com/signin"), popup_has_domain_mismatch).is_empty());
}

#[test]
fn classifies_unlock_2fa_and_passkey_as_human_gate() {
    let w = win(2, "1Password", "1password", "Unlock 1Password", true);
    let cands = [
        cand("1", "label", "Enter master password to unlock vault", "", None),
        cand("2", "password text", "Master password", "", Some("nope")),
        cand("3", "button", "Unlock", "", None),
    ];
    assert!(matches!(classify_popup(&w, &cands, Some("https://example.com")), PopupKind::HumanGate { .. }));

    let gp = win(1, "Google Chrome", "google-chrome", "Sign in - Google Chrome", true);
    let passkey = [cand("1", "label", "Use your passkey to verify it's you", "Google Password Manager", None)];
    assert!(matches!(classify_popup(&gp, &passkey, Some("https://accounts.google.com")), PopupKind::HumanGate { .. }));
}

#[test]
fn classifies_save_password_bubble_and_prefers_not_now_over_never() {
    let w = win(1, "Google Chrome", "google-chrome", "Example - Google Chrome", true);
    let cands = [
        cand("1", "label", "Save password?", "Google Password Manager", None),
        cand("2", "button", "Save", "", None),
        cand("3", "button", "Never", "", None),
        cand("4", "button", "Not now", "", None),
    ];
    let kind = classify_popup(&w, &cands, Some("https://example.com"));
    let PopupKind::Unwanted { dismiss, provider } = kind else {
        panic!("expected Unwanted, got {kind:?}");
    };
    assert_eq!(provider, Some(PopupProvider::GooglePasswords));
    assert_eq!(dismiss.unwrap().label, "Not now");
}

#[test]
fn wait_until_url_ready_stops_immediately_on_extension_popup_error() {
    struct BlockedTab {
        eval_calls: usize,
        escape_calls: usize,
    }
    impl Driver for BlockedTab {
        fn call(&mut self, tool: &str, _args: serde_json::Value, _t: u64) -> Result<ToolOutput, ClientError> {
            match tool {
                "press" => {
                    self.escape_calls += 1;
                    Ok(ToolOutput {
                        text: "Another extension's popup (a password manager) is covering the page".into(),
                        structured: None,
                        is_error: true,
                    })
                }
                "eval" => {
                    self.eval_calls += 1;
                    Ok(ToolOutput {
                        text: "Another extension's popup (a password manager) is covering the page".into(),
                        structured: None,
                        is_error: true,
                    })
                }
                _ => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false }),
            }
        }
    }
    let mut tab = BlockedTab { eval_calls: 0, escape_calls: 0 };
    assert!(!act::dismiss_extension_popup(&mut tab, "1", None, None, false));
    assert_eq!(tab.escape_calls, 1);
    assert_eq!(tab.eval_calls, 1);

    let out = handle_popup(&mut tab, "1", None, None, Some("https://accounts.google.com"), None, false, true);
    assert!(matches!(out, PopupOutcome::Handoff(Reason::ConfirmRequired, _)));
}

#[test]
fn atspi_parse_drops_password_field_values() {
    let md = "[1] password text \"Password\" value=\"super-secret\" path=[0,1,2]\n[2] textbox \"Email\" value=\"a@b.test\" path=[0,1,3]\n";
    let cands = crate::desktop::atspi_parse::parse_tree_markdown(md);
    assert_eq!(cands[0].value, None);
    assert_eq!(cands[1].value.as_deref(), Some("a@b.test"));
}
