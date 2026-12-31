use super::classify::*;
use super::domain::*;
use super::*;
use crate::browse::client::{ClientError, ToolOutput};
use crate::desktop::atspi_parse::{AtspiNode, parse_tree_nodes};
use crate::desktop::gnome::DesktopWindow;
use serde_json::json;

fn win(id: u64, app: &str, wm: &str, title: &str, focused: bool, w: i64, h: i64) -> DesktopWindow {
    DesktopWindow {
        pid: 42,
        window_id: id,
        app_name: app.into(),
        wm_class: wm.into(),
        title: title.into(),
        x: 0,
        y: 0,
        w,
        h,
        focused,
        minimized: false,
    }
}

fn node(id: &str, role: &str, name: &str, ancestor: &str, path: &[u32]) -> AtspiNode {
    AtspiNode {
        id: id.into(),
        role: role.into(),
        name: name.into(),
        value: None,
        has_actions: false,
        path: path.to_vec(),
        ancestor: ancestor.into(),
    }
}

#[test]
fn popup_window_candidates_ignore_vault_and_title_spoofs() {
    let wins = [
        win(1, "Google Chrome", "google-chrome", "1Password — Docs - Google Chrome", true, 1280, 900),
        win(2, "Code", "code", "fix 1password popup - VS Code", false, 1200, 800),
        win(3, "1Password", "1password", "1Password Vault", false, 1200, 800),
        win(4, "1Password", "1password", "1Password Quick Access", false, 400, 320),
    ];
    let cands = popup_window_candidates(&wins, Some(1));
    assert_eq!(cands.iter().map(|w| w.window_id).collect::<Vec<_>>(), vec![1, 4]);

    let focused_pm = [
        win(1, "Google Chrome", "google-chrome", "Sign in - Google Chrome", false, 1280, 900),
        win(5, "1Password", "1password", "1Password — accounts.google.com", true, 400, 300),
    ];
    let cands2 = popup_window_candidates(&focused_pm, Some(1));
    assert_eq!(cands2[0].window_id, 5);
}

#[test]
fn chrome_scoping_blocks_dom_and_toolbar_spoofing_and_allows_dialog() {
    let chrome = win(1, "Google Chrome", "google-chrome", "Settings - Google Chrome", true, 1280, 900);
    let spoofed = [
        node("1", "frame", "Settings - Google Chrome", "", &[0]),
        node("2", "tool bar", "Toolbar", "Settings", &[0, 1]),
        node("3", "button", "1Password", "Toolbar", &[0, 1, 0]),
        node("4", "button", "Close tab", "Toolbar", &[0, 1, 1]),
        node("5", "document web", "Account", "Settings", &[0, 2]),
        node("6", "label", "Update password in Google Password Manager", "Account", &[0, 2, 0]),
        node("7", "button", "Cancel subscription", "Account", &[0, 2, 1]),
    ];
    assert_eq!(classify_popup_nodes(&chrome, &spoofed, Some("https://example.com")), PopupKind::Unknown);

    let dialog = [
        node("1", "frame", "Example - Google Chrome", "", &[0]),
        node("2", "tool bar", "Toolbar", "Example", &[0, 1]),
        node("3", "button", "Close tab", "Toolbar", &[0, 1, 0]),
        node("10", "dialog", "Save password?", "Example", &[0, 3]),
        node("11", "label", "Google Password Manager — Save password?", "Save password?", &[0, 3, 0]),
        node("12", "button", "Save", "Save password?", &[0, 3, 1]),
        node("13", "button", "Never", "Save password?", &[0, 3, 2]),
        node("14", "button", "Not now", "Save password?", &[0, 3, 3]),
    ];
    let PopupKind::Unwanted { dismiss, provider } =
        classify_popup_nodes(&chrome, &dialog, Some("https://example.com"))
    else {
        panic!("expected Unwanted");
    };
    assert_eq!(provider, Some(PopupProvider::GooglePasswords));
    assert_eq!(dismiss.unwrap().label, "Not now");

    let no_exact_dismiss = [
        node("10", "dialog", "Save password?", "Example", &[0, 3]),
        node("11", "label", "Google Password Manager — Save password?", "Save password?", &[0, 3, 0]),
        node("12", "button", "Cancel subscription", "Save password?", &[0, 3, 1]),
        node("13", "button", "Close tab", "Save password?", &[0, 3, 2]),
    ];
    let PopupKind::Unwanted { dismiss, .. } =
        classify_popup_nodes(&chrome, &no_exact_dismiss, Some("https://example.com"))
    else {
        panic!("expected Unwanted");
    };
    assert_eq!(dismiss, None);
}

#[test]
fn classifies_1password_choice_filters_utilities_and_fails_closed_on_unknown_origin() {
    let w = win(2, "1Password", "1password", "1Password — accounts.google.com", true, 400, 300);
    let nodes = [
        node("1", "label", "1Password", "", &[0, 1]),
        node("2", "button", "alice@gmail.com", "accounts.google.com", &[0, 2]),
        node("3", "password text", "Password", "", &[0, 3]),
        node("4", "button", "Suggest strong password", "", &[0, 4]),
        node("5", "button", "Generate password", "", &[0, 5]),
        node("6", "button", "Manage passwords…", "", &[0, 6]),
        node("7", "button", "Create a new login", "", &[0, 7]),
        node("8", "button", "Use a different account", "", &[0, 8]),
        node("9", "button", "Sign in with a passkey", "", &[0, 9]),
    ];
    let PopupKind::CredentialChoice { provider, options, popup_has_domain_mismatch } =
        classify_popup_nodes(&w, &nodes, Some("https://accounts.google.com/v3/signin"))
    else {
        panic!("expected CredentialChoice");
    };
    assert_eq!(provider, PopupProvider::OnePassword);
    assert!(!popup_has_domain_mismatch);
    assert_eq!(options.len(), 1);
    assert_eq!(options[0].label, "alice@gmail.com");
    assert!(eligible_credentials(&options, None, false).is_empty());
    let eligible = eligible_credentials(&options, Some("https://accounts.google.com/v3/signin"), false);
    assert_eq!(eligible.len(), 1);
    assert_eq!(select_credential(&eligible, None, Some("https://accounts.google.com")).map(|a| a.index), Some(2));
}

#[test]
fn domain_matching_handles_multilabel_tlds_shared_hosts_userinfo_and_homographs() {
    assert!(host_matches_site("accounts.google.com", "play.google.com"));
    assert!(!host_matches_site("evil-google.com", "google.com"));
    assert!(!host_matches_site("bank.co.uk", "attacker.co.uk"));
    assert!(!host_matches_site("a.github.io", "b.github.io"));
    assert!(!host_matches_site("a.vercel.app", "b.vercel.app"));
    assert!(!host_matches_site("198.51.100.1", "203.0.113.1"));
    assert!(host_matches_site("198.51.100.1", "198.51.100.1"));

    assert_eq!(extract_domain_hint("alice@gmail.com"), None);
    assert_eq!(extract_domain_hint("Node.js Next.js Dr.Smith index.html"), None);
    assert_eq!(extract_domain_hint("Sign in to github.com"), Some("github.com".into()));
    assert_eq!(extract_domain_hint("HTTPS://evil.com:8443/login"), Some("evil.com".into()));
    assert_eq!(extract_domain_hint("https://google.com@evil.com/"), Some("evil.com".into()));
    assert_eq!(extract_domain_hint("1Password—evil.com:8443"), Some("evil.com".into()));
    let both = extract_domain_hints("accounts.google.com — evil.com");
    assert_eq!(both.hosts, vec!["accounts.google.com", "evil.com"]);
    assert!(!both.suspicious_homograph);
    let homo = extract_domain_hints("g\u{043e}\u{043e}gle.com");
    assert!(homo.suspicious_homograph);

    let w = win(2, "1Password", "1password", "1Password — accounts.google.com — evil.com", true, 400, 300);
    let nodes = [node("2", "button", "alice@example.com", "", &[0, 1])];
    let PopupKind::CredentialChoice { options, popup_has_domain_mismatch, .. } =
        classify_popup_nodes(&w, &nodes, Some("https://accounts.google.com/signin"))
    else {
        panic!("expected CredentialChoice");
    };
    assert!(popup_has_domain_mismatch);
    assert!(eligible_credentials(&options, Some("https://accounts.google.com/signin"), popup_has_domain_mismatch).is_empty());
}

#[test]
fn select_credential_respects_word_boundaries_negation_and_site_labels() {
    let mk = |idx: u64, label: &str| PopupAction {
        index: idx,
        label: label.into(),
        role: "button".into(),
        domain_hints: Vec::new(),
        suspicious_homograph: false,
    };
    let opts = [mk(10, "alice@work.example"), mk(11, "alice@personal.example")];
    let elig: Vec<&PopupAction> = opts.iter().collect();
    assert_eq!(select_credential(&elig, None, Some("https://example.com")), None);
    assert_eq!(select_credential(&elig, Some("Log in using alice@work.example"), Some("https://example.com")).map(|a| a.index), Some(10));
    assert_eq!(select_credential(&elig, Some("Use personal login"), Some("https://example.com")), None);

    let short = [mk(10, "Dan"), mk(11, "Bob")];
    let elig_short: Vec<&PopupAction> = short.iter().collect();
    assert_eq!(select_credential(&elig_short, Some("Use standard account"), Some("https://example.com")), None);

    let tagged = [mk(10, "Work - alice@example.com"), mk(11, "Personal - bob@example.com")];
    let elig_tagged: Vec<&PopupAction> = tagged.iter().collect();
    assert_eq!(select_credential(&elig_tagged, Some("open console with work account"), Some("https://example.com")).map(|a| a.index), Some(10));
    assert_eq!(select_credential(&elig_tagged, Some("do not use personal account"), Some("https://example.com")), None);

    let unicode = [mk(10, "caf\u{00e9}"), mk(11, "tea")];
    let elig_uni: Vec<&PopupAction> = unicode.iter().collect();
    assert_eq!(select_credential(&elig_uni, Some("caf\u{00e9}x and \u{00e9}caf\u{00e9} then caf\u{00e9}"), Some("https://example.com")).map(|a| a.index), Some(10));
    assert_eq!(select_credential(&elig_uni, Some("\u{00e9}caf\u{00e9}x"), Some("https://example.com")), None);

    let site_named = [mk(10, "github-prod"), mk(11, "github-staging")];
    let elig_site: Vec<&PopupAction> = site_named.iter().collect();
    assert_eq!(select_credential(&elig_site, Some("open github"), Some("https://github.com/login")), None);
}

#[test]
fn classifies_unlock_2fa_and_passkey_as_human_gate() {
    let w = win(2, "1Password", "1password", "Unlock 1Password", true, 400, 300);
    let nodes = [
        node("1", "label", "Enter master password to unlock vault", "", &[0, 1]),
        node("2", "password text", "Master password", "", &[0, 2]),
        node("3", "button", "Unlock", "", &[0, 3]),
    ];
    assert!(matches!(classify_popup_nodes(&w, &nodes, Some("https://example.com")), PopupKind::HumanGate { .. }));

    let gp = win(1, "Google Chrome", "google-chrome", "Sign in - Google Chrome", true, 1280, 900);
    let passkey = [
        node("10", "dialog", "Passkey", "", &[0, 1]),
        node("11", "label", "Use your passkey to verify it's you", "Google Password Manager", &[0, 1, 0]),
    ];
    assert!(matches!(classify_popup_nodes(&gp, &passkey, Some("https://accounts.google.com")), PopupKind::HumanGate { .. }));
}

#[test]
fn wait_until_url_ready_stops_on_popup_and_retries_after_os_escape() {
    struct MockTab {
        eval_calls: usize,
        clear_on_call: Option<usize>,
        tab_closed: bool,
    }
    impl Driver for MockTab {
        fn call(&mut self, tool: &str, _args: serde_json::Value, _t: u64) -> Result<ToolOutput, ClientError> {
            match tool {
                "press" => Ok(ToolOutput {
                    text: "Another extension's popup (a password manager) is covering the page".into(),
                    structured: None,
                    is_error: true,
                }),
                "eval" => {
                    self.eval_calls += 1;
                    if self.tab_closed {
                        return Ok(ToolOutput { text: "no tab with id 1".into(), structured: None, is_error: true });
                    }
                    if self.clear_on_call == Some(self.eval_calls) {
                        Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": "https://example.com"})), is_error: false })
                    } else {
                        Ok(ToolOutput {
                            text: "Another extension's popup (a password manager) is covering the page".into(),
                            structured: None,
                            is_error: true,
                        })
                    }
                }
                _ => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false }),
            }
        }
    }
    let mut blocked = MockTab { eval_calls: 0, clear_on_call: None, tab_closed: false };
    assert!(!act::popup_guard::dismiss_extension_popup(&mut blocked, "1", None, None, false));
    assert_eq!(blocked.eval_calls, 1);

    let mut full_auto = true;
    let out = handle_popup(&mut blocked, "1", None, None, Some("https://accounts.google.com"), None, false, false, &mut full_auto);
    assert!(matches!(out, PopupOutcome::Handoff(Reason::ConfirmRequired, _)));

    let mut delayed = MockTab { eval_calls: 0, clear_on_call: Some(2), tab_closed: false };
    assert!(act::popup_guard::wait_until_url_ready_for_test(&mut delayed, "1", false, &[0]));
    assert_eq!(delayed.eval_calls, 2);

    let mut capped = MockTab { eval_calls: 0, clear_on_call: None, tab_closed: false };
    assert!(!act::popup_guard::wait_until_url_ready_for_test(&mut capped, "1", false, &[0, 0]));
    assert_eq!(capped.eval_calls, 3);

    struct StructuredBlocked;
    impl Driver for StructuredBlocked {
        fn call(&mut self, _tool: &str, _args: serde_json::Value, _t: u64) -> Result<ToolOutput, ClientError> {
            Ok(ToolOutput {
                text: String::new(),
                structured: Some(json!({"value": "https://example.com", "tab": {"protected_ui": {"blocked": true}}})),
                is_error: false,
            })
        }
    }
    let blocked_err = act::current_url_result(&mut StructuredBlocked, "1").unwrap_err();
    assert!(crate::desktop::session_env::is_extension_popup_err(&blocked_err));
    assert!(act::snapshot(&mut StructuredBlocked, "1").unwrap_err().contains("protected_ui"));

    let mut closed = MockTab { eval_calls: 0, clear_on_call: None, tab_closed: true };
    assert!(matches!(wait_popup_cleared(&mut closed, "1"), Err(Some(_))));
}

#[test]
fn redacts_secrets_revealed_passwords_urls_and_backticks() {
    let md = "\
[1] password text \"Password\" value=\"super-secret\" path=[0,1,2]
[2] textbox \"One-time code\" value=\"123456\" path=[0,1,3]
[3] textbox \"Email\" value=\"a@b.test\" path=[0,1,4]
[4] label \"ghp_abcdefghijklmnopqrstuvwxyz0123\" path=[0,1,5]
";
    let nodes = parse_tree_nodes(md);
    assert_eq!(nodes[0].value, None);
    assert_eq!(nodes[1].value, None);
    assert_eq!(nodes[2].value.as_deref(), Some("a@b.test"));
    assert_eq!(nodes[3].name, "[redacted]");
    assert_eq!(sanitize_label("ghp_abcdefghijklmnopqrstuvwxyz0123"), "[redacted]");
    assert_eq!(sanitize_label("see https://ex.com/a?token=secret123"), "see https://ex.com/a");
    assert!(!sanitize_label("matched `foo`").contains('`'));
}
