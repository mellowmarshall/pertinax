use crate::desktop::gnome::{DesktopWindow, is_chrome_window};
use crate::browse::overlay;
use crate::dom::candidates::Candidate;
use crate::ledger::redact::parse_origin;

const HUMAN_GATE_TERMS: &[&str] = &[
    "unlock 1password",
    "master password",
    "unlock vault",
    "touch id",
    "fingerprint",
    "biometric",
    "use your passkey",
    "create a passkey",
    "choose a passkey",
    "insert your security key",
    "security key",
    "verify it's you",
    "two-factor",
    "2-step",
    "verification code",
    "one-time code",
    "enter code",
    "totp",
    "mfa",
    "2fa",
    "captcha",
    "not a robot",
];

const UNWANTED_TERMS: &[&str] = &[
    "save password",
    "save your password",
    "update password",
    "update your password",
    "save login",
    "update login",
    "never for this site",
    "never save",
];

const DISMISS_PRIORITY: &[&str] = &[
    "not now",
    "no thanks",
    "cancel",
    "close",
    "dismiss",
    "never",
];

const UTILITY_LABELS: &[&str] = &[
    "manage passwords",
    "password manager",
    "settings",
    "lock",
    "open 1password",
    "view in 1password",
    "create new",
    "new login",
    "add login",
    "close",
    "cancel",
    "dismiss",
    "not now",
    "no thanks",
    "never",
    "help",
    "more options",
    "search",
    "autofill settings",
    "never for this site",
    "save",
    "update",
    "got it",
    "edit",
    "delete",
    "copy password",
    "copy username",
    "show password",
    "hide password",
    "back",
];

const GENERIC_HINT_WORDS: &[&str] = &[
    "sign", "with", "into", "from", "that", "this", "your", "login", "account", "email", "google",
    "password", "pass", "chrome", "continue", "select", "click", "open", "user", "name", "auto",
    "save", "gmail", "outlook", "icloud", "yahoo", "mail", "site", "page", "using", "saved",
    "choose", "option", "item", "1password",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PopupProvider {
    OnePassword,
    GooglePasswords,
    BrowserPasswords,
}

impl PopupProvider {
    pub fn label(self) -> &'static str {
        match self {
            PopupProvider::OnePassword => "1Password",
            PopupProvider::GooglePasswords => "Google Password Manager",
            PopupProvider::BrowserPasswords => "Password manager",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PopupAction {
    pub index: u64,
    pub label: String,
    pub role: String,
    pub domain_hint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PopupKind {
    Unwanted {
        dismiss: Option<PopupAction>,
        provider: Option<PopupProvider>,
    },
    HumanGate {
        provider: Option<PopupProvider>,
        detail: String,
    },
    CredentialChoice {
        provider: PopupProvider,
        options: Vec<PopupAction>,
        popup_has_domain_mismatch: bool,
    },
    Unknown,
}

fn sanitize_label(raw: &str) -> String {
    overlay::scrub_text(raw, None, 80)
}

fn is_password_manager_window(w: &DesktopWindow) -> bool {
    let joined = format!("{} {} {}", w.app_name, w.wm_class, w.title).to_ascii_lowercase();
    joined.contains("1password")
        || joined.contains("1pass")
        || joined.contains("google password")
        || joined.contains("password manager")
        || joined.contains("passkey")
}

pub fn find_popup_window<'a>(
    wins: &'a [DesktopWindow],
    web_window_id: Option<u64>,
) -> Option<&'a DesktopWindow> {
    let pm_wins: Vec<&DesktopWindow> = wins
        .iter()
        .filter(|w| !w.minimized && is_password_manager_window(w))
        .collect();
    if let Some(w) = pm_wins.iter().copied().find(|w| w.focused) {
        return Some(w);
    }
    if let Some(w) = pm_wins.first().copied() {
        return Some(w);
    }
    if let Some(wid) = web_window_id
        && let Some(w) = wins.iter().find(|w| w.window_id == wid)
    {
        return Some(w);
    }
    wins.iter()
        .find(|w| !w.minimized && w.focused && is_chrome_window(w))
}

fn detect_provider(text: &str) -> Option<PopupProvider> {
    let lower = text.to_ascii_lowercase();
    if lower.contains("1password") || lower.contains("1pass") {
        Some(PopupProvider::OnePassword)
    } else if lower.contains("google password") {
        Some(PopupProvider::GooglePasswords)
    } else if lower.contains("password manager")
        || lower.contains("saved password")
        || lower.contains("save password")
        || lower.contains("update password")
        || lower.contains("use saved")
        || lower.contains("saved login")
        || lower.contains("passkey")
    {
        Some(PopupProvider::BrowserPasswords)
    } else {
        None
    }
}

fn is_valid_host_token(tok: &str) -> bool {
    let labels: Vec<&str> = tok.split('.').collect();
    if labels.len() < 2 {
        return false;
    }
    let tld = labels[labels.len() - 1];
    if tld.len() < 2 || !tld.bytes().all(|b| b.is_ascii_alphabetic()) {
        return false;
    }
    labels.iter().all(|l| {
        !l.is_empty()
            && !l.starts_with('-')
            && !l.ends_with('-')
            && l.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
    })
}

pub fn extract_domain_hint(text: &str) -> Option<String> {
    for raw in text.split_whitespace() {
        let trimmed = raw.trim_matches(|c: char| {
            matches!(c, '(' | ')' | '[' | ']' | ',' | ';' | '"' | '\'' | ':' | '.')
        });
        if trimmed.is_empty() || trimmed.contains('@') {
            continue;
        }
        let host = if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
            parse_origin(trimmed).map(|o| o.host)
        } else {
            let cut = trimmed.split('/').next().unwrap_or(trimmed).to_ascii_lowercase();
            is_valid_host_token(&cut).then_some(cut)
        };
        if let Some(h) = host
            && is_valid_host_token(&h)
        {
            return Some(h);
        }
    }
    None
}

fn registrable_suffix(host: &str) -> &str {
    let parts: Vec<&str> = host.split('.').collect();
    if parts.len() <= 2 {
        return host;
    }
    let offset = host.len() - parts[parts.len() - 2].len() - parts[parts.len() - 1].len() - 1;
    &host[offset..]
}

pub fn host_matches_site(hint: &str, page_host: &str) -> bool {
    let (h, p) = (
        hint.trim().to_ascii_lowercase(),
        page_host.trim().to_ascii_lowercase(),
    );
    if h.is_empty() || p.is_empty() {
        return false;
    }
    if h == p {
        return true;
    }
    registrable_suffix(&h) == registrable_suffix(&p)
}

fn is_actionable_role(role: &str) -> bool {
    matches!(
        role,
        "button"
            | "push button"
            | "toggle button"
            | "menu item"
            | "list item"
            | "option"
            | "radio"
            | "link"
    )
}

pub fn classify_popup(
    win: &DesktopWindow,
    cands: &[Candidate],
    page_url: Option<&str>,
) -> PopupKind {
    let page_host = page_url.and_then(parse_origin).map(|o| o.host);
    let mut joined = format!("{} {} {}", win.app_name, win.wm_class, win.title);
    let mut saw_password_field = false;
    for c in cands {
        if c.role.to_ascii_lowercase().contains("password") {
            saw_password_field = true;
            continue;
        }
        joined.push(' ');
        joined.push_str(&c.name);
        joined.push(' ');
        joined.push_str(&c.ancestor);
    }
    let lower = joined.to_ascii_lowercase();
    let provider = detect_provider(&joined);

    if HUMAN_GATE_TERMS.iter().any(|t| lower.contains(t)) {
        let who = provider.map_or("Password manager", PopupProvider::label);
        return PopupKind::HumanGate {
            provider,
            detail: format!("{who} requires unlock, passkey, or verification in the browser"),
        };
    }

    if UNWANTED_TERMS.iter().any(|t| lower.contains(t)) {
        let dismiss = DISMISS_PRIORITY.iter().find_map(|want| {
            cands.iter().find_map(|c| {
                let role = c.role.to_ascii_lowercase();
                if role.contains("password") || !is_actionable_role(&role) {
                    return None;
                }
                let idx: u64 = c.id.parse().ok()?;
                let cl = c.name.trim().to_ascii_lowercase();
                (cl == *want || cl.starts_with(want)).then(|| PopupAction {
                    index: idx,
                    label: sanitize_label(&c.name),
                    role,
                    domain_hint: None,
                })
            })
        });
        return PopupKind::Unwanted { dismiss, provider };
    }

    let Some(provider) = provider else {
        return PopupKind::Unknown;
    };

    let mut header_hints = Vec::new();
    if let Some(h) = extract_domain_hint(&win.title) {
        header_hints.push(h);
    }
    for c in cands {
        let role = c.role.to_ascii_lowercase();
        if role.contains("password") || is_actionable_role(&role) {
            continue;
        }
        if let Some(h) = extract_domain_hint(&c.name) {
            header_hints.push(h);
        }
    }
    let popup_has_domain_mismatch = page_host
        .as_deref()
        .is_some_and(|ph| header_hints.iter().any(|h| !host_matches_site(h, ph)));

    let mut options = Vec::new();
    for c in cands {
        let role = c.role.to_ascii_lowercase();
        if role.contains("password") || !is_actionable_role(&role) {
            continue;
        }
        let Ok(index) = c.id.parse::<u64>() else {
            continue;
        };
        let label = sanitize_label(&c.name);
        if label.is_empty() || UTILITY_LABELS.contains(&label.to_ascii_lowercase().as_str()) {
            continue;
        }
        let domain_hint = extract_domain_hint(&label).or_else(|| extract_domain_hint(&c.ancestor));
        options.push(PopupAction {
            index,
            label,
            role,
            domain_hint,
        });
    }

    if options.is_empty() && saw_password_field {
        return PopupKind::HumanGate {
            provider: Some(provider),
            detail: format!("{} requires manual sign-in or unlock in the browser", provider.label()),
        };
    }

    if options.is_empty() {
        return PopupKind::Unknown;
    }

    PopupKind::CredentialChoice {
        provider,
        options,
        popup_has_domain_mismatch,
    }
}

pub fn eligible_credentials<'a>(
    options: &'a [PopupAction],
    page_url: Option<&str>,
    popup_has_domain_mismatch: bool,
) -> Vec<&'a PopupAction> {
    if popup_has_domain_mismatch {
        return Vec::new();
    }
    let page_host = page_url.and_then(parse_origin).map(|o| o.host);
    options
        .iter()
        .filter(|opt| match (opt.domain_hint.as_deref(), page_host.as_deref()) {
            (Some(hint), Some(ph)) => host_matches_site(hint, ph),
            _ => true,
        })
        .collect()
}

pub fn select_credential<'a>(
    eligible: &[&'a PopupAction],
    preferred_hint: Option<&str>,
) -> Option<(&'a PopupAction, bool)> {
    if eligible.is_empty() {
        return None;
    }
    if eligible.len() == 1 {
        return Some((eligible[0], true));
    }
    let hint = preferred_hint.map(str::trim).filter(|s| !s.is_empty())?;
    let hint_lower = hint.to_ascii_lowercase();
    let exact: Vec<&PopupAction> = eligible
        .iter()
        .copied()
        .filter(|opt| {
            let ll = opt.label.to_ascii_lowercase();
            ll.len() >= 3 && hint_lower.contains(&ll)
        })
        .collect();
    if exact.len() == 1 {
        return Some((exact[0], true));
    }
    let hint_tokens: Vec<&str> = hint_lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '@' && c != '.' && c != '-' && c != '_')
        .filter(|t| t.len() >= 4 && !GENERIC_HINT_WORDS.contains(t))
        .collect();
    if hint_tokens.is_empty() {
        return None;
    }
    let by_token: Vec<&PopupAction> = eligible
        .iter()
        .copied()
        .filter(|opt| {
            let ll = opt.label.to_ascii_lowercase();
            hint_tokens.iter().any(|tok| {
                ll.split(|c: char| !c.is_ascii_alphanumeric() && c != '@' && c != '.' && c != '-' && c != '_')
                    .any(|part| part == *tok)
            })
        })
        .collect();
    (by_token.len() == 1).then(|| (by_token[0], true))
}
