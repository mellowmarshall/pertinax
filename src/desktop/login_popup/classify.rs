use super::catalog::{
    DISMISS_PRIORITY, GENERIC_HINT_WORDS, HUMAN_GATE_TERMS, NEGATION_WORDS, UNWANTED_TERMS,
    detect_provider, is_utility_label,
};
pub use super::catalog::PopupProvider;
use super::domain::{extract_domain_hints, host_matches_site, site_labels};
use crate::browse::overlay;
use crate::desktop::atspi_parse::AtspiNode;
use crate::desktop::gnome::{DesktopWindow, is_chrome_window};
use crate::ledger::redact::{looks_secret, parse_origin, scrub_urls};

const COMPACT_PM_MAX_W: i64 = 600;
const COMPACT_PM_MAX_H: i64 = 720;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PopupAction {
    pub index: u64,
    pub label: String,
    pub role: String,
    pub domain_hints: Vec<String>,
    pub suspicious_homograph: bool,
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

pub fn sanitize_label(raw: &str) -> String {
    if looks_secret(raw) {
        return "[redacted]".into();
    }
    let flat = raw.replace(['\r', '\n', '\t', '`'], " ");
    let scrubbed = scrub_urls(&flat);
    overlay::scrub_text(&scrubbed, None, 80)
}

fn is_password_manager_app(w: &DesktopWindow) -> bool {
    let joined = format!("{} {}", w.app_name, w.wm_class).to_ascii_lowercase();
    joined.contains("1password")
        || joined.contains("1pass")
        || joined.contains("google password")
        || joined.contains("password manager")
}

fn is_compact_pm_window(w: &DesktopWindow) -> bool {
    w.w > 0 && w.h > 0 && w.w <= COMPACT_PM_MAX_W && w.h <= COMPACT_PM_MAX_H
}

pub fn popup_window_candidates<'a>(
    wins: &'a [DesktopWindow],
    web_window_id: Option<u64>,
) -> Vec<&'a DesktopWindow> {
    let mut out: Vec<&DesktopWindow> = Vec::new();
    let mut push = |w: &'a DesktopWindow| {
        if !out.iter().any(|existing| existing.window_id == w.window_id) {
            out.push(w);
        }
    };
    for w in wins {
        if !w.minimized && w.focused && is_password_manager_app(w) {
            push(w);
        }
    }
    if let Some(wid) = web_window_id
        && let Some(w) = wins.iter().find(|w| w.window_id == wid && !w.minimized)
    {
        push(w);
    }
    for w in wins {
        if !w.minimized && w.focused && is_chrome_window(w) {
            push(w);
        }
    }
    for w in wins {
        if !w.minimized && !w.focused && is_password_manager_app(w) && is_compact_pm_window(w) {
            push(w);
        }
    }
    out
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

fn is_excluded_chrome_container(role: &str) -> bool {
    matches!(
        role,
        "document web"
            | "web area"
            | "tool bar"
            | "page tab list"
            | "menu bar"
            | "status bar"
            | "bookmark bar"
    )
}

fn is_popup_container_role(role: &str) -> bool {
    matches!(role, "dialog" | "alert" | "popup menu" | "menu" | "window")
}

fn under_any(path: &[u32], prefixes: &[Vec<u32>]) -> bool {
    !path.is_empty()
        && prefixes
            .iter()
            .any(|p| !p.is_empty() && p.len() <= path.len() && path.starts_with(p))
}

fn scope_chrome_nodes(nodes: &[AtspiNode]) -> Option<Vec<&AtspiNode>> {
    let excluded: Vec<Vec<u32>> = nodes
        .iter()
        .filter(|n| !n.path.is_empty() && is_excluded_chrome_container(&n.role))
        .map(|n| n.path.clone())
        .collect();

    let mut containers: Vec<&AtspiNode> = nodes
        .iter()
        .filter(|n| {
            !n.path.is_empty()
                && !under_any(&n.path, &excluded)
                && (is_popup_container_role(&n.role)
                    || (n.role == "panel"
                        && !n.name.is_empty()
                        && (detect_provider(&n.name).is_some()
                            || HUMAN_GATE_TERMS
                                .iter()
                                .any(|t| n.name.to_ascii_lowercase().contains(t))
                            || UNWANTED_TERMS
                                .iter()
                                .any(|t| n.name.to_ascii_lowercase().contains(t)))))
        })
        .collect();

    containers.sort_by_key(|a| std::cmp::Reverse(a.path.len()));
    for c in containers {
        let scoped: Vec<&AtspiNode> = nodes
            .iter()
            .filter(|n| {
                !n.path.is_empty()
                    && !under_any(&n.path, &excluded)
                    && n.path.len() >= c.path.len()
                    && n.path.starts_with(&c.path)
            })
            .collect();
        if scoped.is_empty() {
            continue;
        }
        let text = scoped
            .iter()
            .filter(|n| !n.role.contains("password"))
            .map(|n| n.name.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let low = text.to_ascii_lowercase();
        if detect_provider(&text).is_some() || HUMAN_GATE_TERMS.iter().any(|t| low.contains(t)) {
            return Some(scoped);
        }
    }
    None
}

pub fn classify_popup_nodes(
    win: &DesktopWindow,
    nodes: &[AtspiNode],
    page_url: Option<&str>,
) -> PopupKind {
    let is_chrome = is_chrome_window(win);
    let scoped: Vec<&AtspiNode> = if is_chrome {
        let Some(s) = scope_chrome_nodes(nodes) else {
            return PopupKind::Unknown;
        };
        s
    } else {
        nodes.iter().collect()
    };

    let page_host = page_url.and_then(parse_origin).map(|o| o.host);
    let mut joined = if is_chrome {
        String::new()
    } else {
        format!("{} {} {}", win.app_name, win.wm_class, win.title)
    };
    let mut saw_password_field = false;
    for n in &scoped {
        if n.role.contains("password") {
            saw_password_field = true;
            continue;
        }
        joined.push(' ');
        joined.push_str(&n.name);
        if !is_chrome {
            joined.push(' ');
            joined.push_str(&n.ancestor);
        }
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
    let Some(provider) = provider else {
        return PopupKind::Unknown;
    };
    if UNWANTED_TERMS.iter().any(|t| lower.contains(t)) {
        let dismiss = DISMISS_PRIORITY.iter().find_map(|want| {
            scoped.iter().find_map(|n| {
                if n.role.contains("password") || !is_actionable_role(&n.role) {
                    return None;
                }
                let idx: u64 = n.id.parse().ok()?;
                (n.name.trim().to_ascii_lowercase() == *want).then(|| PopupAction {
                    index: idx,
                    label: sanitize_label(&n.name),
                    role: n.role.clone(),
                    domain_hints: Vec::new(),
                    suspicious_homograph: false,
                })
            })
        });
        return PopupKind::Unwanted {
            dismiss,
            provider: Some(provider),
        };
    }

    let (header_hosts, header_homograph) = collect_header_hints(win, &scoped, is_chrome);
    let popup_has_domain_mismatch = header_homograph
        || page_host
            .as_deref()
            .is_some_and(|ph| header_hosts.iter().any(|h| !host_matches_site(h, ph)));

    let options = collect_options(&scoped, is_chrome);
    if options.is_empty() && saw_password_field {
        return PopupKind::HumanGate {
            provider: Some(provider),
            detail: format!(
                "{} requires manual sign-in or unlock in the browser",
                provider.label()
            ),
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

fn collect_header_hints(
    win: &DesktopWindow,
    scoped: &[&AtspiNode],
    is_chrome: bool,
) -> (Vec<String>, bool) {
    let mut hosts = Vec::new();
    let mut homograph = false;
    if !is_chrome {
        let dh = extract_domain_hints(&win.title);
        homograph |= dh.suspicious_homograph;
        hosts.extend(dh.hosts);
    }
    for n in scoped {
        if n.role.contains("password") || is_actionable_role(&n.role) {
            continue;
        }
        let dh = extract_domain_hints(&n.name);
        homograph |= dh.suspicious_homograph;
        hosts.extend(dh.hosts);
    }
    (hosts, homograph)
}

fn collect_options(scoped: &[&AtspiNode], is_chrome: bool) -> Vec<PopupAction> {
    let mut options = Vec::new();
    for n in scoped {
        if n.role.contains("password") || !is_actionable_role(&n.role) {
            continue;
        }
        let Ok(index) = n.id.parse::<u64>() else {
            continue;
        };
        let label = sanitize_label(&n.name);
        if label.is_empty() || label == "[redacted]" || is_utility_label(&label) {
            continue;
        }
        let mut dh = extract_domain_hints(&n.name);
        let anc_dh = (!is_chrome).then(|| extract_domain_hints(&n.ancestor));
        let suspicious_homograph =
            dh.suspicious_homograph || anc_dh.as_ref().is_some_and(|a| a.suspicious_homograph);
        if let Some(a) = anc_dh {
            dh.hosts.extend(a.hosts);
        }
        options.push(PopupAction {
            index,
            label,
            role: n.role.clone(),
            domain_hints: dh.hosts,
            suspicious_homograph,
        });
    }
    options
}

pub fn eligible_credentials<'a>(
    options: &'a [PopupAction],
    page_url: Option<&str>,
    popup_has_domain_mismatch: bool,
) -> Vec<&'a PopupAction> {
    if popup_has_domain_mismatch {
        return Vec::new();
    }
    let Some(page_host) = page_url.and_then(parse_origin).map(|o| o.host) else {
        return Vec::new();
    };
    options
        .iter()
        .filter(|opt| {
            !opt.suspicious_homograph
                && opt
                    .domain_hints
                    .iter()
                    .all(|h| host_matches_site(h, &page_host))
        })
        .collect()
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '-')
}

fn is_negated_before(haystack: &str, pos: usize) -> bool {
    let words: Vec<&str> = haystack[..pos]
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
        .filter(|w| !w.is_empty())
        .collect();
    words[words.len().saturating_sub(3)..]
        .iter()
        .any(|w| NEGATION_WORDS.contains(w))
}

fn contains_word_unnegated(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(needle) {
        let pos = start + rel;
        let end = pos + needle.len();
        let left_ok = !haystack[..pos].chars().next_back().is_some_and(is_word_char);
        let right_ok = !haystack[end..].chars().next().is_some_and(is_word_char);
        if left_ok && right_ok && !is_negated_before(haystack, pos) {
            return true;
        }
        let step = haystack[pos..].chars().next().map_or(1, char::len_utf8);
        start = pos + step;
    }
    false
}

fn tag_tokens(label: &str, site_words: &[String]) -> Vec<String> {
    label
        .split_whitespace()
        .filter(|raw| !raw.contains('@') && !raw.contains("://"))
        .flat_map(|raw| {
            raw.to_ascii_lowercase()
                .split(|c: char| !c.is_ascii_alphanumeric())
                .filter(|t| {
                    t.len() >= 3
                        && !GENERIC_HINT_WORDS.contains(t)
                        && !site_words.iter().any(|sw| sw == t)
                })
                .map(String::from)
                .collect::<Vec<_>>()
        })
        .collect()
}

pub fn select_credential<'a>(
    eligible: &[&'a PopupAction],
    preferred_hint: Option<&str>,
    page_url: Option<&str>,
) -> Option<&'a PopupAction> {
    if eligible.is_empty() {
        return None;
    }
    if eligible.len() == 1 {
        return Some(eligible[0]);
    }
    let hint = preferred_hint.map(str::trim).filter(|s| !s.is_empty())?;
    let hint_lower = hint.to_ascii_lowercase();
    let exact: Vec<&PopupAction> = eligible
        .iter()
        .copied()
        .filter(|opt| {
            let ll = opt.label.to_ascii_lowercase();
            ll.len() >= 3
                && !GENERIC_HINT_WORDS.contains(&ll.as_str())
                && contains_word_unnegated(&hint_lower, &ll)
        })
        .collect();
    if exact.len() == 1 {
        return Some(exact[0]);
    }
    let site_words = site_labels(page_url);
    let by_tag: Vec<&PopupAction> = eligible
        .iter()
        .copied()
        .filter(|opt| {
            tag_tokens(&opt.label, &site_words)
                .iter()
                .any(|tok| contains_word_unnegated(&hint_lower, tok))
        })
        .collect();
    (by_tag.len() == 1).then(|| by_tag[0])
}
