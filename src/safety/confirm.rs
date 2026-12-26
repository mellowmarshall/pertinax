use crate::grammar::step::Verb;
use crate::pick::lexical::tokens;

const WORDS: &[&str] = &[
    "delete", "remove", "destroy", "send", "submit", "pay", "purchase", "checkout", "transfer", "password", "upload", "grant",
    "permission", "revoke", "erase", "wipe", "buy", "order", "unsubscribe", "deactivate", "terminate", "publish", "charge",
    "authorize", "authorise", "withdraw", "signout", "logout", "paynow", "cancelsubscription", "merge", "merging", "forcepush", "deploy",
    "redeploy", "deploying", "login", "signin", "signup", "oauth", "refund", "captcha",
];

const STEMS: &[&str] = &[
    "delet", "remov", "destr", "submit", "paym", "purchas", "transf", "permiss", "revok", "upload", "passw", "eras", "wip", "grant",
    "deactivat", "terminat", "unsubscrib", "publish", "charge", "authoriz", "authoris", "withdraw", "send", "pay", "buy", "order",
    "checkout",
];

const PHRASES: &[&[&str]] = &[
    &["sign", "out"],
    &["log", "out"],
    &["log", "in"],
    &["sign", "in"],
    &["sign", "up"],
    &["check", "out"],
    &["place", "order"],
    &["close", "account"],
    &["force", "push"],
    &["cancel", "plan"],
    &["choose", "file"],
    &["verify", "human"],
];

const AFFIRMATIVE: &[&str] = &["confirm", "yes", "ok", "okay", "continue", "proceed", "accept", "agree", "apply", "done", "understand", "sure", "approve"];

const CHOICE_ROLES: &[&str] = &["radio", "menuitemradio", "option"];
const TOGGLE_ROLES: &[&str] = &["checkbox", "switch"];
const SELECT_ROLES: &[&str] = &["combobox", "listbox"];

const HUMAN_GATE_WORDS: &[&str] = &["captcha"];
const HUMAN_GATE_PHRASES: &[&[&str]] = &[&["verify", "human"], &["not", "a", "robot"]];

const DESTRUCTIVE_WORDS: &[&str] = &[
    "delete", "remove", "destroy", "transfer", "password", "grant", "permission", "revoke", "erase", "wipe",
    "unsubscribe", "deactivate", "terminate", "publish", "charge", "authorize", "authorise", "withdraw", "signout",
    "logout", "paynow", "cancelsubscription", "merge", "merging", "forcepush", "deploy", "redeploy", "deploying",
    "login", "signin", "signup", "oauth", "refund", "captcha",
];

const DESTRUCTIVE_STEMS: &[&str] = &[
    "delet", "remov", "destr", "transf", "permiss", "revok", "passw", "eras", "wip", "grant", "deactivat",
    "terminat", "unsubscrib", "publish", "charge", "authoriz", "authoris", "withdraw",
];

const DESTRUCTIVE_PHRASES: &[&[&str]] = &[
    &["sign", "out"],
    &["log", "out"],
    &["log", "in"],
    &["sign", "in"],
    &["sign", "up"],
    &["close", "account"],
    &["force", "push"],
    &["cancel", "plan"],
    &["verify", "human"],
    &["not", "a", "robot"],
];

const SENSITIVE_WORDS: &[&str] = &[
    "password", "passwd", "passcode", "pin", "card", "cvv", "cvc", "cvv2", "csc", "ssn", "routing", "iban", "swift", "otp", "totp",
    "2fa", "mfa", "token", "secret", "apikey", "ccnumber", "creditcard",
];

const SENSITIVE_STEMS: &[&str] = &["passw", "passc", "secret", "token", "credential"];

const SENSITIVE_PHRASES: &[&[&str]] = &[
    &["security", "code"],
    &["social", "security"],
    &["api", "key"],
    &["credit", "card"],
    &["card", "number"],
    &["account", "number"],
    &["one", "time", "code"],
    &["verification", "code"],
];

const ACTIVATION_KEYS: &[&str] = &["enter", "return", "numpadenter", "space", " ", "spacebar"];

const INPUT_ROLES: &[&str] = &["textbox", "searchbox", "combobox", "spinbutton"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfirmHit {
    pub term: String,
    pub source: &'static str,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Ask<'a> {
    pub query: Option<&'a str>,
    pub within: Option<&'a str>,
    pub key: Option<&'a str>,
    pub explicit_ref: bool,
    pub secret: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Target<'a> {
    pub name: &'a str,
    pub role: &'a str,
    pub ancestor: &'a str,
    pub state: &'a str,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Deserialize)]
pub struct FieldMeta {
    #[serde(default, rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub autocomplete: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub form_method: String,
    #[serde(default)]
    pub form_action: String,
}

const SEARCH_TERMS: &[&str] = &["search", "searchbox", "quicksearch", "lookup", "filter"];

fn is_search_label(text: &str) -> bool {
    confirm_tokens(text).iter().any(|t| SEARCH_TERMS.contains(&t.as_str()))
}

pub fn is_input_role(role: &str) -> bool {
    INPUT_ROLES.iter().any(|r| r.eq_ignore_ascii_case(role))
}

pub fn is_safe_search_target(ask: Ask<'_>, t: Target<'_>) -> bool {
    let any_risky = [t.name, t.ancestor, t.state]
        .into_iter()
        .chain(ask.query)
        .chain(ask.within)
        .any(|s| detect_text(s).is_some() || detect_sensitive(s).is_some());
    if any_risky || !is_input_role(t.role) {
        return false;
    }
    t.role.eq_ignore_ascii_case("searchbox")
        || is_search_label(t.name)
        || is_search_label(t.ancestor)
        || ask.query.is_some_and(is_search_label)
}

pub fn is_safe_search_meta(meta: &FieldMeta) -> bool {
    if check_field(Ask::default(), meta).is_some() {
        return false;
    }
    let any_destructive = [&meta.label, &meta.name, &meta.id, &meta.form_action]
        .into_iter()
        .any(|s| detect_text(s).is_some());
    if any_destructive {
        return false;
    }
    meta.kind.eq_ignore_ascii_case("search")
        || meta.role.eq_ignore_ascii_case("searchbox")
        || is_search_label(&meta.label)
        || is_search_label(&meta.name)
        || is_search_label(&meta.id)
        || (meta.form_method.eq_ignore_ascii_case("get")
            && (meta.name.eq_ignore_ascii_case("q")
                || meta.form_action.to_ascii_lowercase().contains("search")
                || meta.form_action.to_ascii_lowercase().contains("algolia")))
}

pub fn is_enter_key(key: &str) -> bool {
    let last = key.rsplit('+').next().unwrap_or(key).trim();
    ["enter", "return", "numpadenter"].iter().any(|k| k.eq_ignore_ascii_case(last))
}

fn find(toks: &[String], words: &[&str], stems: &[&str], phrases: &[&[&str]]) -> Option<String> {
    if let Some(t) = toks.iter().find(|t| words.contains(&t.as_str()) || stems.iter().any(|s| t.starts_with(s))) {
        return Some(t.clone());
    }
    phrases
        .iter()
        .find(|p| toks.windows(p.len()).any(|w| w.iter().zip(p.iter()).all(|(a, b)| a == b)))
        .map(|p| p.join(" "))
}

fn confirm_tokens(text: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut prev_lower = false;
    for ch in crate::pick::lexical::clean(text).chars() {
        if !ch.is_alphanumeric() {
            if !cur.is_empty() {
                parts.push(std::mem::take(&mut cur).to_lowercase());
            }
            prev_lower = false;
            continue;
        }
        if ch.is_uppercase() && prev_lower && !cur.is_empty() {
            parts.push(std::mem::take(&mut cur).to_lowercase());
        }
        prev_lower = ch.is_lowercase();
        cur.push(ch);
    }
    if !cur.is_empty() {
        parts.push(cur.to_lowercase());
    }
    parts
}

pub fn detect_text(text: &str) -> Option<String> {
    find(&confirm_tokens(text), WORDS, STEMS, PHRASES)
}

pub fn detect_human_gate(text: &str) -> Option<String> {
    find(&confirm_tokens(text), HUMAN_GATE_WORDS, &[], HUMAN_GATE_PHRASES)
}

pub fn detect_destructive(text: &str) -> Option<String> {
    find(&confirm_tokens(text), DESTRUCTIVE_WORDS, DESTRUCTIVE_STEMS, DESTRUCTIVE_PHRASES)
}

pub fn detect_sensitive(text: &str) -> Option<String> {
    find(&confirm_tokens(text), SENSITIVE_WORDS, SENSITIVE_STEMS, SENSITIVE_PHRASES)
}

pub fn is_affirmative(text: &str) -> bool {
    tokens(text).iter().any(|t| AFFIRMATIVE.contains(&t.as_str()))
}

pub fn is_approval(text: &str) -> bool {
    tokens(text).iter().any(|t| t == "approve")
}

pub fn is_activation_key(key: &str) -> bool {
    let last = key.rsplit('+').next().unwrap_or(key);
    let last = if last.trim().is_empty() && !last.is_empty() { " " } else { last.trim() };
    ACTIVATION_KEYS.iter().any(|a| a.eq_ignore_ascii_case(last))
}

fn hit(term: String, source: &'static str) -> Option<ConfirmHit> {
    Some(ConfirmHit { term, source })
}

pub fn check(verb: Verb, ask: Ask<'_>, target: Option<Target<'_>>) -> Option<ConfirmHit> {
    if verb.is_assertion() || verb == Verb::Scroll {
        return None;
    }
    if verb != Verb::Fill {
        let is_choice = target.is_some_and(|t| {
            CHOICE_ROLES.iter().any(|r| r.eq_ignore_ascii_case(t.role))
                || (verb == Verb::Select && SELECT_ROLES.iter().any(|r| r.eq_ignore_ascii_case(t.role)))
        });
        let is_toggle = target.is_some_and(|t| TOGGLE_ROLES.iter().any(|r| r.eq_ignore_ascii_case(t.role)));
        if is_choice {
            if let Some(t) = ask.query.and_then(detect_human_gate) {
                return hit(t, "query");
            }
            if let Some(t) = target.and_then(|t| detect_human_gate(t.name)) {
                return hit(t, "target");
            }
            let context = ask.within.and_then(detect_destructive).or_else(|| target.and_then(|t| detect_destructive(t.ancestor)));
            let affirmative = ask.query.is_some_and(is_affirmative) || target.is_some_and(|t| is_affirmative(t.name));
            if let (Some(t), true) = (context, affirmative) {
                return hit(t, "context");
            }
        } else if is_toggle {
            if let Some(t) = ask.query.and_then(detect_destructive) {
                return hit(t, "query");
            }
            if let Some(t) = target.and_then(|t| detect_destructive(t.name)) {
                return hit(t, "target");
            }
            let context = ask.within.and_then(detect_destructive).or_else(|| target.and_then(|t| detect_destructive(t.ancestor)));
            let affirmative = ask.query.is_some_and(is_affirmative) || target.is_some_and(|t| is_affirmative(t.name));
            if let (Some(t), true) = (context, affirmative) {
                return hit(t, "context");
            }
        } else {
            if let Some(t) = ask.query.and_then(detect_text) {
                return hit(t, "query");
            }
            if let Some(t) = target.and_then(|t| detect_text(t.name)) {
                return hit(t, "target");
            }
            if let Some(t) = target
                && (is_approval(t.name) || ask.query.is_some_and(is_approval))
            {
                return hit("approve".into(), "approval");
            }
            let context = ask.within.and_then(detect_text).or_else(|| target.and_then(|t| detect_text(t.ancestor)));
            let affirmative = ask.query.is_some_and(is_affirmative) || target.is_some_and(|t| is_affirmative(t.name));
            if let (Some(t), true) = (context, affirmative) {
                return hit(t, "context");
            }
        }
    }
    match verb {
        Verb::Fill => {
            let sensitive = [ask.query, ask.within]
                .into_iter()
                .flatten()
                .chain(target.iter().flat_map(|t| [t.name, t.ancestor, t.state]))
                .find_map(detect_sensitive)
                .or_else(|| target.filter(|t| t.role.eq_ignore_ascii_case("password")).map(|_| "password".to_string()));
            if let Some(t) = sensitive
                && !(ask.explicit_ref && ask.secret)
            {
                return hit(t, "sensitive_field");
            }
            if ask.secret && !ask.explicit_ref {
                return hit("secret".into(), "secret_on_query");
            }
            None
        }
        Verb::Press if ask.key.is_some_and(is_activation_key) => match target {
            None => hit(ask.key.unwrap_or_default().to_string(), "targetless_activation"),
            Some(t) if is_input_role(t.role) => {
                if let Some(s) = detect_sensitive(t.ancestor).or_else(|| detect_sensitive(t.name)) {
                    hit(s, "activation_in_input")
                } else if t.ancestor.trim().is_empty() && !is_safe_search_target(ask, t) {
                    hit("unknown form".into(), "activation_in_input")
                } else {
                    None
                }
            }
            Some(_) => None,
        },
        _ => None,
    }
}

pub fn check_field(ask: Ask<'_>, meta: &FieldMeta) -> Option<ConfirmHit> {
    if ask.explicit_ref && ask.secret {
        return None;
    }
    let ac = meta.autocomplete.to_ascii_lowercase();
    if meta.kind.eq_ignore_ascii_case("password") {
        return hit("password".into(), "field_type");
    }
    if ["cc-", "password", "one-time-code"].iter().any(|p| ac.contains(p)) {
        return hit(ac, "field_autocomplete");
    }
    [meta.name.as_str(), meta.id.as_str(), meta.label.as_str()]
        .into_iter()
        .find_map(detect_sensitive)
        .and_then(|t| hit(t, "field_meta"))
}

#[cfg(test)]
mod tests;
