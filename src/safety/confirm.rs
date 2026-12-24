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
mod tests {
    use super::*;

    fn q(text: &str) -> Ask<'_> {
        Ask { query: Some(text), ..Ask::default() }
    }

    fn t<'a>(name: &'a str, role: &'a str, ancestor: &'a str) -> Option<Target<'a>> {
        Some(Target { name, role, ancestor, state: "" })
    }

    #[test]
    fn every_required_term_escalates() {
        let required = [
            "Delete account", "Remove item", "Destroy project", "Send", "Submit order", "Pay now", "Purchase", "Checkout", "Check out",
            "Transfer funds", "Password", "Upload file", "Grant access", "Permission settings", "Sign out", "Revoke token", "DELETE",
            "Payment", "Deleting...", "Erasing", "Wipe disk", "Buy", "Order", "Unsubscribe", "Deactivate", "Terminate", "Publish",
            "Charge card", "Authorize", "Withdraw", "Sending", "De\u{200B}lete", "Re\u{0301}move", "P\u{00AD}ay",
        ];
        for r in required {
            assert!(check(Verb::Click, q(r), None).is_some(), "{r}");
        }
    }

    #[test]
    fn target_name_checked_for_ref_steps() {
        let hit = check(Verb::Click, Ask { explicit_ref: true, ..Ask::default() }, t("Delete account", "button", "")).unwrap();
        assert_eq!(hit.source, "target");
    }

    #[test]
    fn affirmative_inside_destructive_context() {
        assert_eq!(check(Verb::Click, Ask::default(), t("Confirm", "button", "Delete account?")).unwrap().source, "context");
        assert_eq!(check(Verb::Click, Ask { query: Some("OK"), within: Some("Remove member"), ..Ask::default() }, None).unwrap().source, "context");
        assert!(check(Verb::Click, Ask::default(), t("Cancel", "button", "Delete account?")).is_none());
    }

    #[test]
    fn sensitive_fills_and_secret_on_query() {
        for f in ["Password", "PIN", "Card number", "CVV", "Security code", "SSN", "Social security number", "Routing number", "IBAN", "OTP", "API key", "Access token", "Client secret"] {
            assert!(check(Verb::Fill, q(f), None).is_some(), "{f}");
        }
        assert!(check(Verb::Fill, Ask::default(), t("Name", "textbox", "Credit card details")).is_some());
        let secret_query = Ask { query: Some("Street"), secret: true, ..Ask::default() };
        assert_eq!(check(Verb::Fill, secret_query, t("Street", "textbox", "Shipping")).unwrap().source, "secret_on_query");
        let ref_secret = Ask { explicit_ref: true, secret: true, ..Ask::default() };
        assert!(check(Verb::Fill, ref_secret, t("Password", "textbox", "Login")).is_none());
        let ref_literal = Ask { explicit_ref: true, ..Ask::default() };
        assert!(check(Verb::Fill, ref_literal, t("CVV", "textbox", "Billing")).is_some());
        assert!(check(Verb::Fill, q("Street"), t("Street", "textbox", "Shipping")).is_none());
    }

    #[test]
    fn field_metadata_detects_hidden_password_and_card() {
        let pw = FieldMeta { kind: "password".into(), ..FieldMeta::default() };
        assert_eq!(check_field(Ask::default(), &pw).unwrap().source, "field_type");
        let cc = FieldMeta { autocomplete: "cc-number".into(), ..FieldMeta::default() };
        assert!(check_field(Ask::default(), &cc).is_some());
        let named = FieldMeta { name: "user_ssn".into(), ..FieldMeta::default() };
        assert!(check_field(Ask::default(), &named).is_some());
        let plain = FieldMeta { name: "username".into(), ..FieldMeta::default() };
        assert!(check_field(Ask::default(), &plain).is_none());
        let named = FieldMeta { id: "ssn".into(), ..FieldMeta::default() };
        assert!(check_field(Ask::default(), &named).is_some());
        assert!(check_field(Ask { explicit_ref: true, secret: true, ..Ask::default() }, &pw).is_none());
        assert!(check_field(Ask::default(), &FieldMeta { kind: "text".into(), name: "street".into(), ..FieldMeta::default() }).is_none());
    }

    #[test]
    fn press_activation_keys() {
        let enter = Ask { key: Some("Enter"), ..Ask::default() };
        assert_eq!(check(Verb::Press, enter, None).unwrap().source, "targetless_activation");
        assert!(check(Verb::Press, Ask { key: Some("Control+Enter"), ..Ask::default() }, None).is_some());
        assert!(check(Verb::Press, Ask { key: Some(" "), ..Ask::default() }, None).is_some());
        assert!(check(Verb::Press, Ask { key: Some("Escape"), ..Ask::default() }, None).is_none());
        assert!(check(Verb::Press, enter, t("Search", "searchbox", "")).is_none());
        assert!(check(Verb::Press, enter, t("Search Wikipedia", "textbox", "")).is_none());
        assert_eq!(check(Verb::Press, enter, t("Username", "textbox", "")).unwrap().source, "activation_in_input");
        assert!(check(Verb::Press, enter, t("Password search", "searchbox", "")).is_some());
        assert!(check(Verb::Press, enter, t("Card holder", "textbox", "Card details")).is_some());
        assert!(check(Verb::Press, enter, t("Street", "textbox", "Shipping")).is_none());
        assert!(check(Verb::Press, enter, t("Refresh", "button", "Danger zone")).is_none());
        let hn_meta = FieldMeta { kind: "text".into(), name: "q".into(), form_method: "get".into(), form_action: "//hn.algolia.com/".into(), ..FieldMeta::default() };
        assert!(is_safe_search_meta(&hn_meta));
        let post_q = FieldMeta { kind: "text".into(), name: "q".into(), form_method: "post".into(), form_action: "/submit".into(), ..FieldMeta::default() };
        assert!(!is_safe_search_meta(&post_q));
    }

    #[test]
    fn merge_deploy_force_push_and_approval_gate() {
        for r in ["Merge pull request", "Merging...", "Force push", "Deploy to production", "Redeploy", "forcepush"] {
            assert!(check(Verb::Click, q(r), None).is_some(), "{r}");
        }
        for b in ["Mergeable", "Deployments", "Push", "Force refresh"] {
            assert!(check(Verb::Click, q(b), t(b, "button", "Repository")).is_none(), "{b}");
        }
        assert_eq!(check(Verb::Click, Ask::default(), t("Approve", "button", "Pull request")).unwrap().source, "approval");
        assert!(check(Verb::Click, Ask::default(), t("Approve", "menuitemradio", "Review changes")).is_none());
        assert!(check(Verb::Click, q("Approve"), t("Approve", "radio", "Review")).is_none());
        assert_eq!(check(Verb::Click, Ask::default(), t("Approve", "menuitemradio", "Delete branch?")).unwrap().source, "context");
        assert!(is_affirmative("Approve") && is_approval("approve all"));
    }

    #[test]
    fn camelcase_and_human_action_terms_escalate() {
        for r in ["confirmDelete", "btnRemove", "Log in", "Sign in", "Sign up", "OAuth", "Refund order", "Cancel plan", "Choose file", "Verify human", "captcha"] {
            assert!(check(Verb::Click, q(r), None).is_some(), "{r}");
        }
    }

    #[test]
    fn benign_controls_pass() {
        for b in ["Save", "Refresh", "Next page", "Card holder", "Country", "Display options", "Cancel", "Street", "Shipping", "Do nothing"] {
            assert!(check(Verb::Click, q(b), t(b, "button", "Billing")).is_none(), "{b}");
        }
        assert!(check(Verb::AssertDom, q("Delete"), None).is_none());
    }

    #[test]
    fn passive_choice_and_toggle_options_do_not_false_positive() {
        let salary = "Salary (the pay is about the same each pay period)";
        assert!(check(Verb::Click, q(salary), t(salary, "radio", "Job 1")).is_none());
        assert!(check(Verb::Click, q("No (bonus pay)"), t("No (bonus pay)", "radio", "Bonus pay")).is_none());
        assert!(check(Verb::Click, Ask { query: Some("Yes"), within: Some("Did you receive any bonus pay?"), ..Ask::default() }, t("Yes", "radio", "Did you receive any bonus pay?")).is_none());
        assert!(check(Verb::Click, q("Order by lowest monthly payment"), t("Order by lowest monthly payment", "option", "Sort")).is_none());
        assert!(check(Verb::Select, q("Payment method"), t("Payment method", "combobox", "Checkout")).is_none());
        assert!(check(Verb::Click, q("Money Order"), t("Money Order", "checkbox", "Payment options")).is_none());

        for g in ["Verify human", "captcha", "I am not a robot"] {
            assert!(check(Verb::Click, q(g), t(g, "checkbox", "Security")).is_some(), "checkbox {g}");
            assert!(check(Verb::Click, q(g), t(g, "radio", "Security")).is_some(), "radio {g}");
        }
        for d in ["Delete associated data", "Authorize charge"] {
            assert!(check(Verb::Click, q(d), t(d, "checkbox", "Settings")).is_some(), "checkbox {d}");
        }
        assert_eq!(check(Verb::Click, Ask::default(), t("Approve", "menuitemradio", "Delete branch?")).unwrap().source, "context");
        assert!(check(Verb::Click, q("Pay now"), t("Pay now", "button", "Billing")).is_some());
        assert!(check(Verb::Click, q("Submit order"), t("Submit order", "button", "Checkout")).is_some());
    }
}
