use crate::grammar::step::Verb;
use crate::pick::lexical::tokens;

const WORDS: &[&str] = &[
    "delete",
    "remove",
    "destroy",
    "send",
    "submit",
    "pay",
    "purchase",
    "checkout",
    "transfer",
    "password",
    "upload",
    "grant",
    "permission",
    "revoke",
    "erase",
    "wipe",
    "buy",
    "order",
    "unsubscribe",
    "deactivate",
    "terminate",
];

const PHRASES: &[&[&str]] = &[&["sign", "out"], &["log", "out"], &["place", "order"], &["close", "account"]];

const STEMS: &[&str] = &["delet", "remov", "destr", "submit", "paym", "purchas", "transf", "permiss", "revok", "upload", "passw"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfirmHit {
    pub term: String,
    pub source: &'static str,
}

pub fn detect_text(text: &str) -> Option<String> {
    let toks = tokens(text);
    for t in &toks {
        if WORDS.contains(&t.as_str()) || STEMS.iter().any(|s| t.starts_with(s)) {
            return Some(t.clone());
        }
        if matches!(t.as_str(), "signout" | "logout" | "sendmoney" | "paynow") {
            return Some(t.clone());
        }
    }
    for p in PHRASES {
        if toks.windows(p.len()).any(|w| w.iter().zip(p.iter()).all(|(a, b)| a == b)) {
            return Some(p.join(" "));
        }
    }
    None
}

pub fn check(verb: Verb, query: Option<&str>, target_name: Option<&str>, target_role: Option<&str>) -> Option<ConfirmHit> {
    if verb.is_assertion() || verb == Verb::Scroll {
        return None;
    }
    if let Some(t) = query.and_then(detect_text) {
        return Some(ConfirmHit { term: t, source: "query" });
    }
    if let Some(t) = target_name.and_then(detect_text) {
        return Some(ConfirmHit { term: t, source: "target" });
    }
    if verb == Verb::Fill && target_role.is_some_and(|r| r.eq_ignore_ascii_case("password")) {
        return Some(ConfirmHit { term: "password".into(), source: "role" });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_required_term_escalates() {
        let required = [
            "Delete account",
            "Remove item",
            "Destroy project",
            "Send",
            "Submit order",
            "Pay now",
            "Purchase",
            "Checkout",
            "Transfer funds",
            "Password",
            "Upload file",
            "Grant access",
            "Permission settings",
            "Sign out",
            "Revoke token",
            "Sign Out",
            "DELETE",
            "Payment",
            "Deleting...",
        ];
        for r in required {
            assert!(check(Verb::Click, Some(r), None, None).is_some(), "{r}");
        }
    }

    #[test]
    fn target_name_checked_even_for_ref_steps() {
        let hit = check(Verb::Click, None, Some("Delete account"), Some("button")).unwrap();
        assert_eq!(hit.source, "target");
    }

    #[test]
    fn benign_controls_pass() {
        for b in ["Save", "Refresh", "Next page", "Card holder", "Country", "Display options"] {
            assert!(check(Verb::Click, Some(b), Some(b), None).is_none(), "{b}");
        }
        assert!(check(Verb::AssertDom, Some("Delete"), None, None).is_none());
    }
}
