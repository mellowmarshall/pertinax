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
    let salary = "Fixed rate (regular pay schedule)";
    assert!(check(Verb::Click, q(salary), t(salary, "radio", "Job 1")).is_none());
    assert!(check(Verb::Click, q("No (extra pay)"), t("No (extra pay)", "radio", "Extra pay")).is_none());
    assert!(check(Verb::Click, Ask { query: Some("Yes"), within: Some("Include extra pay?"), ..Ask::default() }, t("Yes", "radio", "Include extra pay?")).is_none());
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
