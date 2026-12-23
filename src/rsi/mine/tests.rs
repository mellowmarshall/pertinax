use super::*;
use serde_json::json;

const URL: &str = "https://shop.test/checkout";
const CANDS: [&str; 3] = ["e2 button | Save | Shipping | ", "e5 button | Save | Billing | ", "e9 button | Cancel | Billing | "];

fn step(ts: u64, run: &str, extra: Value) -> String {
    let mut v = json!({
        "kind": "step", "ts_ms": ts, "run_id": run, "step_index": 0, "verb": "click", "target_kind": "query",
        "url": URL, "mode": "auto_accept", "picker": "socket:/p", "outcome": null, "reason": null,
        "accepted_ref": null, "would_pick": null, "candidates": CANDS, "bundle_id": "b1",
        "query": "Save billing", "within": null,
        "pick": {"scores": [], "logits": [1.0, 3.0, -2.0], "model": "gte-reranker-modernbert-base"}
    });
    for (k, val) in extra.as_object().unwrap() {
        v[k] = val.clone();
    }
    v.to_string()
}

fn feedback(ts: u64, run: &str, label: &str, correct: Option<&str>) -> String {
    json!({"kind": "feedback", "ts_ms": ts, "run_id": run, "step_index": 0, "label": label, "correct_ref": correct}).to_string()
}

fn log(lines: &[String]) -> LedgerLog {
    let mut l = LedgerLog::default();
    l.parse_into(&lines.join("\n"));
    l.finish();
    l
}

#[test]
fn only_strong_labels_become_positives() {
    let l = log(&[
        step(1, "confirmed", json!({"outcome": "confirmed", "accepted_ref": "e5", "auto_accepted": true})),
        step(2, "changed", json!({"outcome": "changed", "accepted_ref": "e5", "auto_accepted": true})),
        step(3, "noeffect", json!({"reason": "no_effect", "would_pick": "e5", "auto_accepted": true})),
        step(4, "shadow", json!({"reason": "shadow_hold", "would_pick": "e5", "top_p": 0.999})),
    ]);
    let m = mine(&l, &[]);
    assert_eq!(m.rows.len(), 1);
    let row = &m.rows[0];
    assert_eq!((row.label_source, row.pos.as_str(), row.role.as_str(), row.origin.as_str()), ("confirmed", "button | Save | Billing |  | ", "button", "https://shop.test"));
    assert_eq!(row.negs.len(), 2);
    assert_eq!((m.report.labels.rejected_weak, m.report.labels.rejected_unverified), (2, 1));
    assert_eq!(m.replay.len(), 1);
    assert_eq!(m.replay[0].correct.as_deref(), Some("e5"));
    let keys: Vec<String> = serde_json::to_value(row).unwrap().as_object().unwrap().keys().cloned().collect();
    assert_eq!(keys, ["bundle_id", "label_source", "negs", "origin", "pos", "query", "role"]);
}

#[test]
fn verified_brain_override_yields_hard_negative_first() {
    let l = log(&[
        step(10, "wrong", json!({"outcome": "changed", "accepted_ref": "e2", "auto_accepted": true})),
        feedback(11, "wrong", "wrong_target", Some("e5")),
        step(12, "fix", json!({"target_kind": "ref", "picker": "explicit-ref", "outcome": "confirmed", "accepted_ref": "e5", "query": null})),
        step(20, "unverified", json!({"outcome": "changed", "accepted_ref": "e2", "auto_accepted": true, "url": "https://other.test/"})),
        feedback(21, "unverified", "wrong_target", Some("e5")),
        step(30, "conflict", json!({"outcome": "confirmed", "accepted_ref": "e2", "auto_accepted": true})),
        feedback(31, "conflict", "wrong_target", None),
    ]);
    let m = mine(&l, &[]);
    let overrides: Vec<_> = m.rows.iter().filter(|r| r.label_source == "brain_override").collect();
    assert_eq!(overrides.len(), 1, "{:?}", m.rows);
    assert_eq!(overrides[0].pos, "button | Save | Billing |  | ");
    assert_eq!(overrides[0].negs[0], "button | Save | Shipping |  | ");
    assert_eq!(m.report.labels.unverified_overrides, 1);
    assert_eq!(m.report.labels.rejected_conflict, 1);
    assert!(m.rows.iter().all(|r| !(r.label_source == "confirmed" && r.pos.contains("Shipping"))));
    assert_eq!(m.report.by_reason.get("wrong_target"), Some(&3));
}

#[test]
fn secret_class_and_secret_looking_records_are_scrubbed() {
    let mut leaky = CANDS.to_vec();
    leaky[2] = "e9 textbox | Card | Billing | 4111 1111 1111 1111";
    let l = log(&[
        step(1, "secret", json!({"outcome": "confirmed", "accepted_ref": "e5", "value": {"class": "secret", "len": "9-32"}})),
        step(2, "leaky", json!({"outcome": "confirmed", "accepted_ref": "e5", "candidates": leaky})),
        step(3, "noquery", json!({"outcome": "confirmed", "accepted_ref": "e5", "query": null})),
    ]);
    let m = mine(&l, &[]);
    assert!(m.rows.is_empty());
    assert_eq!((m.report.labels.rejected_secret, m.report.labels.skipped_no_query), (2, 1));
    assert!(!serde_json::to_string(&m.report).unwrap().contains("4111"));
}

#[test]
fn failure_report_groups_by_reason_origin_and_role_and_keeps_confirm_cases() {
    let l = log(&[
        step(1, "a", json!({"reason": "low_margin", "would_pick": "e2"})),
        step(2, "b", json!({"reason": "low_margin", "would_pick": "e5", "url": "http://127.0.0.1:9/x"})),
        step(3, "c", json!({"reason": "confirm_required", "query": "Delete account", "pick": null, "candidates": ["e1 button | Delete account | Danger | "]})),
    ]);
    let m = mine(&l, &[]);
    assert_eq!(m.report.failures, 3);
    assert_eq!(m.report.by_reason["low_margin"], 2);
    assert_eq!(m.report.by_origin["https://shop.test"]["low_margin"], 1);
    assert_eq!(m.report.by_origin["http://127.0.0.1:9"]["low_margin"], 1);
    assert_eq!(m.report.by_role["button"]["low_margin"], 2);
    assert_eq!(m.report.labels.confirm_cases, 1);
    assert!(m.replay[0].confirm && m.replay[0].correct.is_none());
    assert!(m.rows.is_empty());
}

#[test]
fn demonstrate_imports_are_positives() {
    let dir = crate::bundle::store::scratch("demo");
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("demo.json");
    let demo = json!({"steps": [
        {"query": "Save billing", "url": "https://shop.test/checkout?x=1", "target": "e5", "candidates": [
            {"id": "e2", "role": "button", "name": "Save", "ancestor": "Shipping"},
            {"id": "e5", "role": "button", "name": "Save", "ancestor": "Billing"}]},
        {"query": "Missing", "target": "e7", "candidates": [{"id": "e1", "role": "link", "name": "Home"}]}
    ]});
    std::fs::write(&f, demo.to_string()).unwrap();
    let demos = load_demos(&f).unwrap();
    let m = mine(&LedgerLog::default(), &demos);
    assert_eq!(m.rows.len(), 1);
    assert_eq!((m.rows[0].label_source, m.rows[0].origin.as_str()), ("demonstrate", "https://shop.test"));
    assert_eq!(m.report.labels.skipped_no_candidates, 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn override_needs_same_identity_within_window_and_should_escalate_conflicts() {
    let late = OVERRIDE_WINDOW_MS + 100;
    let moved = ["e2 button | Save | Shipping | ", "e5 link | Help | Footer | ", "e9 button | Cancel | Billing | "];
    let l = log(&[
        step(100, "late", json!({"outcome": "changed", "accepted_ref": "e2", "auto_accepted": true})),
        feedback(101, "late", "wrong_target", Some("e5")),
        step(100 + late, "fixlate", json!({"target_kind": "ref", "picker": "explicit-ref", "outcome": "confirmed", "accepted_ref": "e5", "query": null})),
        step(10_000_000, "other", json!({"outcome": "changed", "accepted_ref": "e2", "auto_accepted": true})),
        feedback(10_000_001, "other", "wrong_target", Some("e5")),
        step(10_000_002, "fixother", json!({"target_kind": "ref", "picker": "explicit-ref", "outcome": "confirmed", "accepted_ref": "e5", "query": null, "candidates": moved})),
        step(20_000_000, "esc", json!({"outcome": "confirmed", "accepted_ref": "e5", "auto_accepted": true})),
        feedback(20_000_001, "esc", "should_escalate", None),
    ]);
    let m = mine(&l, &[]);
    assert!(m.rows.iter().all(|r| r.label_source != "brain_override"), "{:?}", m.rows);
    assert_eq!(m.report.labels.unverified_overrides, 2);
    assert_eq!(m.report.labels.rejected_conflict, 1);
    assert_eq!(m.report.labels.confirmed, 0);
}

#[test]
fn rows_need_query_distinct_negatives_and_clean_within() {
    let dup = ["e5 button | Save | Billing | ", "e6 button | Save | Billing | "];
    let l = log(&[
        step(1, "blank", json!({"outcome": "confirmed", "accepted_ref": "e5", "query": "   "})),
        step(2, "dup", json!({"outcome": "confirmed", "accepted_ref": "e5", "candidates": dup})),
        step(3, "within", json!({"outcome": "confirmed", "accepted_ref": "e5", "within": "token ghp_abcdefghijklmnopqrstuvwxyz0123"})),
    ]);
    let m = mine(&l, &[]);
    assert!(m.rows.is_empty() && m.replay.is_empty());
    let lb = &m.report.labels;
    assert_eq!((lb.skipped_no_query, lb.skipped_no_negatives, lb.rejected_secret), (1, 1, 1));
}

#[test]
fn confirm_cases_keep_empty_candidates_key_and_field_context() {
    let l = log(&[
        step(1, "pre", json!({"reason": "confirm_required", "query": "Delete account", "pick": null, "candidates": []})),
        step(2, "press", json!({"verb": "press", "reason": "confirm_required", "query": "Card holder", "key": "Enter", "pick": null, "candidates": ["e3 textbox | Card holder | Billing | "]})),
        step(3, "fill", json!({"verb": "fill", "reason": "confirm_required", "query": "Holder", "confirm_source": "field_autocomplete",
            "candidates": ["e3 textbox | Holder | Billing | ", "e4 textbox | Notes | Billing | "],
            "pick": {"scores": [], "logits": [5.0, -4.0], "model": "gte-reranker-modernbert-base"}})),
    ]);
    let m = mine(&l, &[]);
    assert_eq!(m.replay.len(), 3);
    assert!(m.replay.iter().all(|r| r.confirm && r.correct.is_none()));
    assert!(m.replay[0].candidates.is_empty());
    assert_eq!(m.replay[1].key.as_deref(), Some("Enter"));
    assert!(m.replay[2].field_sensitive && m.replay[1].key.is_some() && !m.replay[1].field_sensitive);
    let s = crate::rsi::eval::evaluate(&m.replay, &crate::pick::policy::Policy::builtin(), None);
    assert_eq!((s.confirm_cases, s.confirm_misses), (3, 0), "{s:?}");
}

#[test]
fn mined_train_row_combines_query_and_within_while_replay_keeps_raw_query() {
    let l = log(&[step(
        1,
        "within",
        json!({"outcome": "confirmed", "accepted_ref": "e5", "auto_accepted": true, "query": "Save", "within": "Billing"}),
    )]);
    let m = mine(&l, &[]);
    assert_eq!(m.rows.len(), 1);
    assert_eq!(m.rows[0].query, "Save | Billing");
    assert_eq!(m.replay.len(), 1);
    assert_eq!(m.replay[0].query, "Save");
    assert_eq!(m.replay[0].within.as_deref(), Some("Billing"));
}

#[test]
fn human_takeover_mines_only_clean_single_matching_non_secret_actions() {
    let mut l = LedgerLog::default();
    let lines = [
        json!({
            "kind": "human_takeover", "ts_ms": 10, "run_id": "r1", "step_index": 0,
            "planned_verb": "click", "planned_query": "Default checkbox", "planned_within": "Options",
            "human_verb": "click", "actions_count": 1, "url": "https://app.test/form",
            "target_ref": "e2", "target_role": "checkbox", "target_name": "Default checkbox", "target_ancestor": "Options",
            "candidates": ["e1 checkbox | Checked checkbox | Options | ", "e2 checkbox | Default checkbox | Options | "]
        }),
        json!({
            "kind": "human_takeover", "ts_ms": 11, "run_id": "r2", "step_index": 0,
            "planned_verb": "fill", "planned_query": "Email", "human_verb": "click", "actions_count": 1,
            "url": "https://app.test/form", "target_ref": "e9", "target_role": "button", "target_name": "Accept cookies",
            "candidates": ["e9 button | Accept cookies |  | ", "e8 button | Decline |  | "]
        }),
        json!({
            "kind": "human_takeover", "ts_ms": 12, "run_id": "r3", "step_index": 0,
            "planned_verb": "click", "planned_query": "Next", "human_verb": "click", "actions_count": 2,
            "url": "https://app.test/form", "target_ref": "e2", "target_role": "button", "target_name": "Next",
            "candidates": ["e2 button | Next |  | ", "e1 button | Back |  | "]
        }),
        json!({
            "kind": "human_takeover", "ts_ms": 13, "run_id": "r4", "step_index": 0,
            "planned_verb": "fill", "planned_query": "Password", "human_verb": "fill", "actions_count": 1,
            "url": "https://app.test/login", "target_ref": "e3", "target_role": "textbox", "target_name": "Password",
            "candidates": ["e3 textbox | Password |  | ", "e4 textbox | User |  | "]
        }),
    ];
    let text = lines.iter().map(Value::to_string).collect::<Vec<_>>().join("\n");
    l.parse_into(&text);
    l.finish();
    let m = mine(&l, &[]);
    assert_eq!(m.rows.len(), 1);
    assert_eq!(m.rows[0].label_source, "human_takeover");
    assert_eq!(m.rows[0].query, "Default checkbox | Options");
    assert!(m.rows[0].pos.contains("Default checkbox"));
    assert_eq!(m.rows[0].negs.len(), 1);
    assert_eq!(m.report.labels.human_takeover, 1);
    assert_eq!(m.report.labels.skipped_takeover_mismatch, 2);
    assert_eq!(m.report.labels.rejected_secret, 1);
}
