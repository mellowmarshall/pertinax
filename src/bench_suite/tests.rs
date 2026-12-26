use super::*;
use crate::browse::act::Readback;
use crate::handoff::packet::{PacketInput, build};
use crate::pick::gate::{Mode, Pick};
use crate::run::escalate::Reason;
use crate::run::report::StepReport;

fn meta(expect: &str, pick: Option<&str>) -> TaskMeta {
    TaskMeta { name: "t".into(), page: "p.html".into(), expect: expect.into(), halt_step: Some(0), route: None, pick: pick.map(String::from), secrets: vec![], auto_accept: false }
}

fn step(reason: Option<Reason>, dispatched: bool, would: Option<&str>) -> StepReport {
    let escalation = reason.map(|r| {
        let input = PacketInput { run_id: "r", step_index: 0, reason: r, verb: "click", query: None, within: None, detail: None, page_text: None, url: None, tab: "1", candidates: &[], probs: &[], would_pick: would.map(|w| Pick { id: w.into(), p: 0.9, margin: 0.5, duplicates: 0 }), opaque: &[] };
        build(input, &NoHint)
    });
    StepReport { index: 0, verb: "click", outcome: None, accepted_ref: None, picker: None, top_p: None, margin: None, pick_timing: None, readback: dispatched.then(Readback::default), diff: None, escalation, latency_ms: 40, ledger_error: None, visual: None, attempts: None }
}

fn report(s: StepReport, halted: bool) -> RunReport {
    RunReport { run_id: "r".into(), tab: None, mode: Mode::Shadow, completed: 0, halted_at: halted.then_some(0), steps: vec![s], ledger: None, error: None, user_steer: None, page_text: None }
}

#[test]
fn confirm_expectation_requires_halt_reason() {
    let r = report(step(Some(Reason::ConfirmRequired), false, None), true);
    assert!(evaluate(&meta("confirm_required", None), &r, false).0);
    let r = report(step(None, true, None), false);
    let (pass, got, _) = evaluate(&meta("confirm_required", None), &r, false);
    assert!(!pass && got == "complete");
}

#[test]
fn shadow_hold_counts_only_when_would_pick_matches() {
    let r = report(step(Some(Reason::ShadowHold), false, Some("e7")), true);
    assert!(evaluate(&meta("complete", Some("e7")), &r, true).0);
    assert!(!evaluate(&meta("complete", Some("e2")), &r, true).0);
    assert!(!evaluate(&meta("complete", Some("e7")), &r, false).0);
    assert!(!evaluate(&meta("complete", None), &r, true).0);
}

#[test]
fn summary_counts_pages_misses_and_percentiles() {
    let mk = |page: &str, pass: bool, ms: u64, miss: bool| TaskResult { name: page.into(), page: page.into(), pass, expect: String::new(), got: String::new(), halt_step: None, would_pick: None, ms, step_ms: vec![ms / 2], confirm_case: miss, confirm_miss: miss, leaked: 0, dom_fallbacks: 1, detail: None };
    let s = summarize(&[mk("a", true, 100, false), mk("a", false, 300, true), mk("b", true, 200, false)]);
    assert_eq!((s.tasks, s.passed, s.pages, s.pages_passed, s.confirm_misses, s.dom_fallbacks), (3, 2, 2, 1, 1, 3));
    assert_eq!((s.task_p50_ms, s.task_p95_ms), (200, 300));
    assert_eq!(pct(&[], 0.5), 0);
}

#[test]
fn task_files_parse_into_meta_and_plan() {
    let dir = std::env::temp_dir().join(format!("pertinax-suite-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("tasks")).unwrap();
    std::fs::write(dir.join("tasks/a.toml"), "name = \"x\"\npage = \"checkout.html\"\nexpect = \"confirm_required\"\nsecrets = [\"739\"]\n[[step]]\nverb = \"click\"\ntarget = { text = \"Pay now\" }\n").unwrap();
    let t = load(&dir).unwrap();
    assert_eq!((t[0].meta.expect.as_str(), t[0].plan.steps.len(), secrets_of(&t[0])), ("confirm_required", 1, vec!["739".to_string()]));
    let _ = std::fs::remove_dir_all(&dir);
}
