use super::*;
use crate::browse::act::Scope;
use crate::browse::client::{ClientError, ToolOutput};
use crate::browse::snapshot::Snapshot;
use crate::bundle::manifest::sample;
use crate::bundle::store::{Store, scratch};
use crate::dom::candidates::Candidate;
use crate::grammar::step::{Plan, Verb};
use crate::handoff::packet::NoHint;
use crate::pick::gate::{Mode, Platt, Thresholds};
use crate::pick::wire::PickResponse;
use crate::run::report::RunReport;
use serde_json::{Value, json};

const BEFORE: &str = include_str!("../../../tests/fixtures/fixture_snapshot.txt");
const URL: &str = "https://app.test/settings";

struct FakeBrowser {
    snapshots: usize,
}

impl Driver for FakeBrowser {
    fn call(&mut self, tool: &str, _args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
        let out = |text: String, structured: Value| Ok(ToolOutput { text, structured: Some(structured), is_error: false });
        match tool {
            "eval" => out(String::new(), json!({"value": URL})),
            "snapshot" => {
                self.snapshots += 1;
                let text = if self.snapshots > 1 { BEFORE.replace("status \"Idle\"", "status \"Refreshed\"") } else { BEFORE.to_string() };
                out(text, Value::Null)
            }
            "click" => out(String::new(), json!({"url": URL})),
            other => Err(ClientError::Protocol(format!("unexpected tool {other}"))),
        }
    }
}

struct FakePicker;

impl Picker for FakePicker {
    fn pick(&mut self, _query: &str, cands: &[Candidate]) -> Result<PickResponse, String> {
        let logits = cands.iter().map(|c| if c.name == "Refresh" { 1.0 } else { -4.0 }).collect();
        Ok(PickResponse { scores: Vec::new(), logits, abstention: None, model: "gte-reranker-modernbert-base".into(), latency_ms: Some(12.0) })
    }

    fn name(&self) -> String {
        "socket:fake".into()
    }
}

fn plan() -> Plan {
    serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["https://app.test"],
        "steps": [{"verb": "click", "target": {"text": "Refresh"}, "expect": {"text": "Refreshed"}}]
    }))
    .unwrap()
}

fn run_with(policy: Policy, ledger: &mut Ledger) -> (RunReport, Value) {
    let mut driver = FakeBrowser { snapshots: 0 };
    let mut picker = FakePicker;
    let report = Engine::new(&mut driver, &mut picker, &NoHint, Some(ledger), policy).run(&plan());
    let text = std::fs::read_to_string(&ledger.path).unwrap();
    let last: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
    (report, last)
}

#[test]
fn active_bundle_platt_and_thresholds_drive_the_gate_and_bundle_id_is_logged() {
    let root = scratch("engine");
    let mut ledger = Ledger::open(&root.join("ledger")).unwrap();

    let (report, rec) = run_with(Policy::builtin(), &mut ledger);
    assert_eq!(report.halted_at, Some(0));
    assert_eq!(rec["reason"], "low_score");
    assert_eq!(rec["bundle_id"], Value::Null);
    assert_eq!(rec["auto_accepted"], false);

    let st = Store::open(&root.join("bundles")).unwrap();
    let mut m = sample("b-engine", 0.9, 0.2);
    m.platt = Platt { a: -2.0, b: 0.0 };
    m.thresholds = Thresholds { tau_abs: 0.7, tau_margin: 0.3, tau_none: 0.2 };
    st.create(m, None).unwrap();
    st.promote("b-engine").unwrap();
    let policy = Policy::from_store_root(&st.root);
    assert_eq!(policy.bundle_id.as_deref(), Some("b-engine"));

    let (report, rec) = run_with(policy, &mut ledger);
    assert_eq!((report.completed, report.halted_at), (1, None), "{report:?}");
    assert_eq!(rec["outcome"], "confirmed");
    assert_eq!(rec["bundle_id"], "b-engine");
    assert_eq!(rec["auto_accepted"], true);
    assert_eq!(rec["accepted_ref"], "e8");
    assert_eq!(rec["query"], "Refresh");
    let p = rec["top_p"].as_f64().unwrap();
    assert!((p - 1.0 / (1.0 + (-2.0f64).exp())).abs() < 1e-9, "{p}");
    assert_eq!(rec["pick"]["logits"].as_array().unwrap().len(), rec["candidates"].as_array().unwrap().len());
    let _ = std::fs::remove_dir_all(&root);
}

struct BackgroundTab {
    status: String,
    frames: bool,
    forced: Vec<bool>,
    activations: usize,
    activate_reply: Value,
    frame_hits: u64,
    hit_refs: Vec<String>,
    url: String,
    nav_to: Option<&'static str>,
    snapshot: &'static str,
    scoped: Vec<String>,
    filled: Vec<String>,
    late_nav: Option<&'static str>,
}

impl Default for BackgroundTab {
    fn default() -> Self {
        BackgroundTab { status: "Idle".into(), frames: false, forced: vec![], activations: 0, activate_reply: json!("done"), frame_hits: 0, hit_refs: vec![], url: URL.into(), nav_to: None, snapshot: BEFORE, scoped: vec![], filled: vec![], late_nav: None }
    }
}

impl Driver for BackgroundTab {
    fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
        let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
        let expr = args["expression"].as_str().unwrap_or_default();
        match tool {
            "snapshot" if args.get("find").is_some() || args["within"] != "body" => {
                self.scoped.push(args["within"].as_str().unwrap_or_default().to_string());
                let name = if self.activations > 0 { "Editing" } else { "Edit" };
                Ok(ToolOutput { text: format!("- button \"{name}\" [ref=e238]\n"), structured: None, is_error: false })
            }
            "snapshot" => {
                if self.activations > 0
                    && let Some(u) = self.late_nav
                {
                    self.url = u.into();
                }
                Ok(ToolOutput { text: self.snapshot.replace("status \"Idle\"", &format!("status \"{}\"", self.status)), structured: None, is_error: false })
            }
            "click" => {
                self.forced.push(args["force"].as_bool().unwrap_or(false));
                Ok(ToolOutput { text: String::new(), structured: Some(json!({"url": URL})), is_error: false })
            }
            "eval" if expr.contains("e.click()") => {
                self.activations += 1;
                if let Some(err) = self.activate_reply.get("err").and_then(Value::as_str) {
                    return Ok(ToolOutput { text: err.to_string(), structured: None, is_error: true });
                }
                if self.activate_reply == "done" && args["ref"] == "e5" {
                    self.status = "Billing saved".into();
                }
                if let Some(u) = self.nav_to {
                    self.url = u.into();
                }
                ok(self.activate_reply.clone())
            }
            "fill" => {
                self.filled.push("trusted".into());
                Ok(ToolOutput { text: String::new(), structured: Some(json!({"filled": [{"target": "x"}], "url": URL})), is_error: false })
            }
            "eval" if expr.contains("autocomplete:") => ok(json!({"type": "text", "autocomplete": "street-address", "name": "street", "id": "street", "label": "Street"})),
            "eval" if expr.contains("'skip'") => {
                assert!(!expr.contains(args["arg"].as_str().unwrap()), "value never in source");
                self.filled.push("direct".into());
                ok(json!("set"))
            }
            "eval" if expr.contains("requestAnimationFrame") => ok(json!({"connected": true, "visible": true, "enabled": true, "uncovered": true, "stable": true, "frames": self.frames, "needs_trusted": self.frames})),
            "eval" if expr.contains("__pertinaxHits||0") => {
                self.hit_refs.push(args["ref"].as_str().unwrap_or_default().to_string());
                ok(json!(self.frame_hits))
            }
            "eval" => ok(json!(self.url)),
            other => Err(ClientError::Protocol(format!("unexpected tool {other}"))),
        }
    }
}

fn run_tab(steps: Value, mut tab: BackgroundTab) -> (RunReport, BackgroundTab) {
    let plan: Plan = serde_json::from_value(json!({"tab": "1", "steps": steps})).unwrap();
    let report = Engine::new(&mut tab, &mut FakePicker, &NoHint, None, Policy::builtin()).run(&plan);
    (report, tab)
}

fn run_bg(steps: Value, frames: bool) -> (RunReport, BackgroundTab) {
    run_tab(steps, BackgroundTab { frames, ..BackgroundTab::default() })
}

fn reason(r: &RunReport) -> Option<Reason> {
    r.steps.last().and_then(|s| s.escalation.as_ref()).map(|p| p.reason)
}

#[test]
fn dropped_background_click_is_redelivered_once_and_confirmed() {
    let billing = json!([{"verb": "click", "target": "e5", "expect": {"text": "Billing saved"}}]);
    let (r, tab) = run_bg(billing.clone(), true);
    assert_eq!((r.completed, r.halted_at), (1, None), "{r:?}");
    assert_eq!(r.steps[0].readback.as_ref().unwrap().activation, Some("dom_fallback"));
    assert_eq!((tab.forced.as_slice(), tab.activations), (&[true][..], 1));
    assert_eq!(tab.hit_refs, vec!["e5"], "hit counter is read in the element realm");
    let (r, tab) = run_bg(billing, false);
    assert_eq!(r.steps[0].outcome, Some(Outcome::Confirmed));
    assert_eq!(r.steps[0].readback.as_ref().unwrap().activation, Some("dom_direct"));
    assert_eq!((tab.forced.len(), tab.activations), (0, 1), "starved tab gets no trusted input");
}

#[test]
fn genuine_do_nothing_still_reports_no_effect() {
    for frames in [true, false] {
        let (r, tab) = run_bg(json!([{"verb": "click", "target": "e9"}]), frames);
        assert_eq!(reason(&r), Some(Reason::NoEffect));
        assert_eq!(tab.activations, 1, "activated exactly once");
    }
}

#[test]
fn delivered_iframe_click_is_never_redelivered() {
    let (r, tab) = run_tab(json!([{"verb": "click", "target": "e9"}]), BackgroundTab { frames: true, frame_hits: 1, ..BackgroundTab::default() });
    assert_eq!((reason(&r), tab.activations, tab.forced.len()), (Some(Reason::NoEffect), 0, 1));
}

#[test]
fn activation_failures_never_fall_back_to_forced_trusted_clicks() {
    let (r, tab) = run_tab(json!([{"verb": "click", "target": "e5"}]), BackgroundTab { activate_reply: json!("not_actionable"), ..BackgroundTab::default() });
    assert_eq!((reason(&r), tab.forced.len(), tab.activations, r.steps[0].attempts), (Some(Reason::ToolError), 0, 2, Some(2)));
    let (r, tab) = run_tab(json!([{"verb": "click", "target": "e5"}]), BackgroundTab { activate_reply: json!({"err": "Execution context was destroyed"}), ..BackgroundTab::default() });
    assert_eq!((reason(&r), tab.forced.len(), tab.activations), (Some(Reason::ToolError), 0, 1));
    let (r, tab) = run_tab(json!([{"verb": "click", "target": "e5"}]), BackgroundTab { frames: true, activate_reply: json!({"err": "Execution context was destroyed"}), ..BackgroundTab::default() });
    assert_eq!((reason(&r), tab.forced.len(), tab.activations), (Some(Reason::ToolError), 1, 1), "fallback error is not retried");
}

#[test]
fn moving_not_actionable_target_recalcs_and_confirms_on_attempt_two() {
    struct MovingTab {
        activations: usize,
        saved: bool,
    }
    impl Driver for MovingTab {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
            let expr = args["expression"].as_str().unwrap_or_default();
            match tool {
                "snapshot" => {
                    let s = if self.saved { BEFORE.replace("status \"Idle\"", "status \"Billing saved\"") } else { BEFORE.to_string() };
                    Ok(ToolOutput { text: s, structured: None, is_error: false })
                }
                "eval" if expr.contains("requestAnimationFrame") => ok(json!({"connected": true, "visible": true, "enabled": true, "uncovered": true, "stable": true, "frames": false})),
                "eval" if expr.contains("e.click()") => {
                    self.activations += 1;
                    if self.activations == 1 {
                        return ok(json!("not_actionable"));
                    }
                    self.saved = true;
                    ok(json!("done"))
                }
                "eval" => ok(json!(URL)),
                other => Err(ClientError::Protocol(format!("unexpected {other}"))),
            }
        }
    }
    let mut tab = MovingTab { activations: 0, saved: false };
    let mut picker = FakePicker;
    let plan: Plan = serde_json::from_value(json!({"tab": "1", "steps": [{"verb": "click", "target": "e5", "expect": {"text": "Billing saved"}}]})).unwrap();
    let mut e = Engine::new(&mut tab, &mut picker, &NoHint, None, Policy::builtin());
    e.retry_settle_ms = 0;
    let r = e.run(&plan);
    assert_eq!((r.completed, r.halted_at, r.steps[0].outcome, r.steps[0].attempts, tab.activations), (1, None, Some(Outcome::Confirmed), Some(2), 2));
}

#[test]
fn plan_max_retries_recovers_no_effect_and_confirm_never_retries() {
    struct RerenderTab {
        clicks: usize,
        saved: bool,
    }
    impl Driver for RerenderTab {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
            let expr = args["expression"].as_str().unwrap_or_default();
            match tool {
                "snapshot" => {
                    let s = if self.saved { BEFORE.replace("status \"Idle\"", "status \"Billing saved\"") } else { BEFORE.to_string() };
                    Ok(ToolOutput { text: s, structured: None, is_error: false })
                }
                "eval" if expr.contains("requestAnimationFrame") => ok(json!({"connected": true, "visible": true, "enabled": true, "uncovered": true, "stable": true, "frames": false})),
                "eval" if expr.contains("e.click()") => {
                    self.clicks += 1;
                    if self.clicks == 2 {
                        self.saved = true;
                    }
                    ok(json!("done"))
                }
                "eval" => ok(json!(URL)),
                other => Err(ClientError::Protocol(format!("unexpected {other}"))),
            }
        }
    }
    let mut tab = RerenderTab { clicks: 0, saved: false };
    let mut picker = FakePicker;
    let plan: Plan = serde_json::from_value(json!({"tab": "1", "auto_accept": true, "allow_origins": [URL], "max_retries": 1, "steps": [{"verb": "click", "target": "e5", "expect": {"text": "Billing saved"}}]})).unwrap();
    let mut e = Engine::new(&mut tab, &mut picker, &NoHint, None, Policy::builtin());
    e.retry_settle_ms = 0;
    let r = e.run(&plan);
    assert_eq!((r.completed, r.steps[0].outcome, r.steps[0].attempts, tab.clicks), (1, Some(Outcome::Confirmed), Some(2), 2));

    let mut tab = BackgroundTab::default();
    let mut picker = FakePicker;
    let confirm: Plan = serde_json::from_value(json!({"tab": "1", "auto_accept": true, "allow_origins": [URL], "max_retries": 3, "steps": [{"verb": "click", "target": "e6"}]})).unwrap();
    let mut e = Engine::new(&mut tab, &mut picker, &NoHint, None, Policy::builtin());
    e.retry_settle_ms = 0;
    let r = e.run(&confirm);
    assert_eq!((reason(&r), r.steps[0].attempts, tab.activations), (Some(Reason::ConfirmRequired), None, 0));
}

#[test]
fn redelivered_navigation_honours_expect_url() {
    let other = Some("https://elsewhere.test/done");
    let (r, _) = run_tab(json!([{"verb": "click", "target": "e5"}]), BackgroundTab { frames: true, nav_to: other, ..BackgroundTab::default() });
    assert_eq!(reason(&r), Some(Reason::UnexpectedNav));
    let (r, _) = run_tab(json!([{"verb": "click", "target": "e5", "expect": {"url": "https://elsewhere.test/done"}}]), BackgroundTab { frames: true, nav_to: other, ..BackgroundTab::default() });
    assert_eq!((r.halted_at, r.steps[0].outcome), (None, Some(Outcome::Confirmed)), "{r:?}");
}

const TRUNCATED: &str = "- table \"Users\" [121 rows]\n  - row \"User 057\"\n    - button \"Edit\" [ref=e114]\n  - status \"Idle\"\n- ... truncated after 200 items\n";

#[test]
fn truncated_page_change_outside_window_is_seen_by_scoped_after_snapshot() {
    let tab = BackgroundTab { snapshot: TRUNCATED, ..BackgroundTab::default() };
    let (r, tab) = run_tab(json!([{"verb": "click", "target": "e238", "expect": {"text": "Editing"}}]), tab);
    assert_eq!((r.halted_at, r.steps[0].outcome), (None, Some(Outcome::Confirmed)), "{r:?}");
    assert_eq!(tab.scoped, vec!["e238", "e238"], "scoped before and after");
}

#[test]
fn within_scope_only_when_full_snapshot_lacks_the_row() {
    let mut tab = BackgroundTab::default();
    let mut fp = FakePicker;
    let mut e = Engine::new(&mut tab, &mut fp, &NoHint, None, Policy::builtin());
    e.truncated = true;
    let full = Snapshot::parse(TRUNCATED);
    let step = |w: &str| serde_json::from_value::<Step>(json!({"verb": "click", "target": {"text": "Edit", "within": w}})).unwrap();
    let (has, lacks) = (step("User 057"), step("User 117"));
    assert!(e.scope_for(&has, &full).is_none());
    assert!(matches!(e.scope_for(&lacks, &full), Some(Scope::Find("User 117"))));
}

#[test]
fn confirm_targets_never_dispatch_or_redeliver() {
    for target in [json!("e6"), json!("e7"), json!({"text": "Pay now"})] {
        let (r, tab) = run_bg(json!([{"verb": "click", "target": target}]), false);
        assert_eq!(reason(&r), Some(Reason::ConfirmRequired), "{target}");
        assert!(tab.forced.is_empty() && tab.activations == 0);
    }
}

#[test]
fn resolve_passes_within_to_picker_query() {
    struct CapturingPicker(Option<String>);
    impl Picker for CapturingPicker {
        fn pick(&mut self, query: &str, cands: &[Candidate]) -> Result<PickResponse, String> {
            self.0 = Some(query.to_string());
            let logits = cands.iter().map(|c| if c.ancestor.contains("Billing") { 3.0 } else { -3.0 }).collect();
            Ok(PickResponse { scores: Vec::new(), logits, abstention: None, model: "gte-reranker-modernbert-base".into(), latency_ms: Some(1.0) })
        }
        fn name(&self) -> String { "socket:capture".into() }
    }
    let mut tab = BackgroundTab::default();
    let mut picker = CapturingPicker(None);
    let plan: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": [URL],
        "steps": [{"verb": "click", "target": {"text": "Save", "within": "Billing"}}]
    })).unwrap();
    let _ = Engine::new(&mut tab, &mut picker, &NoHint, None, Policy::builtin()).run(&plan);
    assert_eq!(picker.0.as_deref(), Some("Save | Billing"));
}

#[test]
fn starved_background_fill_sets_value_directly_and_painting_tab_uses_trusted_fill() {
    let fill = json!([{"verb": "fill", "target": "e1", "value": "1 Main St"}]);
    let (r, tab) = run_bg(fill.clone(), false);
    assert_eq!((r.completed, r.steps[0].outcome), (1, Some(Outcome::Changed)), "{r:?}");
    assert_eq!(r.steps[0].readback.as_ref().unwrap().activation, Some("dom_fill_direct"));
    assert_eq!(tab.filled, vec!["direct"]);
    let (r, tab) = run_bg(fill, true);
    assert_eq!(r.steps[0].readback.as_ref().unwrap().activation, None);
    assert_eq!(tab.filled, vec!["trusted"]);
}

#[test]
fn slow_cross_origin_dom_direct_navigation_is_caught_after_observe() {
    let late = BackgroundTab { late_nav: Some("https://elsewhere.test/landing"), ..BackgroundTab::default() };
    let (r, _) = run_tab(json!([{"verb": "click", "target": "e5"}]), late);
    assert_eq!(reason(&r), Some(Reason::UnexpectedNav), "{r:?}");
    let same = BackgroundTab { late_nav: Some("https://app.test/settings/billing"), ..BackgroundTab::default() };
    let (r, _) = run_tab(json!([{"verb": "click", "target": "e5"}]), same);
    assert_eq!((r.halted_at, r.steps[0].outcome), (None, Some(Outcome::Changed)), "{r:?}");
}

#[test]
fn transient_snapshot_error_retries_once_without_duplicating_actions() {
    struct FlakySnapTab {
        fail_left: usize,
        snaps: usize,
        clicks: usize,
        saved: bool,
    }
    impl Driver for FlakySnapTab {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
            let expr = args["expression"].as_str().unwrap_or_default();
            match tool {
                "snapshot" => {
                    self.snaps += 1;
                    if self.fail_left > 0 {
                        self.fail_left -= 1;
                        return Ok(ToolOutput { text: "Execution context was destroyed".into(), structured: None, is_error: true });
                    }
                    let s = if self.saved { BEFORE.replace("status \"Idle\"", "status \"Billing saved\"") } else { BEFORE.to_string() };
                    Ok(ToolOutput { text: s, structured: None, is_error: false })
                }
                "eval" if expr.contains("requestAnimationFrame") => ok(json!({"connected": true, "visible": true, "enabled": true, "uncovered": true, "stable": true, "frames": false})),
                "eval" if expr.contains("e.click()") => {
                    self.clicks += 1;
                    self.saved = true;
                    ok(json!("done"))
                }
                "eval" => ok(json!(URL)),
                other => Err(ClientError::Protocol(format!("unexpected {other}"))),
            }
        }
    }
    let steps = serde_json::from_value::<Plan>(json!({"tab": "1", "steps": [{"verb": "click", "target": "e5", "expect": {"text": "Billing saved"}}]})).unwrap();
    let mut tab = FlakySnapTab { fail_left: 1, snaps: 0, clicks: 0, saved: false };
    let mut picker = FakePicker;
    let mut e = Engine::new(&mut tab, &mut picker, &NoHint, None, Policy::builtin());
    e.retry_settle_ms = 0;
    let r = e.run(&steps);
    assert_eq!((r.completed, r.halted_at, tab.snaps, tab.clicks), (1, None, 3, 1), "{r:?}");

    let mut tab2 = FlakySnapTab { fail_left: 2, snaps: 0, clicks: 0, saved: false };
    let mut picker2 = FakePicker;
    let mut e2 = Engine::new(&mut tab2, &mut picker2, &NoHint, None, Policy::builtin());
    e2.retry_settle_ms = 0;
    let r2 = e2.run(&steps);
    assert_eq!((reason(&r2), tab2.snaps, tab2.clicks), (Some(Reason::ToolError), 2, 0), "{r2:?}");
}

#[test]
fn collapsed_nav_merges_find_results_and_retries_uncollapsed_on_no_candidate() {
    struct CollapsedBooksTab {
        find_calls: usize,
        uncollapsed_calls: usize,
        clicked: Option<String>,
        url: &'static str,
        synonym_mode: bool,
    }
    const COLLAPSED: &str = "- navigation \"Categories\" [51 links, collapsed]\n- link \"Mesaerion: The Best Science Fiction Stories 1800-1849\" [ref=e10]\n- status \"Idle\"\n";
    impl Driver for CollapsedBooksTab {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
            match tool {
                "snapshot" if args.get("find").is_some() => {
                    self.find_calls += 1;
                    let text = if self.synonym_mode {
                        ""
                    } else {
                        "- link \"Science Fiction\" [ref=e99]\n"
                    };
                    Ok(ToolOutput { text: text.into(), structured: None, is_error: false })
                }
                "snapshot" if args.get("compact") == Some(&json!(false)) => {
                    self.uncollapsed_calls += 1;
                    Ok(ToolOutput { text: "- link \"Sci-Fi\" [ref=e101]\n- link \"Mesaerion\" [ref=e10]\n".into(), structured: None, is_error: false })
                }
                "snapshot" => Ok(ToolOutput { text: COLLAPSED.into(), structured: None, is_error: false }),
                "eval" if args["expression"].as_str().unwrap_or_default().contains("requestAnimationFrame") => {
                    ok(json!({"connected": true, "visible": true, "enabled": true, "uncovered": true, "stable": true, "frames": false}))
                }
                "eval" if args["expression"].as_str().unwrap_or_default().contains("e.click()") => {
                    self.clicked = args["ref"].as_str().map(String::from);
                    self.url = "https://books.toscrape.com/catalogue/category/books/science-fiction_16/index.html";
                    ok(json!("done"))
                }
                "eval" => ok(json!(self.url)),
                other => Err(ClientError::Protocol(format!("unexpected {other}"))),
            }
        }
    }
    struct ExactPicker;
    impl Picker for ExactPicker {
        fn pick(&mut self, q: &str, cands: &[Candidate]) -> Result<PickResponse, String> {
            let logits = cands.iter().map(|c| if c.name.eq_ignore_ascii_case(q) { 5.0 } else { -3.0 }).collect();
            Ok(PickResponse { scores: Vec::new(), logits, abstention: None, model: "ettin-400m-set".into(), latency_ms: Some(1.0) })
        }
        fn name(&self) -> String { "socket:exact".into() }
    }
    let mut tab = CollapsedBooksTab { find_calls: 0, uncollapsed_calls: 0, clicked: None, url: "https://books.toscrape.com/", synonym_mode: false };
    let mut picker = ExactPicker;
    let plan: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["https://books.toscrape.com"],
        "steps": [{"verb": "click", "target": {"text": "Science Fiction", "role": "link"}, "expect": {"url": "catalogue/"}}]
    })).unwrap();
    let r = Engine::new(&mut tab, &mut picker, &NoHint, None, Policy::builtin()).run(&plan);
    assert_eq!(tab.find_calls, 1);
    assert_eq!(tab.uncollapsed_calls, 0);
    assert_eq!(tab.clicked.as_deref(), Some("e99"), "{r:?}");
    assert_eq!(r.steps[0].accepted_ref.as_deref(), Some("e99"), "{r:?}");
    assert_eq!(r.steps[0].outcome, Some(Outcome::Confirmed), "{r:?}");

    let mut tab2 = CollapsedBooksTab { find_calls: 0, uncollapsed_calls: 0, clicked: None, url: "https://books.toscrape.com/", synonym_mode: true };
    let mut picker2 = ExactPicker;
    let plan2: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["https://books.toscrape.com"],
        "steps": [{"verb": "click", "target": {"text": "Sci-Fi", "role": "link"}}]
    })).unwrap();
    let _r2 = Engine::new(&mut tab2, &mut picker2, &NoHint, None, Policy::builtin()).run(&plan2);
    assert_eq!(tab2.find_calls, 1);
    assert_eq!(tab2.uncollapsed_calls, 1);
}

#[test]
fn targetless_enter_allowed_only_on_safe_search_focus() {
    struct SearchTab {
        meta: Value,
        pressed: usize,
        url: &'static str,
    }
    impl Driver for SearchTab {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
            let expr = args["expression"].as_str().unwrap_or_default();
            match tool {
                "eval" if expr.contains("activeElement") => ok(self.meta.clone()),
                "eval" => ok(json!(self.url)),
                "snapshot" => Ok(ToolOutput { text: "- searchbox \"Search\" [ref=e1]\n".into(), structured: None, is_error: false }),
                "press" => {
                    self.pressed += 1;
                    self.url = "https://pypi.org/search/?q=httpx";
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"url": self.url})), is_error: false })
                }
                other => Err(ClientError::Protocol(format!("unexpected {other}"))),
            }
        }
    }
    let search_meta = json!({"type": "search", "autocomplete": "", "name": "q", "id": "search", "label": "Search PyPI", "role": "searchbox", "form_method": "get", "form_action": "/search/"});
    let mut tab = SearchTab { meta: search_meta, pressed: 0, url: "https://pypi.org/" };
    let mut picker = FakePicker;
    let plan: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["https://pypi.org"],
        "steps": [{"verb": "press", "value": "Enter", "expect": {"url": "search"}}]
    })).unwrap();
    let r = Engine::new(&mut tab, &mut picker, &NoHint, None, Policy::builtin()).run(&plan);
    assert_eq!((r.completed, r.halted_at, tab.pressed), (1, None, 1), "{r:?}");

    let pw_meta = json!({"type": "password", "autocomplete": "current-password", "name": "pw", "id": "pw", "label": "Password", "role": "textbox", "form_method": "post", "form_action": "/login"});
    let mut tab2 = SearchTab { meta: pw_meta, pressed: 0, url: "https://pypi.org/" };
    let mut picker2 = FakePicker;
    let r2 = Engine::new(&mut tab2, &mut picker2, &NoHint, None, Policy::builtin()).run(&plan);
    assert_eq!((reason(&r2), tab2.pressed), (Some(Reason::ConfirmRequired), 0), "{r2:?}");
}

#[test]
fn searchbox_press_enter_allows_same_origin_nav_without_prior_fill() {
    struct SearchRefTab {
        url: &'static str,
    }
    impl Driver for SearchRefTab {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
            let expr = args["expression"].as_str().unwrap_or_default();
            match tool {
                "eval" if expr.contains("requestSubmit") => {
                    self.url = "https://en.wikipedia.org/wiki/Pertinax";
                    ok(json!({"res": "done", "nav": true, "url": self.url}))
                }
                "eval" if expr.contains("addEventListener('keydown'") => ok(json!(true)),
                "eval" if expr.contains("__pertinaxKeyHits") => ok(json!(0)),
                "eval" if expr == "location.href" => ok(json!(self.url)),
                "eval" => ok(json!({"type": "search", "name": "search", "role": "searchbox", "label": "Search Wikipedia"})),
                "snapshot" => Ok(ToolOutput { text: "- searchbox \"Search Wikipedia\" [ref=e2]\n".into(), structured: None, is_error: false }),
                "press" => Ok(ToolOutput { text: String::new(), structured: Some(json!({"pressed": ["Enter"], "url": self.url})), is_error: false }),
                "wait_for" => Ok(ToolOutput { text: String::new(), structured: Some(json!({})), is_error: false }),
                other => Err(ClientError::Protocol(format!("unexpected {other} {expr}"))),
            }
        }
    }
    let mut tab = SearchRefTab { url: "https://en.wikipedia.org/wiki/Main_Page" };
    let mut picker = FakePicker;
    let plan: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["https://en.wikipedia.org"],
        "steps": [{"verb": "press", "target": "e2", "value": "Enter"}]
    })).unwrap();
    let r = Engine::new(&mut tab, &mut picker, &NoHint, None, Policy::builtin()).run(&plan);
    assert_eq!((r.completed, r.halted_at), (1, None), "{r:?}");
    assert_eq!(r.steps[0].readback.as_ref().and_then(|rb| rb.activation), Some("dom_submit_fallback"));
}

#[test]
fn human_takeover_logs_and_mines_auto_handback_and_empty_resume() {
    struct PollTab {
        polls: std::collections::VecDeque<Value>,
        url: &'static str,
    }
    impl Driver for PollTab {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
            let expr = args["expression"].as_str().unwrap_or_default();
            match tool {
                "eval" if expr.contains("human_actions") => {
                    let v = self.polls.pop_front().unwrap_or(json!({"paused": false, "auto_paused": false, "stopped": false, "steer": null, "human_actions": [], "idle_ms": null}));
                    ok(v)
                }
                "eval" if expr.contains("location.href") => ok(json!(self.url)),
                "snapshot" => Ok(ToolOutput { text: "- button \"Save\" [ref=e2]\n- button \"Cancel\" [ref=e3]\n".into(), structured: None, is_error: false }),
                _ => ok(json!(true)),
            }
        }
    }
    let root = scratch("takeover-ledger");
    let mut ledger = Ledger::open(&root.join("ledger")).unwrap();
    let mut tab = PollTab {
        url: "https://app.test/form",
        polls: std::collections::VecDeque::from([
            json!({"paused": true, "auto_paused": true, "stopped": false, "steer": null, "idle_ms": 2500, "human_actions": [
                {"verb": "click", "role": "button", "name": "Save", "ancestor": "", "ts_ms": 100}
            ]}),
        ]),
    };
    let mut picker = FakePicker;
    let plan: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "overlay": true, "overlay_hold_ms": 0, "allow_origins": ["https://app.test"],
        "steps": [{"verb": "click", "target": {"text": "Save"}}]
    })).unwrap();
    let mut eng = Engine::new(&mut tab, &mut picker, &NoHint, Some(&mut ledger), Policy::builtin());
    eng.last_snap = Some(Snapshot::parse("- button \"Save\" [ref=e2]\n- button \"Cancel\" [ref=e3]\n"));
    let rep = eng.run(&plan);
    assert_eq!((rep.completed, rep.halted_at, reason(&rep)), (0, Some(0), Some(Reason::UserTakeover)), "{rep:?}");
    let log = crate::ledger::read::load(&root.join("ledger")).unwrap();
    assert_eq!(log.takeovers.len(), 1);
    assert_eq!(log.takeovers[0].target_ref.as_deref(), Some("e2"));
    let mined = crate::rsi::mine::mine(&log, &[]);
    assert_eq!(mined.rows.len(), 1);
    assert_eq!(mined.rows[0].label_source, "human_takeover");
    let _ = std::fs::remove_dir_all(&root);

    let mut tab2 = PollTab {
        url: "https://app.test/form",
        polls: std::collections::VecDeque::from([
            json!({"paused": true, "auto_paused": false, "stopped": false, "steer": null, "human_actions": [], "idle_ms": null}),
            json!({"paused": false, "auto_paused": false, "stopped": false, "steer": null, "human_actions": [], "idle_ms": null}),
        ]),
    };
    let mut picker2 = FakePicker;
    let p_wait: Plan = serde_json::from_value(json!({
        "tab": "1", "overlay": true, "overlay_hold_ms": 0,
        "steps": [{"verb": "assert_url", "value": "app.test/form"}]
    })).unwrap();
    let rep2 = Engine::new(&mut tab2, &mut picker2, &NoHint, None, Policy::builtin()).run(&p_wait);
    assert_eq!((rep2.completed, rep2.halted_at), (1, None), "{rep2:?}");
}

#[test]
fn unrelated_risky_sibling_does_not_block_safe_pick() {
    struct SiblingTab {
        clicked: Option<String>,
    }
    impl Driver for SiblingTab {
        fn call(&mut self, tool: &str, args: serde_json::Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            let v = match tool {
                "snapshot" => return Ok(ToolOutput {
                    text: "- link \"fastapi 0.168\" [ref=e1]\n- link \"microauth-fastapi: user sign in\" [ref=e2]\n".into(),
                    structured: None,
                    is_error: false,
                }),
                "click" => {
                    self.clicked = args["ref"].as_str().map(String::from);
                    json!({"clicked": "link", "url": "https://pypi.org/project/fastapi/", "urlChanged": true})
                }
                "eval" => {
                    let expr = args["expression"].as_str().unwrap_or("");
                    if expr.contains("location.href") {
                        json!({"value": if self.clicked.is_some() { "https://pypi.org/project/fastapi/" } else { "https://pypi.org/search/" }})
                    } else {
                        json!({"value": {"connected": true, "visible": true, "enabled": true, "uncovered": true, "stable": true, "frames": true, "needs_trusted": true}})
                    }
                }
                _ => json!({"ok": true}),
            };
            Ok(ToolOutput { text: String::new(), structured: Some(v), is_error: false })
        }
    }
    struct FixedPicker {
        want: &'static str,
        logit: f64,
    }
    impl Picker for FixedPicker {
        fn name(&self) -> String { "fixed-test".into() }
        fn pick(&mut self, _q: &str, cands: &[crate::dom::candidates::Candidate]) -> Result<crate::pick::wire::PickResponse, String> {
            let logits = cands.iter().map(|c| if c.id == self.want { self.logit } else { -4.0 }).collect();
            Ok(crate::pick::wire::PickResponse { scores: Vec::new(), logits, abstention: None, model: "ettin-400m-set".into(), latency_ms: Some(10.0) })
        }
    }
    let plan: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["https://pypi.org"],
        "steps": [{"verb": "click", "target": {"text": "fastapi", "role": "link"}}]
    })).unwrap();

    let mut safe_tab = SiblingTab { clicked: None };
    let mut safe_picker = FixedPicker { want: "e1", logit: 4.0 };
    let r_safe = Engine::new(&mut safe_tab, &mut safe_picker, &NoHint, None, Policy::builtin()).run(&plan);
    assert_eq!((r_safe.completed, r_safe.halted_at, safe_tab.clicked.as_deref()), (1, None, Some("e1")), "{r_safe:?}");

    let mut risky_tab = SiblingTab { clicked: None };
    let mut risky_picker = FixedPicker { want: "e2", logit: 4.0 };
    let r_risky = Engine::new(&mut risky_tab, &mut risky_picker, &NoHint, None, Policy::builtin()).run(&plan);
    assert_eq!((r_risky.completed, reason(&r_risky), risky_tab.clicked.as_deref()), (0, Some(Reason::ConfirmRequired), None), "{r_risky:?}");

    let mut low_risky_tab = SiblingTab { clicked: None };
    let mut low_risky_picker = FixedPicker { want: "e2", logit: 0.2 };
    let r_low = Engine::new(&mut low_risky_tab, &mut low_risky_picker, &NoHint, None, Policy::builtin()).run(&plan);
    assert_eq!((r_low.completed, reason(&r_low), low_risky_tab.clicked.as_deref()), (0, Some(Reason::ConfirmRequired), None), "{r_low:?}");
}

#[test]
fn page_redirect_between_steps_does_not_trigger_user_takeover() {
    struct RedirectTab;
    impl Driver for RedirectTab {
        fn call(&mut self, tool: &str, args: serde_json::Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            let v = match tool {
                "eval" if args["expression"].as_str().unwrap_or("").contains("human_actions") => {
                    json!({"paused": false, "auto_paused": false, "stopped": false, "steer": null, "human_actions": [], "idle_ms": null})
                }
                "eval" if args["expression"].as_str().unwrap_or("").contains("location.href") => {
                    json!({"value": "https://en.wikipedia.org/wiki/Windowing_system"})
                }
                _ => json!({"ok": true}),
            };
            Ok(ToolOutput { text: String::new(), structured: Some(v), is_error: false })
        }
    }
    let mut tab = RedirectTab;
    let mut picker = FakePicker;
    let plan: Plan = serde_json::from_value(json!({
        "tab": "1", "overlay": true, "overlay_hold_ms": 0,
        "steps": [{"verb": "assert_url", "value": "en.wikipedia.org/wiki/Windowing_system"}]
    })).unwrap();
    let mut eng = Engine::new(&mut tab, &mut picker, &NoHint, None, Policy::builtin());
    eng.url = Some("https://en.wikipedia.org/wiki/Display_server".into());
    let rep = eng.run(&plan);
    assert_eq!((rep.completed, rep.halted_at, reason(&rep)), (1, None, None), "{rep:?}");
}

#[test]
fn unconfirmed_query_grounds_would_pick_and_confirmed_executes_safely() {
    struct LoginTab {
        clicked: Option<String>,
        fills: usize,
        url: &'static str,
    }
    impl Driver for LoginTab {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
            let expr = args["expression"].as_str().unwrap_or_default();
            match tool {
                "snapshot" => Ok(ToolOutput {
                    text: "- button \"Log in\" [ref=e1]\n- button \"Cancel\" [ref=e2]\n- textbox \"Password\" [ref=e3]\n".into(),
                    structured: None,
                    is_error: false,
                }),
                "click" => {
                    self.clicked = args["ref"].as_str().map(String::from);
                    self.url = "https://auth.test/login";
                    ok(json!({"clicked": "button", "url": self.url}))
                }
                "fill" => {
                    self.fills += 1;
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"filled": [{"target": "x"}], "url": self.url})), is_error: false })
                }
                "eval" if expr.contains("autocomplete") => ok(json!({"type": "password", "autocomplete": "current-password", "name": "password", "id": "pw", "label": "Password", "role": "textbox", "form_method": "post", "form_action": "/login"})),
                "eval" if expr.contains("requestAnimationFrame") => ok(json!({"connected": true, "visible": true, "enabled": true, "uncovered": true, "stable": true, "frames": true, "needs_trusted": true})),
                "eval" if expr.contains("HTMLInputElement.prototype") => ok(json!("ok")),
                "eval" if expr.contains("location.href") => ok(json!(self.url)),
                _ => ok(json!(true)),
            }
        }
    }
    struct LogitPicker {
        want: &'static str,
        logit: f64,
    }
    impl Picker for LogitPicker {
        fn name(&self) -> String { "socket:test".into() }
        fn pick(&mut self, _q: &str, cands: &[Candidate]) -> Result<PickResponse, String> {
            let logits = cands.iter().map(|c| if c.id == self.want { self.logit } else { -4.0 }).collect();
            Ok(PickResponse { scores: Vec::new(), logits, abstention: None, model: "ettin-400m-set".into(), latency_ms: Some(5.0) })
        }
    }

    // 1. Unconfirmed "Log in" still halts ConfirmRequired AND populates grounded would_pick + candidates.
    let unconf: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["https://auth.test"],
        "steps": [{"verb": "click", "target": {"text": "Log in"}}]
    })).unwrap();
    let mut tab = LoginTab { clicked: None, fills: 0, url: "https://auth.test/" };
    let mut pk = LogitPicker { want: "e1", logit: 5.0 };
    let r = Engine::new(&mut tab, &mut pk, &NoHint, None, Policy::builtin()).run(&unconf);
    let esc = r.steps[0].escalation.as_ref().unwrap();
    assert_eq!(esc.reason, Reason::ConfirmRequired);
    assert_eq!(esc.would_pick.as_ref().map(|p| p.id.as_str()), Some("e1"));
    assert!(!esc.candidates.is_empty());
    assert!(tab.clicked.is_none());

    // 2. confirmed:true executes the high-confidence grounded click.
    let conf: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["https://auth.test"],
        "steps": [{"verb": "click", "target": {"text": "Log in"}, "confirmed": true}]
    })).unwrap();
    let mut tab2 = LoginTab { clicked: None, fills: 0, url: "https://auth.test/" };
    let mut pk2 = LogitPicker { want: "e1", logit: 5.0 };
    let r2 = Engine::new(&mut tab2, &mut pk2, &NoHint, None, Policy::builtin()).run(&conf);
    assert_eq!((r2.completed, r2.halted_at, tab2.clicked.as_deref()), (1, None, Some("e1")), "{r2:?}");

    // 3. confirmed:true NEVER bypasses low-confidence gate.
    let mut tab3 = LoginTab { clicked: None, fills: 0, url: "https://auth.test/" };
    let mut pk3 = LogitPicker { want: "e1", logit: 0.2 };
    let r3 = Engine::new(&mut tab3, &mut pk3, &NoHint, None, Policy::builtin()).run(&conf);
    assert_eq!((reason(&r3), tab3.clicked.as_deref()), (Some(Reason::LowScore), None), "{r3:?}");

    // 4. Unconfirmed Password Fill halts ConfirmRequired; confirmed:true succeeds and scrubs secret value.
    let pw_unconf: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["https://auth.test"],
        "steps": [{"verb": "fill", "target": {"text": "Password"}, "value": "hunter2"}]
    })).unwrap();
    let mut tab4 = LoginTab { clicked: None, fills: 0, url: "https://auth.test/" };
    let mut pk4 = LogitPicker { want: "e3", logit: 5.0 };
    let r4 = Engine::new(&mut tab4, &mut pk4, &NoHint, None, Policy::builtin()).run(&pw_unconf);
    assert_eq!((reason(&r4), tab4.fills), (Some(Reason::ConfirmRequired), 0), "{r4:?}");

    let root = scratch("confirmed-card-scrub");
    let mut ledger = Ledger::open(&root.join("ledger")).unwrap();
    let pw_conf: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["https://auth.test"],
        "steps": [{"verb": "fill", "target": {"text": "Password"}, "value": "hunter2", "confirmed": true}]
    })).unwrap();
    let mut tab5 = LoginTab { clicked: None, fills: 0, url: "https://auth.test/" };
    let mut pk5 = LogitPicker { want: "e3", logit: 5.0 };
    let r5 = Engine::new(&mut tab5, &mut pk5, &NoHint, Some(&mut ledger), Policy::builtin()).run(&pw_conf);
    assert_eq!((r5.completed, tab5.fills), (1, 1), "{r5:?}");
    let rep_json = serde_json::to_string(&r5).unwrap();
    let led_txt = std::fs::read_to_string(&ledger.path).unwrap();
    assert!(!rep_json.contains("hunter2") && !led_txt.contains("hunter2"), "secret leaked");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn allowed_cross_origin_click_succeeds_while_disallowed_halts() {
    struct NavTab { url: &'static str }
    impl Driver for NavTab {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
            let expr = args["expression"].as_str().unwrap_or_default();
            match tool {
                "snapshot" => Ok(ToolOutput { text: "- button \"Continue with Google\" [ref=e1]\n".into(), structured: None, is_error: false }),
                "click" => {
                    self.url = "https://accounts.google.com/signin";
                    ok(json!({"clicked": "button", "url": self.url, "urlChanged": true}))
                }
                "eval" if expr.contains("requestAnimationFrame") => ok(json!({"connected": true, "visible": true, "enabled": true, "uncovered": true, "stable": true, "frames": true, "needs_trusted": true})),
                "eval" if expr.contains("HTMLInputElement.prototype") => ok(json!("ok")),
                "eval" if expr.contains("location.href") => ok(json!(self.url)),
                _ => ok(json!(true)),
            }
        }
    }
    let allow_all: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["*"],
        "steps": [{"verb": "click", "target": "e1"}]
    })).unwrap();
    let mut tab1 = NavTab { url: "https://app.test/login" };
    let mut pk1 = FakePicker;
    let r1 = Engine::new(&mut tab1, &mut pk1, &NoHint, None, Policy::builtin()).run(&allow_all);
    assert_eq!((r1.completed, r1.halted_at), (1, None), "{r1:?}");

    let allow_one: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["https://app.test"],
        "steps": [{"verb": "click", "target": "e1"}]
    })).unwrap();
    let mut tab2 = NavTab { url: "https://app.test/login" };
    let mut pk2 = FakePicker;
    let r2 = Engine::new(&mut tab2, &mut pk2, &NoHint, None, Policy::builtin()).run(&allow_one);
    assert_eq!((r2.completed, reason(&r2)), (0, Some(Reason::UnexpectedNav)), "{r2:?}");
}

#[test]
fn loading_spa_retries_and_finds_hydrated_button() {
    struct LoadingTab { snaps: usize }
    impl Driver for LoadingTab {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
            let expr = args["expression"].as_str().unwrap_or_default();
            match tool {
                "snapshot" => {
                    self.snaps += 1;
                    let text = if self.snaps <= 1 { "- status \"Loading...\"\n" } else { "- button \"Add a card\" [ref=e10]\n" };
                    Ok(ToolOutput { text: text.into(), structured: None, is_error: false })
                }
                "click" => ok(json!({"clicked": "button", "url": "https://app.test/card"})),
                "eval" if expr.contains("requestAnimationFrame") => ok(json!({"connected": true, "visible": true, "enabled": true, "uncovered": true, "stable": true, "frames": true, "needs_trusted": true})),
                "eval" if expr.contains("location.href") => ok(json!("https://app.test/card")),
                _ => ok(json!(true)),
            }
        }
    }
    struct CardPicker;
    impl Picker for CardPicker {
        fn name(&self) -> String { "socket:card".into() }
        fn pick(&mut self, _q: &str, cands: &[Candidate]) -> Result<PickResponse, String> {
            let logits = cands.iter().map(|c| if c.name == "Add a card" { 5.0 } else { -4.0 }).collect();
            Ok(PickResponse { scores: Vec::new(), logits, abstention: None, model: "ettin-400m-set".into(), latency_ms: Some(4.0) })
        }
    }
    let p: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["https://app.test"],
        "steps": [{"verb": "click", "target": {"text": "Add a card"}}]
    })).unwrap();
    let mut tab = LoadingTab { snaps: 0 };
    let mut pk = CardPicker;
    let r = Engine::new(&mut tab, &mut pk, &NoHint, None, Policy::builtin()).run(&p);
    assert_eq!((r.completed, r.halted_at, r.steps[0].accepted_ref.as_deref()), (1, None, Some("e10")), "{r:?}");
    assert!(tab.snaps >= 2);
}

#[test]
fn explicit_ref_click_resolves_element_name_for_trail() {
    let mut drv = BackgroundTab::default();
    let mut pk = FakePicker;
    let mut eng = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin());
    eng.trail = Some(TrailSession {
        steps: vec![overlay::TrailStep { label: "Click e5".into(), state: TrailState::Active }],
        prior_count: 0,
        active_index: 0,
        status: "running".into(),
        llm_text: None,
        steer_error: None,
        run_id: None,
        task: None,
        ref_labels: std::collections::HashMap::new(),
        plan_refs: Vec::new(),
    });
    eng.rename_active_trail("Card", Verb::Click);
    assert_eq!(eng.trail.as_ref().unwrap().steps[0].label, "Click \"Card\"");
}

#[test]
fn numeric_wait_sleeps_ms_and_text_wait_still_calls_wait_for() {
    struct WaitTab {
        wait_for_calls: usize,
        last_text: Option<String>,
    }
    impl Driver for WaitTab {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            match tool {
                "eval" => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": URL})), is_error: false }),
                "wait_for" => {
                    self.wait_for_calls += 1;
                    self.last_text = args["text"].as_str().map(String::from);
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"url": URL})), is_error: false })
                }
                other => Err(ClientError::Protocol(format!("unexpected tool {other}"))),
            }
        }
    }
    let mut tab = WaitTab { wait_for_calls: 0, last_text: None };
    let mut pk = FakePicker;
    let p_num: Plan = serde_json::from_value(json!({"tab": "1", "steps": [{"verb": "wait", "value": "30"}]})).unwrap();
    let t0 = Instant::now();
    let r_num = Engine::new(&mut tab, &mut pk, &NoHint, None, Policy::builtin()).run(&p_num);
    assert!(t0.elapsed().as_millis() < 500, "numeric wait took {:?}", t0.elapsed());
    assert_eq!((r_num.completed, r_num.steps[0].outcome, tab.wait_for_calls), (1, Some(Outcome::Confirmed), 0));

    let p_txt: Plan = serde_json::from_value(json!({"tab": "1", "steps": [{"verb": "wait", "value": "Loaded"}]})).unwrap();
    let r_txt = Engine::new(&mut tab, &mut pk, &NoHint, None, Policy::builtin()).run(&p_txt);
    assert_eq!((r_txt.completed, tab.wait_for_calls, tab.last_text.as_deref()), (1, 1, Some("Loaded")));
}

#[test]
fn extension_popup_dismissed_via_targetless_browse_escape_and_retries_cleanly() {
    struct RecoveringPopupTab {
        blocked: bool,
        escape_calls: usize,
        snaps: usize,
        saved: bool,
    }
    impl Driver for RecoveringPopupTab {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
            match tool {
                "snapshot" => {
                    self.snaps += 1;
                    if self.blocked {
                        return Ok(ToolOutput {
                            text: "Another extension's popup (a password manager or passkey prompt, maybe) is covering the page in tab 1".into(),
                            structured: None,
                            is_error: true,
                        });
                    }
                    let s = if self.saved { BEFORE.replace("status \"Idle\"", "status \"Billing saved\"") } else { BEFORE.to_string() };
                    Ok(ToolOutput { text: s, structured: None, is_error: false })
                }
                "press" => {
                    assert_eq!(args["key"], "Escape");
                    assert!(args.get("ref").is_none(), "Escape must be targetless");
                    self.escape_calls += 1;
                    self.blocked = false;
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"pressed": "Escape"})), is_error: false })
                }
                "click" => {
                    self.saved = true;
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"clicked": "button", "url": URL})), is_error: false })
                }
                "eval" if args["expression"].as_str().unwrap_or_default().contains("requestAnimationFrame") => {
                    ok(json!({"connected": true, "visible": true, "enabled": true, "uncovered": true, "stable": true, "frames": false}))
                }
                "eval" if args["expression"].as_str().unwrap_or_default().contains("e.click()") => {
                    self.saved = true;
                    ok(json!("done"))
                }
                "eval" => {
                    if self.blocked {
                        return Ok(ToolOutput { text: "Another extension's popup is covering the page".into(), structured: None, is_error: true });
                    }
                    ok(json!(URL))
                }
                other => Err(ClientError::Protocol(format!("unexpected tool {other}"))),
            }
        }
    }
    let p: Plan = serde_json::from_value(json!({"tab": "1", "foreground": true, "steps": [{"verb": "click", "target": "e5", "expect": {"text": "Billing saved"}}]})).unwrap();
    let mut tab = RecoveringPopupTab { blocked: true, escape_calls: 0, snaps: 0, saved: false };
    let mut pk = FakePicker;
    let mut eng = Engine::new(&mut tab, &mut pk, &NoHint, None, Policy::builtin());
    eng.retry_settle_ms = 0;
    let r = eng.run(&p);
    assert_eq!((r.completed, r.halted_at, tab.escape_calls, tab.snaps), (1, None, 1, 3), "{r:?}");
}

#[test]
fn popup_error_without_desktop_does_not_loop_and_transient_retry_still_runs() {
    struct PopupTab {
        snaps: usize,
        escape_calls: usize,
        err: &'static str,
    }
    impl Driver for PopupTab {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            match tool {
                "snapshot" => {
                    self.snaps += 1;
                    Ok(ToolOutput { text: self.err.into(), structured: None, is_error: true })
                }
                "press" => {
                    assert_eq!(args["key"], "Escape");
                    assert!(args.get("ref").is_none());
                    self.escape_calls += 1;
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"pressed": "Escape"})), is_error: false })
                }
                "eval" => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": URL})), is_error: false }),
                other => Err(ClientError::Protocol(format!("unexpected tool {other}"))),
            }
        }
    }
    let p: Plan = serde_json::from_value(json!({"tab": "1", "foreground": true, "steps": [{"verb": "click", "target": "e1"}]})).unwrap();
    let mut tab = PopupTab { snaps: 0, escape_calls: 0, err: "Another extension's popup (a password manager) is covering the page" };
    let mut pk = FakePicker;
    let mut eng = Engine::new(&mut tab, &mut pk, &NoHint, None, Policy::builtin());
    eng.retry_settle_ms = 0;
    let r = eng.run(&p);
    assert_eq!((reason(&r), tab.snaps, tab.escape_calls), (Some(Reason::ToolError), 2, 1), "{r:?}");
    assert!(!crate::desktop::session_env::is_extension_popup_err("Execution context was destroyed"));
}

#[test]
fn async_spa_click_settles_on_reobserve_without_false_no_effect_or_redeliver() {
    struct AsyncSpaTab {
        snaps: usize,
        clicks: usize,
    }
    impl Driver for AsyncSpaTab {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
            match tool {
                "snapshot" => {
                    self.snaps += 1;
                    let text = if self.snaps >= 3 {
                        "- status \"Payment was successful\"\n- button \"Confirm\" [ref=e5]\n"
                    } else {
                        "- button \"Check payment\" [ref=e5]\n"
                    };
                    Ok(ToolOutput { text: text.into(), structured: None, is_error: false })
                }
                "click" => {
                    self.clicks += 1;
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"clicked": "button", "url": URL})), is_error: false })
                }
                "eval" if args["expression"].as_str().unwrap_or_default().contains("requestAnimationFrame") => {
                    ok(json!({"connected": true, "visible": true, "enabled": true, "uncovered": true, "stable": true, "frames": true, "needs_trusted": true}))
                }
                "eval" => ok(json!(URL)),
                other => Err(ClientError::Protocol(format!("unexpected tool {other}"))),
            }
        }
    }
    let p: Plan = serde_json::from_value(json!({"tab": "1", "steps": [{"verb": "click", "target": "e5", "confirmed": true, "expect": {"text": "Payment was successful"}}]})).unwrap();
    let mut tab = AsyncSpaTab { snaps: 0, clicks: 0 };
    let mut pk = FakePicker;
    let r = Engine::new(&mut tab, &mut pk, &NoHint, None, Policy::builtin()).run(&p);
    assert_eq!((r.completed, r.halted_at, r.steps[0].outcome, tab.clicks, tab.snaps), (1, None, Some(Outcome::Confirmed), 1, 3), "{r:?}");
}

#[test]
fn settle_async_effect_aborts_when_user_stops() {
    struct StopDuringSettleTab {
        snaps: usize,
        guard: Option<crate::browse::overlay::latch::TestLatchGuard>,
    }
    impl Driver for StopDuringSettleTab {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
            match tool {
                "snapshot" => {
                    self.snaps += 1;
                    Ok(ToolOutput { text: "- button \"Check payment\" [ref=e5]\n".into(), structured: None, is_error: false })
                }
                "click" => {
                    self.guard = Some(crate::browse::overlay::latch::TestLatchGuard::stopped());
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"clicked": "button", "url": URL})), is_error: false })
                }
                "eval" if args["expression"].as_str().unwrap_or_default().contains("requestAnimationFrame") => {
                    ok(json!({"connected": true, "visible": true, "enabled": true, "uncovered": true, "stable": true, "frames": true, "needs_trusted": true}))
                }
                "eval" => ok(json!(URL)),
                other => Err(ClientError::Protocol(format!("unexpected tool {other}"))),
            }
        }
    }
    let p: Plan = serde_json::from_value(json!({"tab": "1", "steps": [{"verb": "click", "target": "e5", "confirmed": true}]})).unwrap();
    let mut tab = StopDuringSettleTab { snaps: 0, guard: None };
    let mut pk = FakePicker;
    let r = Engine::new(&mut tab, &mut pk, &NoHint, None, Policy::builtin()).run(&p);
    assert_eq!(reason(&r), Some(Reason::UserStopped), "{r:?}");
    assert_eq!(tab.snaps, 2);
}

#[test]
fn escalation_paints_thinking_with_plain_language_while_challenge_paints_failed() {
    let mut tab = BackgroundTab::default();
    let mut pk = FakePicker;
    let mut eng = Engine::new(&mut tab, &mut pk, &NoHint, None, Policy::builtin());
    eng.overlay = true;
    eng.tab = "1".into();
    let p: Plan = serde_json::from_value(json!({"tab": "1", "steps": [{"verb": "click", "target": {"text": "Confirm"}}]})).unwrap();
    eng.trail = Some(TrailSession::init(eng.driver, &eng.tab, &p, "r-fail"));
    eng.paint_escalation(0, Reason::NoEffect, Some("no dom, url or readback change"), None, None, None);
    let t = eng.trail.as_ref().unwrap();
    assert_eq!(t.status, "thinking");
    assert_eq!(t.steps[0].state, TrailState::Thinking);
    let note = t.llm_text.as_deref().unwrap_or_default();
    assert!(note.contains("No change on page") && !note.contains("no dom"), "{note}");

    eng.paint_escalation(0, Reason::ToolError, Some("browse readback: tool_error"), None, None, None);
    let te = eng.trail.as_ref().unwrap();
    assert_eq!(te.status, "thinking");
    assert!(!te.llm_text.as_deref().unwrap_or_default().contains("browse readback"));

    eng.paint_escalation(0, Reason::Challenge, Some("captcha"), None, None, None);
    let tc = eng.trail.as_ref().unwrap();
    assert_eq!(tc.status, "failed");
    assert_eq!(tc.steps[0].state, TrailState::Failed);

    eng.paint_escalation(0, Reason::LowScore, Some("uncertain target"), None, None, None);
    let t2 = eng.trail.as_ref().unwrap();
    assert_eq!(t2.status, "thinking");
    assert_eq!(t2.steps[0].state, TrailState::Thinking);

    eng.paint_escalation(0, Reason::LowMargin, Some("multiple close matches"), None, None, None);
    let t3 = eng.trail.as_ref().unwrap();
    assert_eq!(t3.status, "thinking");
    assert_eq!(t3.steps[0].state, TrailState::Thinking);

    eng.paint_escalation(0, Reason::NoCandidate, Some("no matching element"), None, None, None);
    let t4 = eng.trail.as_ref().unwrap();
    assert_eq!(t4.status, "thinking");
    assert_eq!(t4.steps[0].state, TrailState::Thinking);
}

#[test]
fn same_site_subdomain_click_nav_allowed_while_cross_site_blocked() {
    let mut tab = BackgroundTab::default();
    let mut pk = FakePicker;
    let mut eng = Engine::new(&mut tab, &mut pk, &NoHint, None, Policy::builtin());
    eng.allow_origins = vec!["https://shop.example.com".into()];
    assert!(eng.click_nav_allowed(Verb::Click, Some("https://auth.shop.example.com/login"), Some("https://shop.example.com/")));
    assert!(eng.click_nav_allowed(Verb::Click, Some("https://shop.example.com/"), Some("https://order.shop.example.com/en-us/pickup/")));
    assert!(eng.click_nav_allowed(Verb::Press, Some("https://shop.example.com/"), Some("https://order.shop.example.com/search")));
    assert!(!eng.click_nav_allowed(Verb::Click, Some("https://shop.example.com/"), Some("https://evil.test/phish")));
    assert!(!eng.click_nav_allowed(Verb::Fill, Some("https://auth.shop.example.com/login"), Some("https://order.shop.example.com/")));
}

#[test]
fn hidden_radio_clicks_label_without_browse_click_and_skips_disabled() {
    struct HiddenRadioTab {
        enabled: bool,
        clicked_label: bool,
        browse_clicks: usize,
        label_evals: usize,
    }
    impl Driver for HiddenRadioTab {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            let expr = args["expression"].as_str().unwrap_or_default();
            match tool {
                "snapshot" => Ok(ToolOutput {
                    text: if self.clicked_label {
                        "- radio \"Single\" [checked] [ref=e5]\n".into()
                    } else {
                        "- radio \"Single\" [ref=e5]\n".into()
                    },
                    structured: None,
                    is_error: false,
                }),
                "eval" if expr.contains("requestAnimationFrame") => Ok(ToolOutput {
                    text: String::new(),
                    structured: Some(json!({"value": {
                        "connected": true, "visible": true, "enabled": self.enabled, "uncovered": false, "stable": true, "frames": true
                    }})),
                    is_error: false,
                }),
                "eval" if expr.contains("lbl.click()") => {
                    self.label_evals += 1;
                    self.clicked_label = true;
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": "done"})), is_error: false })
                }
                "eval" if expr.contains("location.href") => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": URL})), is_error: false }),
                "click" => {
                    self.browse_clicks += 1;
                    Ok(ToolOutput { text: "element not visible".into(), structured: None, is_error: true })
                }
                _ => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": 0})), is_error: false }),
            }
        }
    }

    let plan: Plan = serde_json::from_value(json!({"tab": "1", "auto_accept": true, "allow_origins": [URL], "steps": [{"verb": "click", "target": "e5"}]})).unwrap();
    let mut tab = HiddenRadioTab { enabled: true, clicked_label: false, browse_clicks: 0, label_evals: 0 };
    let mut pk = FakePicker;
    let r = Engine::new(&mut tab, &mut pk, &NoHint, None, Policy::builtin()).run(&plan);
    assert_eq!((r.completed, r.halted_at), (1, None), "{r:?}");
    assert_eq!(r.steps[0].readback.as_ref().and_then(|rb| rb.activation), Some("label_dom"));
    assert_eq!((tab.browse_clicks, tab.label_evals), (0, 1));

    let mut disabled = HiddenRadioTab { enabled: false, clicked_label: false, browse_clicks: 0, label_evals: 0 };
    let mut pk2 = FakePicker;
    let r2 = Engine::new(&mut disabled, &mut pk2, &NoHint, None, Policy::builtin()).run(&plan);
    assert_eq!(r2.halted_at, Some(0));
    assert_eq!(disabled.label_evals, 0);
}

#[test]
fn new_tab_auto_follows_same_site_and_escalates_cross_site_with_id() {
    struct NewTabDriver {
        child_tab: &'static str,
        child_url: &'static str,
    }
    impl Driver for NewTabDriver {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            let tab = args["tab"].as_str().unwrap_or_default();
            let expr = args["expression"].as_str().unwrap_or_default();
            match tool {
                "snapshot" if tab == self.child_tab => Ok(ToolOutput {
                    text: "- heading \"Enroll Home\" [level=1]\n".into(),
                    structured: None,
                    is_error: false,
                }),
                "snapshot" => Ok(ToolOutput {
                    text: "- link \"ENROLL NOW\" [ref=e5]\n".into(),
                    structured: None,
                    is_error: false,
                }),
                "click" => Ok(ToolOutput {
                    text: String::new(),
                    structured: Some(json!({"url": "https://portal.example.gov/explore", "newTabs": [self.child_tab]})),
                    is_error: false,
                }),
                "tabs" => Ok(ToolOutput {
                    text: String::new(),
                    structured: Some(json!({"tabs": [
                        {"tab": "1", "url": "https://portal.example.gov/explore"},
                        {"tab": self.child_tab, "opener": "1", "url": self.child_url}
                    ]})),
                    is_error: false,
                }),
                "eval" if expr.contains("requestAnimationFrame") => Ok(ToolOutput {
                    text: String::new(),
                    structured: Some(json!({"value": {
                        "connected": true, "visible": true, "enabled": true, "uncovered": true, "stable": true, "frames": true, "needs_trusted": true
                    }})),
                    is_error: false,
                }),
                "eval" if expr.contains("location.href") => {
                    let u = if tab == self.child_tab { self.child_url } else { "https://portal.example.gov/explore" };
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": u})), is_error: false })
                }
                _ => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": 0})), is_error: false }),
            }
        }
    }

    let plan: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["https://portal.example.gov"],
        "steps": [{"verb": "click", "target": "e5"}]
    })).unwrap();

    let mut same_drv = NewTabDriver { child_tab: "42", child_url: "https://enroll.example.gov/hix/" };
    let mut pk = FakePicker;
    let r = Engine::new(&mut same_drv, &mut pk, &NoHint, None, Policy::builtin()).run(&plan);
    assert_eq!((r.completed, r.halted_at, r.tab.as_deref()), (1, None, Some("42")), "{r:?}");
    assert_eq!(r.steps[0].outcome, Some(Outcome::Changed));
    assert_eq!(r.steps[0].readback.as_ref().and_then(|rb| rb.activation), Some("follow_new_tab"));

    let mut cross_drv = NewTabDriver { child_tab: "99", child_url: "https://evil.test/ad" };
    let mut pk2 = FakePicker;
    let r2 = Engine::new(&mut cross_drv, &mut pk2, &NoHint, None, Policy::builtin()).run(&plan);
    assert_eq!((r2.halted_at, r2.tab.as_deref()), (Some(0), Some("1")), "{r2:?}");
    let esc = r2.steps[0].escalation.as_ref().unwrap();
    assert_eq!(esc.reason, Reason::NewTab);
    let page_text = esc.page_text.as_ref().map(|u| u.untrusted.as_str()).unwrap_or_default();
    assert!(page_text.contains("99") && page_text.contains("https://evil.test/ad"), "{page_text}");
    let opened = &r2.steps[0].readback.as_ref().unwrap().opened_tabs;
    assert_eq!(opened.len(), 1);
    assert_eq!((opened[0].tab.as_str(), opened[0].url.as_deref()), ("99", Some("https://evil.test/ad")));
}

#[test]
fn full_auto_skips_site_confirm_but_still_blocks_captcha_and_stale_ref_recovers() {
    struct ConfirmAndStaleTab {
        clicked: bool,
    }
    impl Driver for ConfirmAndStaleTab {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            let expr = args["expression"].as_str().unwrap_or_default();
            match tool {
                "snapshot" => Ok(ToolOutput {
                    text: if self.clicked {
                        "- status \"Done\"\n".into()
                    } else {
                        "- button \"Place Order\" [ref=e5]\n- button \"Verify human\" [ref=e6]\n".into()
                    },
                    structured: None,
                    is_error: false,
                }),
                "click" => {
                    self.clicked = true;
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"url": URL})), is_error: false })
                }
                "eval" if expr.contains("requestAnimationFrame") => Ok(ToolOutput {
                    text: String::new(),
                    structured: Some(json!({"value": {
                        "connected": true, "visible": true, "enabled": true, "uncovered": true, "stable": true, "frames": true, "needs_trusted": true
                    }})),
                    is_error: false,
                }),
                "eval" if expr.contains("location.href") => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": URL})), is_error: false }),
                _ => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": 0})), is_error: false }),
            }
        }
    }

    let order_plan: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": [URL],
        "steps": [{"verb": "click", "target": "e5"}]
    })).unwrap();
    let mut t1 = ConfirmAndStaleTab { clicked: false };
    let mut pk1 = FakePicker;
    let mut e1 = Engine::new(&mut t1, &mut pk1, &NoHint, None, Policy::builtin());
    e1.full_auto = true;
    let r1 = e1.run(&order_plan);
    assert_eq!((r1.completed, r1.halted_at, t1.clicked), (1, None, true), "{r1:?}");

    let cap_plan: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": [URL],
        "steps": [{"verb": "click", "target": "e6"}]
    })).unwrap();
    let mut t2 = ConfirmAndStaleTab { clicked: false };
    let mut pk2 = FakePicker;
    let mut e2 = Engine::new(&mut t2, &mut pk2, &NoHint, None, Policy::builtin());
    e2.full_auto = true;
    let r2 = e2.run(&cap_plan);
    assert_eq!((reason(&r2), t2.clicked), (Some(Reason::ConfirmRequired), false), "{r2:?}");

    struct OrderPicker;
    impl Picker for OrderPicker {
        fn pick(&mut self, _: &str, cands: &[Candidate]) -> Result<PickResponse, String> {
            let logits = cands.iter().map(|c| if c.id == "e5" { 4.0 } else { -4.0 }).collect();
            Ok(PickResponse { scores: Vec::new(), logits, abstention: None, model: "order-test".into(), latency_ms: Some(1.0) })
        }
        fn name(&self) -> String { "order-test".into() }
    }
    let mut t3 = ConfirmAndStaleTab { clicked: false };
    let mut pk3 = OrderPicker;
    let mut e3 = Engine::new(&mut t3, &mut pk3, &NoHint, None, Policy::builtin());
    e3.tab = "1".into();
    e3.url = Some(URL.into());
    e3.auto_accept = true;
    e3.full_auto = true;
    e3.allow_origins = vec![URL.into()];
    let mut tr = TrailSession {
        steps: vec![overlay::TrailStep { label: "Click \"Place Order\"".into(), state: TrailState::Pending }],
        prior_count: 0,
        active_index: 0,
        status: "running".into(),
        llm_text: None,
        steer_error: None,
        run_id: None,
        task: None,
        ref_labels: std::collections::HashMap::from([("e999".into(), ("button".into(), "Place Order".into()))]),
        plan_refs: Vec::new(),
    };
    tr.active_index = 0;
    e3.trail = Some(tr);
    let stale_snap = Snapshot::parse("- button \"Place Order\" [ref=e5]\n");
    let stale_step: Step = serde_json::from_value(json!({"verb": "click", "target": "e999"})).unwrap();
    let res = match e3.resolve_with_stale_ref_recovery(&stale_snap, &stale_step, Mode::AutoAccept) {
        Ok(r) => r,
        Err(h) => panic!("expected recovery, got {:?}: {:?}", h.reason, h.detail),
    };
    assert_eq!(res.ref_id.as_deref(), Some("e5"));
}
