use super::*;
use crate::browse::client::{ClientError, ToolOutput};
use crate::bundle::manifest::sample;
use crate::bundle::store::{Store, scratch};
use crate::dom::candidates::Candidate;
use crate::handoff::packet::NoHint;
use crate::pick::gate::{Platt, Thresholds};
use crate::pick::wire::PickResponse;
use crate::visual::{VisualRequest, VisualStatus};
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
}

impl Driver for BackgroundTab {
    fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
        let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
        let expr = args["expression"].as_str().unwrap_or_default();
        match tool {
            "snapshot" => Ok(ToolOutput { text: BEFORE.replace("status \"Idle\"", &format!("status \"{}\"", self.status)), structured: None, is_error: false }),
            "click" => {
                self.forced.push(args["force"].as_bool().unwrap_or(false));
                Ok(ToolOutput { text: String::new(), structured: Some(json!({"url": URL})), is_error: false })
            }
            "eval" if expr.contains("elementFromPoint") => ok(json!({"connected": true, "visible": true, "enabled": true, "uncovered": true, "stable": true, "frames": self.frames})),
            "eval" if expr == "window.__domstepHits||0" => ok(json!(0)),
            "eval" if expr.contains("e.click()") => {
                self.activations += 1;
                if args["ref"] == "e5" {
                    self.status = "Billing saved".into();
                }
                ok(json!(true))
            }
            "eval" => ok(json!(URL)),
            other => Err(ClientError::Protocol(format!("unexpected tool {other}"))),
        }
    }
}

fn run_bg(steps: Value, frames: bool) -> (RunReport, BackgroundTab) {
    let mut tab = BackgroundTab { status: "Idle".into(), frames, forced: vec![], activations: 0 };
    let plan: Plan = serde_json::from_value(json!({"tab": "1", "steps": steps})).unwrap();
    let report = Engine::new(&mut tab, &mut FakePicker, &NoHint, None, Policy::builtin()).run(&plan);
    (report, tab)
}

#[test]
fn dropped_background_click_is_redelivered_once_and_confirmed() {
    let billing = json!([{"verb": "click", "target": "e5", "expect": {"text": "Billing saved"}}]);
    let (r, tab) = run_bg(billing.clone(), true);
    assert_eq!((r.completed, r.halted_at), (1, None), "{r:?}");
    assert_eq!(r.steps[0].readback.as_ref().unwrap().activation, Some("dom_fallback"));
    assert_eq!((tab.forced.as_slice(), tab.activations), (&[true][..], 1));
    let (r, tab) = run_bg(billing, false);
    assert_eq!(r.steps[0].outcome, Some(Outcome::Confirmed));
    assert_eq!(r.steps[0].readback.as_ref().unwrap().activation, Some("dom_direct"));
    assert_eq!((tab.forced.len(), tab.activations), (0, 1), "starved tab gets no trusted input");
}

#[test]
fn genuine_do_nothing_still_reports_no_effect() {
    for frames in [true, false] {
        let (r, tab) = run_bg(json!([{"verb": "click", "target": "e9"}]), frames);
        assert_eq!(r.steps[0].escalation.as_ref().unwrap().reason, Reason::NoEffect);
        assert_eq!(tab.activations, 1, "activated exactly once");
    }
}

#[test]
fn confirm_targets_never_dispatch_or_redeliver() {
    for target in [json!("e6"), json!("e7"), json!({"text": "Pay now"})] {
        let (r, tab) = run_bg(json!([{"verb": "click", "target": target}]), false);
        assert_eq!(r.steps[0].escalation.as_ref().unwrap().reason, Reason::ConfirmRequired, "{target}");
        assert!(tab.forced.is_empty() && tab.activations == 0);
    }
}

struct FakeVisual(Vec<VisualRequestLog>, VisualStatus, bool);
type VisualRequestLog = (Reason, Option<String>);

impl VisualTier for FakeVisual {
    fn attempt(&mut self, req: &VisualRequest<'_>) -> crate::visual::VisualOutcome {
        self.0.push((req.reason, req.query.map(String::from)));
        crate::visual::VisualOutcome { status: self.1, confirm_required: self.2, detail: None, ms: 7 }
    }
}

struct Canvas;

impl Driver for Canvas {
    fn call(&mut self, tool: &str, args: Value, _t: u64) -> Result<ToolOutput, ClientError> {
        let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
        match (tool, args["expression"].as_str().unwrap_or_default()) {
            ("snapshot", _) => Ok(ToolOutput { text: BEFORE.to_string(), structured: None, is_error: false }),
            ("eval", e) if e.contains("canvas") => ok(json!([{"tag": "canvas", "label": "Drawing board"}, {"tag": "canvas", "label": "Erase all"}])),
            ("eval", _) => ok(json!(URL)),
            (other, _) => Err(ClientError::Protocol(format!("unexpected tool {other}"))),
        }
    }
}

#[test]
fn opaque_surface_routes_to_visual_tier_and_logs_outcome() {
    let root = scratch("engine-visual");
    let mut ledger = Ledger::open(&root.join("ledger")).unwrap();
    let plan: Plan = serde_json::from_value(json!({"tab": "1", "steps": [{"verb": "click", "target": {"text": "Drawing board"}}, {"verb": "click", "target": {"text": "Erase all"}}]})).unwrap();
    let mut v = FakeVisual(vec![], VisualStatus::Confirmed, false);
    let mut d = Canvas;
    let mut fp = FakePicker;
    let mut e = Engine::new(&mut d, &mut fp, &NoHint, Some(&mut ledger), Policy::builtin());
    e.visual = Some(&mut v);
    let r = e.run(&plan);
    assert_eq!((r.steps[0].outcome, r.halted_at), (Some(Outcome::Confirmed), Some(1)));
    assert_eq!(r.steps[1].escalation.as_ref().unwrap().reason, Reason::ConfirmRequired);
    assert_eq!(v.0, vec![(Reason::OpaqueSurface, Some("Drawing board".to_string()))], "confirm canvas never reaches the visual tier");
    let text = std::fs::read_to_string(&ledger.path).unwrap();
    let first: Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
    assert_eq!((first["visual_status"].as_str(), first["visual_ms"].as_u64()), (Some("confirmed"), Some(7)));
    let mut busy = FakeVisual(vec![], VisualStatus::Busy, false);
    let mut e = Engine::new(&mut d, &mut fp, &NoHint, None, Policy::builtin());
    e.visual = Some(&mut busy);
    let p = e.run(&plan).steps[0].escalation.clone().unwrap();
    assert_eq!((p.reason, p.route), (Reason::OpaqueSurface, crate::run::escalate::Route::Visual));
    let mut gated = FakeVisual(vec![], VisualStatus::Escalated, true);
    let mut e = Engine::new(&mut d, &mut fp, &NoHint, None, Policy::builtin());
    e.visual = Some(&mut gated);
    assert_eq!(e.run(&plan).steps[0].escalation.as_ref().unwrap().reason, Reason::ConfirmRequired);
    let _ = std::fs::remove_dir_all(&root);
}
