use super::*;
use crate::browse::client::{ClientError, ToolOutput};
use crate::bundle::store::scratch;
use crate::dom::candidates::Candidate;
use crate::grammar::step::Plan;
use crate::handoff::packet::NoHint;
use crate::pick::wire::PickResponse;
use crate::run::escalate::Route;
use crate::run::report::RunReport;
use crate::visual::{VisualOutcome, VisualRequest, VisualStatus};
use serde_json::{Value, json};
use std::cell::Cell;
use std::rc::Rc;

const BEFORE: &str = include_str!("../../../tests/fixtures/fixture_snapshot.txt");
const URL: &str = "https://app.test/settings";
const CANVAS_ONLY: &str = "- heading \"Whiteboard\" [level=1]\n- status \"Idle\"\n";

struct NoPick;

impl Picker for NoPick {
    fn pick(&mut self, _q: &str, _c: &[Candidate]) -> Result<PickResponse, String> {
        Err("no picker in visual tests".into())
    }

    fn name(&self) -> String {
        "none".into()
    }
}

struct FakeVisual {
    calls: Vec<(Option<String>, Vec<String>)>,
    status: VisualStatus,
    confirm: bool,
    acted: Rc<Cell<bool>>,
}

impl VisualTier for FakeVisual {
    fn attempt(&mut self, req: &VisualRequest<'_>) -> VisualOutcome {
        self.calls.push((req.query.map(String::from), req.surfaces.to_vec()));
        self.acted.set(true);
        VisualOutcome::new(self.status, self.confirm, None, 7)
    }
}

struct Canvas {
    labels: Vec<&'static str>,
    page: &'static str,
    acted: Rc<Cell<bool>>,
    after_url: &'static str,
    tab_gone: bool,
}

impl Driver for Canvas {
    fn call(&mut self, tool: &str, args: Value, _t: u64) -> Result<ToolOutput, ClientError> {
        let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
        let acted = self.acted.get();
        match (tool, args["expression"].as_str().unwrap_or_default()) {
            ("snapshot", _) => {
                let text = if acted { self.page.replace("status \"Idle\"", "status \"Stroke added\"") } else { self.page.to_string() };
                Ok(ToolOutput { text, structured: None, is_error: false })
            }
            ("eval", e) if e.contains("canvas") => ok(json!(self.labels.iter().map(|l| json!({"tag": "canvas", "label": l})).collect::<Vec<_>>())),
            ("eval", _) if self.tab_gone && acted => Err(ClientError::Io("tab gone".into())),
            ("eval", _) if self.tab_gone => ok(Value::Null),
            ("eval", _) => ok(json!(if acted { self.after_url } else { URL })),
            (other, _) => Err(ClientError::Protocol(format!("unexpected tool {other}"))),
        }
    }
}

fn canvas(labels: Vec<&'static str>) -> Canvas {
    Canvas { labels, page: BEFORE, acted: Rc::new(Cell::new(false)), after_url: URL, tab_gone: false }
}

fn visual(status: VisualStatus, confirm: bool, acted: &Rc<Cell<bool>>) -> FakeVisual {
    FakeVisual { calls: vec![], status, confirm, acted: acted.clone() }
}

fn plan(auto: bool, allow: &str, step: Value) -> Plan {
    serde_json::from_value(json!({"tab": "1", "auto_accept": auto, "allow_origins": [allow], "steps": [step]})).unwrap()
}

fn draw(expect: Option<Value>) -> Value {
    let mut s = json!({"verb": "click", "target": {"text": "Drawing board"}});
    if let Some(e) = expect {
        s["expect"] = e;
    }
    s
}

fn run(d: &mut Canvas, v: &mut FakeVisual, p: &Plan, ledger: Option<&mut Ledger>) -> RunReport {
    let mut np = NoPick;
    let mut e = Engine::new(d, &mut np, &NoHint, ledger, Policy::builtin());
    e.visual = Some(v);
    e.run(p)
}

fn reason(r: &RunReport) -> Option<Reason> {
    r.steps[0].escalation.as_ref().map(|p| p.reason)
}

#[test]
fn auto_accept_visual_confirms_only_after_expectation_and_logs_outcome() {
    let root = scratch("engine-visual");
    let mut ledger = Ledger::open(&root.join("ledger")).unwrap();
    let mut d = canvas(vec!["Drawing board"]);
    let mut v = visual(VisualStatus::Confirmed, false, &d.acted);
    let r = run(&mut d, &mut v, &plan(true, "https://app.test", draw(Some(json!({"text": "Stroke added"})))), Some(&mut ledger));
    assert_eq!((r.steps[0].outcome, r.halted_at), (Some(Outcome::Confirmed), None), "{r:?}");
    assert_eq!(v.calls, vec![(Some("Drawing board".to_string()), vec!["Drawing board".to_string()])]);
    let first: Value = serde_json::from_str(std::fs::read_to_string(&ledger.path).unwrap().lines().next().unwrap()).unwrap();
    assert_eq!((first["visual_status"].as_str(), first["visual_ms"].as_u64()), (Some("confirmed"), Some(7)));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn visual_success_without_expect_is_changed_and_failed_expect_is_contradicted() {
    let mut d = canvas(vec!["Drawing board"]);
    let mut v = visual(VisualStatus::Confirmed, false, &d.acted);
    let r = run(&mut d, &mut v, &plan(true, "https://app.test", draw(None)), None);
    assert_eq!(r.steps[0].outcome, Some(Outcome::Changed));
    let mut d = canvas(vec!["Drawing board"]);
    let mut v = visual(VisualStatus::Confirmed, false, &d.acted);
    let r = run(&mut d, &mut v, &plan(true, "https://app.test", draw(Some(json!({"gone": "Account settings", "text": "Stroke added"})))), None);
    assert_eq!(reason(&r), Some(Reason::Contradicted), "gone not satisfied: {r:?}");
}

#[test]
fn visual_cross_origin_navigation_is_unexpected() {
    let mut d = Canvas { after_url: "https://evil.test/x", ..canvas(vec!["Drawing board"]) };
    let mut v = visual(VisualStatus::Confirmed, false, &d.acted);
    let r = run(&mut d, &mut v, &plan(true, "https://app.test", draw(None)), None);
    assert_eq!(reason(&r), Some(Reason::UnexpectedNav));
}

#[test]
fn shadow_mode_and_foreign_origins_never_reach_visual_tier() {
    for p in [plan(false, "https://app.test", draw(None)), plan(true, "https://other.test", draw(None))] {
        let mut d = canvas(vec!["Drawing board"]);
        let mut v = visual(VisualStatus::Confirmed, false, &d.acted);
        let r = run(&mut d, &mut v, &p, None);
        let pk = r.steps[0].escalation.clone().unwrap();
        assert_eq!((pk.reason, pk.route), (Reason::OpaqueSurface, Route::Visual));
        assert!(v.calls.is_empty() && r.steps[0].visual.is_none());
    }
}

#[test]
fn destructive_surface_on_page_blocks_visual_and_canvas_only_pages_fail_closed() {
    let mut d = canvas(vec!["Drawing board", "Erase all"]);
    let mut v = visual(VisualStatus::Confirmed, false, &d.acted);
    let r = run(&mut d, &mut v, &plan(true, "https://app.test", draw(None)), None);
    assert_eq!((reason(&r), v.calls.len()), (Some(Reason::ConfirmRequired), 0));
    for q in ["OK", "Board"] {
        let mut d = Canvas { page: CANVAS_ONLY, ..canvas(vec!["Board", "Delete everything"]) };
        let mut v = visual(VisualStatus::Confirmed, false, &d.acted);
        let r = run(&mut d, &mut v, &plan(true, "https://app.test", json!({"verb": "click", "target": {"text": q}})), None);
        assert_eq!((reason(&r), v.calls.len()), (Some(Reason::ConfirmRequired), 0), "{q}");
    }
}

#[test]
fn busy_gated_and_missing_tab_outcomes() {
    let mut d = canvas(vec!["Drawing board"]);
    let mut v = visual(VisualStatus::Busy, false, &d.acted);
    let r = run(&mut d, &mut v, &plan(true, "https://app.test", draw(None)), None);
    assert_eq!(reason(&r), Some(Reason::OpaqueSurface));
    assert!(r.steps[0].escalation.as_ref().unwrap().detail.as_deref().unwrap().contains("visual tier busy"));
    let mut d = canvas(vec!["Drawing board"]);
    let mut v = visual(VisualStatus::Escalated, true, &d.acted);
    assert_eq!(reason(&run(&mut d, &mut v, &plan(true, "https://app.test", draw(None)), None)), Some(Reason::ConfirmRequired));
    let mut d = Canvas { tab_gone: true, ..canvas(vec!["Drawing board"]) };
    let mut v = visual(VisualStatus::Confirmed, false, &d.acted);
    let r = run(&mut d, &mut v, &plan(true, "https://app.test", draw(None)), None);
    assert!(v.calls.is_empty() && reason(&r) != Some(Reason::ShadowHold));
}
