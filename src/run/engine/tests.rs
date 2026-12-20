use super::*;
use crate::browse::client::{ClientError, ToolOutput};
use crate::bundle::manifest::sample;
use crate::bundle::store::{Store, scratch};
use crate::dom::candidates::Candidate;
use crate::handoff::packet::NoHint;
use crate::pick::gate::{Platt, Thresholds};
use crate::pick::wire::PickResponse;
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
