use super::*;
use crate::browse::act;
use crate::browse::client::{ClientError, ToolOutput};
use crate::dom::candidates::Candidate;
use crate::handoff::packet::NoHint;
use crate::pick::policy::Policy;
use crate::pick::wire::{BatchQuery, PickResponse};
use serde_json::{Value, json};

struct BatchMockPicker(usize);
impl crate::pick::wire::Picker for BatchMockPicker {
    fn pick(&mut self, _: &str, _: &[Candidate]) -> Result<PickResponse, String> { panic!("should batch") }
    fn pick_batch(&mut self, queries: &[BatchQuery<'_>], cands: &[Candidate]) -> Result<Vec<PickResponse>, String> {
        self.0 += 1;
        Ok(queries.iter().map(|q| {
            let logits = cands.iter().map(|c| if c.name.contains(q.query) { 6.0 } else { -6.0 }).collect();
            PickResponse { scores: Vec::new(), logits, abstention: None, model: "mock-batch".into(), latency_ms: Some(5.0) }
        }).collect())
    }
    fn name(&self) -> String { "mock-batch".into() }
}

struct FormMockDriver { fills: usize }
impl act::Driver for FormMockDriver {
    fn call(&mut self, tool: &str, args: Value, _: u64) -> Result<ToolOutput, ClientError> {
        match tool {
            "snapshot" => Ok(ToolOutput {
                text: "- textbox \"Name\" [ref=e1]\n- textbox \"Email\" [ref=e2]\n".into(),
                structured: None,
                is_error: false,
            }),
            "fill" => {
                self.fills += 1;
                Ok(ToolOutput { text: String::new(), structured: Some(json!({"filled": [{"target": "x"}], "url": "https://form.test/"})), is_error: false })
            }
            "eval" => {
                let expr = args["expression"].as_str().unwrap_or_default();
                let val = if expr.contains("location.href") { json!("https://form.test/") }
                    else if expr.contains("requestAnimationFrame") || expr.contains("frames") { json!({"visible": true, "frames": true, "disabled": false, "inert": false}) }
                    else if expr.contains("autocomplete") { json!({"type": "text", "autocomplete": "", "name": "f", "id": "", "label": "", "role": "textbox", "form_method": "", "form_action": ""}) }
                    else { json!(null) };
                Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": val})), is_error: false })
            }
            _ => Ok(ToolOutput { text: String::new(), structured: Some(json!({})), is_error: false }),
        }
    }
}

#[test]
fn web_batch_calls_picker_once_for_multiple_fills_and_stops_on_confirm() {
    let mut drv = FormMockDriver { fills: 0 };
    let mut pk = BatchMockPicker(0);
    let mut eng = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin());
    eng.tab = "1".into();
    eng.url = Some("https://form.test/".into());
    eng.auto_accept = true;
    eng.allow_origins = vec!["https://form.test".into()];
    let steps: Vec<Step> = serde_json::from_value(json!([
        {"verb": "fill", "target": {"text": "Name"}, "value": "Ada"},
        {"verb": "fill", "target": {"text": "Email"}, "value": "ada@example.org"}
    ])).unwrap();
    assert_eq!(batchable_web_len(&steps, Mode::AutoAccept), 2);
    let reps = eng.run_web_batch(0, 0, &steps);
    assert_eq!(pk.0, 1);
    assert_eq!(reps.len(), 2);
    assert!(reps.iter().all(|r| r.escalation.is_none() && r.outcome == Some(Outcome::Changed)));
    assert_eq!(drv.fills, 2);

    let risky: Vec<Step> = serde_json::from_value(json!([
        {"verb": "fill", "target": {"text": "Name"}, "value": "Ada"},
        {"verb": "fill", "target": {"text": "Password"}, "value": "secret"},
        {"verb": "fill", "target": {"text": "Email"}, "value": "ada@example.org"}
    ])).unwrap();
    assert_eq!(batchable_web_len(&risky, Mode::AutoAccept), 1.min(0));
}

#[test]
fn web_batch_aborts_between_fields_when_stopped() {
    struct StopOnFillDriver {
        fills: usize,
        guard: Option<crate::browse::overlay::latch::TestLatchGuard>,
    }
    impl act::Driver for StopOnFillDriver {
        fn call(&mut self, tool: &str, args: Value, _: u64) -> Result<ToolOutput, ClientError> {
            match tool {
                "snapshot" => Ok(ToolOutput { text: "- textbox \"Name\" [ref=e1]\n- textbox \"Email\" [ref=e2]\n".into(), structured: None, is_error: false }),
                "fill" => {
                    self.fills += 1;
                    self.guard = Some(crate::browse::overlay::latch::TestLatchGuard::stopped());
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"filled": [{"target": "x"}], "url": "https://form.test/"})), is_error: false })
                }
                "eval" => {
                    let expr = args["expression"].as_str().unwrap_or_default();
                    let val = if expr.contains("location.href") { json!("https://form.test/") }
                        else if expr.contains("requestAnimationFrame") || expr.contains("frames") { json!({"visible": true, "frames": true, "disabled": false, "inert": false}) }
                        else if expr.contains("autocomplete") { json!({"type": "text", "autocomplete": "", "name": "f", "id": "", "label": "", "role": "textbox", "form_method": "", "form_action": ""}) }
                        else { json!(null) };
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": val})), is_error: false })
                }
                _ => Ok(ToolOutput { text: String::new(), structured: Some(json!({})), is_error: false }),
            }
        }
    }
    let mut drv = StopOnFillDriver { fills: 0, guard: None };
    let mut pk = BatchMockPicker(0);
    let mut eng = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin());
    eng.tab = "1".into();
    eng.url = Some("https://form.test/".into());
    eng.auto_accept = true;
    eng.allow_origins = vec!["https://form.test".into()];
    let steps: Vec<Step> = serde_json::from_value(json!([
        {"verb": "fill", "target": {"text": "Name"}, "value": "Ada"},
        {"verb": "fill", "target": {"text": "Email"}, "value": "ada@example.org"}
    ])).unwrap();
    let reps = eng.run_web_batch(0, 0, &steps);
    assert_eq!(drv.fills, 1);
    assert_eq!(reps.len(), 2);
    assert_eq!(reps[1].escalation.as_ref().unwrap().reason, Reason::UserStopped);
}

#[test]
fn web_batch_halts_with_user_steer_instead_of_dropping_it() {
    struct SteerOnFillDriver {
        fills: usize,
        steered: bool,
    }
    impl act::Driver for SteerOnFillDriver {
        fn call(&mut self, tool: &str, args: Value, _: u64) -> Result<ToolOutput, ClientError> {
            match tool {
                "snapshot" => Ok(ToolOutput { text: "- textbox \"Name\" [ref=e1]\n- textbox \"Email\" [ref=e2]\n".into(), structured: None, is_error: false }),
                "fill" => {
                    self.fills += 1;
                    self.steered = true;
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"filled": [{"target": "x"}], "url": "https://form.test/"})), is_error: false })
                }
                "eval" => {
                    let expr = args["expression"].as_str().unwrap_or_default();
                    let val = if expr.contains("window.__pertinaxCtrl") {
                        let s = if self.steered { json!("pick regional store") } else { json!(null) };
                        self.steered = false;
                        json!({"paused": false, "auto_paused": false, "stopped": false, "steer": s, "human_actions": []})
                    } else if expr.contains("location.href") { json!("https://form.test/") }
                    else if expr.contains("requestAnimationFrame") || expr.contains("frames") { json!({"visible": true, "frames": true, "disabled": false, "inert": false}) }
                    else if expr.contains("autocomplete") { json!({"type": "text", "autocomplete": "", "name": "f", "id": "", "label": "", "role": "textbox", "form_method": "", "form_action": ""}) }
                    else { json!(null) };
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": val})), is_error: false })
                }
                _ => Ok(ToolOutput { text: String::new(), structured: Some(json!({})), is_error: false }),
            }
        }
    }
    let mut drv = SteerOnFillDriver { fills: 0, steered: false };
    let mut pk = BatchMockPicker(0);
    let mut eng = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin());
    eng.tab = "1".into();
    eng.url = Some("https://form.test/".into());
    eng.auto_accept = true;
    eng.overlay = true;
    eng.allow_origins = vec!["https://form.test".into()];
    let steps: Vec<Step> = serde_json::from_value(json!([
        {"verb": "fill", "target": {"text": "Name"}, "value": "Ada"},
        {"verb": "fill", "target": {"text": "Email"}, "value": "ada@example.org"}
    ])).unwrap();
    let reps = eng.run_web_batch(0, 0, &steps);
    assert_eq!(drv.fills, 1);
    assert_eq!(reps.len(), 2);
    let esc = reps[1].escalation.as_ref().unwrap();
    assert_eq!(esc.reason, Reason::UserSteer);
    assert_eq!(esc.detail.as_deref(), Some("pick regional store"));
}
