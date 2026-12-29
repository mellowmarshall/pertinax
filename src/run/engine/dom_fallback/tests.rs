use super::*;
use crate::browse::act;
use crate::run::engine::dom_fallback::hidden_probe::should_wait_hidden;
use serde_json::json;
use crate::browse::client::{ClientError, ToolOutput};
use crate::dom::candidates::Candidate;
use crate::grammar::step::Plan;
use crate::handoff::packet::NoHint;
use crate::pick::policy::Policy;
use crate::pick::wire::{PickResponse, Picker};
use serde_json::Value;

struct EmptyPicker;
impl Picker for EmptyPicker {
    fn pick(&mut self, _: &str, _: &[Candidate]) -> Result<PickResponse, String> {
        Ok(PickResponse { scores: vec![0.01], logits: vec![-4.0], abstention: Some(0.9), model: "mock".into(), latency_ms: Some(1.0) })
    }
    fn name(&self) -> String { "mock".into() }
}

struct AriaOmittedTab {
    clicked: bool,
    label: &'static str,
}
impl act::Driver for AriaOmittedTab {
    fn call(&mut self, tool: &str, args: Value, _: u64) -> Result<ToolOutput, ClientError> {
        let expr = args["expression"].as_str().unwrap_or_default();
        match tool {
            "snapshot" => Ok(ToolOutput {
                text: if self.clicked { "- heading \"Find a Location\" [level=1]\n".into() } else { "- heading \"Start your request\" [level=1]\n".into() },
                structured: None,
                is_error: false,
            }),
            "eval" if expr.contains("FIND_DOM_CLICKABLE") || expr.contains("elementFromPoint") => Ok(ToolOutput {
                text: String::new(),
                structured: Some(json!({"value": {
                    "text": self.label,
                    "tag": "a",
                    "role": "",
                    "ancestor": "Start your request",
                    "pos": {"vx": 1000.0, "vy": 550.0, "vw": 1600.0, "vh": 900.0, "w": 200.0, "h": 28.0, "outer_w": 1600.0}
                }})),
                is_error: false,
            }),
            "eval" if expr.contains("e.click()") => {
                self.clicked = true;
                Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false })
            }
            "eval" if expr.contains("location.href") => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": "https://order.shop.example.com/en-us/pickup/"})), is_error: false }),
            _ => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false }),
        }
    }
}

#[test]
fn aria_omitted_anchor_clicks_via_dom_fallback() {
    let mut drv = AriaOmittedTab { clicked: false, label: "Change Location" };
    let mut pk = EmptyPicker;
    let p: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["*"],
        "steps": [{"verb": "click", "target": {"text": "Change Location"}}]
    })).unwrap();
    let r = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin()).run(&p);
    assert_eq!((r.completed, r.halted_at), (1, None), "{r:?}");
    assert_eq!(r.steps[0].outcome, Some(Outcome::Changed));
    assert_eq!(r.steps[0].readback.as_ref().and_then(|rb| rb.activation), Some("dom_text_fallback"));
}

#[test]
fn confirm_gated_dom_fallback_still_halts_when_unconfirmed() {
    let mut drv = AriaOmittedTab { clicked: false, label: "Place Order" };
    let mut pk = EmptyPicker;
    let p: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["*"],
        "steps": [{"verb": "click", "target": {"text": "Place Order"}}]
    })).unwrap();
    let r = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin()).run(&p);
    assert_eq!(r.halted_at, Some(0));
    assert!(!drv.clicked);
    assert_eq!(r.steps[0].escalation.as_ref().map(|e| e.reason), Some(Reason::ConfirmRequired));
}

struct HiddenOrErrorRefDriver {
    probe_hidden: bool,
    has_visible_match: bool,
    click_calls: usize,
    spotlight_calls: usize,
    clicked_fallback: bool,
}
impl act::Driver for HiddenOrErrorRefDriver {
    fn call(&mut self, tool: &str, args: Value, _: u64) -> Result<ToolOutput, ClientError> {
        let expr = args["expression"].as_str().unwrap_or_default();
        match tool {
            "snapshot" => Ok(ToolOutput {
                text: if self.clicked_fallback {
                    "- heading \"Email Routing\" [level=1]\n".into()
                } else {
                    "- link \"Email Routing\" [ref=e5]\n".into()
                },
                structured: None,
                is_error: false,
            }),
            "click" => {
                self.click_calls += 1;
                Ok(ToolOutput { text: "element click intercepted".into(), structured: None, is_error: true })
            }
            "eval" if expr.contains("e.click()") => {
                self.clicked_fallback = true;
                Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false })
            }
            "eval" if expr.contains("window.__pertinaxDomFallbackEl = pick.el") => {
                let val = if self.has_visible_match {
                    json!({
                        "text": "Email Routing",
                        "tag": "a",
                        "role": "link",
                        "ancestor": "Email Service",
                        "pos": {"vx": 120.0, "vy": 260.0, "vw": 1600.0, "vh": 900.0, "w": 160.0, "h": 28.0, "outer_w": 1600.0}
                    })
                } else {
                    Value::Null
                };
                Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": val})), is_error: false })
            }
            "eval" if expr.contains("__pertinax_spotlight_root") => {
                self.spotlight_calls += 1;
                Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false })
            }
            "eval" if self.probe_hidden && args.get("ref").is_some() => Ok(ToolOutput {
                text: "Ref e5 (link \"Email Routing\") is hidden (waited 350 ms for it to become visible)".into(),
                structured: None,
                is_error: true,
            }),
            "eval" if expr.contains("location.href") => Ok(ToolOutput {
                text: String::new(),
                structured: Some(json!({"value": "https://dash.cloudflare.com/email-service"})),
                is_error: false,
            }),
            _ => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false }),
        }
    }
}

struct PickFirst;
impl Picker for PickFirst {
    fn pick(&mut self, _: &str, _: &[Candidate]) -> Result<PickResponse, String> {
        Ok(PickResponse { scores: vec![0.99], logits: vec![5.0], abstention: Some(0.005), model: "mock".into(), latency_ms: Some(1.0) })
    }
    fn name(&self) -> String { "mock".into() }
}

#[test]
fn hidden_ref_skips_click_and_falls_back_to_visible_match_immediately() {
    let mut drv = HiddenOrErrorRefDriver { probe_hidden: true, has_visible_match: true, click_calls: 0, spotlight_calls: 0, clicked_fallback: false };
    let mut pk = PickFirst;
    let p: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["*"],
        "steps": [{"verb": "click", "target": {"role": "link", "text": "Email Routing"}}]
    })).unwrap();
    let r = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin()).run(&p);
    assert_eq!((r.completed, r.halted_at), (1, None), "{r:?}");
    assert_eq!(drv.click_calls, 0);
    assert_eq!(drv.spotlight_calls, 0);
    assert!(drv.clicked_fallback);
    assert_eq!(r.steps[0].readback.as_ref().and_then(|rb| rb.activation), Some("dom_text_fallback"));
}

#[test]
fn transient_hidden_probe_waits_for_dom_mutation_and_clicks_when_visible() {
    struct AnimatedMenuTab {
        probes: usize,
        mutated: bool,
        clicked: bool,
    }
    impl act::Driver for AnimatedMenuTab {
        fn call(&mut self, tool: &str, args: Value, _: u64) -> Result<ToolOutput, ClientError> {
            let expr = args["expression"].as_str().unwrap_or_default();
            match tool {
                "snapshot" => Ok(ToolOutput {
                    text: if self.clicked { "- status \"Muted\"\n".into() } else { "- menuitem \"Mute\" [ref=e5]\n".into() },
                    structured: None,
                    is_error: false,
                }),
                "eval" if expr.contains("MutationObserver") => {
                    self.mutated = true;
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false })
                }
                "eval" if expr.contains("needs_trusted") => {
                    self.probes += 1;
                    Ok(ToolOutput {
                        text: String::new(),
                        structured: Some(json!({"value": {
                            "connected": true, "visible": self.mutated, "enabled": true,
                            "uncovered": true, "stable": true, "frames": true, "needs_trusted": false
                        }})),
                        is_error: false,
                    })
                }
                "eval" if expr.contains("e.click()") => {
                    self.clicked = true;
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": {"res": "done", "url": "https://x.com/home"}})), is_error: false })
                }
                "eval" if expr == "location.href" => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": "https://x.com/home"})), is_error: false }),
                _ => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false }),
            }
        }
    }
    assert!(should_wait_hidden("target is hidden"));
    assert!(should_wait_hidden("Ref e5 (button \"Awaited approval\") is hidden"));
    assert!(!should_wait_hidden("Ref e5 is hidden (waited 350 ms for it to become visible)"));
    let mut drv = AnimatedMenuTab { probes: 0, mutated: false, clicked: false };
    let mut pk = PickFirst;
    let p: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["*"],
        "steps": [{"verb": "click", "target": {"role": "menuitem", "text": "Mute"}}]
    })).unwrap();
    let r = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin()).run(&p);
    assert_eq!((r.completed, r.halted_at), (1, None), "{r:?}");
    assert_eq!(drv.probes, 2);
    assert!(drv.mutated && drv.clicked);
}

#[test]
fn hidden_ref_without_visible_match_fails_fast_with_clear_detail() {
    let mut drv = HiddenOrErrorRefDriver { probe_hidden: true, has_visible_match: false, click_calls: 0, spotlight_calls: 0, clicked_fallback: false };
    let mut pk = PickFirst;
    let p: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["*"],
        "steps": [{"verb": "click", "target": {"role": "link", "text": "Email Routing"}}]
    })).unwrap();
    let r = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin()).run(&p);
    assert_eq!(r.halted_at, Some(0));
    assert_eq!(drv.click_calls, 0);
    let esc = r.steps[0].escalation.as_ref().unwrap();
    assert_eq!(esc.reason, Reason::ToolError);
    assert!(esc.detail.as_deref().unwrap_or_default().to_ascii_lowercase().contains("hidden"), "{esc:?}");
}

#[test]
fn click_tool_error_immediately_runs_query_click_fallback() {
    let mut drv = HiddenOrErrorRefDriver { probe_hidden: false, has_visible_match: true, click_calls: 0, spotlight_calls: 0, clicked_fallback: false };
    let mut pk = PickFirst;
    let p: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["*"],
        "steps": [{"verb": "click", "target": {"role": "link", "text": "Email Routing"}}]
    })).unwrap();
    let r = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin()).run(&p);
    assert_eq!((r.completed, r.halted_at), (1, None), "{r:?}");
    assert_eq!(drv.click_calls, 1);
    assert!(drv.clicked_fallback);
    assert_eq!(r.steps[0].readback.as_ref().and_then(|rb| rb.activation), Some("dom_text_fallback"));
}

#[test]
fn css_transition_timeout_reprobes_once_and_clicks_when_visible() {
    struct CssFadeTab {
        waits: usize,
        probes: usize,
        clicked: bool,
    }
    impl act::Driver for CssFadeTab {
        fn call(&mut self, tool: &str, args: Value, _: u64) -> Result<ToolOutput, ClientError> {
            let expr = args["expression"].as_str().unwrap_or_default();
            match tool {
                "snapshot" => Ok(ToolOutput {
                    text: if self.clicked { "- status \"Muted\"\n".into() } else { "- menuitem \"Mute\" [ref=e5]\n".into() },
                    structured: None,
                    is_error: false,
                }),
                "eval" if expr.contains("MutationObserver") => {
                    self.waits += 1;
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": false})), is_error: false })
                }
                "eval" if expr.contains("needs_trusted") => {
                    self.probes += 1;
                    Ok(ToolOutput {
                        text: String::new(),
                        structured: Some(json!({"value": {
                            "connected": true, "visible": self.waits > 0, "enabled": true,
                            "uncovered": true, "stable": true, "frames": true, "needs_trusted": false
                        }})),
                        is_error: false,
                    })
                }
                "eval" if expr.contains("e.click()") => {
                    self.clicked = true;
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": {"res": "done", "url": "https://x.com/home"}})), is_error: false })
                }
                "eval" if expr == "location.href" => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": "https://x.com/home"})), is_error: false }),
                _ => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false }),
            }
        }
    }
    let mut drv = CssFadeTab { waits: 0, probes: 0, clicked: false };
    let mut pk = PickFirst;
    let p: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["*"],
        "steps": [{"verb": "click", "target": {"role": "menuitem", "text": "Mute"}}]
    })).unwrap();
    let r = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin()).run(&p);
    assert_eq!((r.completed, r.halted_at), (1, None), "{r:?}");
    assert_eq!((drv.waits, drv.probes, drv.clicked), (1, 2, true));
}

#[test]
fn hidden_wait_aborts_immediately_when_user_stops() {
    struct StopGuardTab {
        probes: usize,
        waits: usize,
        fallback_clicks: usize,
        stop_guard: Option<crate::browse::overlay::latch::TestLatchGuard>,
    }
    impl act::Driver for StopGuardTab {
        fn call(&mut self, tool: &str, args: Value, _: u64) -> Result<ToolOutput, ClientError> {
            let expr = args["expression"].as_str().unwrap_or_default();
            match tool {
                "snapshot" => Ok(ToolOutput { text: "- menuitem \"Mute\" [ref=e5]\n".into(), structured: None, is_error: false }),
                "eval" if expr.contains("MutationObserver") => {
                    self.waits += 1;
                    self.stop_guard = Some(crate::browse::overlay::latch::TestLatchGuard::stopped());
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": false})), is_error: false })
                }
                "eval" if expr.contains("needs_trusted") => {
                    self.probes += 1;
                    Ok(ToolOutput {
                        text: String::new(),
                        structured: Some(json!({"value": {
                            "connected": true, "visible": false, "enabled": true,
                            "uncovered": true, "stable": true, "frames": true, "needs_trusted": false
                        }})),
                        is_error: false,
                    })
                }
                "eval" if expr.contains("e.click()") => {
                    self.fallback_clicks += 1;
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false })
                }
                "eval" if expr == "location.href" => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": "https://x.com/home"})), is_error: false }),
                _ => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false }),
            }
        }
    }
    let mut drv = StopGuardTab { probes: 0, waits: 0, fallback_clicks: 0, stop_guard: None };
    let mut pk = PickFirst;
    let p: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["*"],
        "steps": [{"verb": "click", "target": {"role": "menuitem", "text": "Mute"}}]
    })).unwrap();
    let r = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin()).run(&p);
    assert_eq!(r.halted_at, Some(0));
    assert_eq!(r.steps[0].escalation.as_ref().map(|e| e.reason), Some(Reason::UserStopped));
    assert_eq!((drv.probes, drv.waits, drv.fallback_clicks), (1, 1, 0));
}

#[test]
fn dom_fallback_checks_stop_and_clears_acting_before_fallback_click() {
    struct ActingStopTab {
        acting_states: Vec<bool>,
        fallback_clicks: usize,
        stop_guard: Option<crate::browse::overlay::latch::TestLatchGuard>,
    }
    impl act::Driver for ActingStopTab {
        fn call(&mut self, tool: &str, args: Value, _: u64) -> Result<ToolOutput, ClientError> {
            let expr = args["expression"].as_str().unwrap_or_default();
            match tool {
                "snapshot" => Ok(ToolOutput { text: "- heading \"Start\" [level=1]\n".into(), structured: None, is_error: false }),
                "eval" if expr.contains("FIND_DOM_CLICKABLE") || expr.contains("elementFromPoint") => Ok(ToolOutput {
                    text: String::new(),
                    structured: Some(json!({"value": {
                        "text": "Change Location",
                        "tag": "a",
                        "role": "",
                        "ancestor": "Start",
                        "pos": {"vx": 100.0, "vy": 100.0, "vw": 1600.0, "vh": 900.0, "w": 160.0, "h": 28.0, "outer_w": 1600.0}
                    }})),
                    is_error: false,
                }),
                "eval" if expr.contains("__pertinaxActing") => {
                    let on = args.get("arg").and_then(Value::as_bool).unwrap_or(false);
                    self.acting_states.push(on);
                    if on && self.stop_guard.is_none() {
                        self.stop_guard = Some(crate::browse::overlay::latch::TestLatchGuard::stopped());
                    }
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false })
                }
                "eval" if expr.contains("e.click()") => {
                    self.fallback_clicks += 1;
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false })
                }
                "eval" if expr == "location.href" => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": "https://example.test/"})), is_error: false }),
                _ => Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false }),
            }
        }
    }
    let mut drv = ActingStopTab { acting_states: Vec::new(), fallback_clicks: 0, stop_guard: None };
    let mut pk = EmptyPicker;
    let p: Plan = serde_json::from_value(json!({
        "tab": "1", "auto_accept": true, "allow_origins": ["*"], "overlay": true,
        "steps": [{"verb": "click", "target": {"text": "Change Location"}}]
    })).unwrap();
    let r = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin()).run(&p);
    assert_eq!(r.halted_at, Some(0));
    assert_eq!(r.steps[0].escalation.as_ref().map(|e| e.reason), Some(Reason::UserStopped));
    assert_eq!(drv.fallback_clicks, 0);
    assert_eq!(drv.acting_states.last().copied(), Some(false));
}
