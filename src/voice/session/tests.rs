use super::*;
use crate::browse::client::{ClientError, ToolOutput};
use crate::dom::candidates::Candidate;
use crate::grammar::step::{TargetSpec, ValueSpec};
use crate::pick::wire::{PickResponse, Picker};
use crate::run::escalate::Reason;
use serde_json::json;
use std::collections::VecDeque;

struct VoiceTestDriver {
    polls: VecDeque<Value>,
    tools: Vec<String>,
    clicked: bool,
    saw_overlay_paint: bool,
    saw_control_poll: bool,
}

impl Driver for VoiceTestDriver {
    fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
        self.tools.push(tool.into());
        let ok = |v: Value| Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": v})), is_error: false });
        let expr = args["expression"].as_str().unwrap_or_default();
        match tool {
            "eval" if expr.contains("human_actions") => {
                self.saw_control_poll = true;
                let v = self
                    .polls
                    .pop_front()
                    .unwrap_or_else(|| json!({"paused": false, "auto_paused": false, "stopped": false, "steer": null, "human_actions": [], "idle_ms": null}));
                ok(v)
            }
            "eval" if expr.contains("location.href") => ok(json!(if self.clicked { "https://app.test/pricing" } else { "https://app.test/chat" })),
            "eval" => {
                if expr.contains("__pertinax_overlay_root") {
                    self.saw_overlay_paint = true;
                }
                ok(json!(true))
            }
            "snapshot" => {
                let text = if self.clicked {
                    "- heading \"Plans\" [ref=e9]\n- button \"Close\" [ref=e10]\n"
                } else {
                    "- link \"Pricing\" [ref=e2]\n- button \"Refresh\" [ref=e3]\n"
                };
                Ok(ToolOutput { text: text.into(), structured: None, is_error: false })
            }
            "click" => {
                self.clicked = true;
                Ok(ToolOutput { text: String::new(), structured: Some(json!({"url": "https://app.test/pricing"})), is_error: false })
            }
            "fill" | "press" => ok(json!(true)),
            other => Err(ClientError::Protocol(format!("unexpected tool {other}"))),
        }
    }
}

struct PricingPicker;

impl Picker for PricingPicker {
    fn pick(&mut self, _query: &str, cands: &[Candidate]) -> Result<PickResponse, String> {
        let logits = cands.iter().map(|c| if c.name == "Pricing" { 3.0 } else { -4.0 }).collect();
        Ok(PickResponse { scores: Vec::new(), logits, abstention: None, model: "fake".into(), latency_ms: Some(1.0) })
    }

    fn name(&self) -> String {
        "socket:fake".into()
    }
}

fn test_session(use_panel: bool) -> VoiceSession {
    VoiceSession {
        cfg: VoiceConfig {
            use_panel,
            foreground: true,
            close_owned: false,
            allow_origins: vec!["https://app.test".into()],
            fallback_url: None,
            fallback_model: "local".into(),
            fallback_cmd: None,
            stt_bin: None,
            stt_lib: None,
            stt_model: None,
            threads: None,
            silence_ms: None,
        },
        ledger: None,
        browse: None,
        desktop: None,
        last_tab: None,
        owned_tabs: Vec::new(),
        last_web_window_id: None,
        last_desktop: None,
        last_disambig: None,
        last_focused_hit: None,
        watch: WatchHook::new(),
    }
}

fn two_step_voice_plan(session: &VoiceSession) -> Plan {
    let steps = vec![
        Step {
            verb: Verb::Click,
            surface: Surface::Auto,
            app: None,
            target: Some(TargetSpec::Query { text: "Pricing".into(), role: Some("link".into()), within: None }),
            value: None,
            expect: None,
            timeout_ms: None,
            confirmed: false,
        },
        Step {
            verb: Verb::Press,
            surface: Surface::Auto,
            app: None,
            target: None,
            value: Some(ValueSpec::Literal("Escape".into())),
            expect: None,
            timeout_ms: None,
            confirmed: false,
        },
    ];
    session.base_plan_for(&ActiveTarget::Web { tab: "1".into(), window_id: None, geom: None }, steps, "Open Pricing")
}

#[test]
fn voice_zero_hold_plan_runs_two_steps_with_overlay_and_respects_stop() {
    let session = test_session(true);
    let plan = two_step_voice_plan(&session);
    assert!(plan.overlay);
    assert_eq!(plan.overlay_hold_ms, Some(0));

    let mut driver = VoiceTestDriver { polls: VecDeque::new(), tools: Vec::new(), clicked: false, saw_overlay_paint: false, saw_control_poll: false };
    let mut picker = PricingPicker;
    let rep = Engine::new(&mut driver, &mut picker, &NoHint, None, Policy::builtin()).run(&plan);
    assert_eq!((rep.completed, rep.halted_at), (2, None), "{rep:?}");
    assert!(driver.saw_overlay_paint);
    assert!(driver.saw_control_poll);
    assert!(driver.tools.iter().any(|t| t == "click"));
    assert!(driver.tools.iter().any(|t| t == "press"));

    let mut stop_driver = VoiceTestDriver {
        polls: VecDeque::from([json!({"paused": false, "auto_paused": false, "stopped": true, "steer": null, "human_actions": [], "idle_ms": null})]),
        tools: Vec::new(),
        clicked: false,
        saw_overlay_paint: false,
        saw_control_poll: false,
    };
    let mut picker2 = PricingPicker;
    let stop_rep = Engine::new(&mut stop_driver, &mut picker2, &NoHint, None, Policy::builtin()).run(&plan);
    assert_eq!((stop_rep.completed, stop_rep.halted_at), (0, Some(0)), "{stop_rep:?}");
    assert_eq!(stop_rep.steps[0].escalation.as_ref().map(|e| e.reason), Some(Reason::UserStopped));
    assert!(!stop_driver.tools.iter().any(|t| t == "click" || t == "press"));

    let no_overlay_plan = two_step_voice_plan(&test_session(false));
    assert!(!no_overlay_plan.overlay);
    let mut no_ov_driver = VoiceTestDriver { polls: VecDeque::new(), tools: Vec::new(), clicked: false, saw_overlay_paint: false, saw_control_poll: false };
    let mut picker3 = PricingPicker;
    let no_ov_rep = Engine::new(&mut no_ov_driver, &mut picker3, &NoHint, None, Policy::builtin()).run(&no_overlay_plan);
    assert_eq!((no_ov_rep.completed, no_ov_rep.halted_at), (2, None), "{no_ov_rep:?}");
    assert!(!no_ov_driver.saw_overlay_paint);
    assert!(!no_ov_driver.saw_control_poll);
}
