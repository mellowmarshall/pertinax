use super::super::act::Driver;
use super::script::{ACTING_JS, CLEAR_JS, POLL_JS, RENDER_JS, STATUS_JS, TRAIL_CLEAR_JS, TRAIL_READ_JS, TRAIL_WRITE_JS};
use super::{OverlayState, TrailState, TrailStep, scrub_text};
use serde_json::{Value, json};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HumanAction {
    pub verb: String,
    pub role: String,
    pub name: String,
    pub ancestor: String,
    pub ts_ms: u64,
}

impl HumanAction {
    pub fn display_label(&self) -> String {
        let name = scrub_text(&self.name, None, 36);
        match (self.verb.as_str(), name.is_empty()) {
            ("click", false) => format!("You: Click \"{name}\""),
            ("click", true) => format!("You: Click {}", self.role),
            ("fill", false) => format!("You: Fill {name}"),
            ("fill", true) => "You: Fill field".into(),
            ("select", false) => format!("You: Select \"{name}\""),
            ("select", true) => "You: Select option".into(),
            (v, false) => format!("You: {v} {name}"),
            (v, true) => format!("You: {v}"),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ControlPoll {
    pub paused: bool,
    pub auto_paused: bool,
    pub stopped: bool,
    pub steer: Option<String>,
    pub human_actions: Vec<HumanAction>,
    pub idle_ms: Option<u64>,
    pub full_auto: Option<bool>,
    pub focus_mode: Option<bool>,
    pub natural_input: Option<bool>,
    pub confirm_decision: Option<bool>,
}

pub fn set_acting(d: &mut dyn Driver, tab: &str, acting: bool) {
    super::spotlight::set_acting_flag(d, tab, acting);
    if super::panel::enabled() {
        return;
    }
    let _ = d.call("eval", json!({"tab": tab, "arg": acting, "expression": ACTING_JS}), 2_000);
}

pub fn poll_control(d: &mut dyn Driver, tab: &str) -> Result<ControlPoll, String> {
    if super::panel::is_stopped() {
        return Ok(ControlPoll { stopped: true, ..ControlPoll::default() });
    }
    if super::panel::enabled() {
        let mut p = super::panel::poll().unwrap_or_default();
        if let Some(h) = super::spotlight::poll_human_input(d, tab) {
            if !h.human_actions.is_empty() {
                p.human_actions.extend(h.human_actions);
            }
            if h.auto_paused && !p.stopped {
                p.paused = true;
                p.auto_paused = true;
            }
            p.idle_ms = h.idle_ms;
        }
        return Ok(p);
    }
    let out = d
        .call("eval", json!({"tab": tab, "expression": POLL_JS}), 2_000)
        .map_err(|e| e.to_string())?;
    if out.is_error {
        return Err(out.text);
    }
    let Some(v) = out.structured.as_ref().and_then(|s| s.get("value")) else {
        return Ok(ControlPoll::default());
    };
    let paused = v["paused"].as_bool().unwrap_or(false);
    let auto_paused = v["auto_paused"].as_bool().unwrap_or(false);
    let stopped = v["stopped"].as_bool().unwrap_or(false);
    let idle_ms = v["idle_ms"].as_u64();
    let steer = v.get("steer").and_then(|s| {
        if s.is_null() {
            return None;
        }
        let text = s.as_str().or_else(|| s["text"].as_str())?.trim().to_string();
        (!text.is_empty()).then_some(text)
    });
    let human_actions = parse_human_actions(v);
    Ok(ControlPoll { paused, auto_paused, stopped, steer, human_actions, idle_ms, ..ControlPoll::default() })
}

pub(super) fn parse_human_actions(v: &Value) -> Vec<HumanAction> {
    v.get("human_actions")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|a| {
                    let verb = a["verb"].as_str()?.trim().to_ascii_lowercase();
                    if verb.is_empty() {
                        return None;
                    }
                    Some(HumanAction {
                        verb,
                        role: scrub_text(a["role"].as_str().unwrap_or_default(), None, 32),
                        name: scrub_text(a["name"].as_str().unwrap_or_default(), None, 80),
                        ancestor: scrub_text(a["ancestor"].as_str().unwrap_or_default(), None, 80),
                        ts_ms: a["ts_ms"].as_u64().unwrap_or(0),
                    })
                })
                .take(20)
                .collect()
        })
        .unwrap_or_default()
}

pub fn read_prior_trail(d: &mut dyn Driver, tab: &str) -> Vec<String> {
    if super::panel::enabled() {
        return super::panel::read_prior_trail().unwrap_or_default();
    }
    let Ok(out) = d.call("eval", json!({"tab": tab, "expression": TRAIL_READ_JS}), 2_000) else {
        return Vec::new();
    };
    if out.is_error {
        return Vec::new();
    }
    out.structured
        .as_ref()
        .and_then(|s| s.get("value"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| scrub_text(s, None, 64)))
                .filter(|s| !s.is_empty())
                .take(30)
                .collect()
        })
        .unwrap_or_default()
}

pub fn write_prior_trail(d: &mut dyn Driver, tab: &str, labels: &[String]) {
    let capped: Vec<String> = labels.iter().rev().take(30).collect::<Vec<_>>().into_iter().rev().cloned().collect();
    if super::panel::enabled() {
        let _ = super::panel::write_prior_trail(&capped);
        return;
    }
    let _ = d.call("eval", json!({"tab": tab, "arg": capped, "expression": TRAIL_WRITE_JS}), 2_000);
}

pub fn clear_prior_trail(d: &mut dyn Driver, tab: &str) {
    if super::panel::enabled() {
        let _ = super::panel::clear_ctrl(true);
        return;
    }
    let _ = d.call("eval", json!({"tab": tab, "expression": TRAIL_CLEAR_JS}), 2_000);
}

pub fn set_status(
    d: &mut dyn Driver,
    tab: &str,
    status: &str,
    text: Option<&str>,
    active_step: Option<&str>,
) -> Result<(), String> {
    if super::panel::enabled() {
        let clean_text = text.map(|t| scrub_text(t, None, 280));
        let clean_step = active_step.map(|s| scrub_text(s, None, 64));
        return if super::panel::send_status(status, clean_text.as_deref(), clean_step.as_deref()) {
            Ok(())
        } else {
            Err("panel unavailable".into())
        };
    }
    if status == "clear" {
        let out = d.call("eval", json!({"tab": tab, "expression": CLEAR_JS}), 2_000).map_err(|e| e.to_string())?;
        if out.is_error {
            return Err(out.text);
        }
        return Ok(());
    }
    let clean_text = text.map(|t| scrub_text(t, None, 280));
    let clean_step = active_step.map(|s| scrub_text(s, None, 64));
    let arg = json!({
        "status": status,
        "llm_text": clean_text,
        "active_step": clean_step,
    });
    let out = d
        .call("eval", json!({"tab": tab, "arg": arg, "expression": STATUS_JS}), 2_000)
        .map_err(|e| e.to_string())?;
    if out.is_error {
        return Err(out.text);
    }
    let updated = out
        .structured
        .as_ref()
        .and_then(|s| s.get("value"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if !updated {
        let prior = read_prior_trail(d, tab);
        let mut steps: Vec<TrailStep> = prior
            .into_iter()
            .map(|label| TrailStep { label, state: TrailState::Done })
            .collect();
        let active_index = steps.len();
        let st = match status {
            "planning" => TrailState::Pending,
            "thinking" => TrailState::Thinking,
            "paused" => TrailState::Paused,
            "done" => TrailState::Done,
            "confirm" => TrailState::Confirm,
            "failed" => TrailState::Failed,
            "stopped" => TrailState::Stopped,
            _ => TrailState::Active,
        };
        if let Some(label) = clean_step {
            steps.push(TrailStep { label, state: st });
        } else if !steps.is_empty() {
            let last = steps.len() - 1;
            steps[last].state = st;
        } else {
            steps.push(TrailStep { label: if status == "planning" { "Planning".to_string() } else { status.to_string() }, state: st });
        }
        let state = OverlayState {
            steps,
            active_index: active_index.min(100),
            status: status.to_string(),
            llm_text: clean_text,
            steer_error: None,
            target_rect: None,
            target_ref: None,
            target_prob: None,
            run_id: None,
            task: None,
            viewport_h: None,
        };
        let payload = serde_json::to_value(&state).unwrap_or(Value::Null);
        let r = d
            .call("eval", json!({"tab": tab, "arg": payload, "expression": RENDER_JS}), 2_000)
            .map_err(|e| e.to_string())?;
        if r.is_error {
            return Err(r.text);
        }
    }
    Ok(())
}
