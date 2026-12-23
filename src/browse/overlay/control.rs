use super::super::act::Driver;
use super::script::{CLEAR_JS, POLL_JS, RENDER_JS, STATUS_JS, TRAIL_CLEAR_JS, TRAIL_READ_JS, TRAIL_WRITE_JS};
use super::{OverlayState, TrailState, TrailStep, scrub_text};
use serde_json::{Value, json};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SteerMode {
    Llm,
    Step,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SteerCommand {
    pub mode: SteerMode,
    pub text: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ControlPoll {
    pub paused: bool,
    pub stopped: bool,
    pub steer: Option<SteerCommand>,
}

pub fn poll_control(d: &mut dyn Driver, tab: &str) -> Result<ControlPoll, String> {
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
    let stopped = v["stopped"].as_bool().unwrap_or(false);
    let steer = v.get("steer").and_then(|s| {
        if s.is_null() {
            return None;
        }
        let text = s["text"].as_str()?.trim().to_string();
        if text.is_empty() {
            return None;
        }
        let mode = match s["mode"].as_str() {
            Some("step") => SteerMode::Step,
            _ => SteerMode::Llm,
        };
        Some(SteerCommand { mode, text })
    });
    Ok(ControlPoll { paused, stopped, steer })
}

pub fn read_prior_trail(d: &mut dyn Driver, tab: &str) -> Vec<String> {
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
    let capped: Vec<&str> = labels.iter().rev().take(30).collect::<Vec<_>>().into_iter().rev().map(String::as_str).collect();
    let _ = d.call("eval", json!({"tab": tab, "arg": capped, "expression": TRAIL_WRITE_JS}), 2_000);
}

pub fn clear_prior_trail(d: &mut dyn Driver, tab: &str) {
    let _ = d.call("eval", json!({"tab": tab, "expression": TRAIL_CLEAR_JS}), 2_000);
}

pub fn set_status(
    d: &mut dyn Driver,
    tab: &str,
    status: &str,
    text: Option<&str>,
    active_step: Option<&str>,
) -> Result<(), String> {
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
            "thinking" => TrailState::Thinking,
            "paused" => TrailState::Paused,
            "done" => TrailState::Done,
            "confirm" => TrailState::Confirm,
            "stopped" => TrailState::Stopped,
            _ => TrailState::Active,
        };
        if let Some(label) = clean_step {
            steps.push(TrailStep { label, state: st });
        } else if !steps.is_empty() {
            let last = steps.len() - 1;
            steps[last].state = st;
        } else {
            steps.push(TrailStep { label: status.to_string(), state: st });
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
