pub mod control;
pub mod latch;
pub mod panel;
pub mod panel_proc;
pub mod prefs;
mod script;
pub mod spotlight;

pub use control::{
    ControlPoll, HumanAction, clear_prior_trail, poll_control, read_prior_trail, set_acting, set_status, write_prior_trail,
};

use super::act::Driver;
use crate::grammar::step::{Step, TargetSpec, ValueSpec, Verb};
use script::{CLEAR_JS, RECT_PROBE, RENDER_JS};
use serde::Serialize;
use serde_json::{Value, json};

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TrailState {
    Pending,
    Active,
    Done,
    Thinking,
    Paused,
    Confirm,
    Failed,
    Stopped,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TrailStep {
    pub label: String,
    pub state: TrailState,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OverlayState {
    pub steps: Vec<TrailStep>,
    pub active_index: usize,
    pub status: String,
    pub llm_text: Option<String>,
    pub steer_error: Option<String>,
    pub target_rect: Option<Rect>,
    pub target_ref: Option<String>,
    pub target_prob: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub viewport_h: Option<f64>,
}

pub fn scrub_text(s: &str, secret: Option<&str>, max_chars: usize) -> String {
    let mut cleaned = match secret.filter(|v| !v.is_empty()) {
        Some(v) => s.replace(v, "[redacted]"),
        None => s.to_string(),
    };
    cleaned = cleaned.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    let trimmed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let count = trimmed.chars().count();
    if count <= max_chars {
        return trimmed;
    }
    let head: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{head}…")
}

pub fn clean_aria_label(raw: &str, max_chars: usize) -> String {
    let mut s = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let lower = s.to_ascii_lowercase();
    for marker in [" select this radio button", " select this checkbox", " press enter to", " click to"] {
        if let Some(idx) = lower.find(marker)
            && idx > 0
        {
            s.truncate(idx);
            break;
        }
    }
    let trimmed = s.trim();
    let lower2 = trimmed.to_ascii_lowercase();
    if let Some(idx) = lower2.find("exterior swatch").or_else(|| lower2.find("interior swatch")) {
        let kind = if lower2[idx..].starts_with("exterior") { "Exterior" } else { "Interior" };
        let rest = trimmed[idx + "exterior swatch".len()..].trim_start_matches([' ', '-', '–', '—', ':']);
        if !rest.is_empty() {
            return scrub_text(&format!("{kind}: {rest}"), None, max_chars);
        }
    }
    let mut out = trimmed.to_string();
    for suffix in [" Unselected", " Selected", " unselected", " selected"] {
        if let Some(head) = out.strip_suffix(suffix)
            && !head.trim().is_empty()
        {
            out = head.trim().to_string();
            break;
        }
    }
    scrub_text(&out, None, max_chars)
}

fn is_raw_ref(s: &str) -> bool {
    s.len() >= 2 && s.starts_with('e') && s[1..].bytes().all(|b| b.is_ascii_digit())
}

pub fn format_step_label(step: &Step, secret: Option<&str>) -> String {
    let raw_target = step.target.as_ref().and_then(|t| match t {
        TargetSpec::Ref(r) if is_raw_ref(r) => None,
        TargetSpec::Ref(r) => Some(scrub_text(r, secret, 24)),
        TargetSpec::Query { text, .. } => Some(clean_aria_label(&scrub_text(text, secret, 80), 40)),
    });
    let quoted_target = step.target.as_ref().and_then(|t| match t {
        TargetSpec::Ref(r) if is_raw_ref(r) => None,
        TargetSpec::Ref(r) => Some(scrub_text(r, secret, 24)),
        TargetSpec::Query { text, .. } => Some(format!("\"{}\"", clean_aria_label(&scrub_text(text, secret, 80), 40))),
    });
    match (step.verb, raw_target, quoted_target) {
        (Verb::Click, _, Some(t)) => format!("Click {t}"),
        (Verb::Click, _, None) => "Click item".into(),
        (Verb::Fill, Some(t), _) => format!("Fill {t}"),
        (Verb::Fill, None, _) => "Fill field".into(),
        (Verb::Select, _, Some(t)) => format!("Select {t}"),
        (Verb::Select, _, None) => "Select option".into(),
        (Verb::Press, Some(t), _) => {
            let k = match &step.value {
                Some(ValueSpec::Literal(k)) => scrub_text(k, secret, 16),
                _ => "key".into(),
            };
            format!("Press {k} on {t}")
        }
        (Verb::Press, None, _) => {
            let k = match &step.value {
                Some(ValueSpec::Literal(k)) => scrub_text(k, secret, 16),
                _ => "key".into(),
            };
            format!("Press {k}")
        }
        (Verb::Scroll, Some(t), _) => format!("Scroll to {t}"),
        (Verb::Scroll, None, _) => match &step.value {
            Some(ValueSpec::Literal(v)) if v.starts_with('-') => "Scroll up".into(),
            Some(ValueSpec::Literal(v)) if v == "top" || v == "bottom" => format!("Scroll {v}"),
            _ => "Scroll down".into(),
        },
        (Verb::Wait, _, _) => "Wait".into(),
        (Verb::AssertUrl, _, _) => "Check URL".into(),
        (Verb::AssertDom, _, _) => "Check page".into(),
        (Verb::LaunchApp, _, _) => format!("Open {}", match &step.value { Some(ValueSpec::Literal(v)) => v.as_str(), _ => "app" }),
        (Verb::FocusApp, _, _) => format!("Focus {}", match &step.value { Some(ValueSpec::Literal(v)) => v.as_str(), _ => "app" }),
        (Verb::OpenUrl, _, _) => "Open URL".into(),
    }
}

pub fn fetch_rect(d: &mut dyn Driver, tab: &str, ref_id: &str) -> Option<Rect> {
    let out = d.call("eval", json!({"tab": tab, "ref": ref_id, "expression": RECT_PROBE, "timeout": 1_000}), 2_000).ok()?;
    if out.is_error {
        return None;
    }
    let v = out.structured.as_ref()?.get("value")?;
    if v.is_null() {
        return None;
    }
    let (x, y, w, h) = (v["x"].as_f64()?, v["y"].as_f64()?, v["w"].as_f64()?, v["h"].as_f64()?);
    ([x, y, w, h].iter().all(|n| n.is_finite()) && w > 1.0 && h > 1.0).then_some(Rect { x, y, w, h })
}

pub fn paint_trail(d: &mut dyn Driver, tab: &str, state: &OverlayState, show_spot: bool, sync_top: bool, cached_vh: Option<f64>) -> Option<f64> {
    if panel::enabled() {
        let clear_spot = state.target_ref.is_none() || matches!(state.status.as_str(), "done" | "stopped" | "paused" | "takeover");
        let vh = if sync_top || clear_spot {
            spotlight::sync_top_frame(d, tab, clear_spot).or(cached_vh)
        } else {
            cached_vh
        };
        let mut with_vh = state.clone();
        if vh.is_some() {
            with_vh.viewport_h = vh;
        }
        let _ = panel::send_state(&with_vh);
        if show_spot
            && !clear_spot
            && let Some(ref_id) = state.target_ref.as_deref()
        {
            spotlight::paint_spotlight_ref(d, tab, ref_id, &state.status, false, state.status == "confirm", false);
        }
        return vh;
    }
    let arg: Value = serde_json::to_value(state).unwrap_or(Value::Null);
    let _ = d.call("eval", json!({"tab": tab, "arg": arg, "expression": RENDER_JS}), 2_000);
    cached_vh
}

pub fn clear(d: &mut dyn Driver, tab: &str) {
    if panel::enabled() {
        let _ = panel::clear_ctrl(false);
        spotlight::clear_spotlight(d, tab);
        return;
    }
    let _ = d.call("eval", json!({"tab": tab, "expression": CLEAR_JS}), 2_000);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::browse::client::{ClientError, ToolOutput};

    struct MockDriver {
        calls: Vec<(String, Value)>,
    }

    impl Driver for MockDriver {
        fn call(&mut self, tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            self.calls.push((tool.into(), args.clone()));
            if args.get("ref").is_some() {
                return Ok(ToolOutput {
                    text: String::new(),
                    structured: Some(json!({"value": {"x": 10.0, "y": 20.0, "w": 80.0, "h": 30.0}})),
                    is_error: false,
                });
            }
            Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": true})), is_error: false })
        }
    }

    #[test]
    fn scrub_redacts_strips_controls_and_truncates() {
        assert_eq!(scrub_text("tok=s3cr3t\nok\nnext", Some("s3cr3t"), 40), "tok=[redacted] ok next");
        assert_eq!(scrub_text("abcdefghij", None, 5), "abcd…");
        assert_eq!(clean_aria_label("Standard Plan Select this radio button if standard", 40), "Standard Plan");
        assert_eq!(clean_aria_label("2026 Model A Exterior Swatch – Crimson Metallic", 48), "Exterior: Crimson Metallic");
        assert_eq!(clean_aria_label("Trim B Standard Unselected", 40), "Trim B Standard");
    }

    #[test]
    fn format_step_label_hides_fill_values_and_secrets() {
        let fill = Step {
            verb: Verb::Fill,
            surface: crate::grammar::step::Surface::Auto,
            app: None,
            target: Some(TargetSpec::Query { text: "Email".into(), role: None, within: None }),
            value: Some(ValueSpec::Literal("secret@example.com".into())),
            expect: None,
            timeout_ms: None,
            confirmed: false,
        };
        let label = format_step_label(&fill, Some("secret@example.com"));
        assert_eq!(label, "Fill Email");
        assert!(!label.contains("secret@example.com"));

        let click = Step {
            verb: Verb::Click,
            surface: crate::grammar::step::Surface::Auto,
            app: None,
            target: Some(TargetSpec::Query { text: "Submit".into(), role: None, within: None }),
            value: None,
            expect: None,
            timeout_ms: None,
            confirmed: false,
        };
        assert_eq!(format_step_label(&click, None), "Click \"Submit\"");

        let press_ref = Step {
            verb: Verb::Press,
            surface: crate::grammar::step::Surface::Auto,
            app: None,
            target: Some(TargetSpec::Ref("e330".into())),
            value: Some(ValueSpec::Literal("Enter".into())),
            expect: None,
            timeout_ms: None,
            confirmed: false,
        };
        assert_eq!(format_step_label(&press_ref, None), "Press Enter");
        let click_ref = Step { verb: Verb::Click, target: Some(TargetSpec::Ref("e120".into())), value: None, ..press_ref };
        assert_eq!(format_step_label(&click_ref, None), "Click item");
    }

    #[test]
    fn paint_trail_uses_closed_shadow_dom_and_fetches_rect() {
        let mut d = MockDriver { calls: Vec::new() };
        let rect = fetch_rect(&mut d, "7", "e1");
        assert_eq!(rect.as_ref().unwrap().w, 80.0);
        let state = OverlayState {
            steps: vec![
                TrailStep { label: "Fill \"Name\"".into(), state: TrailState::Done },
                TrailStep { label: "Click \"Submit\"".into(), state: TrailState::Thinking },
            ],
            active_index: 1,
            status: "thinking".into(),
            llm_text: Some("checking label".into()),
            steer_error: None,
            target_rect: rect,
            target_ref: Some("e1".into()),
            target_prob: Some(0.45),
            run_id: None,
            task: None,
            viewport_h: None,
        };
        paint_trail(&mut d, "7", &state, true, true, None);
        assert_eq!(d.calls.len(), 2);
        let expr = d.calls[1].1["expression"].as_str().unwrap();
        assert!(expr.starts_with("(_el, arg)=>{"));
        assert!(expr.contains("attachShadow({mode:'closed'})"));
        assert!(expr.contains("data-pertinax-overlay"));
        assert!(expr.contains("pertinaxBlink"));
        assert!(expr.contains("data-steer-input"));
        assert!(expr.contains("ui={hlLayer,drawer,scrim,"));
        assert!(expr.contains("flex-direction:column"));
        assert!(expr.contains("__pertinax_scroll_v1"));
        assert!(!expr.contains("__pertinax_cursor_v1"));
        assert!(expr.contains("left:0;bottom:0;width:320px"));
        assert!(expr.contains("font:700 24px"));
        assert!(expr.contains("s==='planning'"));
        assert!(script::ACTING_JS.contains("scrim.style.pointerEvents=pe"));
        assert!(script::ACTING_JS.contains("drawer.style.pointerEvents=pe"));
    }
}
