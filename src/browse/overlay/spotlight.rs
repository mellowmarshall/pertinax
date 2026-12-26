use super::super::act::Driver;
use super::control::{HumanAction, parse_human_actions};
use super::Rect;
use serde_json::json;

pub const SPOTLIGHT_JS: &str = include_str!("js/spotlight.js");

pub const CLEAR_SPOTLIGHT_JS: &str = "(()=>{const h=document.getElementById('__pertinax_spotlight_root');if(!h)return true;if(h.__dsRaf){cancelAnimationFrame(h.__dsRaf);h.__dsRaf=0;}h.__dsTarget=null;const r=h.__dsRing;if(r){r.style.opacity='0';r.style.boxShadow='none';}setTimeout(()=>{try{if(h.hidePopover&&h.matches&&h.matches(':popover-open'))h.hidePopover();}catch(_e){}},150);return true;})()";

pub const SET_ACTING_JS: &str = "(_el, arg)=>{const on=!!arg;window.__pertinaxActing=on;if(!on)window.__pertinaxActEndTs=Date.now()+250;return true;}";

pub const WATCH_HUMAN_JS: &str = include_str!("js/watch_human.js");

pub const POLL_HUMAN_JS: &str = "(()=>{const c=window.__pertinaxCtrl;if(!c)return {paused:false,auto_paused:false,human_actions:[],idle_ms:null};const acts=Array.isArray(c.humanActions)?c.humanActions.splice(0,c.humanActions.length):[];return {paused:!!c.paused,auto_paused:!!c.autoPaused,human_actions:acts,idle_ms:c.lastHumanTs?Math.max(0,Date.now()-c.lastHumanTs):null};})()";

pub const CLEAR_HUMAN_PAUSE_JS: &str = "(()=>{const c=window.__pertinaxCtrl;if(c){c.paused=false;c.autoPaused=false;}return true;})()";

pub fn accent_color(status: &str) -> &'static str {
    match status {
        "thinking" | "retrying" => "#B7791F",
        "paused" | "takeover" => "#7C5CF0",
        "confirm" | "approve" | "needs_input" | "failed" | "step_failed" | "stopped" => "#E5484D",
        _ => "#22C55E",
    }
}

pub fn paint_spotlight_ref(d: &mut dyn Driver, tab: &str, ref_id: &str, status: &str, pulse: bool, dim: bool, acting: bool) {
    if tab.is_empty() || ref_id.is_empty() {
        return;
    }
    let arg = json!({"color": accent_color(status), "pulse": pulse, "dim": dim, "acting": acting});
    let _ = d.call("eval", json!({"tab": tab, "ref": ref_id, "arg": arg, "expression": SPOTLIGHT_JS, "timeout": 350}), 1_500);
}

#[allow(dead_code)]
pub fn paint_spotlight(d: &mut dyn Driver, tab: &str, rect: &Rect, status: &str, pulse: bool) {
    if tab.is_empty() {
        return;
    }
    let arg = json!({"rect": rect, "color": accent_color(status), "pulse": pulse, "dim": status == "confirm"});
    let _ = d.call("eval", json!({"tab": tab, "arg": arg, "expression": SPOTLIGHT_JS, "timeout": 350}), 1_500);
}

pub fn clear_spotlight(d: &mut dyn Driver, tab: &str) {
    if tab.is_empty() {
        return;
    }
    let _ = d.call("eval", json!({"tab": tab, "expression": CLEAR_SPOTLIGHT_JS, "timeout": 350}), 1_500);
}

pub fn sync_top_frame(d: &mut dyn Driver, tab: &str, clear_spot: bool) -> Option<f64> {
    if tab.is_empty() {
        return None;
    }
    let out = d
        .call(
            "eval",
            json!({"tab": tab, "arg": {"clearSpotlight": clear_spot}, "expression": WATCH_HUMAN_JS, "timeout": 500}),
            1_500,
        )
        .ok()?;
    if out.is_error {
        return None;
    }
    out.structured
        .as_ref()?
        .get("value")?
        .get("viewport_h")?
        .as_f64()
        .filter(|v| v.is_finite() && *v > 100.0)
}

pub fn set_acting_flag(d: &mut dyn Driver, tab: &str, acting: bool) {
    if tab.is_empty() {
        return;
    }
    let _ = d.call("eval", json!({"tab": tab, "arg": acting, "expression": SET_ACTING_JS, "timeout": 350}), 1_500);
}

pub fn clear_human_pause(d: &mut dyn Driver, tab: &str) {
    if tab.is_empty() {
        return;
    }
    let _ = d.call("eval", json!({"tab": tab, "expression": CLEAR_HUMAN_PAUSE_JS, "timeout": 350}), 1_500);
}

pub struct HumanPoll {
    pub auto_paused: bool,
    pub human_actions: Vec<HumanAction>,
    pub idle_ms: Option<u64>,
}

pub fn poll_human_input(d: &mut dyn Driver, tab: &str) -> Option<HumanPoll> {
    if tab.is_empty() {
        return None;
    }
    let out = d.call("eval", json!({"tab": tab, "expression": POLL_HUMAN_JS, "timeout": 350}), 1_500).ok()?;
    if out.is_error {
        return None;
    }
    let v = out.structured.as_ref()?.get("value")?;
    let auto_paused = v["auto_paused"].as_bool().unwrap_or(false);
    let idle_ms = v["idle_ms"].as_u64();
    let human_actions = parse_human_actions(v);
    Some(HumanPoll { auto_paused, human_actions, idle_ms })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watch_human_js_never_reads_values_and_masks_sensitive_fields() {
        assert!(!WATCH_HUMAN_JS.contains(".value"));
        for needle in ["isTrusted", "__pertinaxActEndTs", "sensitiveKind", "password", "cc-", "one-time-code", "Password", "Card field", "viewport_h"] {
            assert!(WATCH_HUMAN_JS.contains(needle), "missing {needle}");
        }
        assert!(SPOTLIGHT_JS.contains("pointer-events:none"));
        assert!(SPOTLIGHT_JS.contains("attachShadow({mode:'closed'})"));
        assert!(SPOTLIGHT_JS.contains("adoptedStyleSheets"));
        assert!(SPOTLIGHT_JS.contains("popover"));
        assert!(SPOTLIGHT_JS.contains("requestAnimationFrame"));
        assert!(SPOTLIGHT_JS.contains("arg.acting"));
        assert_eq!(accent_color("thinking"), "#B7791F");
        assert_eq!(accent_color("running"), "#22C55E");
        assert_eq!(accent_color("paused"), "#7C5CF0");
        assert_eq!(accent_color("failed"), "#E5484D");
    }
}
