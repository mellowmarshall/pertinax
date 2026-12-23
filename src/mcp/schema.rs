use serde_json::{Value, json};

pub const PROTOCOL_VERSION: &str = "2025-06-18";

fn target_schema() -> Value {
    json!({
        "description": "A snapshot ref like \"e12\", or a query {text, role?, within?}",
        "anyOf": [
            {"type": "string"},
            {"type": "object", "properties": {
                "text": {"type": "string"},
                "role": {"type": "string"},
                "within": {"type": "string", "description": "Heading or landmark the target sits under; required to disambiguate duplicate role+name"}
            }, "required": ["text"]}
        ]
    })
}

fn step_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "verb": {"type": "string", "enum": ["click", "fill", "select", "press", "scroll", "wait", "assert_url", "assert_dom", "launch_app", "focus_app", "open_url"]},
            "surface": {"type": "string", "enum": ["auto", "web", "desktop", "visual"]},
            "app": {"type": "string"},
            "target": target_schema(),
            "value": {"description": "Literal string, or {\"secret\": NAME} read from DOMSTEP_SECRET_<NAME>; never logged", "anyOf": [{"type": "string"}, {"type": "object", "properties": {"secret": {"type": "string"}}, "required": ["secret"]}]},
            "expect": {"type": "object", "properties": {"url": {"type": "string"}, "text": {"type": "string"}, "gone": {"type": "string"}}},
            "timeout_ms": {"type": "integer", "minimum": 100, "maximum": 120000}
        },
        "required": ["verb"]
    })
}

pub fn tools() -> Value {
    let page = json!({
        "url": {"type": "string", "description": "Open a new background tab at this url"},
        "tab": {"type": "string", "description": "Continue in an existing browse tab id"},
        "allow_origins": {"type": "array", "items": {"type": "string"}, "description": "Origins where auto_accept may act and candidate text may be logged"}
    });
    let mut run_props = page.clone();
    run_props["steps"] = json!({"type": "array", "items": step_schema(), "maxItems": 32});
    run_props["auto_accept"] = json!({"type": "boolean", "description": "Act on picked query targets without escalation, only on allow_origins (default false: shadow mode)"});
    run_props["max_retries"] = json!({"type": "integer", "minimum": 0, "maximum": 3, "default": 0, "description": "Optional retries for no_effect/contradicted in auto_accept mode; transient moving/stale DOM targets always recalc once"});
    run_props["close_tab"] = json!({"type": "boolean"});
    run_props["overlay"] = json!({"type": "boolean", "description": "Paint subtitle-style bottom scrim step trail, target glow, and Pause/Stop/Steer controls"});
    run_props["foreground"] = json!({"type": "boolean", "description": "Open new tab with keepVisible=true"});
    run_props["brain_summary"] = json!({"type": "string", "description": "Summary/thinking text shown in the overlay scrim"});
    run_props["overlay_hold_ms"] = json!({"type": "integer", "minimum": 0, "maximum": 10000, "default": 250});
    let mut resolve_props = page;
    resolve_props["verb"] = json!({"type": "string", "enum": ["click", "fill", "select", "press"]});
    resolve_props["target"] = target_schema();
    resolve_props["value"] = step_schema()["properties"]["value"].clone();
    let mut unified_props = run_props.clone();
    unified_props["app"] = json!({"type": "string", "description": "Desktop app name/title to attach or launch for desktop-first plans"});
    unified_props["surface"] = json!({"type": "string", "enum": ["auto", "web", "desktop", "visual"], "default": "auto"});
    json!([
        {
            "name": "computer_run",
            "description": "Unified computer-use loop routing automatically across Chrome DOM (W2_Ettin), native Linux desktop AT-SPI (cua-driver + W2_Ettin), and DeskDive visual fallback (Dexter + VLX) within one plan. Supports mixed web and desktop steps via open_url, launch_app, focus_app, or per-step surface/app.",
            "inputSchema": {"type": "object", "properties": unified_props, "required": ["steps"]}
        },
        {
            "name": "computer_observe",
            "description": "List active desktop windows (and optional AT-SPI elements for `app`) via cua-driver.",
            "inputSchema": {"type": "object", "properties": {
                "app": {"type": "string", "description": "Optional app name/title to snapshot AT-SPI elements for"}
            }}
        },
        {
            "name": "web_run",
            "description": "Run deterministic DOM steps in the user's browser through browse. Stops at the first step that needs a decision and returns a versioned handoff packet (reason, route, candidates marked untrusted). Auto-accept only applies to origins also listed in the server's DOMSTEP_ALLOW_ORIGINS.",
            "inputSchema": {"type": "object", "properties": run_props, "required": ["steps"]}
        },
        {
            "name": "web_resolve",
            "description": "Resolve a target to ranked candidates and a gate verdict without acting.",
            "inputSchema": {"type": "object", "properties": resolve_props, "required": ["verb", "target"]}
        },
        {
            "name": "web_feedback",
            "description": "Record whether a step's pick or escalation was right, for picker calibration.",
            "inputSchema": {"type": "object", "properties": {
                "run_id": {"type": "string"},
                "step_index": {"type": "integer", "minimum": 0},
                "label": {"type": "string", "enum": ["correct", "wrong_target", "should_escalate", "should_not_escalate"]},
                "correct_ref": {"type": "string"}
            }, "required": ["run_id", "step_index", "label"]}
        },
        {
            "name": "web_overlay",
            "description": "Update the bottom subtitle scrim status and live thinking text on a browse tab.",
            "inputSchema": {"type": "object", "properties": {
                "tab": {"type": "string"},
                "state": {"type": "string", "enum": ["thinking", "active", "paused", "done", "confirm", "stopped", "visual", "clear"], "default": "thinking"},
                "text": {"type": "string", "description": "Live LLM thinking/output text shown in the scrim"},
                "step": {"type": "string", "description": "Optional active step label"}
            }, "required": ["tab"]}
        }
    ])
}

#[cfg(test)]
pub fn tool_names() -> Vec<String> {
    tools()
        .as_array()
        .map(|a| a.iter().filter_map(|t| t["name"].as_str().map(String::from)).collect())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposes_six_tools_with_schemas() {
        assert_eq!(tool_names(), vec!["computer_run", "computer_observe", "web_run", "web_resolve", "web_feedback", "web_overlay"]);
        for t in tools().as_array().unwrap() {
            assert_eq!(t["inputSchema"]["type"], "object");
        }
    }
}
