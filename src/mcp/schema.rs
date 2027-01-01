use serde_json::{Value, json};

pub const PROTOCOL_VERSION: &str = "2025-06-18";

pub const OVERLAY_STATES: &[&str] = &[
    "planning",
    "thinking",
    "active",
    "listening",
    "paused",
    "done",
    "failed",
    "confirm",
    "stopped",
    "visual",
    "clear",
];

pub const SERVER_INSTRUCTIONS: &str = "Use Pertinax (local GPU picker) in batched plans: (1) default to background mode (foreground=false, DOM input) so you do not interrupt the user's mouse, keyboard, or active window — pass foreground=true only when the user wants visible control of their active browser; (2) pass goal/tasks on the first computer_run call (no separate planning turn needed) and batch {text, role?, within?} query steps per call (use snapshot refs like \"e12\" only after an escalation); (3) computer_observe automatically reuses one background tab across sequential URLs and Pertinax closes tabs it opened when the MCP session exits — pass include_snapshot=false for compact read-only page_text without ARIA bloat; (4) never close user-shared tabs unless asked; call web_overlay(state=\"done\") only when the visible panel is active.";

fn target_schema() -> Value {
    json!({
        "description": "Preferred: query object {text, role?, within?} routed through the local Pertinax GPU picker (~150-300ms). Pass a snapshot ref string like \"e12\" only to disambiguate or recover after an escalation.",
        "anyOf": [
            {"type": "object", "properties": {
                "text": {"type": "string"},
                "role": {"type": "string"},
                "within": {"type": "string", "description": "Heading or landmark the target sits under; required to disambiguate duplicate role+name"}
            }, "required": ["text"]},
            {"type": "string", "description": "Snapshot ref like \"e12\"; use only after an escalation"}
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
            "value": {"description": "Literal string, or {\"secret\": NAME} read from PERTINAX_SECRET_<NAME>; never logged. Required for fill, select, press (key name), launch_app/focus_app (app name), and open_url (URL).", "anyOf": [{"type": "string"}, {"type": "object", "properties": {"secret": {"type": "string"}}, "required": ["secret"]}]},
            "expect": {"type": "object", "properties": {"url": {"type": "string"}, "text": {"type": "string"}, "gone": {"type": "string"}}},
            "timeout_ms": {"type": "integer", "minimum": 100, "maximum": 120000},
            "confirmed": {"type": "boolean", "description": "Set true only when the user has explicitly authorized this confirm-gated action (including user-authorized test/payment fills; fill values are always scrubbed from reports and ledgers). Never bypasses low-confidence gates."}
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
    run_props["close_tab"] = json!({"type": "boolean", "description": "Optional; leave unset/false to keep shared browser tabs open unless the user asked to close the tab"});
    run_props["overlay"] = json!({"type": "boolean", "description": "Paint docked step trail, target glow, and Pause/Stop/Steer controls (used with foreground=true)"});
    run_props["foreground"] = json!({"type": "boolean", "description": "Opt in to driving the user's visible active browser window (default false: background tab, never steals mouse/keyboard)"});
    run_props["brain_summary"] = json!({"type": "string", "description": "Summary/thinking text shown in the overlay scrim"});
    run_props["goal"] = json!({"type": "string", "description": "Overall task objective displayed prominently at the top of the overlay HUD"});
    run_props["tasks"] = json!({"type": "array", "items": {"type": "string"}, "description": "Top-level tasks planned by the agent (never wiped when subtasks run); alias: upcoming"});
    run_props["task"] = json!({"type": "string", "description": "Which top-level task this call executes so its steps nest as subtasks under that task without changing the top-level counter"});
    run_props["done_tasks"] = json!({"type": "array", "items": {"type": "string"}, "description": "Optional titles of top-level tasks to mark completed"});
    run_props["failed_tasks"] = json!({"type": "array", "items": {"type": "string"}, "description": "Optional titles of top-level tasks to mark failed"});
    run_props["upcoming"] = json!({"type": "array", "items": {"type": "string"}, "description": "Alias for tasks"});
    run_props["overlay_hold_ms"] = json!({"type": "integer", "minimum": 0, "maximum": 10000, "description": "ms pause before acting (default 0 in dom mode, 250 in natural mode)"});
    run_props["include_text"] = json!({"type": "boolean", "description": "Include rendered document.body.innerText (up to 6000 chars) on the completed run response to avoid a separate computer_observe call"});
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
            "description": "Unified computer-use loop routing automatically across Chrome DOM (Pertinax GPU picker), native Linux desktop AT-SPI (GNOME/AT-SPI + Pertinax), and DeskDive visual fallback within one plan. Pass goal/tasks on the first computer_run call (no separate planning turn needed), pass task on follow-up calls so actions nest as subtasks without changing the top-level counter, batch multiple {text, role?, within?} query steps per call (use snapshot refs like \"e12\" only after an escalation), and call web_overlay(state=\"done\") only when the visible panel is active. Actions auto-wait for DOM settle; avoid fixed sleeps.",
            "inputSchema": {"type": "object", "properties": unified_props, "required": ["steps"]}
        },
        {
            "name": "computer_observe",
            "description": "Observe either a live browser tab/URL (returns accessibility snapshot and/or page_text and tab id; web URLs only) or active desktop windows (and optional AT-SPI elements for `app`) via GNOME/AT-SPI. Automatically reuses one background tab across sequential url calls (and cleans up Pertinax-opened tabs on session exit). Pass include_snapshot=false for compact read-only page_text without ARIA bloat.",
            "inputSchema": {"type": "object", "properties": {
                "app": {"type": "string", "description": "Optional app name/title to snapshot AT-SPI elements for"},
                "tab": {"type": "string", "description": "Existing browse tab id to snapshot (or pass alongside url to reuse one tab)"},
                "url": {"type": "string", "description": "Web URL to open/navigate and inspect (reuses one background tab by default when tab is omitted)"},
                "new_tab": {"type": "boolean", "default": false, "description": "Set true only if you intentionally need a separate background tab kept alongside the reused observe tab"},
                "foreground": {"type": "boolean", "description": "Open new URL tab visibly maximized and track overlay panel"},
                "compact": {"type": "boolean", "default": true, "description": "Set false to expand collapsed snapshot regions"},
                "within": {"type": "string", "description": "Optional selector/ref scope for web snapshots (default body)"},
                "include_text": {"type": "boolean", "description": "Include rendered document.body.innerText (up to 6000 chars); auto-included when include_snapshot=false or when snapshot omits plain text blocks"},
                "include_snapshot": {"type": "boolean", "default": true, "description": "Set false for read-only text lookups to skip the ARIA snapshot"}
            }}
        },
        {
            "name": "web_run",
            "description": "Run deterministic DOM steps in the user's browser through browse. Pass goal/tasks on the first call (no separate planning turn needed), pass task on follow-up calls so actions nest as subtasks, and batch multiple {text, role?, within?} Pertinax query steps per call (use snapshot refs like \"e12\" only after an escalation). Stops at the first step that needs a decision and returns a versioned handoff packet. Auto-accept only applies to origins also listed in PERTINAX_ALLOW_ORIGINS.",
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
            "description": "Update the docked overlay panel status, objective, top-level tasks, active task, completed tasks, and live thinking text. Declare tasks once at state=\"planning\"; pass task on computer_run calls so steps nest as subtasks; pass state=\"done\" (or done_tasks) when complete. When state=\"paused\", waits for user Resume, Steer, or Stop (up to timeout_ms, default 50000ms) and returns resumed, optional user_steer, and url.",
            "inputSchema": {"type": "object", "properties": {
                "tab": {"type": "string", "description": "Optional browse tab id (not required when native panel is active)"},
                "state": {"type": "string", "enum": OVERLAY_STATES, "default": "thinking"},
                "text": {"type": "string", "description": "Live LLM thinking/output text shown in the panel"},
                "step": {"type": "string", "description": "Optional active step label"},
                "goal": {"type": "string", "description": "Optional objective text shown at the top of the panel"},
                "tasks": {"type": "array", "items": {"type": "string"}, "description": "Top-level tasks planned by the agent"},
                "task": {"type": "string", "description": "Optional active top-level task title"},
                "done_tasks": {"type": "array", "items": {"type": "string"}, "description": "Optional completed top-level task titles"},
                "failed_tasks": {"type": "array", "items": {"type": "string"}, "description": "Optional failed top-level task titles"},
                "upcoming": {"type": "array", "items": {"type": "string"}, "description": "Alias for tasks"},
                "wait_for_resume": {"type": "boolean", "default": true, "description": "When state=\"paused\", block until user clicks Resume, sends Steer, clicks Stop, or timeout_ms expires"},
                "timeout_ms": {"type": "integer", "minimum": 1000, "maximum": 300000, "default": 50000, "description": "Max wait in ms when state=\"paused\" with wait_for_resume=true"}
            }}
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
        let arr = tools();
        for t in arr.as_array().unwrap() {
            assert_eq!(t["inputSchema"]["type"], "object");
        }
        let obs = arr.as_array().unwrap().iter().find(|t| t["name"] == "computer_observe").unwrap();
        for k in ["app", "tab", "url", "new_tab", "foreground", "compact", "within", "include_text", "include_snapshot"] {
            assert!(obs["inputSchema"]["properties"].get(k).is_some(), "missing {k}");
        }
        let ov = arr.as_array().unwrap().iter().find(|t| t["name"] == "web_overlay").unwrap();
        assert!(ov["inputSchema"]["properties"]["state"]["enum"].as_array().unwrap().iter().any(|v| v == "planning"));
        assert!(ov["inputSchema"]["properties"]["state"]["enum"].as_array().unwrap().iter().any(|v| v == "listening"));
        assert!(ov["inputSchema"]["properties"].get("goal").is_some());
        assert!(ov["inputSchema"]["properties"].get("upcoming").is_some());
        assert!(ov["inputSchema"].get("required").is_none());
        let cr = arr.as_array().unwrap().iter().find(|t| t["name"] == "computer_run").unwrap();
        assert!(cr["inputSchema"]["properties"]["steps"]["items"]["properties"].get("confirmed").is_some());
        assert!(SERVER_INSTRUCTIONS.contains("web_overlay") && SERVER_INSTRUCTIONS.contains("Pertinax"));
        let target_desc = cr["inputSchema"]["properties"]["steps"]["items"]["properties"]["target"]["description"].as_str().unwrap();
        assert!(target_desc.starts_with("Preferred: query object"), "{target_desc}");
        assert_eq!(cr["inputSchema"]["properties"]["steps"]["items"]["properties"]["target"]["anyOf"][0]["type"], "object");
    }
}
