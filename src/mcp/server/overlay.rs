use super::Server;
use serde_json::{Value, json};

impl Server {
    pub(super) fn web_overlay(&mut self, args: &Value) -> Result<Value, String> {
        let state = args["state"].as_str().unwrap_or("thinking");
        if ![
            "planning", "thinking", "active", "paused", "done", "failed", "confirm", "stopped",
            "visual", "clear",
        ]
        .contains(&state)
        {
            return Err(format!("invalid state `{state}`"));
        }
        let tab = args["tab"]
            .as_str()
            .map(str::trim)
            .filter(|t| !t.is_empty());
        if state == "clear" {
            crate::browse::overlay::panel::close();
            return Ok(json!({"ok": true, "state": "clear"}));
        }
        self.sync_and_check_stopped(tab, false)?;
        let goal = args["goal"]
            .as_str()
            .map(str::trim)
            .filter(|g| !g.is_empty());
        if state == "planning" && goal.is_some() && self.last_goal.as_deref() != goal {
            self.begin_new_session(false, goal);
        }
        if crate::browse::overlay::panel::is_dismissed() {
            return Ok(json!({"ok": true, "dismissed": true, "state": state}));
        }
        let tasks: Option<Vec<String>> = args["tasks"]
            .as_array()
            .or_else(|| args["upcoming"].as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect()
            });
        let active_task = args["task"]
            .as_str()
            .map(str::trim)
            .filter(|t| !t.is_empty());
        let done_tasks: Option<Vec<String>> = args["done_tasks"].as_array().map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect()
        });
        let failed_tasks: Option<Vec<String>> = args["failed_tasks"].as_array().map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect()
        });
        if let Some(t) = tab
            && !matches!(state, "done" | "failed" | "stopped" | "clear")
            && crate::browse::overlay::prefs::effective_foreground(None)
        {
            self.focus_web_tab(t, true, None);
        }
        if (goal.is_some()
            || tasks.is_some()
            || active_task.is_some()
            || done_tasks.is_some()
            || failed_tasks.is_some())
            && crate::browse::overlay::panel::enabled()
        {
            crate::browse::overlay::panel::send_plan(
                goal,
                tasks.as_deref(),
                active_task,
                done_tasks.as_deref(),
                failed_tasks.as_deref(),
            );
        }
        let steer = if !matches!(state, "done" | "paused" | "stopped") {
            self.check_panel_pause_or_steer(tab)?
        } else {
            None
        };
        let mut resp = if let Some(t) = tab {
            self.ensure_client()?;
            let client = self.browse.as_mut().ok_or("browse unavailable")?;
            crate::browse::overlay::set_status(
                client,
                t,
                state,
                args["text"].as_str(),
                args["step"].as_str(),
            )?;
            json!({"ok": true, "tab": t, "state": state})
        } else if crate::browse::overlay::panel::enabled() {
            if state == "done" && self.last_web_window_id.is_none() {
                crate::browse::overlay::panel::close();
            } else if !crate::browse::overlay::panel::send_status(
                state,
                args["text"].as_str(),
                args["step"].as_str(),
            ) {
                return Err("persistent panel unavailable".into());
            }
            json!({"ok": true, "panel": true, "state": state})
        } else {
            return Err("tab required when native panel is unavailable".into());
        };
        if state == "paused"
            && args["wait_for_resume"].as_bool().unwrap_or(true)
            && crate::browse::overlay::panel::enabled()
        {
            return self.wait_for_panel_resume(
                tab,
                args["timeout_ms"]
                    .as_u64()
                    .unwrap_or(crate::mcp::guard::DEFAULT_PAUSE_WAIT_MS),
                true,
            );
        }
        crate::mcp::guard::attach_steer(&mut resp, steer);
        Ok(resp)
    }
}
