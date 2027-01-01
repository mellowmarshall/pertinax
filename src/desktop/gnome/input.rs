use super::{CALL_TIMEOUT, DesktopWindow, GnomeDesktop};
use crate::grammar::step::Verb;
use serde_json::{Value, json};
use std::time::Duration;

fn clamp_to_bounds(px: i64, py: i64, bounds: Option<(i64, i64, i64, i64)>) -> (i64, i64) {
    match bounds {
        Some((bx, by, bw, bh)) if bw > 4 && bh > 4 => (px.clamp(bx + 2, bx + bw - 2), py.clamp(by + 2, by + bh - 2)),
        _ => (px, py),
    }
}

impl GnomeDesktop {
    pub fn click_index_once(&self, idx: u64) -> Result<Value, String> {
        self.call(
            "click_atspi_element",
            json!({"index": idx, "prefer_semantic": false, "button": "left"}),
            CALL_TIMEOUT,
        )
    }

    pub fn click_index(&self, idx: u64) -> Result<Value, String> {
        match self.call(
            "click_atspi_element",
            json!({"index": idx, "prefer_semantic": false, "button": "left"}),
            CALL_TIMEOUT,
        ) {
            Ok(v) => Ok(v),
            Err(_) => self.call(
                "click_atspi_element",
                json!({"index": idx, "prefer_semantic": true, "button": "left"}),
                CALL_TIMEOUT,
            ),
        }
    }

    pub fn click_point(
        &self,
        window_id: Option<u64>,
        x: i64,
        y: i64,
        bounds: Option<(i64, i64, i64, i64)>,
    ) -> Result<Value, String> {
        self.click_point_opts(window_id, x, y, "left", 1, bounds)
    }

    pub fn click_point_opts(
        &self,
        window_id: Option<u64>,
        x: i64,
        y: i64,
        button: &str,
        count: u32,
        bounds: Option<(i64, i64, i64, i64)>,
    ) -> Result<Value, String> {
        let (ax1, ay1) = clamp_to_bounds(x - 32, y - 12, bounds);
        let (ax2, ay2) = clamp_to_bounds(x - 10, y - 4, bounds);
        let (tx, ty) = clamp_to_bounds(x, y, bounds);
        let mut click_args = json!({"x": tx, "y": ty, "coord_space": "logical", "button": button, "count": count.max(1)});
        if let Some(wid) = window_id {
            click_args["window_id"] = json!(wid);
        }
        let mut steps = Vec::new();
        if let Some(wid) = window_id {
            steps.push(json!({"tool": "activate_window", "args": {"window_id": wid}}));
            steps.push(json!({"tool": "wait", "args": {"ms": 40}}));
        }
        steps.extend([
            json!({"tool": "move_mouse", "args": {"x": ax1, "y": ay1, "coord_space": "logical"}}),
            json!({"tool": "wait", "args": {"ms": 25}}),
            json!({"tool": "move_mouse", "args": {"x": ax2, "y": ay2, "coord_space": "logical"}}),
            json!({"tool": "wait", "args": {"ms": 25}}),
            json!({"tool": "click", "args": click_args}),
        ]);
        self.call("run_steps", json!({"steps": steps, "stop_on_error": true}), CALL_TIMEOUT)
    }

    pub fn type_focused(&self, window_id: Option<u64>, text: &str) -> Result<Value, String> {
        let is_simple_ascii = text.len() <= 80 && text.chars().all(|c| c.is_ascii() && !c.is_control());
        let (tool, mut args) = if is_simple_ascii {
            ("type_text", json!({"text": text, "delay_ms": 2}))
        } else {
            ("paste_text", json!({"text": text, "restore_clipboard": true}))
        };
        if let Some(wid) = window_id {
            args["window_id"] = json!(wid);
        }
        self.call(tool, args, CALL_TIMEOUT)
    }

    pub fn move_cursor_smooth(
        &self,
        x: i64,
        y: i64,
        bounds: Option<(i64, i64, i64, i64)>,
    ) -> Result<Value, String> {
        let pts = [
            clamp_to_bounds(x - 68, y - 24, bounds),
            clamp_to_bounds(x - 32, y - 11, bounds),
            clamp_to_bounds(x - 10, y - 3, bounds),
            clamp_to_bounds(x, y, bounds),
        ];
        let steps = vec![
            json!({"tool": "move_mouse", "args": {"x": pts[0].0, "y": pts[0].1, "coord_space": "logical"}}),
            json!({"tool": "wait", "args": {"ms": 22}}),
            json!({"tool": "move_mouse", "args": {"x": pts[1].0, "y": pts[1].1, "coord_space": "logical"}}),
            json!({"tool": "wait", "args": {"ms": 22}}),
            json!({"tool": "move_mouse", "args": {"x": pts[2].0, "y": pts[2].1, "coord_space": "logical"}}),
            json!({"tool": "wait", "args": {"ms": 22}}),
            json!({"tool": "move_mouse", "args": {"x": pts[3].0, "y": pts[3].1, "coord_space": "logical"}}),
        ];
        self.call("run_steps", json!({"steps": steps, "stop_on_error": false}), CALL_TIMEOUT)
    }

    pub fn act(&self, verb: Verb, win: &DesktopWindow, token: Option<&str>, value: Option<&str>) -> Result<Value, String> {
        match verb {
            Verb::Click => {
                let idx: u64 = token.ok_or("click needs element index")?.parse().map_err(|_| "invalid element index")?;
                let _ = self.activate_window(win.window_id);
                self.click_index(idx)
            }
            Verb::Fill | Verb::Select => {
                let idx: u64 = token.ok_or("fill needs element index")?.parse().map_err(|_| "invalid element index")?;
                let val = value.ok_or("fill needs value")?;
                let _ = self.activate_window(win.window_id);
                let _ = self.click_index(idx)?;
                std::thread::sleep(Duration::from_millis(20));
                let _ = self.call("press_key", json!({"window_id": win.window_id, "keys": "ctrl+a"}), CALL_TIMEOUT)?;
                if val.len() <= 80 && val.chars().all(|c| c.is_ascii() && !c.is_control()) {
                    self.call("type_text", json!({"window_id": win.window_id, "text": val, "delay_ms": 2}), CALL_TIMEOUT)
                } else {
                    self.call("paste_text", json!({"window_id": win.window_id, "text": val, "restore_clipboard": true}), CALL_TIMEOUT)
                }
            }
            Verb::Press => {
                let key = value.ok_or("press needs key")?;
                self.call("press_key", json!({"window_id": win.window_id, "keys": key}), CALL_TIMEOUT)
            }
            Verb::Scroll => {
                let up = value.is_some_and(|v| v.eq_ignore_ascii_case("up"));
                let (cx, cy) = (win.x + win.w / 2, win.y + win.h / 2);
                self.call(
                    "scroll",
                    json!({"window_id": win.window_id, "x": cx, "y": cy, "delta_y": if up { 5 } else { -5 }}),
                    CALL_TIMEOUT,
                )
            }
            _ => Err(format!("verb {} unsupported on native GNOME desktop", verb.as_str())),
        }
    }

    pub fn run_actions(&self, win: &DesktopWindow, actions: &[(Verb, Option<String>, Option<String>)]) -> Result<Value, String> {
        if actions.is_empty() {
            return Ok(json!({"ok": true, "completed": 0, "results": []}));
        }
        let _ = self.activate_window(win.window_id);
        let mut steps: Vec<Value> = Vec::with_capacity(actions.len() * 4);
        for (verb, token, value) in actions {
            match verb {
                Verb::Click => {
                    let idx: u64 = token.as_deref().ok_or("click needs element index")?.parse().map_err(|_| "invalid element index")?;
                    steps.push(json!({"tool": "click_atspi_element", "args": {"index": idx, "prefer_semantic": false, "button": "left"}}));
                }
                Verb::Fill | Verb::Select => {
                    let idx: u64 = token.as_deref().ok_or("fill needs element index")?.parse().map_err(|_| "invalid element index")?;
                    let val = value.as_deref().ok_or("fill needs value")?;
                    steps.push(json!({"tool": "click_atspi_element", "args": {"index": idx, "prefer_semantic": false, "button": "left"}}));
                    steps.push(json!({"tool": "wait", "args": {"ms": 20}}));
                    steps.push(json!({"tool": "press_key", "args": {"window_id": win.window_id, "keys": "ctrl+a"}}));
                    if val.len() <= 80 && val.chars().all(|c| c.is_ascii() && !c.is_control()) {
                        steps.push(json!({"tool": "type_text", "args": {"window_id": win.window_id, "text": val, "delay_ms": 2}}));
                    } else {
                        steps.push(json!({"tool": "paste_text", "args": {"window_id": win.window_id, "text": val, "restore_clipboard": true}}));
                    }
                }
                Verb::Press => {
                    let key = value.as_deref().ok_or("press needs key")?;
                    steps.push(json!({"tool": "press_key", "args": {"window_id": win.window_id, "keys": key}}));
                }
                _ => return Err(format!("verb {} unsupported in desktop batch", verb.as_str())),
            }
        }
        self.call("run_steps", json!({"steps": steps, "stop_on_error": true}), CALL_TIMEOUT)
    }
}
