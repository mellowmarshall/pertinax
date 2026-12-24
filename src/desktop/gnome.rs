use crate::browse::client::{tool_output, tool_path};
use crate::dom::candidates::Candidate;
use crate::grammar::step::Verb;
use crate::stdio_rpc::{RpcChild, strip_secrets};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const CALL_TIMEOUT: Duration = Duration::from_secs(10);
const LAUNCH_POLL_MS: u64 = 50;
const MAX_LINE: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DesktopWindow {
    pub pid: u64,
    pub window_id: u64,
    pub app_name: String,
    pub wm_class: String,
    pub title: String,
    pub x: i64,
    pub y: i64,
    pub w: i64,
    pub h: i64,
    pub focused: bool,
    pub minimized: bool,
}

#[derive(Debug, Clone)]
pub struct DesktopSnapshot {
    pub window: DesktopWindow,
    pub snapshot_id: String,
    pub candidates: Vec<Candidate>,
    pub truncated: bool,
}

#[derive(Clone)]
pub struct GnomeDesktop {
    bin: PathBuf,
    rpc: Arc<Mutex<Option<RpcChild>>>,
}

impl std::fmt::Debug for GnomeDesktop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GnomeDesktop").field("bin", &self.bin).finish()
    }
}

fn is_executable(p: &std::path::Path) -> bool {
    std::fs::metadata(p).is_ok_and(|m| m.is_file() && (m.permissions().mode() & 0o111) != 0)
}

fn norm_app_key(s: &str) -> String {
    s.trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c == '-' || c == '_' || c == ' ' { '.' } else { c })
        .collect()
}

fn parse_window(v: &Value) -> Option<DesktopWindow> {
    let window_id = v["id"].as_u64().or_else(|| v["window_id"].as_u64())?;
    let pid = v["pid"].as_u64().unwrap_or(0);
    let wm_class = v["wm_class"].as_str().unwrap_or_default().to_string();
    let app_name = v["app"]
        .as_str()
        .filter(|s| !s.is_empty())
        .or_else(|| v["app_name"].as_str().filter(|s| !s.is_empty()))
        .unwrap_or(&wm_class)
        .to_string();
    Some(DesktopWindow {
        pid,
        window_id,
        app_name,
        wm_class,
        title: v["title"].as_str().unwrap_or_default().to_string(),
        x: v["x"].as_i64().unwrap_or(0),
        y: v["y"].as_i64().unwrap_or(0),
        w: v["w"].as_i64().unwrap_or(0),
        h: v["h"].as_i64().unwrap_or(0),
        focused: v["focused"].as_bool().unwrap_or(false),
        minimized: v["minimized"].as_bool().unwrap_or(false),
    })
}

pub fn parse_windows(v: &Value) -> Vec<DesktopWindow> {
    let root = v.get("structuredContent").filter(|s| s.is_object()).unwrap_or(v);
    root["windows"].as_array().map(|arr| arr.iter().filter_map(parse_window).collect()).unwrap_or_default()
}

fn match_window(wins: &[DesktopWindow], query: &str) -> Option<DesktopWindow> {
    let q = norm_app_key(query);
    if q.is_empty() {
        return wins.first().cloned();
    }
    wins.iter()
        .find(|w| norm_app_key(&w.app_name) == q || norm_app_key(&w.wm_class) == q || norm_app_key(&w.title) == q)
        .or_else(|| {
            wins.iter().find(|w| {
                norm_app_key(&w.app_name).contains(&q)
                    || norm_app_key(&w.wm_class).contains(&q)
                    || norm_app_key(&w.title).contains(&q)
            })
        })
        .cloned()
}

fn normalize_role(role: &str) -> String {
    match role.trim().to_ascii_lowercase().as_str() {
        "push button" => "button".into(),
        "text" | "entry" => "textbox".into(),
        "check box" => "checkbox".into(),
        "radio button" => "radio".into(),
        other => other.into(),
    }
}

fn take_quoted(s: &str) -> Option<(String, &str)> {
    let rest = s.strip_prefix('"')?;
    let mut out = String::new();
    let mut escaped = false;
    for (i, ch) in rest.char_indices() {
        if escaped {
            out.push(ch);
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some((out, &rest[i + 1..]));
        } else {
            out.push(ch);
        }
    }
    None
}

fn parse_path(tail: &str) -> Vec<u32> {
    let Some(pos) = tail.find("path=[") else { return Vec::new() };
    let rest = &tail[pos + 6..];
    let Some((inner, _)) = rest.split_once(']') else { return Vec::new() };
    inner.split(',').filter_map(|p| p.trim().parse::<u32>().ok()).collect()
}

fn is_control_role(role: &str) -> bool {
    matches!(role, "button" | "toggle button" | "checkbox" | "radio" | "menu item" | "tab" | "link")
}

pub fn parse_tree_markdown(tree_md: &str) -> Vec<Candidate> {
    let mut cands = Vec::new();
    let mut controls: Vec<(Vec<u32>, String)> = Vec::new();
    let mut named_nodes: Vec<(Vec<u32>, String)> = Vec::new();
    for line in tree_md.lines() {
        let trimmed = line.trim_start();
        let Some(after_br) = trimmed.strip_prefix('[') else { continue };
        let Some((idx_str, after_idx)) = after_br.split_once(']') else { continue };
        if idx_str.is_empty() || !idx_str.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let after_idx = after_idx.trim_start();
        let Some(quote_pos) = after_idx.find('"') else { continue };
        let raw_role = after_idx[..quote_pos].trim();
        let role = normalize_role(raw_role);
        let Some((name, full_tail)) = take_quoted(&after_idx[quote_pos..]) else { continue };
        let path = parse_path(full_tail);
        let mut tail = full_tail;
        let mut value: Option<String> = None;
        let mut has_actions = false;
        while !tail.is_empty() {
            tail = tail.trim_start();
            if let Some(v_rest) = tail.strip_prefix("value=") {
                if let Some((val, next)) = take_quoted(v_rest) {
                    value = Some(val);
                    tail = next;
                    continue;
                }
            }
            if let Some(a_rest) = tail.strip_prefix("actions=[") {
                if let Some((inner, next)) = a_rest.split_once(']') {
                    has_actions = !inner.trim().is_empty();
                    tail = next;
                    continue;
                }
            }
            if tail.starts_with("path=") {
                break;
            }
            match tail.find(' ') {
                Some(sp) => tail = &tail[sp + 1..],
                None => break,
            }
        }
        let clean_name = name.trim().to_string();
        let ancestor = named_nodes
            .iter()
            .rev()
            .find(|(p, _)| !p.is_empty() && p.len() < path.len() && path.starts_with(p))
            .map(|(_, lbl)| lbl.clone())
            .unwrap_or_default();
        if !clean_name.is_empty() && !path.is_empty() {
            named_nodes.push((path.clone(), clean_name.clone()));
        }
        if matches!(role.as_str(), "application" | "frame" | "dialog") {
            continue;
        }
        if role == "panel" && clean_name.is_empty() && value.is_none() {
            continue;
        }
        if role == "label"
            && !clean_name.is_empty()
            && controls.iter().any(|(cp, cn)| !cp.is_empty() && cp.len() < path.len() && path.starts_with(cp) && *cn == clean_name)
        {
            continue;
        }
        if is_control_role(&role) && !clean_name.is_empty() && !path.is_empty() {
            controls.push((path, clean_name.clone()));
        }
        if clean_name.is_empty() && value.is_none() && !has_actions {
            continue;
        }
        let order = cands.len();
        cands.push(Candidate {
            id: idx_str.to_string(),
            role,
            name: clean_name,
            ancestor,
            state: String::new(),
            value,
            lexical: 0.0,
            order,
        });
    }
    cands
}

impl GnomeDesktop {
    pub fn from_env() -> Option<GnomeDesktop> {
        let bin = tool_path("DOMSTEP_GNOME_DESKTOP", "gnome-desktop");
        is_executable(&bin).then(|| GnomeDesktop { bin, rpc: Arc::new(Mutex::new(None)) })
    }

    pub fn call(&self, tool: &str, args: Value, timeout: Duration) -> Result<Value, String> {
        let mut guard = self.rpc.lock().map_err(|_| "gnome-desktop session lock poisoned".to_string())?;
        if guard.as_ref().is_none_or(RpcChild::is_dead) {
            let mut cmd = Command::new(&self.bin);
            cmd.arg("mcp");
            let mut child = RpcChild::spawn(cmd, MAX_LINE).map_err(|e| format!("gnome-desktop mcp spawn: {e}"))?;
            child.initialize(10_000).map_err(|e| format!("gnome-desktop mcp init: {e}"))?;
            *guard = Some(child);
        }
        let rpc = guard.as_mut().ok_or("gnome-desktop mcp session missing")?;
        let result = match rpc.request(
            "tools/call",
            json!({"name": tool, "arguments": args}),
            timeout.as_millis() as u64,
        ) {
            Ok(r) => r,
            Err(e) => {
                if rpc.is_dead() {
                    *guard = None;
                }
                return Err(format!("gnome-desktop {tool} failed: {e}"));
            }
        };
        drop(guard);
        let out = tool_output(&result);
        if out.is_error {
            return Err(format!("gnome-desktop {tool} error: {}", out.text.chars().take(240).collect::<String>()));
        }
        Ok(out
            .structured
            .or_else(|| serde_json::from_str::<Value>(&out.text).ok())
            .unwrap_or_else(|| json!({"text": out.text})))
    }

    pub fn list_windows(&self) -> Result<Vec<DesktopWindow>, String> {
        let v = self.call("list_windows", json!({}), CALL_TIMEOUT)?;
        Ok(parse_windows(&v))
    }

    pub fn find_window(&self, app_query: &str) -> Result<Option<DesktopWindow>, String> {
        Ok(match_window(&self.list_windows()?, app_query))
    }

    pub fn activate_window(&self, window_id: u64) -> Result<bool, String> {
        let v = self.call("activate_window", json!({"window_id": window_id}), CALL_TIMEOUT)?;
        Ok(v["focused"].as_bool().unwrap_or(false))
    }

    pub fn maximize_window(&self, window_id: u64) {
        let _ = self.activate_window(window_id);
        std::thread::sleep(Duration::from_millis(100));
        let (sw, sh) = self
            .call("get_screen_size", json!({}), CALL_TIMEOUT)
            .map(|v| (v["width"].as_i64().unwrap_or(2560), v["height"].as_i64().unwrap_or(1440)))
            .unwrap_or((2560, 1440));
        let needs_max = self
            .list_windows()
            .ok()
            .and_then(|ws| ws.into_iter().find(|w| w.window_id == window_id))
            .is_none_or(|w| w.w < sw - 40 || w.h < sh - 120);
        if needs_max {
            let _ = self.call("press_key", json!({"window_id": window_id, "keys": "alt+f10"}), CALL_TIMEOUT);
            std::thread::sleep(Duration::from_millis(180));
        }
    }

    pub fn launch_app(&self, name: &str, timeout_ms: u64) -> Result<DesktopWindow, String> {
        let before: HashSet<u64> = self.list_windows().unwrap_or_default().into_iter().map(|w| w.window_id).collect();
        let mut cmd = Command::new(name);
        cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        strip_secrets(&mut cmd);
        unsafe {
            cmd.pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }
        cmd.spawn().map_err(|e| format!("launch_app `{name}` failed: {e}"))?;
        let deadline = Instant::now() + Duration::from_millis(timeout_ms.clamp(500, 8_000));
        while Instant::now() < deadline {
            let wins = self.list_windows()?;
            let fresh: Vec<DesktopWindow> = wins.iter().filter(|w| !before.contains(&w.window_id)).cloned().collect();
            if let Some(w) = match_window(&fresh, name)
                .or_else(|| fresh.into_iter().next())
                .or_else(|| match_window(&wins, name))
            {
                let _ = self.activate_window(w.window_id);
                std::thread::sleep(Duration::from_millis(80));
                return Ok(w);
            }
            std::thread::sleep(Duration::from_millis(LAUNCH_POLL_MS));
        }
        Err(format!("launched `{name}` but no matching window appeared"))
    }

    pub fn snapshot_window(&self, win: &DesktopWindow) -> Result<DesktopSnapshot, String> {
        let v = self.call(
            "get_window_state",
            json!({
                "window_id": win.window_id,
                "pid": win.pid,
                "include_screenshot": false,
                "activate": false
            }),
            CALL_TIMEOUT,
        )?;
        let tree_md = v["atspi"]["tree_markdown"].as_str().unwrap_or_default();
        let candidates = parse_tree_markdown(tree_md);
        Ok(DesktopSnapshot {
            window: win.clone(),
            snapshot_id: format!("g-{}", win.window_id),
            candidates,
            truncated: false,
        })
    }

    fn click_index(&self, idx: u64) -> Result<Value, String> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gnome_windows_and_matches_normalized_names() {
        let raw = json!({"windows": [
            {"id": 11, "pid": 42, "app": "Calculator", "wm_class": "org.gnome.Calculator", "title": "Calculator", "x": 100, "y": 80, "w": 360, "h": 540, "focused": true, "minimized": false}
        ]});
        let wins = parse_windows(&raw);
        assert_eq!(wins.len(), 1);
        assert_eq!(wins[0].window_id, 11);
        assert_eq!(match_window(&wins, "gnome-calculator").unwrap().window_id, 11);
        assert_eq!(match_window(&wins, "org.gnome.Calculator").unwrap().window_id, 11);
    }

    #[test]
    fn parses_atspi_tree_markdown_with_roles_values_bounds_and_ancestors() {
        let tree = "\
[0] application \"Calculator\" path=[]
  [1] frame \"Calculator\" @(280,350) path=[0]
  [2] text \"\" value=\"7+5\" @(280,150) path=[0,0]
  [3] panel \"\" path=[0,1]
    [4] push button \"7\" actions=['click'] @(180,260) path=[0,1,0]
    [5] label \"7\" actions=['clipboard.copy'] @(180,260) path=[0,1,0,0]
    [6] check box \"Scientific\" actions=['toggle'] @(220,260) path=[0,1,1]
    [7] panel \"\" path=[0,1,2]
";
        let cands = parse_tree_markdown(tree);
        assert_eq!(cands.len(), 3);
        assert_eq!(cands[0].role, "textbox");
        assert_eq!(cands[0].value.as_deref(), Some("7+5"));
        assert_eq!(cands[0].ancestor, "Calculator");
        assert_eq!(cands[1].id, "4");
        assert_eq!(cands[1].role, "button");
        assert_eq!(cands[1].name, "7");
        assert_eq!(cands[1].ancestor, "Calculator");
        assert_eq!(cands[1].state, "");
        assert_eq!(cands[2].role, "checkbox");
    }
}
