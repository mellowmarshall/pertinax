use super::atspi_parse::parse_tree_markdown;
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
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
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

pub fn is_chrome_window(w: &DesktopWindow) -> bool {
    w.app_name.to_ascii_lowercase().contains("chrome") || w.wm_class.to_ascii_lowercase().contains("chrome")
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

pub struct MaximizeWatcher {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<Option<DesktopWindow>>>,
}

impl MaximizeWatcher {
    pub fn finish(mut self) -> Option<DesktopWindow> {
        self.stop.store(true, Ordering::Relaxed);
        self.handle.take().and_then(|h| h.join().ok().flatten())
    }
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
            crate::desktop::session_env::discover().apply_to(&mut cmd);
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

    pub fn dismiss_extension_popup(&self, web_window_id: Option<u64>) -> bool {
        let esc_ok = self.call("press_key", json!({"keys": "Escape"}), CALL_TIMEOUT).is_ok();
        std::thread::sleep(Duration::from_millis(180));
        let focus_ok = web_window_id.is_some_and(|wid| {
            let ok = self.activate_window(wid).is_ok();
            std::thread::sleep(Duration::from_millis(120));
            ok
        });
        esc_ok || focus_ok
    }

    pub fn maximize_window(&self, window_id: u64) -> Option<DesktopWindow> {
        let (sw, sh) = self
            .call("get_screen_size", json!({}), CALL_TIMEOUT)
            .map(|v| (v["width"].as_i64().unwrap_or(2560), v["height"].as_i64().unwrap_or(1440)))
            .unwrap_or((2560, 1440));
        let is_max = |w: &DesktopWindow| w.w >= sw - 40 && w.h >= sh - 120;
        let mut last = None;
        for _ in 0..3 {
            let cur = self.list_windows().ok().and_then(|ws| ws.into_iter().find(|w| w.window_id == window_id));
            if let Some(ref w) = cur {
                if is_max(w) {
                    return Some(w.clone());
                }
                last = Some(w.clone());
            }
            let _ = self.activate_window(window_id);
            let _ = self.call("press_key", json!({"window_id": window_id, "keys": "alt+f10"}), CALL_TIMEOUT);
            std::thread::sleep(Duration::from_millis(110));
            if let Some(after) = self.list_windows().ok().and_then(|ws| ws.into_iter().find(|w| w.window_id == window_id)) {
                if is_max(&after) {
                    return Some(after);
                }
                last = Some(after);
            }
        }
        last
    }

    pub fn watch_maximize_new_chrome(&self, before: HashSet<u64>) -> MaximizeWatcher {
        let desktop = self.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let handle = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(15);
            while !stop_bg.load(Ordering::Relaxed) && Instant::now() < deadline {
                if let Ok(ws) = desktop.list_windows()
                    && let Some(found) = ws.into_iter().find(|w| is_chrome_window(w) && !before.contains(&w.window_id) && w.w > 0 && w.h > 0)
                {
                    let win = desktop.maximize_window(found.window_id).unwrap_or(found);
                    if crate::browse::overlay::panel::enabled() {
                        crate::browse::overlay::panel::set_target_window(win.window_id, Some([win.x, win.y, win.w, win.h]));
                    }
                    return Some(win);
                }
                std::thread::sleep(Duration::from_millis(35));
            }
            None
        });
        MaximizeWatcher { stop, handle: Some(handle) }
    }

    pub fn focus_window_if_unfocused(&self, window_id: u64) -> Option<DesktopWindow> {
        let win = self.list_windows().ok()?.into_iter().find(|w| w.window_id == window_id)?;
        if !win.focused || win.minimized {
            if !self.activate_window(window_id).unwrap_or(false) {
                std::thread::sleep(Duration::from_millis(60));
                let _ = self.activate_window(window_id);
            }
            return self.list_windows().ok().and_then(|ws| ws.into_iter().find(|w| w.window_id == window_id)).or(Some(win));
        }
        Some(win)
    }

    pub fn find_web_window(
        &self,
        before_chrome: &HashSet<u64>,
        known_wid: Option<u64>,
        tab_title: Option<&str>,
        wait_for_new: bool,
    ) -> Option<DesktopWindow> {
        let title_lc = tab_title.map(str::trim).filter(|s| s.len() >= 4).map(str::to_ascii_lowercase);
        let deadline = Instant::now() + Duration::from_millis(if wait_for_new { 1_800 } else { 120 });
        loop {
            if let Ok(ws) = self.list_windows() {
                let pick = ws.iter().find(|w| is_chrome_window(w) && !before_chrome.contains(&w.window_id))
                    .or_else(|| known_wid.and_then(|id| ws.iter().find(|w| w.window_id == id)))
                    .or_else(|| title_lc.as_deref().and_then(|t| ws.iter().find(|w| is_chrome_window(w) && w.title.to_ascii_lowercase().contains(t))));
                if let Some(w) = pick {
                    return Some(w.clone());
                }
            }
            if Instant::now() >= deadline {
                return None;
            }
            std::thread::sleep(Duration::from_millis(if wait_for_new { 40 } else { 120 }));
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

    pub fn click_point(
        &self,
        window_id: Option<u64>,
        x: i64,
        y: i64,
        bounds: Option<(i64, i64, i64, i64)>,
    ) -> Result<Value, String> {
        let clamp = |px: i64, py: i64| -> (i64, i64) {
            match bounds {
                Some((bx, by, bw, bh)) if bw > 4 && bh > 4 => (
                    px.clamp(bx + 2, bx + bw - 2),
                    py.clamp(by + 2, by + bh - 2),
                ),
                _ => (px, py),
            }
        };
        let (ax1, ay1) = clamp(x - 32, y - 12);
        let (ax2, ay2) = clamp(x - 10, y - 4);
        let (tx, ty) = clamp(x, y);
        let mut click_args = json!({"x": tx, "y": ty, "coord_space": "logical", "button": "left", "count": 1});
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

    pub fn move_cursor_smooth(
        &self,
        x: i64,
        y: i64,
        bounds: Option<(i64, i64, i64, i64)>,
    ) -> Result<Value, String> {
        let clamp = |px: i64, py: i64| -> (i64, i64) {
            match bounds {
                Some((bx, by, bw, bh)) if bw > 4 && bh > 4 => (
                    px.clamp(bx + 2, bx + bw - 2),
                    py.clamp(by + 2, by + bh - 2),
                ),
                _ => (px, py),
            }
        };
        let pts = [clamp(x - 68, y - 24), clamp(x - 32, y - 11), clamp(x - 10, y - 3), clamp(x, y)];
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

#[cfg(test)]
mod tests;
