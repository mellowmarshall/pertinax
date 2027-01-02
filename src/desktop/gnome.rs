use super::atspi_parse::{AtspiNode, parse_tree_markdown_with_coords, parse_tree_nodes};
use crate::browse::client::{tool_output, tool_path};
use crate::dom::candidates::Candidate;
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

pub use super::window_focus::is_chrome_window;

pub(super) const CALL_TIMEOUT: Duration = Duration::from_secs(10);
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
    pub coords: Vec<Option<(i64, i64)>>,
    pub truncated: bool,
    pub raw_element_count: u64,
    pub null_children: u64,
}

impl DesktopSnapshot {
    pub fn empty_tree_reason(&self) -> &'static str {
        if self.candidates.is_empty() && self.null_children > 0 {
            "AT-SPI tree inactive (returned null children) — relaunch with --force-renderer-accessibility if Chromium/Electron"
        } else if self.candidates.is_empty() && self.raw_element_count > 0 {
            "AT-SPI tree exposed raw nodes but zero actionable candidates — relaunch with --force-renderer-accessibility if Chromium/Electron"
        } else {
            "no AT-SPI candidates"
        }
    }
}

struct RawAtspiTree {
    tree_markdown: String,
    element_count: u64,
    null_children: u64,
}

fn parse_raw_atspi(v: &Value) -> RawAtspiTree {
    let atspi = &v["atspi"];
    RawAtspiTree {
        tree_markdown: atspi["tree_markdown"].as_str().unwrap_or_default().to_string(),
        element_count: atspi["element_count"].as_u64().unwrap_or(0),
        null_children: atspi["null_children"].as_u64().unwrap_or(0),
    }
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

impl GnomeDesktop {
    pub fn from_env() -> Option<GnomeDesktop> {
        let bin = tool_path("PERTINAX_GNOME_DESKTOP", "gnome-desktop");
        is_executable(&bin).then(|| GnomeDesktop { bin, rpc: Arc::new(Mutex::new(None)) })
    }

    pub fn shutdown(&self) {
        if let Ok(mut guard) = self.rpc.lock() {
            *guard = None;
        }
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
        let focus_ok = web_window_id.is_some_and(|wid| {
            let deadline = Instant::now() + Duration::from_millis(200);
            let ok = self.activate_window(wid).is_ok();
            while Instant::now() < deadline {
                if self.list_windows().ok().is_some_and(|ws| ws.iter().any(|w| w.window_id == wid && w.focused)) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            ok
        });
        esc_ok || focus_ok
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

    fn raw_atspi_tree(&self, win: &DesktopWindow) -> Result<RawAtspiTree, String> {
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
        Ok(parse_raw_atspi(&v))
    }

    pub fn snapshot_popup_nodes(&self, win: &DesktopWindow) -> Result<Vec<AtspiNode>, String> {
        Ok(parse_tree_nodes(&self.raw_atspi_tree(win)?.tree_markdown))
    }

    pub fn snapshot_window(&self, win: &DesktopWindow) -> Result<DesktopSnapshot, String> {
        let raw = self.raw_atspi_tree(win)?;
        let (candidates, coords): (Vec<_>, Vec<_>) = parse_tree_markdown_with_coords(&raw.tree_markdown).into_iter().unzip();
        Ok(DesktopSnapshot {
            window: win.clone(),
            snapshot_id: format!("g-{}", win.window_id),
            candidates,
            coords,
            truncated: false,
            raw_element_count: raw.element_count,
            null_children: raw.null_children,
        })
    }
}

mod input;

#[cfg(test)]
mod tests;
