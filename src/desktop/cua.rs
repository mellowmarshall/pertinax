use crate::browse::client::{tool_output, tool_path};
use crate::dom::candidates::Candidate;
use crate::grammar::step::Verb;
use crate::stdio_rpc::RpcChild;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::os::unix::fs::FileTypeExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const CALL_TIMEOUT: Duration = Duration::from_secs(10);
const LAUNCH_POLL_MS: u64 = 150;
const MAX_LINE: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DesktopWindow {
    pub pid: u64,
    pub window_id: u64,
    pub app_name: String,
    pub title: String,
}

#[derive(Debug, Clone)]
pub struct DesktopSnapshot {
    pub window: DesktopWindow,
    pub snapshot_id: String,
    pub candidates: Vec<Candidate>,
    pub truncated: bool,
}

#[derive(Clone)]
pub struct CuaDesktop {
    bin: PathBuf,
    socket: PathBuf,
    rpc: Arc<Mutex<Option<RpcChild>>>,
}

impl std::fmt::Debug for CuaDesktop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CuaDesktop").field("bin", &self.bin).field("socket", &self.socket).finish()
    }
}

fn is_live_socket(p: &Path) -> bool {
    p.is_absolute() && std::fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_socket())
}

fn parse_window(v: &Value) -> Option<DesktopWindow> {
    let pid = v["pid"].as_u64()?;
    let window_id = v["window_id"].as_u64()?;
    Some(DesktopWindow {
        pid,
        window_id,
        app_name: v["app_name"].as_str().unwrap_or_default().to_string(),
        title: v["title"].as_str().unwrap_or_default().to_string(),
    })
}

pub fn parse_windows(v: &Value) -> Vec<DesktopWindow> {
    let root = v.get("structuredContent").filter(|s| s.is_object()).unwrap_or(v);
    root["windows"].as_array().map(|arr| arr.iter().filter_map(parse_window).collect()).unwrap_or_default()
}

pub fn parse_candidates(v: &Value) -> (String, Vec<Candidate>, bool) {
    let root = v.get("structuredContent").filter(|s| s.is_object()).unwrap_or(v);
    let snapshot_id = root["snapshot_id"].as_str().unwrap_or_default().to_string();
    let truncated = root["truncated"].as_bool().unwrap_or(false);
    let Some(elems) = root["elements"].as_array() else {
        return (snapshot_id, Vec::new(), truncated);
    };
    let mut labels_by_idx: HashMap<u64, String> = HashMap::new();
    for el in elems {
        if let Some(idx) = el["element_index"].as_u64() {
            let lbl = el["label"].as_str().or_else(|| el["description"].as_str()).unwrap_or_default();
            if !lbl.is_empty() {
                labels_by_idx.insert(idx, lbl.to_string());
            }
        }
    }
    let mut cands = Vec::new();
    for el in elems {
        if !el["enabled"].as_bool().unwrap_or(true) {
            continue;
        }
        let Some(token) = el["element_token"].as_str().filter(|t| !t.is_empty()) else {
            continue;
        };
        let role = el["role"].as_str().unwrap_or("generic").to_string();
        let name = el["label"].as_str().or_else(|| el["description"].as_str()).unwrap_or_default().trim().to_string();
        let has_actions = el["actions"].as_array().is_some_and(|a| !a.is_empty());
        if name.is_empty() && !has_actions {
            continue;
        }
        let ancestor = el["parent_index"].as_u64().and_then(|pi| labels_by_idx.get(&pi)).cloned().unwrap_or_default();
        let mut state_parts: Vec<String> = Vec::new();
        if let Some(desc) = el["description"].as_str().filter(|d| !d.is_empty() && *d != name) {
            state_parts.push(desc.to_string());
        }
        if el["selected"].as_bool() == Some(true) {
            state_parts.push("selected".into());
        }
        let value = el["value"].as_str().map(String::from);
        let order = cands.len();
        cands.push(Candidate {
            id: token.to_string(),
            role,
            name,
            ancestor,
            state: state_parts.join(", "),
            value,
            lexical: 0.0,
            order,
        });
    }
    (snapshot_id, cands, truncated)
}

fn norm_app_key(s: &str) -> String {
    s.trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c == '-' || c == '_' || c == ' ' { '.' } else { c })
        .collect()
}

fn match_window(wins: &[DesktopWindow], query: &str) -> Option<DesktopWindow> {
    let q = norm_app_key(query);
    if q.is_empty() {
        return wins.first().cloned();
    }
    wins.iter()
        .find(|w| norm_app_key(&w.app_name) == q || norm_app_key(&w.title) == q)
        .or_else(|| wins.iter().find(|w| norm_app_key(&w.app_name).contains(&q) || norm_app_key(&w.title).contains(&q)))
        .cloned()
}

impl CuaDesktop {
    pub fn from_env() -> Option<CuaDesktop> {
        let candidates = [
            std::env::var("DOMSTEP_DESKTOP_SOCKET").ok(),
            std::env::var("DESKDIVE_CUA_SOCKET").ok(),
            std::env::var("XDG_RUNTIME_DIR").ok().map(|r| format!("{r}/cua-sway/cua-driver.sock")),
        ];
        let socket = candidates.into_iter().flatten().map(PathBuf::from).find(|p| is_live_socket(p))?;
        let bin = tool_path("DOMSTEP_CUA_DRIVER", "cua-driver");
        Some(CuaDesktop { bin, socket, rpc: Arc::new(Mutex::new(None)) })
    }

    pub fn call(&self, tool: &str, args: Value, timeout: Duration) -> Result<Value, String> {
        if !is_live_socket(&self.socket) {
            return Err(format!("desktop socket unavailable: {}", self.socket.display()));
        }
        let mut guard = self.rpc.lock().map_err(|_| "cua-driver session lock poisoned".to_string())?;
        if guard.as_ref().is_none_or(RpcChild::is_dead) {
            let mut cmd = Command::new(&self.bin);
            cmd.args(["mcp", "--socket"]).arg(&self.socket);
            let mut child = RpcChild::spawn(cmd, MAX_LINE).map_err(|e| format!("cua-driver mcp spawn: {e}"))?;
            child.initialize(10_000).map_err(|e| format!("cua-driver mcp init: {e}"))?;
            *guard = Some(child);
        }
        let rpc = guard.as_mut().ok_or("cua-driver mcp session missing")?;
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
                return Err(format!("cua-driver {tool} failed: {e}"));
            }
        };
        drop(guard);
        let out = tool_output(&result);
        if out.is_error {
            return Err(format!("cua-driver {tool} error: {}", out.text.chars().take(240).collect::<String>()));
        }
        let payload = out
            .structured
            .or_else(|| serde_json::from_str::<Value>(&out.text).ok())
            .unwrap_or_else(|| json!({"text": out.text}));
        if payload["status"].as_str() == Some("refused") {
            return Err(format!("cua-driver {tool} refused: {}", payload["refusal"]["message"].as_str().unwrap_or("denied")));
        }
        Ok(payload)
    }

    pub fn list_windows(&self) -> Result<Vec<DesktopWindow>, String> {
        let v = self.call("list_windows", json!({}), CALL_TIMEOUT)?;
        Ok(parse_windows(&v))
    }

    pub fn find_window(&self, app_query: &str) -> Result<Option<DesktopWindow>, String> {
        Ok(match_window(&self.list_windows()?, app_query))
    }

    pub fn launch_app(&self, name: &str, timeout_ms: u64) -> Result<DesktopWindow, String> {
        let before: std::collections::HashSet<u64> =
            self.list_windows().unwrap_or_default().into_iter().map(|w| w.window_id).collect();
        let launch = self.call("launch_app", json!({"name": name}), CALL_TIMEOUT)?;
        let launched_wins = parse_windows(&launch);
        if let Some(w) = match_window(&launched_wins, name) {
            return Ok(w);
        }
        let deadline = Instant::now() + Duration::from_millis(timeout_ms.clamp(500, 8_000));
        while Instant::now() < deadline {
            let wins = self.list_windows()?;
            if let Some(w) = match_window(&wins, name)
                .or_else(|| wins.into_iter().find(|w| !before.contains(&w.window_id)))
            {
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
                "pid": win.pid,
                "window_id": win.window_id,
                "tree_format": "elements",
                "include_screenshot": false,
                "max_elements": 250
            }),
            CALL_TIMEOUT,
        )?;
        let (snapshot_id, candidates, truncated) = parse_candidates(&v);
        Ok(DesktopSnapshot { window: win.clone(), snapshot_id, candidates, truncated })
    }

    pub fn act(&self, verb: Verb, win: &DesktopWindow, token: Option<&str>, value: Option<&str>) -> Result<Value, String> {
        match verb {
            Verb::Click => {
                let tok = token.ok_or("click needs element_token")?;
                self.call("click", json!({"pid": win.pid, "element_token": tok, "button": "left", "count": 1}), CALL_TIMEOUT)
            }
            Verb::Fill | Verb::Select => {
                let tok = token.ok_or("fill needs element_token")?;
                let val = value.ok_or("fill needs value")?;
                match self.call("set_value", json!({"pid": win.pid, "element_token": tok, "value": val}), CALL_TIMEOUT) {
                    Ok(v) => Ok(v),
                    Err(_) => {
                        let _ = self.call("click", json!({"pid": win.pid, "element_token": tok, "button": "left", "count": 1}), CALL_TIMEOUT)?;
                        self.call("type_text", json!({"pid": win.pid, "text": val}), CALL_TIMEOUT)
                    }
                }
            }
            Verb::Press => {
                let key = value.ok_or("press needs key")?;
                self.call("press_key", json!({"pid": win.pid, "key": key}), CALL_TIMEOUT)
            }
            Verb::Scroll => {
                let dir = if value.is_some_and(|v| v.eq_ignore_ascii_case("up")) { "up" } else { "down" };
                self.call("scroll", json!({"pid": win.pid, "window_id": win.window_id, "direction": dir, "amount": 3, "by": "line"}), CALL_TIMEOUT)
            }
            _ => Err(format!("verb {} unsupported on desktop AT-SPI", verb.as_str())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_cua_driver_elements_and_windows() {
        let win_json = json!({"windows": [{"pid": 42, "window_id": 5, "app_name": "org.gnome.Calculator", "title": "Calculator [org.gnome.Calculator]"}]});
        let wins = parse_windows(&win_json);
        assert_eq!(wins.len(), 1);
        assert_eq!(match_window(&wins, "calculator").unwrap().window_id, 5);
        assert_eq!(match_window(&wins, "gnome-calculator").unwrap().window_id, 5);

        let state = json!({
            "snapshot_id": "s00000001",
            "truncated": false,
            "elements": [
                {"element_index": 0, "element_token": "s00000001:0", "role": "window", "label": "Calculator", "enabled": true, "actions": ["win.close"]},
                {"element_index": 4, "element_token": "s00000001:4", "role": "generic", "enabled": true, "actions": ["cal.clear"]},
                {"element_index": 8, "element_token": "s00000001:8", "role": "button", "label": "7", "parent_index": 0, "enabled": true, "actions": ["click"]},
                {"element_index": 9, "element_token": "s00000001:9", "role": "button", "label": "Disabled", "enabled": false, "actions": ["click"]}
            ]
        });
        let (sid, cands, trunc) = parse_candidates(&state);
        assert_eq!(sid, "s00000001");
        assert!(!trunc);
        assert_eq!(cands.len(), 3);
        let seven = cands.iter().find(|c| c.name == "7").unwrap();
        assert_eq!((seven.id.as_str(), seven.role.as_str(), seven.ancestor.as_str()), ("s00000001:8", "button", "Calculator"));
    }
}
