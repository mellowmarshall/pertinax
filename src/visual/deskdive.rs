use super::{VisualOutcome, VisualRequest, VisualStatus, VisualTier, confirm_blocked};
use crate::browse::client::{ClientError, tool_output, tool_path};
use crate::grammar::step::Verb;
use crate::run::escalate::Reason;
use crate::stdio_rpc::{RpcChild, strip_secrets};
use serde_json::{Value, json};
use std::os::unix::fs::FileTypeExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

const MAX_LINE: usize = 16 * 1024 * 1024;
const INIT_MS: u64 = 10_000;
const OBSERVE_MS: u64 = 8_000;
const DONE: &[&str] = &["completed", "complete", "done", "ok", "verified", "confirmed", "succeeded", "success"];
const STRIPPED: &[&str] = &[
    "DESKDIVE_UINPUT", "DISPLAY", "DESKDIVE_SESSION", "XAUTHORITY", "WAYLAND_SOCKET", "DBUS_SESSION_BUS_ADDRESS", "DESKTOP_SESSION", "GDMSESSION",
    "KDE_FULL_SESSION", "HYPRLAND_INSTANCE_SIGNATURE", "CUA_SOCKET", "DESKDIVE_CUA_DRIVER",
];
const RPC_BUSY: i64 = -32002;
const RPC_REVIEWING: i64 = -32001;

#[derive(Debug, Clone, PartialEq)]
pub struct SwayEnv {
    pub swaysock: PathBuf,
    pub cua_socket: PathBuf,
    pub wayland: String,
    pub home: Option<PathBuf>,
}

fn is_socket(p: &Path) -> bool {
    std::fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_socket())
}

pub fn sway_env(get: impl Fn(&str) -> Option<String>) -> Result<Option<SwayEnv>, String> {
    if get("PERTINAX_VISUAL_SWAY").as_deref() != Some("1") {
        return Ok(None);
    }
    let sock = |k: &str| -> Result<PathBuf, String> {
        let p = get(k).filter(|v| v.starts_with('/')).map(PathBuf::from).ok_or_else(|| format!("{k} must be an absolute socket path"))?;
        if is_socket(&p) { Ok(p) } else { Err(format!("{k} is not a live socket")) }
    };
    let swaysock = sock("SWAYSOCK")?;
    let cua_socket = sock("DESKDIVE_CUA_SOCKET")?;
    let wayland = get("PERTINAX_VISUAL_WAYLAND").filter(|w| !w.is_empty() && !w.contains('/')).ok_or("PERTINAX_VISUAL_WAYLAND must name the isolated Sway display")?;
    let live_desktop = !get("XDG_CURRENT_DESKTOP").unwrap_or_default().to_ascii_lowercase().contains("sway");
    if live_desktop && get("WAYLAND_DISPLAY").as_deref() == Some(wayland.as_str()) {
        return Err("PERTINAX_VISUAL_WAYLAND names the live desktop display".into());
    }
    let runtime = get("XDG_RUNTIME_DIR").filter(|r| r.starts_with('/')).ok_or("XDG_RUNTIME_DIR unset")?;
    if !is_socket(&Path::new(&runtime).join(&wayland)) {
        return Err("PERTINAX_VISUAL_WAYLAND is not a live display socket".into());
    }
    let home = get("PERTINAX_VISUAL_HOME").filter(|h| h.starts_with('/')).map(PathBuf::from);
    Ok(Some(SwayEnv { swaysock, cua_socket, wayland, home }))
}

pub fn command(env: &SwayEnv, bin: &Path) -> Command {
    let mut c = Command::new(bin);
    c.args(["mcp", "--session", "wayland", "--headless"]);
    for k in STRIPPED {
        c.env_remove(k);
    }
    strip_secrets(&mut c);
    c.env("WAYLAND_DISPLAY", &env.wayland)
        .env("SWAYSOCK", &env.swaysock)
        .env("DESKDIVE_CUA_SOCKET", &env.cua_socket)
        .env("XDG_CURRENT_DESKTOP", "sway")
        .env("XDG_SESSION_DESKTOP", "sway");
    if let Some(h) = &env.home {
        c.env("HOME", h);
    }
    c
}

type Spawn = Box<dyn FnMut() -> Result<RpcChild, ClientError>>;

pub struct DeskDiveVisual {
    spawn: Spawn,
    child: Option<RpcChild>,
}

enum Fail {
    Before(ClientError),
    During(ClientError),
}

impl DeskDiveVisual {
    pub fn from_env() -> Result<Option<DeskDiveVisual>, String> {
        let Some(env) = sway_env(|k| std::env::var(k).ok())? else { return Ok(None) };
        let bin = tool_path("PERTINAX_DESKDIVE", "deskdive");
        Ok(Some(DeskDiveVisual::with_spawner(Box::new(move || RpcChild::spawn(command(&env, &bin), MAX_LINE)))))
    }

    pub fn with_spawner(spawn: Spawn) -> DeskDiveVisual {
        DeskDiveVisual { spawn, child: None }
    }

    pub fn shutdown(&mut self) {
        self.child = None;
    }

    fn ensure(&mut self) -> Result<&mut RpcChild, ClientError> {
        if self.child.as_ref().is_none_or(RpcChild::is_dead) {
            self.child = None;
            let mut c = (self.spawn)()?;
            c.initialize(INIT_MS)?;
            self.child = Some(c);
        }
        self.child.as_mut().ok_or(ClientError::Spawn("no child".into()))
    }

    fn request(&mut self, method: &str, params: Value, timeout_ms: u64) -> Result<Value, ClientError> {
        let r = self.ensure().and_then(|c| c.request(method, params, timeout_ms));
        if r.is_err() && self.child.as_ref().is_some_and(RpcChild::is_dead) {
            self.child = None;
        }
        r
    }

    pub fn tools(&mut self) -> Result<Vec<String>, ClientError> {
        let r = self.request("tools/list", json!({}), INIT_MS)?;
        Ok(r["tools"].as_array().map(|a| a.iter().filter_map(|t| t["name"].as_str().map(String::from)).collect()).unwrap_or_default())
    }

    fn run_goal(&mut self, query: &str, expect: Option<&str>, budget_ms: u64) -> Result<Value, Fail> {
        let observe = json!({"name": "desktop_observe", "arguments": {"max_size": [320, 180]}});
        let obs = self.request("tools/call", observe, OBSERVE_MS).map_err(Fail::Before)?;
        if obs["isError"].as_bool() == Some(true) {
            return Ok(obs);
        }
        let mut step = json!({"do": {"click": {"target": {"query": query}, "button": "left", "count": 1}}});
        if let Some(e) = expect {
            step["expect"] = json!(e);
        }
        let goal = json!({"goal": format!("click {query}"), "steps": [step], "budget_ms": budget_ms, "max_retries": 0});
        self.request("tools/call", json!({"name": "desktop_goal", "arguments": goal}), budget_ms + 5_000).map_err(Fail::During)
    }
}

fn outcome(status: VisualStatus, confirm_required: bool, detail: Option<String>, t0: Instant) -> VisualOutcome {
    VisualOutcome::new(status, confirm_required, detail, t0.elapsed().as_millis() as u64)
}

fn goal_body(result: &Value) -> (String, Value) {
    let out = tool_output(result);
    let body = out.structured.or_else(|| serde_json::from_str(&out.text).ok()).unwrap_or(Value::Null);
    let s = ["status", "outcome", "stop_reason", "stopped", "result"].iter().find_map(|k| body[*k].as_str()).map(str::to_ascii_lowercase);
    let status = match (s, out.is_error) {
        (Some(s), _) => s,
        (None, true) if out.text.to_ascii_lowercase().contains("busy") => "busy".into(),
        (None, true) => "error".into(),
        (None, false) => "unknown".into(),
    };
    (status, body)
}

pub fn classify(result: &Value, t0: Instant) -> VisualOutcome {
    let (s, body) = goal_body(result);
    let mut o = if DONE.contains(&s.as_str()) {
        outcome(VisualStatus::Confirmed, false, Some(s), t0)
    } else if s.contains("confirm") {
        outcome(VisualStatus::Escalated, true, Some(s), t0)
    } else if s.contains("busy") {
        outcome(VisualStatus::Busy, false, Some(s), t0)
    } else {
        outcome(VisualStatus::Escalated, false, Some(s), t0)
    };
    o.gated_step = body["gated_step"].as_u64();
    o.resume_after_confirm = body["resume_after_confirm"].as_u64();
    o.timed_out_steps = body["steps"]
        .as_array()
        .map(|a| a.iter().enumerate().filter(|(_, st)| st["timed_out"].as_bool() == Some(true)).map(|(i, st)| st["index"].as_u64().unwrap_or(i as u64)).collect())
        .unwrap_or_default();
    o
}

fn rpc_code(e: &ClientError) -> Option<i64> {
    match e {
        ClientError::Protocol(s) => serde_json::from_str::<Value>(s).ok()?.get("code")?.as_i64(),
        _ => None,
    }
}

pub fn from_error(e: &ClientError, t0: Instant) -> VisualOutcome {
    match rpc_code(e) {
        Some(RPC_BUSY) => outcome(VisualStatus::Busy, false, Some("desktop busy".into()), t0),
        Some(RPC_REVIEWING) => outcome(VisualStatus::Escalated, true, Some("deskdive reviewing".into()), t0),
        _ => outcome(VisualStatus::Unavailable, false, Some(e.to_string()), t0),
    }
}

impl VisualTier for DeskDiveVisual {
    fn attempt(&mut self, req: &VisualRequest<'_>) -> VisualOutcome {
        let t0 = Instant::now();
        if confirm_blocked(req) {
            return outcome(VisualStatus::Escalated, true, Some("confirm guard".into()), t0);
        }
        let query = req.query.map(str::trim).filter(|q| !q.is_empty());
        let (Reason::OpaqueSurface, Verb::Click, Some(query)) = (req.reason, req.verb, query) else {
            return outcome(VisualStatus::Escalated, false, Some("not a visual click".into()), t0);
        };
        let budget = req.budget_ms.clamp(1_000, 90_000);
        for attempt in 0..2 {
            match self.run_goal(query, req.expect, budget) {
                Ok(r) => return classify(&r, t0),
                Err(Fail::Before(e)) if attempt == 0 && rpc_code(&e).is_none() && !matches!(e, ClientError::Protocol(_)) => continue,
                Err(Fail::Before(e) | Fail::During(e)) => return from_error(&e, t0),
            }
        }
        outcome(VisualStatus::Unavailable, false, None, t0)
    }
}

#[cfg(test)]
mod tests;
