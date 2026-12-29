use super::panel_proc::{exchange, geom_cache, owner_cache, send_ensured, spawn_panel, sync_owner_if_changed};
use super::{ControlPoll, OverlayState};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

pub fn sock_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("PERTINAX_PANEL_SOCK") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    let dir = std::env::var("XDG_RUNTIME_DIR")
        .ok()
        .filter(|d| !d.trim().is_empty())
        .or_else(|| crate::desktop::session_env::discover().xdg_runtime_dir)?;
    Some(PathBuf::from(dir).join("pertinax").join("panel.sock"))
}

pub fn enabled() -> bool {
    if cfg!(test) {
        return false;
    }
    if std::env::var("PERTINAX_PANEL").ok().as_deref() == Some("0") {
        return false;
    }
    crate::desktop::session_env::discover().has_display() && sock_path().is_some()
}

pub fn is_stopped() -> bool {
    super::latch::is_stopped()
}

pub fn is_dismissed() -> bool {
    super::latch::is_dismissed()
}

pub fn rotate_session() -> String {
    super::latch::rotate_session(sock_path().as_deref())
}

pub fn ensure_running() -> Option<PathBuf> {
    if is_stopped() || is_dismissed() {
        return None;
    }
    let path = sock_path()?;
    if path.exists() {
        sync_owner_if_changed(&path);
        if owner_cache().lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|(p, _, _)| p == &path) {
            return Some(path);
        }
    }
    spawn_panel(&path)?;
    Some(path)
}

#[cfg(test)]
pub fn send_state_to(path: &Path, state: &OverlayState) -> Result<(), String> {
    let r = exchange(path, &json!({"cmd": "state", "state": state}))?;
    if r["ok"].as_bool() == Some(true) { Ok(()) } else { Err(r["error"].as_str().unwrap_or("panel rejected state").into()) }
}

#[cfg(test)]
pub fn send_status_to(path: &Path, status: &str, text: Option<&str>, active_step: Option<&str>) -> Result<(), String> {
    let r = exchange(
        path,
        &json!({"cmd": "status", "status": status, "llm_text": text, "active_step": active_step}),
    )?;
    if r["ok"].as_bool() == Some(true) { Ok(()) } else { Err(r["error"].as_str().unwrap_or("panel rejected status").into()) }
}

pub fn poll_from_opts(path: &Path, peek: bool) -> Result<ControlPoll, String> {
    let r = exchange(path, &json!({"cmd": "poll", "peek": peek}))?;
    Ok(parse_poll(&r))
}

fn parse_poll(r: &Value) -> ControlPoll {
    ControlPoll {
        paused: r["paused"].as_bool().unwrap_or(false),
        auto_paused: r["auto_paused"].as_bool().unwrap_or(false),
        stopped: r["stopped"].as_bool().unwrap_or(false),
        steer: r["steer"].as_str().map(str::trim).filter(|s| !s.is_empty()).map(String::from),
        human_actions: Vec::new(),
        idle_ms: None,
        full_auto: r.get("full_auto").and_then(Value::as_bool),
        focus_mode: r.get("focus_mode").and_then(Value::as_str).map(|s| s == "focus"),
        natural_input: r.get("input_mode").and_then(Value::as_str).map(|s| s != "dom"),
        confirm_decision: r.get("confirm_decision").and_then(Value::as_bool),
    }
}

pub fn peek() -> Option<ControlPoll> {
    if is_stopped() {
        return Some(ControlPoll { stopped: true, ..ControlPoll::default() });
    }
    if !enabled() {
        return None;
    }
    let path = sock_path()?;
    if path.exists() {
        poll_from_opts(&path, true).ok().or_else(|| Some(ControlPoll::default()))
    } else {
        Some(ControlPoll::default())
    }
}

pub fn poll_consume_confirm() -> Option<ControlPoll> {
    if is_stopped() {
        return Some(ControlPoll { stopped: true, ..ControlPoll::default() });
    }
    if !enabled() {
        return None;
    }
    let path = sock_path()?;
    if !path.exists() {
        return Some(ControlPoll::default());
    }
    let r = exchange(&path, &json!({"cmd": "poll", "consume_confirm": true})).ok()?;
    Some(parse_poll(&r))
}

pub fn prompt_confirm(label: &str, detail: &str) -> bool {
    if !enabled() || is_stopped() || is_dismissed() {
        return false;
    }
    send_ensured(&json!({"cmd": "confirm_prompt", "label": label, "detail": detail})).is_ok()
}

pub fn poll_from(path: &Path) -> Result<ControlPoll, String> {
    poll_from_opts(path, false)
}

pub fn read_prior_trail_from(path: &Path) -> Vec<String> {
    exchange(path, &json!({"cmd": "prior_trail"}))
        .ok()
        .and_then(|r| r["labels"].as_array().cloned())
        .map(|arr| arr.into_iter().filter_map(|v| v.as_str().map(String::from)).collect())
        .unwrap_or_default()
}

pub fn set_prior_trail_to(path: &Path, labels: &[String]) {
    let _ = exchange(path, &json!({"cmd": "set_prior_trail", "labels": labels}));
}

pub fn clear_ctrl_on(path: &Path, reset_trail: bool) {
    let sid = super::latch::current_session().session_id;
    let _ = exchange(path, &json!({"cmd": "clear_ctrl", "reset_trail": reset_trail, "session_id": sid}));
}

pub fn close_on(path: &Path) -> Result<(), String> {
    let _ = exchange(path, &json!({"cmd": "close"}))?;
    Ok(())
}

pub fn send_state(state: &OverlayState) -> bool {
    if !enabled() || is_stopped() || is_dismissed() {
        return false;
    }
    send_ensured(&json!({"cmd": "state", "state": state})).is_ok_and(|r| r["ok"].as_bool() == Some(true))
}

pub fn send_status(status: &str, text: Option<&str>, active_step: Option<&str>) -> bool {
    if status == "clear" {
        return close();
    }
    if !enabled() || is_stopped() || is_dismissed() {
        return false;
    }
    let req = json!({"cmd": "status", "status": status, "llm_text": text, "active_step": active_step});
    if matches!(status, "done" | "stopped") {
        let Some(path) = sock_path() else { return false };
        let _ = path.exists().then(|| exchange(&path, &req));
        return true;
    }
    send_ensured(&req).is_ok_and(|r| r["ok"].as_bool() == Some(true))
}

pub fn poll() -> Option<ControlPoll> {
    if is_stopped() {
        return Some(ControlPoll { stopped: true, ..ControlPoll::default() });
    }
    if !enabled() {
        return None;
    }
    let path = sock_path()?;
    if path.exists() {
        poll_from(&path).ok().or_else(|| Some(ControlPoll::default()))
    } else {
        Some(ControlPoll::default())
    }
}

pub fn read_prior_trail() -> Option<Vec<String>> {
    if !enabled() {
        return None;
    }
    let path = sock_path()?;
    if !path.exists() {
        return None;
    }
    Some(read_prior_trail_from(&path))
}

pub fn write_prior_trail(labels: &[String]) -> bool {
    if !enabled() {
        return false;
    }
    let Some(path) = ensure_running() else { return false };
    set_prior_trail_to(&path, labels);
    true
}

pub fn clear_pause(text: Option<&str>) -> bool {
    if !enabled() || is_stopped() || is_dismissed() {
        return false;
    }
    let Some(path) = sock_path() else { return false };
    if !path.exists() {
        return false;
    }
    exchange(&path, &json!({"cmd": "unpause", "llm_text": text})).is_ok()
}

pub fn clear_ctrl(reset_trail: bool) -> bool {
    if !enabled() {
        return false;
    }
    let Some(path) = sock_path() else { return false };
    if !path.exists() {
        return false;
    }
    clear_ctrl_on(&path, reset_trail);
    true
}

pub fn send_plan(
    goal: Option<&str>,
    tasks: Option<&[String]>,
    active_task: Option<&str>,
    done_tasks: Option<&[String]>,
    failed_tasks: Option<&[String]>,
) -> bool {
    if !enabled() || is_stopped() || is_dismissed() {
        return false;
    }
    if goal.is_none() && tasks.is_none() && active_task.is_none() && done_tasks.is_none() && failed_tasks.is_none() {
        return true;
    }
    let mut req = serde_json::Map::new();
    req.insert("cmd".into(), json!("plan"));
    if let Some(g) = goal {
        req.insert("goal".into(), json!(g));
    }
    if let Some(ts) = tasks {
        req.insert("tasks".into(), json!(ts));
    }
    if let Some(at) = active_task {
        req.insert("active_task".into(), json!(at));
    }
    if let Some(dt) = done_tasks {
        req.insert("done_tasks".into(), json!(dt));
    }
    if let Some(ft) = failed_tasks {
        req.insert("failed_tasks".into(), json!(ft));
    }
    let body = Value::Object(req);
    send_ensured(&body).is_ok_and(|r| r["ok"].as_bool() == Some(true))
}

pub fn set_target_window(window_id: u64, geom: Option<[i64; 4]>) -> bool {
    super::latch::set_window_id(Some(window_id));
    if let Some(g) = geom { *geom_cache().lock().unwrap_or_else(|e| e.into_inner()) = Some((window_id, g)); }
    if !enabled() || is_stopped() || is_dismissed() {
        return false;
    }
    let Some(path) = sock_path() else { return false };
    if !path.exists() {
        return false;
    }
    let ctx = super::latch::current_session();
    let _ = exchange(&path, &json!({"cmd": "owner", "pid": ctx.owner_pid, "session_id": ctx.session_id}));
    let mut req = json!({"cmd": "target_window", "window_id": window_id});
    if let Some(g) = geom {
        req["geom"] = json!(g);
    }
    exchange(&path, &req).is_ok()
}

pub fn covers_point(x: i64, y: i64) -> bool {
    if !enabled() || is_stopped() || is_dismissed() {
        return false;
    }
    let Some(path) = sock_path() else { return false };
    if !path.exists() {
        return false;
    }
    let Ok(r) = exchange(&path, &json!({"cmd": "geometry"})) else {
        return false;
    };
    let (Some(px), Some(py), Some(pw), Some(ph)) = (r["x"].as_i64(), r["y"].as_i64(), r["w"].as_i64(), r["h"].as_i64()) else {
        return false;
    };
    pw > 0 && ph > 0 && x >= px && x < px + pw && y >= py && y < py + ph
}

pub fn close() -> bool {
    let Some(path) = sock_path() else { return false };
    if !path.exists() {
        return true;
    }
    close_on(&path).is_ok()
}

#[cfg(test)]
mod tests;
