use super::{ControlPoll, OverlayState};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const CONNECT_WAIT_MS: u64 = 2_500;
const IO_TIMEOUT: Duration = Duration::from_millis(1_500);

static LAST_OWNER: OnceLock<Mutex<Option<(PathBuf, u32, String)>>> = OnceLock::new();
static LAST_WIN_GEOM: OnceLock<Mutex<Option<(u64, [i64; 4])>>> = OnceLock::new();

fn owner_cache() -> &'static Mutex<Option<(PathBuf, u32, String)>> {
    LAST_OWNER.get_or_init(|| Mutex::new(None))
}
fn geom_cache() -> &'static Mutex<Option<(u64, [i64; 4])>> { LAST_WIN_GEOM.get_or_init(|| Mutex::new(None)) }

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

fn find_panel_bin() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("PERTINAX_PANEL_BIN") {
        let path = PathBuf::from(p.trim());
        if path.is_file() {
            return Some(path);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("pertinax-panel");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        for cand in [dir.join("pertinax-panel"), dir.join("../panel/pertinax_panel.py")] {
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    let repo_cand = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("panel/pertinax_panel.py");
    repo_cand.is_file().then_some(repo_cand)
}

fn exchange(path: &Path, req: &Value) -> Result<Value, String> {
    let mut stream = UnixStream::connect(path).map_err(|e| e.to_string())?;
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
    let mut line = serde_json::to_string(req).map_err(|e| e.to_string())?;
    line.push('\n');
    stream.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
    let mut reader = BufReader::new(stream);
    let mut resp = String::new();
    let n = reader.read_line(&mut resp).map_err(|e| e.to_string())?;
    if n == 0 {
        return Err("panel closed connection".into());
    }
    serde_json::from_str(&resp).map_err(|e| e.to_string())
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

fn spawn_panel(path: &Path) -> Option<()> {
    let ctx = super::latch::current_session();
    let bin = find_panel_bin()?;
    let mut cmd = if bin.extension().is_some_and(|e| e == "py") {
        let mut c = Command::new("python3");
        c.arg(&bin);
        c
    } else {
        Command::new(&bin)
    };
    crate::desktop::session_env::discover().apply_to(&mut cmd);
    cmd.env("GDK_BACKEND", "x11")
        .env("PERTINAX_PANEL_SOCK", path)
        .env("PERTINAX_PANEL_OWNER_PID", ctx.owner_pid.to_string())
        .env("PERTINAX_PANEL_SESSION_ID", &ctx.session_id)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    unsafe {
        use std::os::unix::process::CommandExt;
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }
    let mut child = cmd.spawn().ok()?;
    std::thread::spawn(move || { let _ = child.wait(); });
    let deadline = Instant::now() + Duration::from_millis(CONNECT_WAIT_MS);
    while Instant::now() < deadline {
        if UnixStream::connect(path).is_ok() {
            *owner_cache().lock().unwrap_or_else(|e| e.into_inner()) =
                Some((path.to_path_buf(), ctx.owner_pid, ctx.session_id));
            if let Some(wid) = ctx.window_id {
                let mut req = json!({"cmd": "target_window", "window_id": wid});
                if let Some((w, g)) = *geom_cache().lock().unwrap_or_else(|e| e.into_inner()) && w == wid { req["geom"] = json!(g); }
                let _ = exchange(path, &req);
            }
            return Some(());
        }
        std::thread::sleep(Duration::from_millis(30));
    }
    None
}

fn sync_owner_if_changed(path: &Path) {
    let ctx = super::latch::current_session();
    let key = (path.to_path_buf(), ctx.owner_pid, ctx.session_id);
    let mut guard = owner_cache().lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref() == Some(&key) {
        return;
    }
    if exchange(path, &json!({"cmd": "owner", "pid": key.1, "session_id": key.2})).is_ok() {
        *guard = Some(key);
    }
}

fn send_ensured(req: &Value) -> Result<Value, String> {
    let path = sock_path().ok_or("panel socket unavailable")?;
    if let Ok(resp) = exchange(&path, req) {
        sync_owner_if_changed(&path);
        return Ok(resp);
    }
    *owner_cache().lock().unwrap_or_else(|e| e.into_inner()) = None;
    spawn_panel(&path).ok_or("failed to start panel")?;
    exchange(&path, req)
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
mod tests {
    use super::*;
    use crate::browse::overlay::{TrailState, TrailStep};
    use std::os::unix::net::UnixListener;

    #[test]
    fn panel_ipc_round_trips_state_status_poll_trail_and_close() {
        let dir = std::env::temp_dir().join(format!("pertinax-panel-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("panel.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let srv = std::thread::spawn(move || {
            let mut seen = Vec::new();
            for _ in 0..6 {
                let (mut s, _) = listener.accept().unwrap();
                let mut line = String::new();
                BufReader::new(&s).read_line(&mut line).unwrap();
                let req: Value = serde_json::from_str(&line).unwrap();
                let cmd = req["cmd"].as_str().unwrap().to_string();
                let resp = match cmd.as_str() {
                    "poll" => json!({"ok": true, "paused": true, "auto_paused": false, "stopped": false, "steer": "try issues"}),
                    "prior_trail" => json!({"ok": true, "labels": ["Click \"Docs\""]}),
                    _ => json!({"ok": true}),
                };
                seen.push(cmd);
                let mut out = serde_json::to_string(&resp).unwrap();
                out.push('\n');
                s.write_all(out.as_bytes()).unwrap();
            }
            seen
        });

        let state = OverlayState {
            steps: vec![TrailStep { label: "Fill Search".into(), state: TrailState::Pending }],
            active_index: 0,
            status: "planning".into(),
            llm_text: Some("checking".into()),
            steer_error: None,
            target_rect: None,
            target_ref: None,
            target_prob: None,
            run_id: None,
            task: None,
            viewport_h: None,
        };
        send_state_to(&sock, &state).unwrap();
        send_status_to(&sock, "thinking", Some("low margin"), Some("Click Docs")).unwrap();
        let p = poll_from(&sock).unwrap();
        assert!(p.paused && !p.stopped && p.steer.as_deref() == Some("try issues"));
        set_prior_trail_to(&sock, &["Click \"Docs\"".into()]);
        assert_eq!(read_prior_trail_from(&sock), vec!["Click \"Docs\"".to_string()]);
        close_on(&sock).unwrap();

        assert_eq!(srv.join().unwrap(), vec!["state", "status", "poll", "set_prior_trail", "prior_trail", "close"]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
