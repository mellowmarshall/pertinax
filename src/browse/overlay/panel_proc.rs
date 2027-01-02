use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const CONNECT_WAIT_MS: u64 = 2_500;
const IO_TIMEOUT: Duration = Duration::from_millis(1_500);

type WinGeomCache = Mutex<Option<(u64, [i64; 4])>>;

static LAST_OWNER: OnceLock<Mutex<Option<(PathBuf, u32, String)>>> = OnceLock::new();
static LAST_WIN_GEOM: OnceLock<WinGeomCache> = OnceLock::new();
static PANEL_REAP_ACTIVE: AtomicUsize = AtomicUsize::new(0);

struct PanelChildGuard;
impl Drop for PanelChildGuard {
    fn drop(&mut self) {
        PANEL_REAP_ACTIVE.fetch_sub(1, Ordering::Release);
    }
}

pub fn has_live_child() -> bool {
    PANEL_REAP_ACTIVE.load(Ordering::Acquire) > 0
}

pub(super) fn owner_cache() -> &'static Mutex<Option<(PathBuf, u32, String)>> {
    LAST_OWNER.get_or_init(|| Mutex::new(None))
}

pub(super) fn geom_cache() -> &'static Mutex<Option<(u64, [i64; 4])>> {
    LAST_WIN_GEOM.get_or_init(|| Mutex::new(None))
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
        for cand in [
            dir.join("pertinax-panel"),
            dir.join("../panel/pertinax_panel.py"),
        ] {
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    let repo_cand = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("panel/pertinax_panel.py");
    repo_cand.is_file().then_some(repo_cand)
}

pub(super) fn exchange(path: &Path, req: &Value) -> Result<Value, String> {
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

pub(super) fn spawn_panel(path: &Path) -> Option<()> {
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
    PANEL_REAP_ACTIVE.fetch_add(1, Ordering::AcqRel);
    let guard = PanelChildGuard;
    std::thread::spawn(move || {
        let _guard = guard;
        let _ = child.wait();
    });
    let deadline = Instant::now() + Duration::from_millis(CONNECT_WAIT_MS);
    while Instant::now() < deadline {
        if UnixStream::connect(path).is_ok() {
            *owner_cache().lock().unwrap_or_else(|e| e.into_inner()) =
                Some((path.to_path_buf(), ctx.owner_pid, ctx.session_id));
            if let Some(wid) = ctx.window_id {
                let mut req = json!({"cmd": "target_window", "window_id": wid});
                if let Some((w, g)) = *geom_cache().lock().unwrap_or_else(|e| e.into_inner())
                    && w == wid
                {
                    req["geom"] = json!(g);
                }
                let _ = exchange(path, &req);
            }
            return Some(());
        }
        std::thread::sleep(Duration::from_millis(30));
    }
    None
}

pub(super) fn sync_owner_if_changed(path: &Path) {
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

pub(super) fn send_ensured(req: &Value) -> Result<Value, String> {
    let path = super::panel::sock_path().ok_or("panel socket unavailable")?;
    if let Ok(resp) = exchange(&path, req) {
        sync_owner_if_changed(&path);
        return Ok(resp);
    }
    *owner_cache().lock().unwrap_or_else(|e| e.into_inner()) = None;
    spawn_panel(&path).ok_or("failed to start panel")?;
    exchange(&path, req)
}
