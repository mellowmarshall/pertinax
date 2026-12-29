use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

pub const SESSION_TTL_MS: u64 = 600_000;
pub const PID_STOP_TTL_MS: u64 = 30_000;
pub const WIN_TTL_MS: u64 = 120_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionCtx {
    pub session_id: String,
    pub owner_pid: u32,
    pub window_id: Option<u64>,
}

#[derive(Debug, Clone, Deserialize, Serialize, Default, PartialEq, Eq)]
pub struct LatchRecord {
    #[serde(default)]
    pub session_id: String,
    #[serde(default)]
    pub owner_pid: u32,
    #[serde(default)]
    pub window_id: Option<u64>,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub ts_ms: u64,
}

static SESSION: OnceLock<Mutex<SessionCtx>> = OnceLock::new();
static BOOT_NONCE: OnceLock<u128> = OnceLock::new();
static NEXT_SEQ: AtomicU64 = AtomicU64::new(2);

fn boot_nonce() -> u128 {
    *BOOT_NONCE.get_or_init(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    })
}

#[cfg(test)]
thread_local! {
    static TEST_STOPPED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TEST_DISMISSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn session_lock() -> &'static Mutex<SessionCtx> {
    SESSION.get_or_init(|| {
        let pid = std::process::id();
        let boot = boot_nonce();
        Mutex::new(SessionCtx {
            session_id: format!("s-{pid}-{boot}-1"),
            owner_pid: pid,
            window_id: None,
        })
    })
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub fn stop_path(sock: &Path) -> PathBuf {
    sock.parent().unwrap_or_else(|| Path::new(".")).join("stop.json")
}

pub fn dismiss_path(sock: &Path) -> PathBuf {
    sock.parent().unwrap_or_else(|| Path::new(".")).join("dismiss.json")
}

pub fn read_latch(path: &Path) -> Option<LatchRecord> {
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

pub fn matches_stop(rec: &LatchRecord, ctx: &SessionCtx, now: u64) -> bool {
    let age = now.saturating_sub(rec.ts_ms);
    (!rec.session_id.is_empty() && rec.session_id == ctx.session_id && age <= SESSION_TTL_MS)
        || (rec.owner_pid != 0 && rec.owner_pid == ctx.owner_pid && age <= PID_STOP_TTL_MS)
        || (ctx.window_id.is_some() && rec.window_id == ctx.window_id && age <= WIN_TTL_MS)
}

pub fn matches_dismiss(rec: &LatchRecord, ctx: &SessionCtx, now: u64) -> bool {
    let age = now.saturating_sub(rec.ts_ms);
    (!rec.session_id.is_empty() && rec.session_id == ctx.session_id && age <= SESSION_TTL_MS)
        || (ctx.window_id.is_some() && rec.window_id == ctx.window_id && age <= WIN_TTL_MS)
}

pub fn is_stopped_at(sock: &Path, ctx: &SessionCtx) -> bool {
    read_latch(&stop_path(sock)).is_some_and(|r| matches_stop(&r, ctx, now_ms()))
}

pub fn is_dismissed_at(sock: &Path, ctx: &SessionCtx) -> bool {
    read_latch(&dismiss_path(sock)).is_some_and(|r| matches_dismiss(&r, ctx, now_ms()))
}

pub fn clear_if_matches(path: &Path, ctx: &SessionCtx, is_stop: bool) {
    let Some(rec) = read_latch(path) else { return };
    let now = now_ms();
    let age = now.saturating_sub(rec.ts_ms);
    let matched = if is_stop {
        matches_stop(&rec, ctx, now)
    } else {
        matches_dismiss(&rec, ctx, now)
    };
    if matched || age > SESSION_TTL_MS {
        let _ = std::fs::remove_file(path);
    }
}

pub fn current_session() -> SessionCtx {
    session_lock().lock().unwrap_or_else(|e| e.into_inner()).clone()
}

pub fn set_window_id(wid: Option<u64>) {
    session_lock().lock().unwrap_or_else(|e| e.into_inner()).window_id = wid;
}

pub fn rotate_session(sock: Option<&Path>) -> String {
    let old = current_session();
    if let Some(p) = sock {
        clear_if_matches(&dismiss_path(p), &old, false);
        if let Some(rec) = read_latch(&stop_path(p))
            && now_ms().saturating_sub(rec.ts_ms) > SESSION_TTL_MS
        {
            let _ = std::fs::remove_file(stop_path(p));
        }
    }
    let seq = NEXT_SEQ.fetch_add(1, Ordering::Relaxed);
    let boot = boot_nonce();
    let mut guard = session_lock().lock().unwrap_or_else(|e| e.into_inner());
    guard.session_id = format!("s-{}-{boot}-{seq}", guard.owner_pid);
    guard.window_id = None;
    guard.session_id.clone()
}

pub fn is_stopped() -> bool {
    #[cfg(test)]
    {
        return TEST_STOPPED.with(|c| c.get());
    }
    #[cfg(not(test))]
    {
        super::panel::sock_path().is_some_and(|p| is_stopped_at(&p, &current_session()))
    }
}

pub fn is_dismissed() -> bool {
    #[cfg(test)]
    {
        return TEST_DISMISSED.with(|c| c.get());
    }
    #[cfg(not(test))]
    {
        super::panel::sock_path().is_some_and(|p| is_dismissed_at(&p, &current_session()))
    }
}

#[cfg(test)]
pub struct TestLatchGuard {
    prev_stopped: bool,
    prev_dismissed: bool,
}

#[cfg(test)]
impl TestLatchGuard {
    pub fn set(stopped: bool, dismissed: bool) -> Self {
        let prev_stopped = TEST_STOPPED.with(|c| c.replace(stopped));
        let prev_dismissed = TEST_DISMISSED.with(|c| c.replace(dismissed));
        TestLatchGuard { prev_stopped, prev_dismissed }
    }

    pub fn stopped() -> Self {
        Self::set(true, false)
    }

    pub fn dismissed() -> Self {
        Self::set(false, true)
    }
}

#[cfg(test)]
impl Drop for TestLatchGuard {
    fn drop(&mut self) {
        TEST_STOPPED.with(|c| c.set(self.prev_stopped));
        TEST_DISMISSED.with(|c| c.set(self.prev_dismissed));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_json(path: &Path, rec: &LatchRecord) {
        std::fs::write(path, serde_json::to_string(rec).unwrap()).unwrap();
    }

    #[test]
    fn matches_stop_and_dismiss_by_session_pid_window_and_ttl() {
        let now = 1_000_000u64;
        let ctx = SessionCtx { session_id: "s-10-1".into(), owner_pid: 10, window_id: Some(42) };
        let other = SessionCtx { session_id: "s-99-1".into(), owner_pid: 99, window_id: Some(77) };

        let by_sid = LatchRecord { session_id: "s-10-1".into(), owner_pid: 0, window_id: None, reason: "user_stopped".into(), ts_ms: now - 5_000 };
        assert!(matches_stop(&by_sid, &ctx, now));
        assert!(matches_dismiss(&by_sid, &ctx, now));
        assert!(!matches_stop(&by_sid, &other, now));
        assert!(!matches_stop(&by_sid, &ctx, now + SESSION_TTL_MS));

        let by_pid = LatchRecord { session_id: "old".into(), owner_pid: 10, window_id: None, reason: "user_stopped".into(), ts_ms: now - 10_000 };
        assert!(matches_stop(&by_pid, &ctx, now));
        assert!(!matches_dismiss(&by_pid, &ctx, now));
        assert!(!matches_stop(&by_pid, &other, now));
        assert!(!matches_stop(&by_pid, &ctx, now + PID_STOP_TTL_MS));

        let by_win = LatchRecord { session_id: "other".into(), owner_pid: 55, window_id: Some(42), reason: "user_closed".into(), ts_ms: now - 10_000 };
        assert!(matches_stop(&by_win, &ctx, now));
        assert!(matches_dismiss(&by_win, &ctx, now));
        assert!(!matches_dismiss(&by_win, &other, now));
        assert!(!matches_dismiss(&by_win, &ctx, now + WIN_TTL_MS));
    }

    #[test]
    fn clear_if_matches_and_disk_helpers_isolate_sessions() {
        let dir = std::env::temp_dir().join(format!("pertinax-latch-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("panel.sock");
        let now = now_ms();
        let mine = SessionCtx { session_id: "s-10-2".into(), owner_pid: 10, window_id: Some(5) };
        let other = SessionCtx { session_id: "s-20-1".into(), owner_pid: 20, window_id: Some(9) };

        write_json(&stop_path(&sock), &LatchRecord { session_id: "s-10-2".into(), owner_pid: 10, window_id: Some(5), reason: "user_stopped".into(), ts_ms: now });
        write_json(&dismiss_path(&sock), &LatchRecord { session_id: "s-20-1".into(), owner_pid: 20, window_id: Some(9), reason: "user_closed".into(), ts_ms: now });
        assert!(is_stopped_at(&sock, &mine));
        assert!(!is_stopped_at(&sock, &other));
        assert!(!is_dismissed_at(&sock, &mine));
        assert!(is_dismissed_at(&sock, &other));

        clear_if_matches(&dismiss_path(&sock), &mine, false);
        assert!(dismiss_path(&sock).exists(), "must not clear unrelated session dismiss");
        clear_if_matches(&dismiss_path(&sock), &other, false);
        assert!(!dismiss_path(&sock).exists());

        clear_if_matches(&stop_path(&sock), &mine, true);
        assert!(!stop_path(&sock).exists());
        let s1 = rotate_session(None);
        let s2 = rotate_session(None);
        assert_ne!(s1, s2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
