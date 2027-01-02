use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Read;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const MAX_CIRCUITS: usize = 64;
const MAX_STATUS_BYTES: usize = 256;

#[derive(Debug, Clone, Copy)]
pub(super) enum CircuitState {
    Warmup,
    Healthy,
    HalfOpen,
    Open { until: Instant },
}

pub(super) struct HttpOptions<'a> {
    pub(super) request_timeout: Duration,
    pub(super) warmup_budget: Duration,
    pub(super) steady_budget: Duration,
    pub(super) cooldown: Duration,
    pub(super) status_path: Option<&'a Path>,
}

fn circuits() -> &'static Mutex<HashMap<String, CircuitState>> {
    static MAP: OnceLock<Mutex<HashMap<String, CircuitState>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(super) fn set_circuit(key: String, st: CircuitState) {
    let mut guard = circuits().lock().unwrap_or_else(|e| e.into_inner());
    if !guard.contains_key(&key) && guard.len() >= MAX_CIRCUITS {
        let now = Instant::now();
        guard.retain(|_, v| {
            matches!(v, CircuitState::HalfOpen)
                || matches!(v, CircuitState::Open { until } if *until > now)
        });
        if guard.len() >= MAX_CIRCUITS
            && let Some(evict) = guard.keys().next().cloned()
        {
            guard.remove(&evict);
        }
    }
    guard.insert(key, st);
}

pub(super) fn acquire_circuit(key: &str) -> Result<CircuitState, String> {
    let now = Instant::now();
    let mut guard = circuits().lock().unwrap_or_else(|e| e.into_inner());
    let st = *guard.get(key).unwrap_or(&CircuitState::Warmup);
    match st {
        CircuitState::Open { until } if now < until => {
            let secs = until.saturating_duration_since(now).as_secs().max(1);
            Err(format!("Local LLM unavailable (retry in {secs}s)"))
        }
        CircuitState::HalfOpen => Err("Local LLM probe already in flight".into()),
        CircuitState::Open { .. } => {
            guard.insert(key.to_string(), CircuitState::HalfOpen);
            Ok(CircuitState::HalfOpen)
        }
        other => Ok(other),
    }
}

pub(super) fn read_launcher_status_at(path: &Path) -> Option<String> {
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .ok()?;
    let meta = f.metadata().ok()?;
    if !meta.is_file() {
        return None;
    }
    let mut buf = Vec::with_capacity(MAX_STATUS_BYTES);
    let _ = f.take(MAX_STATUS_BYTES as u64).read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf).trim().to_string();
    (!text.is_empty()).then_some(text)
}

pub(super) fn launcher_failure_reason(status_path: Option<&Path>) -> Option<String> {
    let p = status_path?;
    let s = read_launcher_status_at(p)?;
    if let Some(detail) = s.strip_prefix("failed:") {
        let msg = detail.trim();
        return Some(if msg.is_empty() {
            "Local LLM failed to start".into()
        } else {
            format!("Local LLM unavailable: {msg}")
        });
    }
    if s == "failed" {
        return Some("Local LLM failed to start".into());
    }
    None
}

pub(super) fn configured_status_path() -> Option<PathBuf> {
    std::env::var_os("PERTINAX_VOICE_LLM_STATUS")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}
