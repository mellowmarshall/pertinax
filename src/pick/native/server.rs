use super::engine::{NativePickerOpts, NativeSetEngine};
use super::unix_http::{BoundSocket, HttpReq, read_http_req, write_json_resp};
use crate::args::Args;
use crate::pick::wire::default_socket;
use serde::Deserialize;
use std::io::ErrorKind;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const MAX_CANDS: usize = 256;
const MAX_BATCH_QUERIES: usize = 32;
const MAX_CONCURRENT_CLIENTS: usize = 16;
const LOCK_TIMEOUT: Duration = Duration::from_millis(500);
const IO_TIMEOUT: Duration = Duration::from_secs(10);

struct LockedEngine {
    busy: Mutex<bool>,
    cv: Condvar,
    inner: Mutex<NativeSetEngine>,
}

struct EnginePermit<'a> {
    owner: &'a LockedEngine,
    guard: Option<std::sync::MutexGuard<'a, NativeSetEngine>>,
}

impl std::ops::Deref for EnginePermit<'_> {
    type Target = NativeSetEngine;
    fn deref(&self) -> &NativeSetEngine {
        self.guard.as_ref().unwrap()
    }
}

impl std::ops::DerefMut for EnginePermit<'_> {
    fn deref_mut(&mut self) -> &mut NativeSetEngine {
        self.guard.as_mut().unwrap()
    }
}

impl Drop for EnginePermit<'_> {
    fn drop(&mut self) {
        self.guard.take();
        if let Ok(mut b) = self.owner.busy.lock() {
            *b = false;
            self.owner.cv.notify_one();
        }
    }
}

impl LockedEngine {
    fn new(engine: NativeSetEngine) -> LockedEngine {
        LockedEngine { busy: Mutex::new(false), cv: Condvar::new(), inner: Mutex::new(engine) }
    }

    fn acquire(&self, timeout: Duration) -> Option<EnginePermit<'_>> {
        let deadline = Instant::now() + timeout;
        let mut busy = self.busy.lock().ok()?;
        while *busy {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return None;
            }
            let (g, res) = self.cv.wait_timeout(busy, rem).ok()?;
            busy = g;
            if res.timed_out() && *busy {
                return None;
            }
        }
        *busy = true;
        drop(busy);
        match self.inner.lock() {
            Ok(guard) => Some(EnginePermit { owner: self, guard: Some(guard) }),
            Err(_) => {
                if let Ok(mut b) = self.busy.lock() {
                    *b = false;
                    self.cv.notify_one();
                }
                None
            }
        }
    }
}

static STOP_FLAG: AtomicBool = AtomicBool::new(false);
static ACTIVE_CLIENTS: AtomicUsize = AtomicUsize::new(0);

struct ClientGuard;

impl Drop for ClientGuard {
    fn drop(&mut self) {
        ACTIVE_CLIENTS.fetch_sub(1, Ordering::AcqRel);
    }
}

extern "C" fn on_signal(_: libc::c_int) {
    STOP_FLAG.store(true, Ordering::SeqCst);
}

#[derive(Debug, Deserialize)]
struct ApiCandidate {
    #[allow(dead_code)]
    id: String,
    text: String,
}

#[derive(Debug, Deserialize)]
struct ApiPickRequest {
    query: String,
    #[serde(default)]
    candidates: Vec<ApiCandidate>,
    #[serde(default = "default_mode")]
    mode: String,
    #[serde(default)]
    verb: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ApiBatchQuery {
    query: String,
    #[serde(default)]
    verb: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ApiBatchPickRequest {
    #[serde(default)]
    items: Option<Vec<ApiPickRequest>>,
    #[serde(default)]
    candidates: Vec<ApiCandidate>,
    #[serde(default)]
    queries: Vec<ApiBatchQuery>,
    #[serde(default = "default_mode")]
    mode: String,
}

fn default_mode() -> String {
    "auto".into()
}

fn dispatch(engine: &Arc<LockedEngine>, req: &HttpReq) -> (u16, &'static str, Vec<u8>) {
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/healthz") => {
            let Some(guard) = engine.acquire(LOCK_TIMEOUT) else {
                return (503, "Service Unavailable", br#"{"error":"busy"}"#.to_vec());
            };
            (200, "OK", serde_json::to_vec(&guard.healthz_json()).unwrap_or_default())
        }
        ("GET", "/v1/policy") => {
            let Some(guard) = engine.acquire(LOCK_TIMEOUT) else {
                return (503, "Service Unavailable", br#"{"error":"busy"}"#.to_vec());
            };
            (200, "OK", guard.manifest_raw.clone())
        }
        ("POST", "/v1/pick") => {
            let parsed: ApiPickRequest = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return (422, "Unprocessable Entity", serde_json::to_vec(&serde_json::json!({"error": "invalid_request", "detail": e.to_string()})).unwrap_or_default()),
            };
            if !matches!(parsed.mode.as_str(), "auto" | "gte" | "laya" | "listwise") {
                return (422, "Unprocessable Entity", br#"{"error":"invalid_request"}"#.to_vec());
            }
            if parsed.mode == "laya" {
                return (503, "Service Unavailable", br#"{"error":"laya-browser model is not loaded"}"#.to_vec());
            }
            if parsed.candidates.len() > MAX_CANDS || parsed.query.len() > 1024 {
                return (422, "Unprocessable Entity", br#"{"error":"invalid_request"}"#.to_vec());
            }
            let cands: Vec<String> = parsed.candidates.into_iter().map(|c| c.text).collect();
            let Some(mut guard) = engine.acquire(LOCK_TIMEOUT) else {
                return (503, "Service Unavailable", br#"{"error":"busy"}"#.to_vec());
            };
            match guard.score(&parsed.query, &cands, parsed.verb.as_deref()) {
                Ok(r) => (
                    200,
                    "OK",
                    serde_json::to_vec(&serde_json::json!({
                        "scores": r.scores,
                        "logits": r.logits,
                        "abstention": r.abstention,
                        "model": r.model,
                        "latency_ms": r.latency_ms,
                    }))
                    .unwrap_or_default(),
                ),
                Err(e) => (503, "Service Unavailable", serde_json::to_vec(&serde_json::json!({"error": e})).unwrap_or_default()),
            }
        }
        ("POST", "/v1/pick_batch") => {
            let t0 = Instant::now();
            let parsed: ApiBatchPickRequest = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return (422, "Unprocessable Entity", serde_json::to_vec(&serde_json::json!({"error": "invalid_request", "detail": e.to_string()})).unwrap_or_default()),
            };
            if !matches!(parsed.mode.as_str(), "auto" | "gte" | "laya" | "listwise") {
                return (422, "Unprocessable Entity", br#"{"error":"invalid_request"}"#.to_vec());
            }
            if parsed.mode == "laya" {
                return (503, "Service Unavailable", br#"{"error":"laya-browser model is not loaded"}"#.to_vec());
            }
            let items: Vec<(String, Vec<String>, Option<String>)> = if let Some(raw_items) = parsed.items {
                if raw_items.len() > MAX_BATCH_QUERIES || raw_items.iter().any(|r| r.candidates.len() > MAX_CANDS) {
                    return (422, "Unprocessable Entity", br#"{"error":"invalid_request"}"#.to_vec());
                }
                raw_items.into_iter().map(|r| (r.query, r.candidates.into_iter().map(|c| c.text).collect(), r.verb)).collect()
            } else {
                if parsed.queries.len() > MAX_BATCH_QUERIES || parsed.candidates.len() > MAX_CANDS {
                    return (422, "Unprocessable Entity", br#"{"error":"invalid_request"}"#.to_vec());
                }
                let texts: Vec<String> = parsed.candidates.into_iter().map(|c| c.text).collect();
                parsed.queries.into_iter().map(|q| (q.query, texts.clone(), q.verb)).collect()
            };
            let Some(mut guard) = engine.acquire(LOCK_TIMEOUT) else {
                return (503, "Service Unavailable", br#"{"error":"busy"}"#.to_vec());
            };
            let model = guard.model_name.clone();
            match guard.score_batch(&items) {
                Ok(rows) => {
                    let results: Vec<serde_json::Value> = rows
                        .into_iter()
                        .map(|r| serde_json::json!({"scores": r.scores, "logits": r.logits, "abstention": r.abstention, "model": r.model, "latency_ms": r.latency_ms}))
                        .collect();
                    let total_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
                    (200, "OK", serde_json::to_vec(&serde_json::json!({"results": results, "model": model, "latency_ms": total_ms})).unwrap_or_default())
                }
                Err(e) => (503, "Service Unavailable", serde_json::to_vec(&serde_json::json!({"error": e})).unwrap_or_default()),
            }
        }
        _ => (404, "Not Found", br#"{"error":"not_found"}"#.to_vec()),
    }
}

fn handle_client(mut stream: UnixStream, engine: Arc<LockedEngine>) {
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
    let mut leftover = Vec::new();
    while !STOP_FLAG.load(Ordering::Relaxed) {
        let req = match read_http_req(&mut stream, &mut leftover) {
            Ok(Some(r)) => r,
            Ok(None) => break,
            Err(_) => {
                let _ = write_json_resp(&mut stream, 400, "Bad Request", br#"{"error":"bad_request"}"#, false);
                break;
            }
        };
        let (status, reason, body) = dispatch(&engine, &req);
        if write_json_resp(&mut stream, status, reason, &body, req.keep_alive).is_err() || !req.keep_alive {
            break;
        }
    }
}

pub fn cli(a: &Args) -> Result<ExitCode, String> {
    if std::env::var_os("GPU_MAX_HW_QUEUES").is_none() {
        unsafe {
            libc::setenv(c"GPU_MAX_HW_QUEUES".as_ptr(), c"1".as_ptr(), 0);
        }
    }
    let sock_path = a
        .get("sock")
        .map(PathBuf::from)
        .or_else(default_socket)
        .ok_or("set --sock, PERTINAX_PICKER_SOCK, or XDG_RUNTIME_DIR")?;

    let opts = NativePickerOpts {
        bundle_dir: a.get("bundle").map(PathBuf::from),
        model_dir: a.get("model-dir").map(PathBuf::from),
        hip_lib: a.get("hip-lib").map(PathBuf::from),
        enable_graphs: !a.has("no-graphs"),
        enforce_kfd_cap: !a.has("ignore-kfd-cap"),
        ..NativePickerOpts::default()
    };

    let t0 = Instant::now();
    let mut engine = NativeSetEngine::load(&opts)?;
    if !a.has("no-warmup") {
        engine.warm()?;
    }
    let health = engine.healthz_json();
    let bound = BoundSocket::bind(sock_path.clone())?;

    STOP_FLAG.store(false, Ordering::SeqCst);
    unsafe {
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
    }

    println!(
        "Native picker ready in {:.1} ms on unix://{}: {}",
        t0.elapsed().as_secs_f64() * 1000.0,
        sock_path.display(),
        health
    );

    let shared = Arc::new(LockedEngine::new(engine));
    while !STOP_FLAG.load(Ordering::Relaxed) {
        match bound.listener.accept() {
            Ok((mut stream, _)) => {
                let _ = stream.set_nonblocking(false);
                if ACTIVE_CLIENTS.fetch_add(1, Ordering::AcqRel) >= MAX_CONCURRENT_CLIENTS {
                    ACTIVE_CLIENTS.fetch_sub(1, Ordering::AcqRel);
                    let _ = write_json_resp(&mut stream, 503, "Service Unavailable", br#"{"error":"busy"}"#, false);
                    continue;
                }
                let eng = Arc::clone(&shared);
                std::thread::spawn(move || {
                    let _guard = ClientGuard;
                    handle_client(stream, eng);
                });
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("accept failed: {e}")),
        }
    }
    Ok(ExitCode::SUCCESS)
}
