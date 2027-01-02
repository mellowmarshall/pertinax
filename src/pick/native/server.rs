use super::engine::{NativePickerOpts, NativeSetEngine};
use super::lock::{AcquireErr, ServerState};
use super::unix_http::{BoundSocket, HttpReq, read_http_req, write_json_resp};
use crate::args::Args;
use crate::pick::wire::default_socket;
use serde::Deserialize;
use std::io::ErrorKind;
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const MAX_CANDS: usize = 256;
const MAX_CAND_ID_CHARS: usize = 128;
const MAX_CAND_TEXT_CHARS: usize = 2048;
const MAX_QUERY_CHARS: usize = 1024;
const MAX_VERB_CHARS: usize = 32;
const MAX_BATCH_QUERIES: usize = 32;
const MAX_CONCURRENT_CLIENTS: usize = 16;
const LOCK_TIMEOUT: Duration = Duration::from_millis(500);
const IO_TIMEOUT: Duration = Duration::from_secs(10);
const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(3);

static STOP_FLAG: AtomicBool = AtomicBool::new(false);
static FATAL_STOP: AtomicBool = AtomicBool::new(false);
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

fn valid_mode(mode: &str) -> bool {
    matches!(mode, "auto" | "gte" | "laya" | "listwise")
}

fn valid_query_fields(query: &str, verb: Option<&str>) -> bool {
    query.chars().count() <= MAX_QUERY_CHARS && verb.is_none_or(|v| v.chars().count() <= MAX_VERB_CHARS)
}

fn valid_candidates(cands: &[ApiCandidate]) -> bool {
    cands.len() <= MAX_CANDS && cands.iter().all(|c| c.id.chars().count() <= MAX_CAND_ID_CHARS && c.text.chars().count() <= MAX_CAND_TEXT_CHARS)
}

fn validate_pick(req: &ApiPickRequest) -> bool {
    valid_mode(&req.mode) && valid_query_fields(&req.query, req.verb.as_deref()) && valid_candidates(&req.candidates)
}

fn acquire_err_resp(err: AcquireErr) -> (u16, &'static str, Vec<u8>) {
    match err {
        AcquireErr::Busy => (503, "Service Unavailable", br#"{"error":"busy"}"#.to_vec()),
        AcquireErr::Poisoned => {
            FATAL_STOP.store(true, Ordering::SeqCst);
            STOP_FLAG.store(true, Ordering::SeqCst);
            (500, "Internal Server Error", br#"{"error":"engine_poisoned"}"#.to_vec())
        }
    }
}

fn validate_batch_request(parsed: &ApiBatchPickRequest) -> bool {
    if !valid_mode(&parsed.mode)
        || parsed.queries.len() > MAX_BATCH_QUERIES
        || !valid_candidates(&parsed.candidates)
        || parsed.queries.iter().any(|q| !valid_query_fields(&q.query, q.verb.as_deref()))
    {
        return false;
    }
    if let Some(raw_items) = &parsed.items
        && (raw_items.len() > MAX_BATCH_QUERIES || raw_items.iter().any(|r| !validate_pick(r)))
    {
        return false;
    }
    true
}

fn dispatch(state: &Arc<ServerState>, req: &HttpReq) -> (u16, &'static str, Vec<u8>) {
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/healthz") => (200, "OK", serde_json::to_vec(&state.healthz_json()).unwrap_or_default()),
        ("GET", "/v1/policy") => (200, "OK", state.manifest_raw.clone()),
        ("POST", "/v1/pick") => {
            let parsed: ApiPickRequest = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return (422, "Unprocessable Entity", serde_json::to_vec(&serde_json::json!({"error": "invalid_request", "detail": e.to_string()})).unwrap_or_default()),
            };
            if !validate_pick(&parsed) {
                return (422, "Unprocessable Entity", br#"{"error":"invalid_request"}"#.to_vec());
            }
            if parsed.mode == "laya" {
                return (503, "Service Unavailable", br#"{"error":"laya-browser model is not loaded"}"#.to_vec());
            }
            let cands: Vec<String> = parsed.candidates.into_iter().map(|c| c.text).collect();
            let mut guard = match state.engine.acquire(LOCK_TIMEOUT) {
                Ok(g) => g,
                Err(e) => return acquire_err_resp(e),
            };
            match guard.score(&parsed.query, &cands, parsed.verb.as_deref()) {
                Ok(r) => {
                    state.cached_graphs.store(guard.cached_graphs(), Ordering::Relaxed);
                    if !cands.is_empty() {
                        state.set_last_error(None);
                    }
                    (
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
                    )
                }
                Err(e) => {
                    state.set_last_error(Some(e.clone()));
                    (503, "Service Unavailable", serde_json::to_vec(&serde_json::json!({"error": e})).unwrap_or_default())
                }
            }
        }
        ("POST", "/v1/pick_batch") => {
            let t0 = Instant::now();
            let parsed: ApiBatchPickRequest = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return (422, "Unprocessable Entity", serde_json::to_vec(&serde_json::json!({"error": "invalid_request", "detail": e.to_string()})).unwrap_or_default()),
            };
            if !validate_batch_request(&parsed) {
                return (422, "Unprocessable Entity", br#"{"error":"invalid_request"}"#.to_vec());
            }
            if parsed.mode == "laya" {
                return (503, "Service Unavailable", br#"{"error":"laya-browser model is not loaded"}"#.to_vec());
            }
            let items: Vec<(String, Vec<String>, Option<String>)> = if let Some(raw_items) = parsed.items {
                if raw_items.iter().any(|r| r.mode == "laya") {
                    return (503, "Service Unavailable", br#"{"error":"laya-browser model is not loaded"}"#.to_vec());
                }
                raw_items.into_iter().map(|r| (r.query, r.candidates.into_iter().map(|c| c.text).collect(), r.verb)).collect()
            } else {
                let texts: Vec<String> = parsed.candidates.into_iter().map(|c| c.text).collect();
                parsed.queries.into_iter().map(|q| (q.query, texts.clone(), q.verb)).collect()
            };
            let ran_gpu = items.iter().any(|(_, c, _)| !c.is_empty());
            let mut guard = match state.engine.acquire(LOCK_TIMEOUT) {
                Ok(g) => g,
                Err(e) => return acquire_err_resp(e),
            };
            let model = guard.model_name.clone();
            match guard.score_batch(&items) {
                Ok(rows) => {
                    state.cached_graphs.store(guard.cached_graphs(), Ordering::Relaxed);
                    if ran_gpu {
                        state.set_last_error(None);
                    }
                    let results: Vec<serde_json::Value> = rows
                        .into_iter()
                        .map(|r| serde_json::json!({"scores": r.scores, "logits": r.logits, "abstention": r.abstention, "model": r.model, "latency_ms": r.latency_ms}))
                        .collect();
                    let total_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
                    (200, "OK", serde_json::to_vec(&serde_json::json!({"results": results, "model": model, "latency_ms": total_ms})).unwrap_or_default())
                }
                Err(e) => {
                    state.set_last_error(Some(e.clone()));
                    (503, "Service Unavailable", serde_json::to_vec(&serde_json::json!({"error": e})).unwrap_or_default())
                }
            }
        }
        _ => (404, "Not Found", br#"{"error":"not_found"}"#.to_vec()),
    }
}

fn handle_client(mut stream: UnixStream, state: Arc<ServerState>) {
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
        let (status, reason, body) = dispatch(&state, &req);
        if write_json_resp(&mut stream, status, reason, &body, req.keep_alive).is_err() || !req.keep_alive {
            break;
        }
    }
}

fn poll_listener(fd: i32, timeout_ms: i32) -> bool {
    let mut pfd = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
    let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
    rc > 0 && (pfd.revents & libc::POLLIN) != 0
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
    let state = Arc::new(ServerState::new(engine));
    let bound = BoundSocket::bind(sock_path.clone())?;

    STOP_FLAG.store(false, Ordering::SeqCst);
    FATAL_STOP.store(false, Ordering::SeqCst);
    unsafe {
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
    }

    println!(
        "Native picker ready in {:.1} ms on unix://{}: {}",
        t0.elapsed().as_secs_f64() * 1000.0,
        sock_path.display(),
        state.healthz_json()
    );

    let listen_fd = bound.listener.as_raw_fd();
    while !STOP_FLAG.load(Ordering::Relaxed) {
        if state.engine.is_poisoned() {
            FATAL_STOP.store(true, Ordering::SeqCst);
            STOP_FLAG.store(true, Ordering::SeqCst);
            break;
        }
        if !poll_listener(listen_fd, 100) {
            continue;
        }
        match bound.listener.accept() {
            Ok((mut stream, _)) => {
                let _ = stream.set_nonblocking(false);
                if ACTIVE_CLIENTS.fetch_add(1, Ordering::AcqRel) >= MAX_CONCURRENT_CLIENTS {
                    ACTIVE_CLIENTS.fetch_sub(1, Ordering::AcqRel);
                    let _ = write_json_resp(&mut stream, 503, "Service Unavailable", br#"{"error":"busy"}"#, false);
                    continue;
                }
                let st = Arc::clone(&state);
                let spawned = std::thread::Builder::new().name("picker-client".into()).spawn(move || {
                    let _guard = ClientGuard;
                    handle_client(stream, st);
                });
                if spawned.is_err() {
                    ACTIVE_CLIENTS.fetch_sub(1, Ordering::AcqRel);
                }
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => continue,
            Err(e) if matches!(e.raw_os_error(), Some(libc::EMFILE | libc::ENFILE)) => {
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => return Err(format!("accept failed: {e}")),
        }
    }

    let drain_deadline = Instant::now() + SHUTDOWN_DRAIN_TIMEOUT;
    while ACTIVE_CLIENTS.load(Ordering::Acquire) > 0 && Instant::now() < drain_deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    if FATAL_STOP.load(Ordering::Acquire) || state.engine.is_poisoned() {
        return Ok(ExitCode::FAILURE);
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_limits_count_characters_and_enforce_field_bounds() {
        let jp_342 = "あ".repeat(342);
        assert!(jp_342.len() > MAX_QUERY_CHARS && jp_342.chars().count() == 342);
        assert!(valid_query_fields(&jp_342, Some("click")));
        assert!(!valid_query_fields(&"a".repeat(1025), None));
        assert!(!valid_query_fields("ok", Some(&"v".repeat(33))));
        assert!(valid_candidates(&[ApiCandidate { id: "a".repeat(128), text: "b".repeat(2048) }]));
        assert!(!valid_candidates(&[ApiCandidate { id: "a".repeat(129), text: "ok".into() }]));
        assert!(!valid_candidates(&[ApiCandidate { id: "ok".into(), text: "b".repeat(2049) }]));

        let mixed: ApiBatchPickRequest = serde_json::from_value(serde_json::json!({
            "items": [{"query": "ok", "candidates": [{"id": "1", "text": "btn"}]}],
            "queries": [{"query": "x".repeat(1025)}]
        }))
        .unwrap();
        assert!(!validate_batch_request(&mixed));
    }
}
