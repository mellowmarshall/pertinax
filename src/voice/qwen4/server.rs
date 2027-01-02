use super::engine::{NativeQwen4Engine, Qwen4Opts};
use crate::args::Args;
use crate::pick::native::lock::{AcquireErr, LockedEngine};
use serde::Deserialize;
use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const MAX_HEADER_BYTES: usize = 32 * 1024;
const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
const MAX_MESSAGES: usize = 64;
const MAX_ROLE_CHARS: usize = 32;
const MAX_TOTAL_CHARS: usize = 32_768;
const MAX_CONCURRENT_CLIENTS: usize = 16;
const LOCK_TIMEOUT: Duration = Duration::from_secs(10);
const IO_TIMEOUT: Duration = Duration::from_secs(30);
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
struct ChatMsg {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct ChatReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMsg>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
}

fn default_max_tokens() -> usize {
    128
}

fn validate_chat_req(req: &ChatReq) -> bool {
    if req.messages.is_empty() || req.messages.len() > MAX_MESSAGES {
        return false;
    }
    let mut total_chars = 0usize;
    for m in &req.messages {
        let rc = m.role.chars().count();
        if rc == 0 || rc > MAX_ROLE_CHARS {
            return false;
        }
        total_chars = total_chars.saturating_add(m.content.chars().count());
        if total_chars > MAX_TOTAL_CHARS {
            return false;
        }
    }
    true
}

struct HttpReq {
    method: String,
    path: String,
    body: Vec<u8>,
    keep_alive: bool,
}

fn read_http_req<R: Read>(stream: &mut R, leftover: &mut Vec<u8>) -> Result<Option<HttpReq>, String> {
    let mut buf = std::mem::take(leftover);
    let mut tmp = [0u8; 8192];
    let head_end = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            if pos > MAX_HEADER_BYTES {
                return Err("header too large".into());
            }
            break pos;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err("header too large".into());
        }
        match stream.read(&mut tmp) {
            Ok(0) => return if buf.is_empty() { Ok(None) } else { Err("truncated request".into()) },
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) && buf.is_empty() => return Ok(None),
            Err(e) => return Err(e.to_string()),
        }
    };
    let head = std::str::from_utf8(&buf[..head_end]).map_err(|_| "non-utf8 headers")?;
    let mut lines = head.split("\r\n");
    let first = lines.next().ok_or("empty request")?;
    let mut parts = first.split_whitespace();
    let method = parts.next().ok_or("missing method")?.to_string();
    let path = parts.next().ok_or("missing path")?.split('?').next().unwrap_or("").to_string();
    let version = parts.next().unwrap_or("HTTP/1.0");
    let mut content_len: Option<usize> = None;
    let mut keep_alive = version.eq_ignore_ascii_case("HTTP/1.1");
    for line in lines {
        let Some((k, v)) = line.split_once(':') else { continue };
        let (k, v) = (k.trim().to_ascii_lowercase(), v.trim());
        if k == "content-length" {
            if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
                return Err("bad content-length".into());
            }
            let n = v.parse::<usize>().map_err(|_| "bad content-length")?;
            if n > MAX_BODY_BYTES {
                return Err("body too large".into());
            }
            if content_len.is_some_and(|prev| prev != n) {
                return Err("conflicting content-length".into());
            }
            content_len = Some(n);
        } else if k == "transfer-encoding" {
            return Err("unsupported transfer-encoding".into());
        } else if k == "connection" {
            let lower = v.to_ascii_lowercase();
            if lower.contains("close") {
                keep_alive = false;
            } else if lower.contains("keep-alive") {
                keep_alive = true;
            }
        }
    }
    let content_len = content_len.unwrap_or(0);
    let body_start = head_end + 4;
    while buf.len() < body_start + content_len {
        match stream.read(&mut tmp) {
            Ok(0) => return Err("truncated body".into()),
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.to_string()),
        }
    }
    *leftover = buf.split_off(body_start + content_len);
    Ok(Some(HttpReq { method, path, body: buf[body_start..].to_vec(), keep_alive }))
}

fn write_json_resp<W: Write>(stream: &mut W, status: u16, reason: &str, body: &[u8], keep_alive: bool) -> Result<(), String> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).and_then(|_| stream.write_all(body)).map_err(|e| e.to_string())
}

fn dispatch(engine: &Arc<LockedEngine<NativeQwen4Engine>>, req: &HttpReq) -> (u16, &'static str, Vec<u8>) {
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") | ("GET", "/healthz") => {
            if engine.is_poisoned() {
                (503, "Service Unavailable", br#"{"status":"error","error":"engine_poisoned"}"#.to_vec())
            } else {
                (200, "OK", br#"{"status":"ok"}"#.to_vec())
            }
        }
        ("POST", "/v1/chat/completions") => {
            let parsed: ChatReq = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return (422, "Unprocessable Entity", serde_json::to_vec(&serde_json::json!({"error": e.to_string()})).unwrap_or_default()),
            };
            if !validate_chat_req(&parsed) {
                return (422, "Unprocessable Entity", br#"{"error":"invalid_request"}"#.to_vec());
            }
            let max_new = parsed.max_tokens.clamp(1, 512);
            let msgs: Vec<(String, String)> = parsed.messages.into_iter().map(|m| (m.role, m.content)).collect();
            let mut guard = match engine.acquire(LOCK_TIMEOUT) {
                Ok(g) => g,
                Err(AcquireErr::Busy) => return (503, "Service Unavailable", br#"{"error":"busy"}"#.to_vec()),
                Err(AcquireErr::Poisoned) => {
                    FATAL_STOP.store(true, Ordering::SeqCst);
                    STOP_FLAG.store(true, Ordering::SeqCst);
                    return (500, "Internal Server Error", br#"{"error":"engine_poisoned"}"#.to_vec());
                }
            };
            let sys_prefix_len = if msgs.first().is_some_and(|(r, _)| r == "system") {
                let mut sys_only = Vec::new();
                sys_only.push(super::tokenizer::TOK_IM_START);
                guard.tok.encode_plain("system\n", &mut sys_only);
                guard.tok.encode_plain(&msgs[0].1, &mut sys_only);
                sys_only.push(super::tokenizer::TOK_IM_END);
                guard.tok.encode_plain("\n", &mut sys_only);
                Some(sys_only.len())
            } else {
                None
            };
            let prompt_tokens = guard.tok.encode_chat_no_think(&msgs);
            match guard.generate_greedy(&prompt_tokens, max_new, sys_prefix_len) {
                Ok(res) => {
                    let body = serde_json::json!({
                        "id": "qwen4-hip",
                        "object": "chat.completion",
                        "model": parsed.model.unwrap_or_else(|| "qwen4-native-hip".into()),
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": res.text},
                            "finish_reason": "stop",
                        }],
                        "usage": {
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.token_ids.len(),
                            "total_tokens": res.prompt_tokens + res.token_ids.len(),
                        },
                        "timings": {
                            "prompt_n": res.prompt_tokens.saturating_sub(res.cached_tokens),
                            "prompt_ms": res.prompt_ms,
                            "predicted_n": res.token_ids.len(),
                            "predicted_ms": res.decode_ms,
                            "predicted_per_second": res.decode_tps,
                            "cache_n": res.cached_tokens,
                            "mtp_drafted": res.mtp_drafted,
                            "mtp_accepted": res.mtp_accepted,
                        },
                    });
                    (200, "OK", serde_json::to_vec(&body).unwrap_or_default())
                }
                Err(e) => (503, "Service Unavailable", serde_json::to_vec(&serde_json::json!({"error": e})).unwrap_or_default()),
            }
        }
        _ => (404, "Not Found", br#"{"error":"not_found"}"#.to_vec()),
    }
}

fn handle_client(mut stream: TcpStream, state: Arc<LockedEngine<NativeQwen4Engine>>) {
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
    if std::env::var_os("HSA_ENABLE_SDMA").is_none() {
        unsafe {
            libc::setenv(c"HSA_ENABLE_SDMA".as_ptr(), c"0".as_ptr(), 0);
        }
    }
    let model_path = a
        .get("model")
        .map(PathBuf::from)
        .or_else(|| std::env::var("PERTINAX_VOICE_LLM_MODEL").ok().map(PathBuf::from))
        .ok_or("pass --model <path-to-gguf> or set PERTINAX_VOICE_LLM_MODEL")?;
    let max_ctx = a.get("ctx").and_then(|v| v.parse().ok()).unwrap_or(1536);
    let opts = Qwen4Opts {
        model_path,
        hip_lib: a.get("hip-lib").map(PathBuf::from),
        max_ctx,
        enable_graphs: !a.has("no-graphs"),
        enable_mtp: !a.has("no-mtp"),
        enforce_kfd_cap: !a.has("ignore-kfd-cap"),
    };

    let t0 = Instant::now();
    let mut engine = NativeQwen4Engine::load(&opts)?;
    let info = engine.info();
    eprintln!(
        "Native Qwen4 HIP ready in {:.1} ms (weights={:.1} MB, state={:.1} MB, ws={:.1} MB, graphs={})",
        t0.elapsed().as_secs_f64() * 1000.0,
        info.vram_weights_bytes as f64 / 1e6,
        info.vram_state_bytes as f64 / 1e6,
        info.vram_workspace_bytes as f64 / 1e6,
        info.graphs_enabled
    );

    if let Some(prompt) = a.get("once") {
        let max_new = a.get("max-tokens").and_then(|v| v.parse().ok()).unwrap_or(64);
        let msgs = vec![("user".to_string(), prompt.to_string())];
        let toks = engine.tok.encode_chat_no_think(&msgs);
        let res = engine.generate_greedy(&toks, max_new, None)?;
        println!(
            "{}",
            serde_json::json!({
                "prompt_tokens": res.prompt_tokens,
                "gen_tokens": res.token_ids.len(),
                "prompt_ms": res.prompt_ms,
                "decode_ms": res.decode_ms,
                "decode_tps": res.decode_tps,
                "mtp_drafted": res.mtp_drafted,
                "mtp_accepted": res.mtp_accepted,
                "token_ids": res.token_ids,
                "text": res.text,
            })
        );
        return Ok(ExitCode::SUCCESS);
    }

    let port: u16 = a.get("port").and_then(|v| v.parse().ok()).unwrap_or(18082);
    let listener = TcpListener::bind(("127.0.0.1", port)).map_err(|e| format!("bind 127.0.0.1:{port}: {e}"))?;
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    STOP_FLAG.store(false, Ordering::SeqCst);
    FATAL_STOP.store(false, Ordering::SeqCst);
    unsafe {
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
    }
    let state = Arc::new(LockedEngine::new(engine));
    println!("listening on http://127.0.0.1:{port}");

    let listen_fd = listener.as_raw_fd();
    while !STOP_FLAG.load(Ordering::Relaxed) {
        if state.is_poisoned() {
            FATAL_STOP.store(true, Ordering::SeqCst);
            STOP_FLAG.store(true, Ordering::SeqCst);
            break;
        }
        if !poll_listener(listen_fd, 100) {
            continue;
        }
        match listener.accept() {
            Ok((mut stream, _)) => {
                let _ = stream.set_nonblocking(false);
                if ACTIVE_CLIENTS.fetch_add(1, Ordering::AcqRel) >= MAX_CONCURRENT_CLIENTS {
                    ACTIVE_CLIENTS.fetch_sub(1, Ordering::AcqRel);
                    let _ = write_json_resp(&mut stream, 503, "Service Unavailable", br#"{"error":"busy"}"#, false);
                    continue;
                }
                let st = Arc::clone(&state);
                let spawned = std::thread::Builder::new().name("qwen4-client".into()).spawn(move || {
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
    if FATAL_STOP.load(Ordering::Acquire) || state.is_poisoned() {
        return Ok(ExitCode::FAILURE);
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests;
