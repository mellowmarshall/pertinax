use super::engine::{GenError, GenerationResult, NativeQwen4Engine};
use super::tokenizer::Qwen4Tokenizer;
use crate::pick::native::lock::{AcquireErr, LockedEngine};
use serde::Deserialize;
use std::io::{ErrorKind, Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

pub const MAX_HEADER_BYTES: usize = 32 * 1024;
pub const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_MESSAGES: usize = 64;
pub const MAX_TOTAL_CHARS: usize = 32_768;
const MAX_CONSECUTIVE_HIP_ERRORS: usize = 2;
const LOCK_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Debug, Deserialize)]
pub struct ChatMsg {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Deserialize)]
pub struct ChatReq {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMsg>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
}

fn default_max_tokens() -> usize {
    128
}

pub fn validate_chat_req(req: &ChatReq) -> bool {
    if req.messages.is_empty() || req.messages.len() > MAX_MESSAGES {
        return false;
    }
    let mut total_chars = 0usize;
    for m in &req.messages {
        if !matches!(m.role.as_str(), "system" | "developer" | "user" | "assistant" | "tool") {
            return false;
        }
        total_chars = total_chars.saturating_add(m.content.chars().count());
        if total_chars > MAX_TOTAL_CHARS {
            return false;
        }
    }
    true
}

pub fn is_loopback_host(host: &str) -> bool {
    let h = host.trim();
    if h.is_empty() {
        return false;
    }
    let (name, port_opt) = if let Some(rest) = h.strip_prefix('[') {
        let Some((addr, after)) = rest.split_once(']') else { return false };
        if after.is_empty() {
            (addr, None)
        } else if let Some(p) = after.strip_prefix(':') {
            (addr, Some(p))
        } else {
            return false;
        }
    } else if let Some((addr, p)) = h.rsplit_once(':') {
        (addr, Some(p))
    } else {
        (h, None)
    };
    if let Some(p) = port_opt
        && (p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) || p.parse::<u16>().is_err())
    {
        return false;
    }
    name.eq_ignore_ascii_case("localhost") || name == "127.0.0.1" || name == "::1"
}

pub fn is_loopback_origin(origin: &str) -> bool {
    let o = origin.trim();
    let rest = o
        .strip_prefix("http://")
        .or_else(|| o.strip_prefix("https://"))
        .or_else(|| o.get(..7).filter(|p| p.eq_ignore_ascii_case("http://")).map(|_| &o[7..]))
        .or_else(|| o.get(..8).filter(|p| p.eq_ignore_ascii_case("https://")).map(|_| &o[8..]));
    let Some(authority) = rest else { return false };
    if authority.contains('/') || authority.contains('@') || authority.contains('?') || authority.contains('#') {
        return false;
    }
    is_loopback_host(authority)
}

pub struct HttpReq {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
    pub keep_alive: bool,
    pub host: Option<String>,
    pub origin: Option<String>,
}

pub fn check_origin_and_host(req: &HttpReq) -> Result<(), &'static str> {
    if let Some(h) = req.host.as_deref()
        && !is_loopback_host(h)
    {
        return Err("forbidden_host");
    }
    if let Some(o) = req.origin.as_deref()
        && !is_loopback_origin(o)
    {
        return Err("forbidden_origin");
    }
    Ok(())
}

pub fn read_http_req<R: Read>(stream: &mut R, leftover: &mut Vec<u8>) -> Result<Option<HttpReq>, String> {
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
    let mut host: Option<String> = None;
    let mut origin: Option<String> = None;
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
        } else if k == "host" {
            if host.is_some() {
                return Err("duplicate host".into());
            }
            host = Some(v.to_string());
        } else if k == "origin" {
            if origin.is_some() {
                return Err("duplicate origin".into());
            }
            origin = Some(v.to_string());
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
    Ok(Some(HttpReq { method, path, body: buf[body_start..].to_vec(), keep_alive, host, origin }))
}

pub fn write_json_resp<W: Write>(stream: &mut W, status: u16, reason: &str, body: &[u8], keep_alive: bool) -> Result<(), String> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).and_then(|_| stream.write_all(body)).map_err(|e| e.to_string())
}

pub trait ChatBackend: Send {
    fn generate_greedy(
        &mut self,
        prompt_tokens: &[i32],
        max_new: usize,
        pin_sys_len: Option<usize>,
        stop_flag: Option<&AtomicBool>,
    ) -> Result<GenerationResult, GenError>;
    fn reset_after_error(&mut self) -> Result<(), String>;
}

impl ChatBackend for NativeQwen4Engine {
    fn generate_greedy(
        &mut self,
        prompt_tokens: &[i32],
        max_new: usize,
        pin_sys_len: Option<usize>,
        stop_flag: Option<&AtomicBool>,
    ) -> Result<GenerationResult, GenError> {
        NativeQwen4Engine::generate_greedy(self, prompt_tokens, max_new, pin_sys_len, stop_flag)
    }

    fn reset_after_error(&mut self) -> Result<(), String> {
        NativeQwen4Engine::reset_after_error(self)
    }
}

pub struct ServerState<B: ChatBackend> {
    engine: LockedEngine<B>,
    tok: Arc<Qwen4Tokenizer>,
    max_ctx: usize,
    fatal_stop: AtomicBool,
    consecutive_hip_errors: AtomicUsize,
    #[cfg(test)]
    lock_waiters: AtomicUsize,
}

impl<B: ChatBackend> ServerState<B> {
    pub fn new(engine: B, tok: Arc<Qwen4Tokenizer>, max_ctx: usize) -> Self {
        Self {
            engine: LockedEngine::new(engine),
            tok,
            max_ctx,
            fatal_stop: AtomicBool::new(false),
            consecutive_hip_errors: AtomicUsize::new(0),
            #[cfg(test)]
            lock_waiters: AtomicUsize::new(0),
        }
    }

    #[cfg(test)]
    pub(super) fn lock_waiters(&self) -> usize {
        self.lock_waiters.load(Ordering::Acquire)
    }

    pub fn is_fatal(&self) -> bool {
        self.fatal_stop.load(Ordering::Acquire) || self.engine.is_poisoned()
    }

    pub fn mark_fatal(&self, stop_flag: &AtomicBool) {
        self.fatal_stop.store(true, Ordering::Release);
        stop_flag.store(true, Ordering::SeqCst);
    }
}

pub fn dispatch<B: ChatBackend>(state: &ServerState<B>, req: &HttpReq, stop_flag: &AtomicBool) -> (u16, &'static str, Vec<u8>) {
    if let Err(code) = check_origin_and_host(req) {
        return (403, "Forbidden", serde_json::to_vec(&serde_json::json!({"error": code})).unwrap_or_default());
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") | ("GET", "/healthz") => {
            if state.is_fatal() {
                (503, "Service Unavailable", br#"{"status":"error","error":"engine_fatal"}"#.to_vec())
            } else {
                (200, "OK", br#"{"status":"ok"}"#.to_vec())
            }
        }
        ("POST", "/v1/chat/completions") => {
            if state.is_fatal() {
                return (503, "Service Unavailable", br#"{"error":"engine_fatal"}"#.to_vec());
            }
            let parsed: ChatReq = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return (422, "Unprocessable Entity", serde_json::to_vec(&serde_json::json!({"error": e.to_string()})).unwrap_or_default()),
            };
            if !validate_chat_req(&parsed) {
                return (422, "Unprocessable Entity", br#"{"error":"invalid_request"}"#.to_vec());
            }
            let max_new = parsed.max_tokens.clamp(1, 512);
            let Some(max_prompt) = state.max_ctx.checked_sub(max_new).filter(|&n| n > 0) else {
                return (400, "Bad Request", br#"{"error":"context_length_exceeded"}"#.to_vec());
            };
            let msgs: Vec<(String, String)> = parsed.messages.into_iter().map(|m| (m.role, m.content)).collect();
            let (prompt_tokens, sys_prefix_len) = match state.tok.encode_chat_no_think_bounded(&msgs, max_prompt) {
                Ok(v) => v,
                Err(e) => return (400, "Bad Request", serde_json::to_vec(&serde_json::json!({"error": e})).unwrap_or_default()),
            };
            #[cfg(test)]
            state.lock_waiters.fetch_add(1, Ordering::AcqRel);
            let acquire_res = state.engine.acquire(LOCK_TIMEOUT);
            #[cfg(test)]
            state.lock_waiters.fetch_sub(1, Ordering::AcqRel);
            let mut guard = match acquire_res {
                Ok(g) => g,
                Err(AcquireErr::Busy) => return (503, "Service Unavailable", br#"{"error":"busy"}"#.to_vec()),
                Err(AcquireErr::Poisoned) => {
                    state.mark_fatal(stop_flag);
                    return (500, "Internal Server Error", br#"{"error":"engine_poisoned"}"#.to_vec());
                }
            };
            if state.is_fatal() || stop_flag.load(Ordering::Acquire) {
                return (503, "Service Unavailable", br#"{"error":"engine_fatal"}"#.to_vec());
            }
            match guard.generate_greedy(&prompt_tokens, max_new, sys_prefix_len, Some(stop_flag)) {
                Ok(res) => {
                    state.consecutive_hip_errors.store(0, Ordering::Release);
                    let body = serde_json::json!({
                        "id": "qwen4-hip",
                        "object": "chat.completion",
                        "model": parsed.model.unwrap_or_else(|| "qwen4-native-hip".into()),
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": res.text},
                            "finish_reason": res.finish_reason,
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
                Err(GenError::Client(e)) => (400, "Bad Request", serde_json::to_vec(&serde_json::json!({"error": e})).unwrap_or_default()),
                Err(GenError::ShuttingDown) => (503, "Service Unavailable", br#"{"error":"shutting_down"}"#.to_vec()),
                Err(GenError::Hip(e)) => {
                    let count = state.consecutive_hip_errors.fetch_add(1, Ordering::AcqRel) + 1;
                    let reset_err = guard.reset_after_error().is_err();
                    if reset_err || count >= MAX_CONSECUTIVE_HIP_ERRORS {
                        state.mark_fatal(stop_flag);
                    }
                    (503, "Service Unavailable", serde_json::to_vec(&serde_json::json!({"error": e})).unwrap_or_default())
                }
            }
        }
        _ => (404, "Not Found", br#"{"error":"not_found"}"#.to_vec()),
    }
}
