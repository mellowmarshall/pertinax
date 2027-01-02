use super::fallback::{FallbackRequest, FallbackResponse, MAX_FALLBACK_STEPS, SYSTEM_PROMPT, compact_user_payload, parse_chat_completion};
use crate::pick::http::{dechunk, snippet};
use circuit::{CircuitState, HttpOptions, acquire_circuit, configured_status_path, launcher_failure_reason, set_circuit};
use serde_json::json;
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

mod circuit;

const HTTP_FALLBACK_TIMEOUT: Duration = Duration::from_secs(25);
const HTTP_STEADY_RETRY_BUDGET: Duration = Duration::from_secs(2);
const CIRCUIT_COOLDOWN: Duration = Duration::from_secs(15);
pub(super) const MAX_HTTP_BYTES: usize = 256 * 1024;
const MAX_HEADER_BYTES: usize = 16 * 1024;

pub fn parse_loopback_http(url: &str) -> Result<(String, u16, String), String> {
    let rest = url.strip_prefix("http://").ok_or("fallback URL must use http://")?;
    let (hostport, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/v1/chat/completions"),
    };
    if !path.starts_with('/') || path.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err("fallback URL path contains invalid characters".into());
    }
    let (host, port_str) = hostport.rsplit_once(':').ok_or("fallback URL requires explicit port")?;
    if host != "127.0.0.1" && host != "localhost" {
        return Err("fallback URL must target loopback (127.0.0.1 or localhost)".into());
    }
    if port_str.bytes().any(|b| !b.is_ascii_digit()) {
        return Err("invalid fallback URL port".into());
    }
    let port: u16 = port_str.parse().map_err(|_| "invalid fallback URL port")?;
    if port == 0 {
        return Err("fallback URL port must be non-zero".into());
    }
    Ok((host.to_string(), port, path.to_string()))
}

fn chat_request_body(model: &str, req: &FallbackRequest) -> Vec<u8> {
    let user_msg = compact_user_payload(req).to_string();
    let schema = json!({
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "maxItems": MAX_FALLBACK_STEPS,
                "items": {
                    "type": "object",
                    "properties": {
                        "verb": {"type": "string", "enum": ["click", "fill", "select", "press", "scroll", "open_url", "focus_app"]},
                        "target": {
                            "anyOf": [
                                {"type": "string"},
                                {
                                    "type": "object",
                                    "properties": {
                                        "text": {"type": "string"},
                                        "role": {"type": "string"},
                                        "within": {"type": "string"}
                                    },
                                    "required": ["text"],
                                    "additionalProperties": false
                                }
                            ]
                        },
                        "value": {"type": "string"}
                    },
                    "required": ["verb"],
                    "additionalProperties": false
                }
            },
            "reply": {"type": "string"}
        },
        "required": ["steps", "reply"],
        "additionalProperties": false
    });
    let payload = json!({
        "model": model,
        "temperature": 0.0,
        "max_tokens": 128,
        "stream": false,
        "cache_prompt": true,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "pertinax_steps", "strict": true, "schema": schema}
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg}
        ]
    });
    serde_json::to_vec(&payload).unwrap_or_default()
}

struct ParsedHeaders {
    status: u16,
    chunked: bool,
    length: Option<usize>,
}

fn parse_headers(head_bytes: &[u8]) -> Result<ParsedHeaders, String> {
    let head = std::str::from_utf8(head_bytes).map_err(|_| "fallback http non-utf8 header")?;
    let mut lines = head.split("\r\n");
    let status: u16 = lines
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse().ok())
        .ok_or("fallback http bad status line")?;
    let mut chunked = false;
    let mut length = None;
    for l in lines {
        let Some((k, v)) = l.split_once(':') else { continue };
        let (k, v) = (k.trim().to_ascii_lowercase(), v.trim());
        if k == "transfer-encoding" && v.to_ascii_lowercase().contains("chunked") {
            chunked = true;
        } else if k == "content-length" {
            let n = v.parse::<usize>().map_err(|_| format!("fallback http malformed content-length {:?}", snippet(v.as_bytes())))?;
            if length.is_some_and(|m| m != n) {
                return Err("fallback http conflicting content-length".into());
            }
            length = Some(n);
        }
    }
    Ok(ParsedHeaders { status, chunked, length })
}

fn find_chunked_end(body: &[u8]) -> Option<usize> {
    let mut off = 0usize;
    loop {
        let eol = body[off..].windows(2).position(|w| w == b"\r\n")?;
        let size_str = std::str::from_utf8(&body[off..off + eol]).ok()?;
        let size = usize::from_str_radix(size_str.split(';').next().unwrap_or("").trim(), 16).ok()?;
        let data = off + eol + 2;
        if size == 0 {
            return (body.len() >= data + 2).then_some(data + 2);
        }
        let next = data.checked_add(size)?.checked_add(2)?;
        if next > MAX_HTTP_BYTES + MAX_HEADER_BYTES || body.len() < next {
            return None;
        }
        off = next;
    }
}

fn finish_http(status: u16, body: Vec<u8>) -> Result<Vec<u8>, (bool, String)> {
    if !(200..300).contains(&status) {
        return Err((status == 503, format!("fallback http {}: {}", status, snippet(&body))));
    }
    Ok(body)
}

fn read_http_response(stream: &mut TcpStream, deadline: Instant) -> Result<Vec<u8>, (bool, String)> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let mut hdr: Option<(usize, ParsedHeaders)> = None;
    loop {
        if hdr.is_none()
            && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
        {
            if pos > MAX_HEADER_BYTES {
                return Err((false, "fallback http header too large".into()));
            }
            let parsed = parse_headers(&buf[..pos]).map_err(|e| (false, e))?;
            hdr = Some((pos + 4, parsed));
        }
        if let Some((body_start, ref h)) = hdr {
            if h.chunked {
                if let Some(end) = find_chunked_end(&buf[body_start..]) {
                    let body = dechunk(&buf[body_start..body_start + end]).map_err(|e| (false, format!("fallback http {e}")))?;
                    if body.len() > MAX_HTTP_BYTES {
                        return Err((false, "local fallback response too large".into()));
                    }
                    return finish_http(h.status, body);
                }
            } else if let Some(n) = h.length {
                if n > MAX_HTTP_BYTES {
                    return Err((false, "local fallback response too large".into()));
                }
                if buf.len() >= body_start + n {
                    return finish_http(h.status, buf[body_start..body_start + n].to_vec());
                }
            }
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err((false, "local fallback timed out".into()));
        }
        stream.set_read_timeout(Some(rem)).map_err(|e| (false, e.to_string()))?;
        match stream.read(&mut chunk) {
            Ok(0) => {
                let Some((body_start, h)) = hdr else {
                    return Err((false, "fallback http no header terminator".into()));
                };
                let raw_body = &buf[body_start..];
                let body = if h.chunked {
                    dechunk(raw_body).map_err(|e| (false, format!("fallback http {e}")))?
                } else if let Some(n) = h.length {
                    if raw_body.len() < n {
                        return Err((false, "fallback http truncated body".into()));
                    }
                    raw_body[..n].to_vec()
                } else {
                    raw_body.to_vec()
                };
                return finish_http(h.status, body);
            }
            Ok(n) => {
                if buf.len() + n > MAX_HTTP_BYTES + MAX_HEADER_BYTES {
                    return Err((false, "local fallback response too large".into()));
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                return Err((false, "local fallback timed out".into()));
            }
            Err(e) => return Err((false, format!("read local fallback: {e}"))),
        }
    }
}

fn invoke_http_once(addr: &SocketAddr, head: &str, body: &[u8], deadline: Instant) -> Result<FallbackResponse, (bool, String)> {
    let rem = deadline.saturating_duration_since(Instant::now());
    if rem.is_zero() {
        return Err((false, "local fallback timed out".into()));
    }
    let mut stream = TcpStream::connect_timeout(addr, rem.min(Duration::from_secs(2))).map_err(|e| {
        let retryable = e.kind() == ErrorKind::ConnectionRefused;
        (retryable, format!("connect local fallback: {e}"))
    })?;
    stream.set_write_timeout(Some(rem.min(Duration::from_secs(2)))).map_err(|e| (false, e.to_string()))?;
    stream
        .write_all(head.as_bytes())
        .and_then(|_| stream.write_all(body))
        .map_err(|e| (false, format!("write local fallback: {e}")))?;
    let resp_body = read_http_response(&mut stream, deadline)?;
    let text = String::from_utf8(resp_body).map_err(|e| (false, format!("non-utf8 local fallback: {e}")))?;
    parse_chat_completion(&text).map_err(|e| (false, e))
}

fn retry_jitter_ms(attempt: u64) -> u64 {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.subsec_nanos() as u64).unwrap_or(0);
    (nanos.wrapping_add(attempt.wrapping_mul(31))) % 97
}

fn invoke_http_addrs(addrs: &[SocketAddr], head: &str, body: &[u8], deadline: Instant) -> Result<FallbackResponse, (bool, String)> {
    let mut last_err = (false, "no loopback address for fallback URL".to_string());
    for addr in addrs {
        match invoke_http_once(addr, head, body, deadline) {
            Ok(resp) => return Ok(resp),
            Err((true, e)) => last_err = (true, e),
            Err((false, e)) => return Err((false, e)),
        }
    }
    Err(last_err)
}

fn invoke_http_with_options(
    url: &str,
    model: &str,
    req: &FallbackRequest,
    opts: &HttpOptions<'_>,
) -> Result<FallbackResponse, String> {
    if let Some(reason) = launcher_failure_reason(opts.status_path) {
        return Err(reason);
    }
    let (host, port, path) = parse_loopback_http(url)?;
    let addrs: Vec<SocketAddr> = (host.as_str(), port)
        .to_socket_addrs()
        .map_err(|e| format!("resolve fallback URL: {e}"))?
        .filter(|a| a.ip().is_loopback())
        .collect();
    if addrs.is_empty() {
        return Err("no loopback address for fallback URL".into());
    }
    let key = format!("{host}:{port}");
    let state = acquire_circuit(&key)?;
    let body = chat_request_body(model, req);
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nAccept: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let retry_budget = match state {
        CircuitState::Warmup => opts.warmup_budget,
        CircuitState::Healthy | CircuitState::HalfOpen | CircuitState::Open { .. } => opts.steady_budget,
    };
    let retry_deadline = Instant::now() + retry_budget;
    let mut last_err = String::new();
    let mut saw_retryable = false;
    for attempt in 0..40u64 {
        if let Some(reason) = launcher_failure_reason(opts.status_path) {
            set_circuit(key, CircuitState::Open { until: Instant::now() + opts.cooldown });
            return Err(reason);
        }
        let req_deadline = Instant::now() + opts.request_timeout;
        match invoke_http_addrs(&addrs, &head, &body, req_deadline) {
            Ok(resp) => {
                set_circuit(key, CircuitState::Healthy);
                return Ok(resp);
            }
            Err((true, e)) => {
                saw_retryable = true;
                last_err = e;
                let base = if attempt < 4 { 200 + attempt * 150 } else { 500 };
                let step = base + retry_jitter_ms(attempt);
                let wait_ms = step.min(retry_deadline.saturating_duration_since(Instant::now()).as_millis() as u64);
                if wait_ms == 0 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(wait_ms));
            }
            Err((_, e)) => {
                if matches!(state, CircuitState::HalfOpen) {
                    set_circuit(key, CircuitState::Open { until: Instant::now() + opts.cooldown });
                }
                return Err(e);
            }
        }
    }
    if saw_retryable || matches!(state, CircuitState::HalfOpen) {
        set_circuit(key, CircuitState::Open { until: Instant::now() + opts.cooldown });
    }
    Err(last_err)
}

pub fn invoke_http(url: &str, model: &str, req: &FallbackRequest) -> Result<FallbackResponse, String> {
    let status = configured_status_path();
    let opts = HttpOptions {
        request_timeout: HTTP_FALLBACK_TIMEOUT,
        warmup_budget: HTTP_FALLBACK_TIMEOUT,
        steady_budget: HTTP_STEADY_RETRY_BUDGET,
        cooldown: CIRCUIT_COOLDOWN,
        status_path: status.as_deref(),
    };
    invoke_http_with_options(url, model, req, &opts)
}

#[cfg(test)]
mod tests;
