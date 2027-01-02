use super::fallback::{FallbackRequest, FallbackResponse, MAX_FALLBACK_STEPS, SYSTEM_PROMPT, compact_user_payload, parse_chat_completion};
use crate::mcp::signal::term_requested;
use circuit::{CircuitState, HttpOptions, acquire_circuit, configured_status_path, launcher_failure_reason, set_circuit};
use serde_json::json;
use std::io::{ErrorKind, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use wire::read_http_response;

mod circuit;
mod wire;

const HTTP_FALLBACK_TIMEOUT: Duration = Duration::from_secs(25);
const HTTP_WARMUP_RETRY_BUDGET: Duration = Duration::from_secs(45);
const HTTP_STEADY_RETRY_BUDGET: Duration = Duration::from_secs(2);
const MAX_RETRY_ATTEMPTS: u64 = 100;
const CIRCUIT_COOLDOWN: Duration = Duration::from_secs(15);
pub(super) const MAX_HTTP_BYTES: usize = 256 * 1024;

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

pub(super) fn chat_request_body(model: &str, req: &FallbackRequest) -> Vec<u8> {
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
    for attempt in 0..MAX_RETRY_ATTEMPTS {
        if term_requested() {
            return Err("local fallback cancelled".into());
        }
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
                let mut waited = 0u64;
                while waited < wait_ms {
                    if term_requested() {
                        return Err("local fallback cancelled".into());
                    }
                    let chunk = (wait_ms - waited).min(50);
                    std::thread::sleep(Duration::from_millis(chunk));
                    waited += chunk;
                }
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

fn default_http_options(status_path: Option<&Path>) -> HttpOptions<'_> {
    HttpOptions {
        request_timeout: HTTP_FALLBACK_TIMEOUT,
        warmup_budget: HTTP_WARMUP_RETRY_BUDGET,
        steady_budget: HTTP_STEADY_RETRY_BUDGET,
        cooldown: CIRCUIT_COOLDOWN,
        status_path,
    }
}

pub fn invoke_http(url: &str, model: &str, req: &FallbackRequest) -> Result<FallbackResponse, String> {
    let status = configured_status_path();
    let opts = default_http_options(status.as_deref());
    invoke_http_with_options(url, model, req, &opts)
}

#[cfg(test)]
mod tests;
