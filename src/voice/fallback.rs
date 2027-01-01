use super::fallback_http::MAX_HTTP_BYTES;
use crate::grammar::step::{Step, Surface, ValueSpec, Verb};
use crate::stdio_rpc::strip_secrets;
use serde::Serialize;
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::os::unix::process::CommandExt;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub use super::fallback_http::invoke_http;

const FALLBACK_TIMEOUT: Duration = Duration::from_secs(45);
const MAX_STDERR_BYTES: usize = 16 * 1024;
const MAX_PAGE_CHARS: usize = 1200;
pub(super) const MAX_FALLBACK_STEPS: usize = 2;
pub(super) const SYSTEM_PROMPT: &str = concat!(
    "Convert the spoken command into 1-2 Pertinax JSON steps. ",
    "Return ONLY {\"steps\":[...],\"reply\":\"<max 5 words>\"}. ",
    "Verb schema: ",
    "click -> {\"verb\":\"click\",\"target\":<candidate id string OR {\"text\":\"...\"}>}; ",
    "fill/select -> {\"verb\":\"fill\"|\"select\",\"target\":<id or {\"text\":\"...\"}>,\"value\":\"<text>\"}; ",
    "press/scroll/open_url/focus_app -> {\"verb\":\"...\",\"value\":\"<arg>\"} (NEVER set target). ",
    "Examples: open_url={\"verb\":\"open_url\",\"value\":\"https://github.com\"}, ",
    "press={\"verb\":\"press\",\"value\":\"Escape\"}, ",
    "scroll={\"verb\":\"scroll\",\"value\":\"600\"}, ",
    "focus_app={\"verb\":\"focus_app\",\"value\":\"terminal\"}. ",
    "Use candidate region/y/ancestor/name to resolve clarifications and return the exact candidate id string. ",
    "When reason is \"user_rejected_choices\", NEVER pick any listed candidate id; instead return a new query target {\"text\":\"...\"} from page_text or scroll. ",
    "Never invent candidate ids or placeholder strings."
);

#[derive(Debug, Clone, Serialize)]
pub struct FallbackRequest {
    pub utterance: String,
    pub surface: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tab: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub app: Option<String>,
    pub reason: String,
    pub candidates: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub page_text: Option<String>,
}

#[derive(Debug, Clone)]
pub struct FallbackResponse {
    pub steps: Vec<Step>,
    pub reply: Option<String>,
}

pub fn resolve_cmd(explicit: Option<&str>) -> Option<String> {
    explicit
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| {
            std::env::var("PERTINAX_VOICE_FALLBACK_CMD")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
}

pub fn resolve_url(explicit: Option<&str>) -> Option<String> {
    explicit
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| {
            std::env::var("PERTINAX_VOICE_FALLBACK_URL")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
}

pub fn resolve_model() -> String {
    std::env::var("PERTINAX_VOICE_FALLBACK_MODEL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "local".into())
}

fn strip_think_and_fences(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    while let Some(a) = s.find("<think>") {
        if let Some(rel) = s[a..].find("</think>") {
            s.replace_range(a..a + rel + "</think>".len(), "");
        } else {
            s.truncate(a);
            break;
        }
    }
    let t = s.trim();
    if t.starts_with("```") {
        let body = t.trim_start_matches("```");
        let body = body.split_once('\n').map(|(_, rest)| rest).unwrap_or(body);
        return body.trim_end_matches("```").trim().to_string();
    }
    t.to_string()
}

fn extract_json_slice(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let (Some(a), Some(b)) = (trimmed.find('{'), trimmed.rfind('}'))
        && a < b
    {
        return &trimmed[a..=b];
    }
    trimmed
}

fn is_safe_http_url(url: &str) -> bool {
    let trimmed = url.trim();
    let lower = trimmed.to_ascii_lowercase();
    (lower.starts_with("http://") || lower.starts_with("https://"))
        && !trimmed.chars().any(|c| c.is_control() || c.is_whitespace())
}

fn sanitize_steps(steps: Vec<Step>) -> Result<Vec<Step>, String> {
    if steps.len() > MAX_FALLBACK_STEPS {
        return Err(format!("fallback returned {} steps (max {MAX_FALLBACK_STEPS})", steps.len()));
    }
    let mut out = Vec::with_capacity(steps.len());
    for mut step in steps {
        step.confirmed = false;
        step.surface = Surface::Auto;
        step.app = None;
        step.expect = None;
        step.timeout_ms = None;
        if matches!(step.value, Some(ValueSpec::Secret { .. })) {
            return Err("fallback steps cannot reference secrets".into());
        }
        match step.verb {
            Verb::Click | Verb::Fill | Verb::Select | Verb::Press | Verb::Scroll | Verb::FocusApp => {}
            Verb::OpenUrl => match step.value.as_ref() {
                Some(ValueSpec::Literal(u)) if is_safe_http_url(u) => {}
                _ => return Err("fallback open_url requires an http:// or https:// URL".into()),
            },
            Verb::LaunchApp => return Err("fallback cannot launch applications".into()),
            other => return Err(format!("fallback verb `{}` is not allowed", other.as_str())),
        }
        out.push(step);
    }
    Ok(out)
}

pub fn parse_response(raw: &str) -> Result<FallbackResponse, String> {
    let cleaned = strip_think_and_fences(raw);
    if cleaned.is_empty() {
        return Err("fallback returned empty output".into());
    }
    let val: Value = serde_json::from_str(&cleaned)
        .or_else(|_| serde_json::from_str(extract_json_slice(&cleaned)))
        .or_else(|_| {
            let last_line = cleaned.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or(&cleaned);
            serde_json::from_str(last_line)
        })
        .map_err(|e| format!("invalid fallback JSON: {e}"))?;
    let steps_val = val
        .get("steps")
        .or_else(|| val.get("plan").and_then(|p| p.get("steps")))
        .or_else(|| val.is_array().then_some(&val));
    let raw_steps: Vec<Step> = match steps_val {
        Some(v) => serde_json::from_value(v.clone()).map_err(|e| format!("invalid fallback steps: {e}"))?,
        None => Vec::new(),
    };
    let steps = sanitize_steps(raw_steps)?;
    let reply = val.get("reply").and_then(Value::as_str).map(String::from);
    Ok(FallbackResponse { steps, reply })
}

pub fn parse_chat_completion(body: &str) -> Result<FallbackResponse, String> {
    let v: Value = serde_json::from_str(body).map_err(|e| format!("invalid completion JSON: {e}"))?;
    if let Some(content) = v.pointer("/choices/0/message/content").and_then(Value::as_str) {
        return parse_response(content);
    }
    parse_response(body)
}

pub(super) fn compact_user_payload(req: &FallbackRequest) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("utterance".into(), json!(req.utterance));
    obj.insert("surface".into(), json!(req.surface));
    obj.insert("reason".into(), json!(req.reason));
    if let Some(u) = req.url.as_deref() {
        obj.insert("url".into(), json!(u.chars().take(256).collect::<String>()));
    }
    if let Some(a) = req.app.as_deref() {
        obj.insert("app".into(), json!(a));
    }
    if !req.candidates.is_empty() {
        obj.insert("candidates".into(), json!(&req.candidates[..req.candidates.len().min(16)]));
    }
    if let Some(pt) = req.page_text.as_deref() {
        obj.insert("page_text".into(), json!(pt.chars().take(MAX_PAGE_CHARS).collect::<String>()));
    }
    Value::Object(obj)
}

fn drain_bounded<R: Read + Send + 'static>(mut reader: R, limit: usize) -> std::thread::JoinHandle<Result<Vec<u8>, String>> {
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let mut limited = (&mut reader).take((limit + 1) as u64);
        limited.read_to_end(&mut buf).map_err(|e| e.to_string())?;
        if buf.len() > limit {
            let mut sink = [0u8; 4096];
            while let Ok(n) = reader.read(&mut sink) {
                if n == 0 {
                    break;
                }
            }
            return Err("output exceeded size limit".into());
        }
        Ok(buf)
    })
}

fn invoke_with_timeout(cmd_str: &str, req: &FallbackRequest, timeout: Duration) -> Result<FallbackResponse, String> {
    let payload = serde_json::to_vec(&compact_user_payload(req)).map_err(|e| e.to_string())?;
    let mut cmd = Command::new("sh");
    cmd.args(["-c", cmd_str])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    strip_secrets(&mut cmd);
    let parent = unsafe { libc::getpid() };
    unsafe {
        cmd.pre_exec(move || {
            if libc::setsid() < 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL as libc::c_ulong) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::getppid() != parent {
                return Err(std::io::Error::other("parent already exited"));
            }
            Ok(())
        });
    }
    let mut child = cmd.spawn().map_err(|e| format!("spawn fallback failed: {e}"))?;
    let pgid = child.id() as libc::pid_t;
    let out_handle = child.stdout.take().map(|r| drain_bounded(r, MAX_HTTP_BYTES));
    let err_handle = child.stderr.take().map(|r| drain_bounded(r, MAX_STDERR_BYTES));
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(&payload);
    }
    let deadline = Instant::now() + timeout;
    let status = loop {
        if let Some(st) = child.try_wait().map_err(|e| e.to_string())? {
            unsafe {
                libc::kill(-pgid, libc::SIGKILL);
            }
            break st;
        }
        if Instant::now() >= deadline {
            unsafe {
                libc::kill(-pgid, libc::SIGKILL);
            }
            let _ = child.kill();
            let _ = child.wait();
            if let Some(h) = out_handle {
                let _ = h.join();
            }
            if let Some(h) = err_handle {
                let _ = h.join();
            }
            return Err("fallback timed out".into());
        }
        std::thread::sleep(Duration::from_millis(25));
    };
    let out_res = out_handle.and_then(|h| h.join().ok()).unwrap_or_else(|| Ok(Vec::new()));
    let err_bytes = err_handle.and_then(|h| h.join().ok()).and_then(Result::ok).unwrap_or_default();
    if !status.success() {
        let err_str = String::from_utf8_lossy(&err_bytes);
        let msg = err_str.lines().next().unwrap_or("non-zero exit");
        return Err(format!("fallback exited {status}: {msg}"));
    }
    let out_bytes = out_res.map_err(|e| format!("fallback stdout {e}"))?;
    let stdout = String::from_utf8(out_bytes).map_err(|e| format!("non-utf8 fallback stdout: {e}"))?;
    parse_response(&stdout)
}

pub fn invoke(cmd_str: &str, req: &FallbackRequest) -> Result<FallbackResponse, String> {
    invoke_with_timeout(cmd_str, req, FALLBACK_TIMEOUT)
}

#[cfg(test)]
mod tests {
    use super::super::fallback_http::parse_loopback_http;
    use super::*;
    use std::net::TcpListener;

    fn sample_req() -> FallbackRequest {
        FallbackRequest {
            utterance: "Click events in nav bar".into(),
            surface: "web".into(),
            url: Some("https://example.com".into()),
            tab: None,
            app: None,
            reason: "user_clarified_choice".into(),
            candidates: vec![json!({"id": "e1", "name": "Events"})],
            page_text: None,
        }
    }

    #[test]
    fn parses_steps_object_and_sanitizes_untrusted_fields() {
        let r = parse_response(
            r#"{"steps":[{"verb":"click","surface":"desktop","app":"Terminal","target":{"text":"Send"},"timeout_ms":99999,"confirmed":true}],"reply":"Clicking Send"}"#,
        )
        .unwrap();
        assert_eq!(r.steps.len(), 1);
        assert_eq!(r.steps[0].verb, Verb::Click);
        assert!(!r.steps[0].confirmed);
        assert_eq!(r.steps[0].surface, Surface::Auto);
        assert_eq!(r.steps[0].app, None);
        assert_eq!(r.steps[0].timeout_ms, None);
        assert_eq!(r.reply.as_deref(), Some("Clicking Send"));
        assert!(parse_response(r#"{"steps":[{"verb":"fill","target":"e1","value":{"secret":"API_KEY"}}]}"#).is_err());
        assert!(parse_response(r#"{"steps":[{"verb":"launch_app","value":"sh"}]}"#).is_err());
        assert!(parse_response(r#"{"steps":[{"verb":"open_url","value":"javascript:alert(1)"}]}"#).is_err());
        assert!(parse_response(r#"{"steps":[{"verb":"open_url","value":"file:///etc/passwd"}]}"#).is_err());
        assert!(parse_response(r#"{"steps":[{"verb":"open_url","value":"https://example.com/a"}]}"#).is_ok());
        assert!(parse_response(r#"{"steps":[{"verb":"scroll","value":"1"},{"verb":"scroll","value":"2"},{"verb":"scroll","value":"3"}]}"#).is_err());
    }

    #[test]
    fn parses_nested_plan_bare_array_and_chat_completion() {
        let r1 = parse_response(r#"{"plan":{"steps":[{"verb":"press","value":"Enter"}]}}"#).unwrap();
        assert_eq!(r1.steps.len(), 1);
        let r2 = parse_response(r#"[{"verb":"scroll","value":"600"}]"#).unwrap();
        assert_eq!(r2.steps[0].verb, Verb::Scroll);
        let comp = r#"{"choices":[{"message":{"content":"<think>picking e1</think>\n```json\n{\"steps\":[{\"verb\":\"click\",\"target\":\"e1\"}],\"reply\":\"Clicking Events\"}\n```"}}]}"#;
        let r3 = parse_chat_completion(comp).unwrap();
        assert_eq!(r3.steps.len(), 1);
        assert_eq!(r3.reply.as_deref(), Some("Clicking Events"));
    }

    #[test]
    fn loopback_http_rejects_injection_and_handles_keepalive_without_eof() {
        assert!(parse_loopback_http("http://example.com:8080/v1/chat/completions").is_err());
        assert!(parse_loopback_http("https://127.0.0.1:8080/v1/chat/completions").is_err());
        assert!(parse_loopback_http("http://127.0.0.1:8080/v1 HTTP/1.1\r\nX-Injected: 1").is_err());
        assert!(parse_loopback_http("http://127.0.0.1:8080/v1\nbar").is_err());
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let srv = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let _ = conn.set_read_timeout(Some(Duration::from_secs(2)));
            let mut req_buf = Vec::new();
            let mut tmp = [0u8; 4096];
            loop {
                let n = conn.read(&mut tmp).unwrap_or(0);
                if n == 0 {
                    break;
                }
                req_buf.extend_from_slice(&tmp[..n]);
                if let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let hdr = std::str::from_utf8(&req_buf[..pos]).unwrap_or("");
                    let cl: usize = hdr
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length").then(|| v.trim().parse().ok()).flatten()
                        })
                        .unwrap_or(0);
                    if req_buf.len() >= pos + 4 + cl {
                        break;
                    }
                }
            }
            let body = r#"{"choices":[{"message":{"content":"{\"steps\":[{\"verb\":\"click\",\"target\":\"e1\"}],\"reply\":\"Clicking Events\"}"}}]}"#;
            let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{}", body.len(), body);
            let _ = conn.write_all(resp.as_bytes());
            let _ = conn.flush();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });
        let t0 = Instant::now();
        let r = invoke_http(&format!("http://127.0.0.1:{port}/v1/chat/completions"), "local", &sample_req()).unwrap();
        assert!(t0.elapsed() < Duration::from_secs(2));
        let _ = done_tx.send(());
        let _ = srv.join();
        assert_eq!(r.steps.len(), 1);
        assert_eq!(r.steps[0].verb, Verb::Click);
        assert_eq!(r.reply.as_deref(), Some("Clicking Events"));
    }

    #[test]
    fn invoke_cmd_strips_secrets_drains_large_output_and_kills_pgid_on_timeout() {
        unsafe { std::env::set_var("PERTINAX_SECRET_FBTEST", "topsecret") };
        let r = invoke_with_timeout(
            r#"printf '{"steps":[],"reply":"%s"}' "${PERTINAX_SECRET_FBTEST:-absent}""#,
            &sample_req(),
            Duration::from_secs(2),
        )
        .unwrap();
        unsafe { std::env::remove_var("PERTINAX_SECRET_FBTEST") };
        assert_eq!(r.reply.as_deref(), Some("absent"));

        let large = invoke_with_timeout(
            r#"python3 -c 'import sys; print("{\"steps\":[],\"reply\":\"" + "a"*80000 + "\"}")'"#,
            &sample_req(),
            Duration::from_secs(3),
        )
        .unwrap();
        assert_eq!(large.reply.as_deref().map(str::len), Some(80000));

        let t0 = Instant::now();
        let err = invoke_with_timeout("sleep 10 & wait", &sample_req(), Duration::from_millis(150)).unwrap_err();
        assert!(err.contains("timed out"));
        assert!(t0.elapsed() < Duration::from_secs(2));
    }
}
