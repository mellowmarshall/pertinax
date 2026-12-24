use crate::dom::candidates::Candidate;
use serde::{Deserialize, Serialize};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const MAX_BODY: usize = 4 * 1024 * 1024;
const MAX_RESPONSE: usize = MAX_BODY + 16 * 1024;

#[derive(Debug, Clone, Serialize)]
pub struct WireCandidate<'a> {
    pub id: &'a str,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct PickRequest<'a> {
    pub query: &'a str,
    pub candidates: Vec<WireCandidate<'a>>,
    pub mode: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verb: Option<&'a str>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
pub struct PickResponse {
    #[serde(default)]
    pub scores: Vec<f64>,
    #[serde(default)]
    pub logits: Vec<f64>,
    #[serde(default)]
    pub abstention: Option<f64>,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub latency_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BatchQuery<'a> {
    pub query: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verb: Option<&'a str>,
}

#[derive(Debug, Clone, Serialize)]
struct BatchPickRequest<'a> {
    candidates: Vec<WireCandidate<'a>>,
    queries: Vec<BatchQuery<'a>>,
    mode: &'a str,
}

#[derive(Debug, Clone, Deserialize)]
struct BatchPickResponse {
    results: Vec<PickResponse>,
}

pub trait Picker {
    fn pick(&mut self, query: &str, cands: &[Candidate]) -> Result<PickResponse, String>;
    fn pick_with_verb(&mut self, query: &str, _verb: Option<&str>, cands: &[Candidate]) -> Result<PickResponse, String> {
        self.pick(query, cands)
    }
    fn pick_batch(&mut self, queries: &[BatchQuery<'_>], cands: &[Candidate]) -> Result<Vec<PickResponse>, String> {
        queries.iter().map(|q| self.pick_with_verb(q.query, q.verb, cands)).collect()
    }
    fn name(&self) -> String;
}

pub struct LexicalPicker;

pub fn lexical_response(cands: &[Candidate]) -> PickResponse {
    PickResponse { scores: cands.iter().map(|c| c.lexical).collect(), logits: Vec::new(), abstention: None, model: "lexical-v1".into(), latency_ms: None }
}

impl Picker for LexicalPicker {
    fn pick(&mut self, _query: &str, cands: &[Candidate]) -> Result<PickResponse, String> {
        Ok(lexical_response(cands))
    }

    fn name(&self) -> String {
        "lexical-v1".into()
    }
}

pub struct SocketPicker {
    pub path: PathBuf,
    pub timeout: Duration,
    pub mode: String,
}

pub fn default_socket() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("DOMSTEP_PICKER_SOCK") {
        return (!p.is_empty()).then(|| PathBuf::from(p));
    }
    let base = std::env::var("XDG_RUNTIME_DIR").ok().filter(|b| b.starts_with('/'))?;
    Some(PathBuf::from(base).join("domstep").join("picker.sock"))
}

impl SocketPicker {
    pub fn new(path: PathBuf, mode: &str) -> SocketPicker {
        SocketPicker { path, timeout: Duration::from_millis(5000), mode: mode.to_string() }
    }
}

impl Picker for SocketPicker {
    fn pick(&mut self, query: &str, cands: &[Candidate]) -> Result<PickResponse, String> {
        self.pick_with_verb(query, None, cands)
    }

    fn pick_with_verb(&mut self, query: &str, verb: Option<&str>, cands: &[Candidate]) -> Result<PickResponse, String> {
        let req = PickRequest {
            query,
            candidates: cands.iter().map(|c| WireCandidate { id: &c.id, text: c.serialized() }).collect(),
            mode: &self.mode,
            verb,
        };
        let body = serde_json::to_vec(&req).map_err(|e| e.to_string())?;
        let raw = post(&self.path, "/v1/pick", &body, self.timeout)?;
        serde_json::from_slice(&raw).map_err(|e| format!("bad picker body: {e}"))
    }

    fn pick_batch(&mut self, queries: &[BatchQuery<'_>], cands: &[Candidate]) -> Result<Vec<PickResponse>, String> {
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        let req = BatchPickRequest {
            candidates: cands.iter().map(|c| WireCandidate { id: &c.id, text: c.serialized() }).collect(),
            queries: queries.to_vec(),
            mode: &self.mode,
        };
        let body = serde_json::to_vec(&req).map_err(|e| e.to_string())?;
        let raw = post(&self.path, "/v1/pick_batch", &body, self.timeout)?;
        let resp: BatchPickResponse = serde_json::from_slice(&raw).map_err(|e| format!("bad batch picker body: {e}"))?;
        if resp.results.len() != queries.len() {
            return Err(format!("picker batch size mismatch: expected {}, got {}", queries.len(), resp.results.len()));
        }
        Ok(resp.results)
    }

    fn name(&self) -> String {
        format!("socket:{}", self.path.display())
    }
}

pub fn get(path: &Path, route: &str, timeout: Duration) -> Result<Vec<u8>, String> {
    let head = format!("GET {route} HTTP/1.1\r\nHost: localhost\r\nAccept: application/json\r\nConnection: close\r\n\r\n");
    request(path, &head, &[], timeout)
}

pub fn post(path: &Path, route: &str, body: &[u8], timeout: Duration) -> Result<Vec<u8>, String> {
    let head = format!(
        "POST {route} HTTP/1.1\r\nHost: domstep\r\nContent-Type: application/json\r\nAccept: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    request(path, &head, body, timeout)
}

fn request(path: &Path, head: &str, body: &[u8], timeout: Duration) -> Result<Vec<u8>, String> {
    let deadline = Instant::now() + timeout;
    let left = || deadline.saturating_duration_since(Instant::now());
    let mut s = UnixStream::connect(path).map_err(|e| format!("connect: {e}"))?;
    s.set_write_timeout(Some(left().max(Duration::from_millis(1)))).map_err(|e| e.to_string())?;
    s.write_all(head.as_bytes()).and_then(|_| if body.is_empty() { Ok(()) } else { s.write_all(body) }).map_err(|e| format!("write: {e}"))?;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 16 * 1024];
    loop {
        let remaining = left();
        if remaining.is_zero() {
            return Err("picker deadline exceeded".into());
        }
        s.set_read_timeout(Some(remaining)).map_err(|e| e.to_string())?;
        match s.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if buf.len() > MAX_RESPONSE {
                    return Err("picker response too large".into());
                }
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => return Err("picker deadline exceeded".into()),
            Err(e) => return Err(format!("read: {e}")),
        }
    }
    parse_response(&buf)
}

fn snippet(b: &[u8]) -> String {
    String::from_utf8_lossy(&b[..b.len().min(160)]).chars().filter(|c| !c.is_control()).collect()
}

pub fn parse_response(buf: &[u8]) -> Result<Vec<u8>, String> {
    let split = buf.windows(4).position(|w| w == b"\r\n\r\n").ok_or("no header terminator")?;
    let head = std::str::from_utf8(&buf[..split]).map_err(|_| "non-utf8 header")?;
    let body = &buf[split + 4..];
    let mut lines = head.split("\r\n");
    let status: u16 = lines
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse().ok())
        .ok_or("bad status line")?;
    let mut chunked = false;
    let mut length = None;
    for l in lines {
        let Some((k, v)) = l.split_once(':') else { continue };
        let (k, v) = (k.trim().to_ascii_lowercase(), v.trim());
        if k == "transfer-encoding" && v.to_ascii_lowercase().contains("chunked") {
            chunked = true;
        } else if k == "content-length" {
            let n = v.parse::<usize>().map_err(|_| format!("malformed content-length {:?}", snippet(v.as_bytes())))?;
            if length.is_some_and(|m| m != n) {
                return Err("conflicting content-length".into());
            }
            length = Some(n);
        }
    }
    let body = if chunked {
        dechunk(body)?
    } else {
        match length {
            Some(n) if n > MAX_BODY => return Err("picker body too large".into()),
            Some(n) if n <= body.len() => body[..n].to_vec(),
            Some(_) => return Err("truncated body".into()),
            None if body.len() > MAX_BODY => return Err("picker body too large".into()),
            None => body.to_vec(),
        }
    };
    if !(200..300).contains(&status) {
        return Err(format!("picker http {status}: {}", snippet(&body)));
    }
    Ok(body)
}

pub fn dechunk(mut b: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let eol = b.windows(2).position(|w| w == b"\r\n").ok_or("bad chunk header")?;
        let size_str = std::str::from_utf8(&b[..eol]).map_err(|_| "bad chunk size")?;
        let size = usize::from_str_radix(size_str.split(';').next().unwrap_or("").trim(), 16).map_err(|_| "bad chunk size")?;
        b = &b[eol + 2..];
        if size == 0 {
            return if b.starts_with(b"\r\n") { Ok(out) } else { Err("missing chunked terminator".into()) };
        }
        if out.len().checked_add(size).is_none_or(|t| t > MAX_BODY) {
            return Err("chunked body too large".into());
        }
        let end = size.checked_add(2).ok_or("chunk size overflow")?;
        if b.len() < end {
            return Err("truncated chunk".into());
        }
        if &b[size..end] != b"\r\n" {
            return Err("chunk missing CRLF".into());
        }
        out.extend_from_slice(&b[..size]);
        b = &b[end..];
    }
}

pub fn connect_picker(mode: &str) -> Box<dyn Picker> {
    connect_picker_at(default_socket(), mode)
}

pub fn connect_picker_at(path: Option<PathBuf>, mode: &str) -> Box<dyn Picker> {
    match path {
        Some(p) if p.exists() => Box::new(SocketPicker::new(p, mode)),
        _ => Box::new(LexicalPicker),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::os::unix::net::UnixListener;

    fn cand(id: &str, name: &str) -> Candidate {
        Candidate { id: id.into(), role: "button".into(), name: name.into(), ancestor: "Billing".into(), state: String::new(), value: None, lexical: 0.5, order: 0 }
    }

    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    fn serve_once(reply: String) -> (PathBuf, std::thread::JoinHandle<serde_json::Value>) {
        let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("domstep-wire-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("picker.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let h = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(conn.try_clone().unwrap());
            let mut first = String::new();
            reader.read_line(&mut first).unwrap();
            let mut len = 0;
            loop {
                let mut l = String::new();
                reader.read_line(&mut l).unwrap();
                if l == "\r\n" {
                    break;
                }
                if let Some(v) = l.to_ascii_lowercase().strip_prefix("content-length:") {
                    len = v.trim().parse().unwrap();
                }
            }
            let mut body = vec![0; len];
            reader.read_exact(&mut body).unwrap();
            conn.write_all(reply.as_bytes()).unwrap();
            assert_eq!(first.trim(), "POST /v1/pick HTTP/1.1");
            serde_json::from_slice(&body).unwrap()
        });
        (sock, h)
    }

    #[test]
    fn http_over_unix_socket_round_trip_with_logits_and_mode() {
        let out = r#"{"scores":[0.1,0.92],"logits":[-2.2,2.44],"abstention":0.08,"model":"gte-reranker-modernbert-base","latency_ms":11.7}"#;
        let (sock, h) = serve_once(format!("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{out}\r\n0\r\n\r\n", out.len()));
        let r = SocketPicker::new(sock.clone(), "auto").pick_with_verb("Save", Some("click"), &[cand("e1", "Cancel"), cand("e5", "Save")]).unwrap();
        let req = h.join().unwrap();
        assert_eq!(req["mode"], "auto");
        assert_eq!(req["verb"], "click");
        assert_eq!(req["candidates"][1]["text"], "button | Save | Billing |  | ");
        assert_eq!(r.logits, vec![-2.2, 2.44]);
        assert_eq!(r.latency_ms, Some(11.7));
        let _ = std::fs::remove_dir_all(sock.parent().unwrap());
    }

    #[test]
    fn non_200_keeps_bounded_snippet() {
        let (sock, h) = serve_once("HTTP/1.1 503 Service Unavailable\r\nContent-Length: 16\r\n\r\n{\"error\":\"busy\"}".into());
        let e = SocketPicker::new(sock.clone(), "auto").pick("x", &[cand("e1", "x")]).unwrap_err();
        h.join().unwrap();
        assert_eq!(e, "picker http 503: {\"error\":\"busy\"}");
        let _ = std::fs::remove_dir_all(sock.parent().unwrap());
    }

    #[test]
    fn chunked_decoder_rejects_overflow_bad_crlf_and_missing_terminator() {
        assert!(dechunk(b"ffffffffffffffff\r\nabc").is_err());
        assert!(dechunk(b"fffffffffffffffff\r\nabc").is_err());
        assert!(dechunk(b"3\r\nabcXX0\r\n\r\n").is_err());
        assert!(dechunk(b"3\r\nabc\r\n0\r\n").is_err());
        assert!(dechunk(format!("{:x}\r\n", MAX_BODY + 1).as_bytes()).is_err());
        assert_eq!(dechunk(b"3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n").unwrap(), b"abcde");
    }

    #[test]
    fn rejects_malformed_or_oversize_length() {
        assert!(parse_response(b"HTTP/1.1 200 OK\r\nContent-Length: 1x\r\n\r\n{}").is_err());
        assert!(parse_response(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\n{}x").is_err());
        assert!(parse_response(format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", MAX_BODY + 1).as_bytes()).is_err());
        assert_eq!(parse_response(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}").unwrap(), b"{}");
    }

    #[test]
    fn deadline_bounds_a_silent_server() {
        let dir = std::env::temp_dir().join(format!("domstep-slow-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("s.sock");
        let _ = std::fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock).unwrap();
        let h = std::thread::spawn(move || {
            let (_c, _) = listener.accept().unwrap();
            std::thread::sleep(Duration::from_millis(400));
        });
        let t = Instant::now();
        let e = post(&sock, "/v1/pick", b"{}", Duration::from_millis(150)).unwrap_err();
        assert!(e.contains("deadline") && t.elapsed() < Duration::from_millis(350), "{e}");
        h.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn absent_socket_uses_lexical_and_no_tmp_fallback() {
        assert_eq!(connect_picker_at(None, "auto").name(), "lexical-v1");
        assert_eq!(connect_picker_at(Some(PathBuf::from("/nonexistent/picker.sock")), "auto").name(), "lexical-v1");
        assert!(SocketPicker::new(PathBuf::from("/nonexistent/p.sock"), "gte").pick("x", &[cand("e1", "x")]).is_err());
    }
}
