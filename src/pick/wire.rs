#[cfg(test)]
pub use super::http::{MAX_BODY, dechunk, parse_response};
use super::http::{exchange_close, exchange_keepalive};
use crate::dom::candidates::Candidate;
use serde::{Deserialize, Serialize};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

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
    conn: Option<UnixStream>,
}

pub fn default_socket() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("PERTINAX_PICKER_SOCK") {
        return (!p.is_empty()).then(|| PathBuf::from(p));
    }
    let base = std::env::var("XDG_RUNTIME_DIR").ok().filter(|b| b.starts_with('/'))?;
    Some(PathBuf::from(base).join("pertinax").join("picker.sock"))
}

impl SocketPicker {
    pub fn new(path: PathBuf, mode: &str) -> SocketPicker {
        SocketPicker { path, timeout: Duration::from_millis(5000), mode: mode.to_string(), conn: None }
    }

    fn post_keepalive(&mut self, route: &str, body: &[u8]) -> Result<Vec<u8>, String> {
        let head = format!(
            "POST {route} HTTP/1.1\r\nHost: pertinax\r\nContent-Type: application/json\r\nAccept: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
            body.len()
        );
        exchange_keepalive(&mut self.conn, &self.path, &head, body, self.timeout)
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
        let raw = self.post_keepalive("/v1/pick", &body)?;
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
        let raw = self.post_keepalive("/v1/pick_batch", &body)?;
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
    exchange_close(path, &head, &[], timeout)
}

#[cfg(test)]
pub fn post(path: &Path, route: &str, body: &[u8], timeout: Duration) -> Result<Vec<u8>, String> {
    let head = format!(
        "POST {route} HTTP/1.1\r\nHost: pertinax\r\nContent-Type: application/json\r\nAccept: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    exchange_close(path, &head, body, timeout)
}

pub fn connect_picker(mode: &str) -> Box<dyn Picker> {
    connect_picker_at(default_socket(), mode)
}

pub fn connect_picker_at(path: Option<PathBuf>, mode: &str) -> Box<dyn Picker> {
    match path {
        Some(p) if p.exists() => Box::new(AutoPicker { socket: SocketPicker::new(p, mode), fell_back: false }),
        _ => Box::new(LexicalPicker),
    }
}

fn is_stale_connect_err(err: &str) -> bool {
    err.starts_with("connect: ")
        && (err.contains("Connection refused")
            || err.contains("No such file")
            || err.contains("os error 111")
            || err.contains("os error 2"))
}

struct AutoPicker {
    socket: SocketPicker,
    fell_back: bool,
}

impl AutoPicker {
    fn fallback_once(&mut self, err: &str) -> bool {
        if !is_stale_connect_err(err) {
            return false;
        }
        eprintln!("pertinax: picker socket unavailable ({err}); falling back to lexical-v1");
        self.fell_back = true;
        true
    }
}

impl Picker for AutoPicker {
    fn pick(&mut self, query: &str, cands: &[Candidate]) -> Result<PickResponse, String> {
        self.pick_with_verb(query, None, cands)
    }

    fn pick_with_verb(&mut self, query: &str, verb: Option<&str>, cands: &[Candidate]) -> Result<PickResponse, String> {
        if self.fell_back {
            return Ok(lexical_response(cands));
        }
        match self.socket.pick_with_verb(query, verb, cands) {
            Ok(resp) => Ok(resp),
            Err(e) if self.fallback_once(&e) => Ok(lexical_response(cands)),
            Err(e) => Err(e),
        }
    }

    fn pick_batch(&mut self, queries: &[BatchQuery<'_>], cands: &[Candidate]) -> Result<Vec<PickResponse>, String> {
        if self.fell_back {
            return Ok(queries.iter().map(|_| lexical_response(cands)).collect());
        }
        match self.socket.pick_batch(queries, cands) {
            Ok(res) => Ok(res),
            Err(e) if self.fallback_once(&e) => Ok(queries.iter().map(|_| lexical_response(cands)).collect()),
            Err(e) => Err(e),
        }
    }

    fn name(&self) -> String {
        if self.fell_back { "lexical-v1".into() } else { self.socket.name() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::time::Instant;
    use std::os::unix::net::UnixListener;

    fn cand(id: &str, name: &str) -> Candidate {
        Candidate { id: id.into(), role: "button".into(), name: name.into(), ancestor: "Billing".into(), state: String::new(), value: None, lexical: 0.5, order: 0 }
    }

    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    fn serve_once(reply: String) -> (PathBuf, std::thread::JoinHandle<serde_json::Value>) {
        let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("pertinax-wire-{}-{n}", std::process::id()));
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
        let dir = std::env::temp_dir().join(format!("pertinax-slow-{}", std::process::id()));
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

    #[test]
    fn stale_socket_falls_back_to_lexical_on_first_pick() {
        let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("pertinax-wire-stale-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("picker.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        drop(listener);
        assert!(sock.exists());
        let mut pk = connect_picker_at(Some(sock.clone()), "auto");
        let resp = pk.pick("Save", &[cand("e1", "Save")]).unwrap();
        assert_eq!(resp.model, "lexical-v1");
        assert_eq!(pk.name(), "lexical-v1");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn connect_picker_at_connects_lazily_on_first_pick() {
        let out = r#"{"scores":[0.95],"logits":[2.9],"abstention":0.05,"model":"set","latency_ms":1.0}"#;
        let reply = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{out}", out.len());
        let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("pertinax-wire-lazy-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("picker.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let h = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(conn.try_clone().unwrap());
            let mut first = String::new();
            reader.read_line(&mut first).unwrap();
            let mut len = 0usize;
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
        });
        let mut pk = connect_picker_at(Some(sock.clone()), "auto");
        assert!(pk.name().starts_with("socket:"));
        assert_eq!(pk.pick("Save", &[cand("e1", "Save")]).unwrap().scores, vec![0.95]);
        h.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn keepalive_reuses_one_connection_and_reconnects_on_stale_eof() {
        let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("pertinax-wire-ka-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("picker.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let out = r#"{"scores":[0.9],"logits":[2.1],"abstention":0.1,"model":"set","latency_ms":1.0}"#;
        let reply = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{out}", out.len());
        let h = std::thread::spawn(move || {
            let mut accepts = 0usize;
            let read_req = |reader: &mut BufReader<UnixStream>| -> bool {
                let mut first = String::new();
                if reader.read_line(&mut first).unwrap_or(0) == 0 {
                    return false;
                }
                let mut len = 0usize;
                loop {
                    let mut l = String::new();
                    if reader.read_line(&mut l).unwrap_or(0) == 0 || l == "\r\n" {
                        break;
                    }
                    if let Some(v) = l.to_ascii_lowercase().strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0; len];
                reader.read_exact(&mut body).unwrap();
                true
            };
            let (mut c1, _) = listener.accept().unwrap();
            accepts += 1;
            let mut r1 = BufReader::new(c1.try_clone().unwrap());
            assert!(read_req(&mut r1));
            c1.write_all(reply.as_bytes()).unwrap();
            assert!(read_req(&mut r1));
            c1.write_all(reply.as_bytes()).unwrap();
            drop(r1);
            drop(c1);
            let (mut c2, _) = listener.accept().unwrap();
            accepts += 1;
            let mut r2 = BufReader::new(c2.try_clone().unwrap());
            assert!(read_req(&mut r2));
            c2.write_all(reply.as_bytes()).unwrap();
            accepts
        });
        let mut pk = SocketPicker::new(sock.clone(), "auto");
        let cs = [cand("e1", "Save")];
        assert_eq!(pk.pick("Save", &cs).unwrap().logits, vec![2.1]);
        assert_eq!(pk.pick("Save", &cs).unwrap().logits, vec![2.1]);
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(pk.pick("Save", &cs).unwrap().logits, vec![2.1]);
        assert_eq!(h.join().unwrap(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
