use crate::dom::candidates::Candidate;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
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
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct PickResponse {
    pub scores: Vec<f64>,
    #[serde(default)]
    pub abstention: Option<f64>,
    #[serde(default)]
    pub model: String,
}

pub trait Picker {
    fn pick(&mut self, query: &str, cands: &[Candidate]) -> Result<PickResponse, String>;
    fn name(&self) -> String;
}

pub struct LexicalPicker;

pub fn lexical_response(cands: &[Candidate]) -> PickResponse {
    PickResponse { scores: cands.iter().map(|c| c.lexical).collect(), abstention: None, model: "lexical-v1".into() }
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
}

pub fn default_socket() -> PathBuf {
    if let Ok(p) = std::env::var("DOMSTEP_PICKER_SOCK") {
        return PathBuf::from(p);
    }
    let base = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".into());
    PathBuf::from(base).join("domstep").join("picker.sock")
}

impl SocketPicker {
    pub fn new(path: PathBuf) -> SocketPicker {
        SocketPicker { path, timeout: Duration::from_millis(1500) }
    }
}

impl Picker for SocketPicker {
    fn pick(&mut self, query: &str, cands: &[Candidate]) -> Result<PickResponse, String> {
        let req = PickRequest {
            query,
            candidates: cands.iter().map(|c| WireCandidate { id: &c.id, text: c.serialized() }).collect(),
        };
        let body = serde_json::to_vec(&req).map_err(|e| e.to_string())?;
        let raw = post(&self.path, "/v1/pick", &body, self.timeout)?;
        let resp: PickResponse = serde_json::from_slice(&raw).map_err(|e| format!("bad picker body: {e}"))?;
        if resp.scores.len() != cands.len() || resp.scores.iter().any(|s| !s.is_finite()) {
            return Err(format!("picker returned {} scores for {} candidates", resp.scores.len(), cands.len()));
        }
        Ok(resp)
    }

    fn name(&self) -> String {
        format!("socket:{}", self.path.display())
    }
}

pub fn post(path: &PathBuf, route: &str, body: &[u8], timeout: Duration) -> Result<Vec<u8>, String> {
    let mut s = UnixStream::connect(path).map_err(|e| format!("connect: {e}"))?;
    s.set_read_timeout(Some(timeout)).map_err(|e| e.to_string())?;
    s.set_write_timeout(Some(timeout)).map_err(|e| e.to_string())?;
    let head = format!(
        "POST {route} HTTP/1.1\r\nHost: domstep\r\nContent-Type: application/json\r\nAccept: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    s.write_all(head.as_bytes()).and_then(|_| s.write_all(body)).map_err(|e| format!("write: {e}"))?;
    let mut buf = Vec::new();
    s.take(4 * 1024 * 1024).read_to_end(&mut buf).map_err(|e| format!("read: {e}"))?;
    parse_response(&buf)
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
            length = v.parse::<usize>().ok();
        }
    }
    let body = if chunked {
        dechunk(body)?
    } else {
        match length {
            Some(n) if n <= body.len() => body[..n].to_vec(),
            Some(_) => return Err("truncated body".into()),
            None => body.to_vec(),
        }
    };
    if !(200..300).contains(&status) {
        return Err(format!("picker http {status}"));
    }
    Ok(body)
}

fn dechunk(mut b: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let eol = b.windows(2).position(|w| w == b"\r\n").ok_or("bad chunk")?;
        let size_str = std::str::from_utf8(&b[..eol]).map_err(|_| "bad chunk size")?;
        let size = usize::from_str_radix(size_str.split(';').next().unwrap_or("").trim(), 16).map_err(|_| "bad chunk size")?;
        b = &b[eol + 2..];
        if size == 0 {
            return Ok(out);
        }
        if b.len() < size + 2 {
            return Err("truncated chunk".into());
        }
        out.extend_from_slice(&b[..size]);
        b = &b[size + 2..];
    }
}

pub fn connect_picker() -> Box<dyn Picker> {
    connect_picker_at(default_socket())
}

pub fn connect_picker_at(path: PathBuf) -> Box<dyn Picker> {
    if path.exists() && UnixStream::connect(&path).is_ok() {
        Box::new(SocketPicker::new(path))
    } else {
        Box::new(LexicalPicker)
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

    #[test]
    fn http_over_unix_socket_round_trip() {
        let dir = std::env::temp_dir().join(format!("domstep-wire-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("picker.sock");
        let _ = std::fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock).unwrap();
        let server = std::thread::spawn(move || {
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
            let req: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(first.trim(), "POST /v1/pick HTTP/1.1");
            assert_eq!(req["candidates"][1]["text"], "button | Save | Billing |  | ");
            let out = r#"{"scores":[0.1,2.5],"abstention":0.05,"model":"m"}"#;
            let resp = format!("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{out}\r\n0\r\n\r\n", out.len());
            conn.write_all(resp.as_bytes()).unwrap();
        });
        let mut p = SocketPicker::new(sock.clone());
        let r = p.pick("Save", &[cand("e1", "Cancel"), cand("e5", "Save")]).unwrap();
        server.join().unwrap();
        assert_eq!(r.scores, vec![0.1, 2.5]);
        assert_eq!(r.abstention, Some(0.05));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn absent_socket_falls_back_to_lexical() {
        let path = PathBuf::from("/nonexistent/domstep/picker.sock");
        assert!(SocketPicker::new(path.clone()).pick("x", &[cand("e1", "x")]).is_err());
        let mut p = connect_picker_at(path);
        assert_eq!(p.name(), "lexical-v1");
        assert_eq!(p.pick("x", &[cand("e1", "x")]).unwrap().scores, vec![0.5]);
        assert!(parse_response(b"HTTP/1.1 500 X\r\nContent-Length: 0\r\n\r\n").is_err());
    }
}
