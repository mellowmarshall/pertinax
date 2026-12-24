use std::io::{ErrorKind, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::{Duration, Instant};

pub const MAX_BODY: usize = 4 * 1024 * 1024;
const MAX_HEADER: usize = 16 * 1024;

pub fn snippet(b: &[u8]) -> String {
    String::from_utf8_lossy(&b[..b.len().min(160)]).chars().filter(|c| !c.is_control()).collect()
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

struct ParsedHeaders {
    status: u16,
    chunked: bool,
    length: Option<usize>,
    close: bool,
}

fn parse_headers(head_bytes: &[u8]) -> Result<ParsedHeaders, String> {
    let head = std::str::from_utf8(head_bytes).map_err(|_| "non-utf8 header")?;
    let mut lines = head.split("\r\n");
    let status: u16 = lines
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse().ok())
        .ok_or("bad status line")?;
    let mut chunked = false;
    let mut length = None;
    let mut close = false;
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
        } else if k == "connection" && v.to_ascii_lowercase().contains("close") {
            close = true;
        }
    }
    Ok(ParsedHeaders { status, chunked, length, close })
}

pub fn parse_response(buf: &[u8]) -> Result<Vec<u8>, String> {
    let split = buf.windows(4).position(|w| w == b"\r\n\r\n").ok_or("no header terminator")?;
    let h = parse_headers(&buf[..split])?;
    let body = &buf[split + 4..];
    let body = if h.chunked {
        dechunk(body)?
    } else {
        match h.length {
            Some(n) if n > MAX_BODY => return Err("picker body too large".into()),
            Some(n) if n <= body.len() => body[..n].to_vec(),
            Some(_) => return Err("truncated body".into()),
            None if body.len() > MAX_BODY => return Err("picker body too large".into()),
            None => body.to_vec(),
        }
    };
    if !(200..300).contains(&h.status) {
        return Err(format!("picker http {}: {}", h.status, snippet(&body)));
    }
    Ok(body)
}

enum ReadOutcome {
    Complete { body: Vec<u8>, reusable: bool },
    StaleEof,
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
        if next > MAX_BODY + MAX_HEADER || body.len() < next {
            return None;
        }
        off = next;
    }
}

fn read_once(s: &mut UnixStream, leftover: &mut Vec<u8>, deadline: Instant, close_delimited_ok: bool) -> Result<ReadOutcome, String> {
    let left = || deadline.saturating_duration_since(Instant::now());
    let mut buf = std::mem::take(leftover);
    let mut chunk = [0u8; 16 * 1024];
    let mut hdr: Option<(usize, ParsedHeaders)> = None;

    loop {
        if hdr.is_none()
            && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
        {
            if pos > MAX_HEADER {
                return Err("picker header too large".into());
            }
            hdr = Some((pos + 4, parse_headers(&buf[..pos])?));
        }
        if let Some((body_start, ref h)) = hdr {
            if h.chunked {
                if let Some(end) = find_chunked_end(&buf[body_start..]) {
                    let tail = buf.split_off(body_start + end);
                    let body = dechunk(&buf[body_start..])?;
                    if !(200..300).contains(&h.status) {
                        return Err(format!("picker http {}: {}", h.status, snippet(&body)));
                    }
                    let reusable = !h.close && tail.is_empty();
                    return Ok(ReadOutcome::Complete { body, reusable });
                }
            } else if let Some(n) = h.length {
                if n > MAX_BODY {
                    return Err("picker body too large".into());
                }
                if buf.len() >= body_start + n {
                    let tail = buf.split_off(body_start + n);
                    let body = buf[body_start..].to_vec();
                    if !(200..300).contains(&h.status) {
                        return Err(format!("picker http {}: {}", h.status, snippet(&body)));
                    }
                    let reusable = !h.close && tail.is_empty();
                    return Ok(ReadOutcome::Complete { body, reusable });
                }
            }
        }
        let remaining = left();
        if remaining.is_zero() {
            return Err("picker deadline exceeded".into());
        }
        s.set_read_timeout(Some(remaining)).map_err(|e| e.to_string())?;
        match s.read(&mut chunk) {
            Ok(0) => {
                if buf.is_empty() {
                    return Ok(ReadOutcome::StaleEof);
                }
                if !close_delimited_ok && hdr.as_ref().is_some_and(|(_, h)| !h.chunked && h.length.is_none()) {
                    return Err("truncated body".into());
                }
                let body = parse_response(&buf)?;
                return Ok(ReadOutcome::Complete { body, reusable: false });
            }
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if buf.len() > MAX_BODY + MAX_HEADER {
                    return Err("picker response too large".into());
                }
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => return Err("picker deadline exceeded".into()),
            Err(e) => return Err(format!("read: {e}")),
        }
    }
}

pub fn exchange_close(path: &Path, head: &str, body: &[u8], timeout: Duration) -> Result<Vec<u8>, String> {
    let deadline = Instant::now() + timeout;
    let left = || deadline.saturating_duration_since(Instant::now());
    let mut s = UnixStream::connect(path).map_err(|e| format!("connect: {e}"))?;
    s.set_write_timeout(Some(left().max(Duration::from_millis(1)))).map_err(|e| e.to_string())?;
    s.write_all(head.as_bytes()).and_then(|_| if body.is_empty() { Ok(()) } else { s.write_all(body) }).map_err(|e| format!("write: {e}"))?;
    let mut leftover = Vec::new();
    match read_once(&mut s, &mut leftover, deadline, true)? {
        ReadOutcome::Complete { body, .. } => Ok(body),
        ReadOutcome::StaleEof => Err("no header terminator".into()),
    }
}

pub fn exchange_keepalive(conn: &mut Option<UnixStream>, path: &Path, head: &str, body: &[u8], timeout: Duration) -> Result<Vec<u8>, String> {
    let deadline = Instant::now() + timeout;
    let left = || deadline.saturating_duration_since(Instant::now());
    for attempt in 0..2 {
        let reused = conn.is_some();
        let mut s = match conn.take() {
            Some(s) => s,
            None => UnixStream::connect(path).map_err(|e| format!("connect: {e}"))?,
        };
        let wt = left();
        if wt.is_zero() {
            return Err("picker deadline exceeded".into());
        }
        s.set_write_timeout(Some(wt)).map_err(|e| e.to_string())?;
        let wrote = s.write_all(head.as_bytes()).and_then(|_| if body.is_empty() { Ok(()) } else { s.write_all(body) });
        if let Err(e) = wrote {
            if reused && attempt == 0 && matches!(e.kind(), ErrorKind::BrokenPipe | ErrorKind::ConnectionReset | ErrorKind::NotConnected) {
                continue;
            }
            return Err(format!("write: {e}"));
        }
        let mut leftover = Vec::new();
        match read_once(&mut s, &mut leftover, deadline, !reused)? {
            ReadOutcome::Complete { body, reusable } => {
                if reusable {
                    *conn = Some(s);
                }
                return Ok(body);
            }
            ReadOutcome::StaleEof if reused && attempt == 0 => continue,
            ReadOutcome::StaleEof => return Err("no header terminator".into()),
        }
    }
    Err("picker connection reset".into())
}
