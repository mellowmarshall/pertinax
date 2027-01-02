use super::MAX_HTTP_BYTES;
use crate::pick::http::{dechunk, snippet};
use std::io::{ErrorKind, Read};
use std::net::TcpStream;
use std::time::Instant;

const MAX_HEADER_BYTES: usize = 16 * 1024;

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

pub(super) fn read_http_response(stream: &mut TcpStream, deadline: Instant) -> Result<Vec<u8>, (bool, String)> {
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
