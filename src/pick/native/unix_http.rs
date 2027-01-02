use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

static UMASK_LOCK: Mutex<()> = Mutex::new(());

const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;

pub struct BoundSocket {
    pub listener: UnixListener,
    path: PathBuf,
    inode: u64,
}

fn verify_socket_parent(parent: &Path) -> Result<(), String> {
    if !parent.exists() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700)).map_err(|e| e.to_string())?;
    }
    let meta = std::fs::symlink_metadata(parent).map_err(|e| e.to_string())?;
    if !meta.is_dir() {
        return Err(format!("picker socket parent is not a directory: {}", parent.display()));
    }
    if meta.uid() != unsafe { libc::geteuid() } {
        return Err(format!("picker socket parent not owned by current user: {}", parent.display()));
    }
    if (meta.mode() & 0o022) != 0 {
        return Err(format!("picker socket parent is group/world writable: {}", parent.display()));
    }
    Ok(())
}

fn remove_stale_socket(path: &Path) -> Result<(), String> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.to_string()),
    };
    if !meta.file_type().is_socket() {
        return Err(format!("refusing to overwrite non-socket path: {}", path.display()));
    }
    match UnixStream::connect(path) {
        Ok(_) => Err(format!("picker socket already active: {}", path.display())),
        Err(e) if e.kind() == ErrorKind::ConnectionRefused => std::fs::remove_file(path).map_err(|er| format!("unlink stale socket: {er}")),
        Err(e) => Err(format!("cannot replace existing socket {}: {e}", path.display())),
    }
}

impl BoundSocket {
    pub fn bind(path: PathBuf) -> Result<BoundSocket, String> {
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        verify_socket_parent(parent)?;
        remove_stale_socket(&path)?;
        let res = {
            let _guard = UMASK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let old_umask = unsafe { libc::umask(0o077) };
            let r = UnixListener::bind(&path);
            unsafe { libc::umask(old_umask) };
            r
        };
        let listener = res.map_err(|e| format!("bind {}: {e}", path.display()))?;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).map_err(|e| e.to_string())?;
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
        let inode = std::fs::symlink_metadata(&path).map_err(|e| e.to_string())?.ino();
        Ok(BoundSocket { listener, path, inode })
    }
}

impl Drop for BoundSocket {
    fn drop(&mut self) {
        if let Ok(m) = std::fs::symlink_metadata(&self.path)
            && m.file_type().is_socket()
            && m.ino() == self.inode
        {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

pub struct HttpReq {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
    pub keep_alive: bool,
}

pub fn read_http_req(stream: &mut UnixStream, leftover: &mut Vec<u8>) -> Result<Option<HttpReq>, String> {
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
    let version = parts.next().unwrap_or("HTTP/1.1");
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
    let body = buf[body_start..].to_vec();
    Ok(Some(HttpReq { method, path, body, keep_alive }))
}

pub fn write_json_resp(stream: &mut UnixStream, status: u16, reason: &str, body: &[u8], keep_alive: bool) -> Result<(), String> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).and_then(|_| stream.write_all(body)).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn read_full_resp(stream: &mut UnixStream) -> String {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 256];
        loop {
            let n = stream.read(&mut tmp).unwrap();
            assert!(n > 0);
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = std::str::from_utf8(&buf[..pos]).unwrap();
                let cl = head
                    .lines()
                    .find_map(|l| l.split_once(':').filter(|(k, _)| k.eq_ignore_ascii_case("content-length")).and_then(|(_, v)| v.trim().parse::<usize>().ok()))
                    .unwrap_or(0);
                if buf.len() >= pos + 4 + cl {
                    return String::from_utf8(buf).unwrap();
                }
            }
        }
    }

    #[test]
    fn bound_socket_replaces_stale_handles_keepalive_and_rejects_bad_headers() {
        let dir = std::env::temp_dir().join(format!("pertinax-unix-http-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let sock = dir.join("picker.sock");

        let stale = UnixListener::bind(&sock).unwrap();
        drop(stale);
        assert!(sock.exists());

        let bound = BoundSocket::bind(sock.clone()).unwrap();
        bound.listener.set_nonblocking(false).unwrap();
        let h = std::thread::spawn(move || {
            let (mut srv, _) = bound.listener.accept().unwrap();
            srv.set_read_timeout(Some(Duration::from_millis(200))).unwrap();
            let mut leftover = Vec::new();
            let r1 = read_http_req(&mut srv, &mut leftover).unwrap().unwrap();
            assert_eq!((r1.method.as_str(), r1.path.as_str(), r1.body.as_slice(), r1.keep_alive), ("POST", "/v1/pick", b"{\"a\":1}".as_slice(), true));
            write_json_resp(&mut srv, 200, "OK", br#"{"ok":true}"#, true).unwrap();
            let r2 = read_http_req(&mut srv, &mut leftover).unwrap().unwrap();
            assert!(!r2.keep_alive);
            write_json_resp(&mut srv, 200, "OK", br#"{"ok":true}"#, false).unwrap();
            assert!(read_http_req(&mut srv, &mut leftover).is_err());

            let (mut srv2, _) = bound.listener.accept().unwrap();
            srv2.set_read_timeout(Some(Duration::from_millis(200))).unwrap();
            let mut lo2 = Vec::new();
            assert!(read_http_req(&mut srv2, &mut lo2).is_err());

            let (mut srv3, _) = bound.listener.accept().unwrap();
            srv3.set_read_timeout(Some(Duration::from_millis(80))).unwrap();
            let mut lo3 = Vec::new();
            assert!(read_http_req(&mut srv3, &mut lo3).unwrap().is_none());
        });

        let mut cli = UnixStream::connect(&sock).unwrap();
        cli.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        cli.write_all(b"POST /v1/pick HTTP/1.1\r\nContent-Length: 7\r\nConnection: keep-alive\r\n\r\n{\"a\":1}")
            .unwrap();
        assert!(read_full_resp(&mut cli).contains("{\"ok\":true}"));
        cli.write_all(b"GET /healthz HTTP/1.0\r\n\r\n").unwrap();
        assert!(read_full_resp(&mut cli).contains("{\"ok\":true}"));
        cli.write_all(b"POST /v1/pick HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 7\r\n\r\n{\"a\":1}")
            .unwrap();

        let mut cli2 = UnixStream::connect(&sock).unwrap();
        cli2.write_all(b"POST /v1/pick HTTP/1.1\r\nContent-Length: +2\r\n\r\n{}").unwrap();

        let _idle = UnixStream::connect(&sock).unwrap();
        h.join().unwrap();
        assert!(!sock.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
