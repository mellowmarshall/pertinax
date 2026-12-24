use crate::browse::client::ClientError;
use crate::framing::{Line, read_line_bounded};
use serde_json::{Value, json};
use std::io::{BufReader, Write};
use std::os::unix::process::CommandExt;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, sync_channel};
use std::thread;
use std::time::{Duration, Instant};

pub fn strip_secrets(cmd: &mut Command) {
    for (k, _) in std::env::vars_os() {
        if k.to_string_lossy().starts_with("PERTINAX_SECRET_") {
            cmd.env_remove(&k);
        }
    }
}

pub struct RpcChild {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<String>,
    next_id: u64,
    dead: bool,
}

impl RpcChild {
    pub fn spawn(mut cmd: Command, max_line: usize) -> Result<RpcChild, ClientError> {
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        strip_secrets(&mut cmd);
        let parent = unsafe { libc::getpid() };
        unsafe {
            cmd.pre_exec(move || {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL as libc::c_ulong) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::getppid() != parent {
                    return Err(std::io::Error::other("parent already exited"));
                }
                Ok(())
            });
        }
        let mut child = cmd.spawn().map_err(|e| ClientError::Spawn(e.to_string()))?;
        let stdin = child.stdin.take().ok_or_else(|| ClientError::Spawn("no stdin".into()))?;
        let stdout = child.stdout.take().ok_or_else(|| ClientError::Spawn("no stdout".into()))?;
        let (tx, rx) = sync_channel(64);
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            while let Ok(Some(line)) = read_line_bounded(&mut reader, max_line) {
                let Line::Text(line) = line else { continue };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        Ok(RpcChild { child, stdin, rx, next_id: 0, dead: false })
    }

    pub fn initialize(&mut self, timeout_ms: u64) -> Result<Value, ClientError> {
        let info = json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "pertinax", "version": env!("CARGO_PKG_VERSION")}});
        let r = self.request("initialize", info, timeout_ms)?;
        self.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))?;
        Ok(r)
    }

    pub fn is_dead(&self) -> bool {
        self.dead
    }

    fn send(&mut self, msg: &Value) -> Result<(), ClientError> {
        let mut line = msg.to_string();
        line.push('\n');
        let r = self
            .stdin
            .write_all(line.as_bytes())
            .and_then(|_| self.stdin.flush())
            .map_err(|e| ClientError::Io(e.to_string()));
        if r.is_err() {
            self.dead = true;
        }
        r
    }

    pub fn request(&mut self, method: &str, params: Value, timeout_ms: u64) -> Result<Value, ClientError> {
        self.next_id += 1;
        let id = self.next_id;
        self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))?;
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        loop {
            if Instant::now() >= deadline {
                self.dead = true;
                return Err(ClientError::Timeout);
            }
            let left = deadline.saturating_duration_since(Instant::now());
            let line = match self.rx.recv_timeout(left) {
                Ok(l) => l,
                Err(RecvTimeoutError::Timeout) => {
                    self.dead = true;
                    return Err(ClientError::Timeout);
                }
                Err(RecvTimeoutError::Disconnected) => {
                    self.dead = true;
                    return Err(ClientError::Io("child exited".into()));
                }
            };
            let Ok(msg) = serde_json::from_str::<Value>(&line) else { continue };
            if msg.get("id").and_then(Value::as_u64) != Some(id) {
                continue;
            }
            if let Some(err) = msg.get("error") {
                return Err(ClientError::Protocol(err.to_string()));
            }
            return msg.get("result").cloned().ok_or_else(|| ClientError::Protocol("missing result".into()));
        }
    }
}

impl Drop for RpcChild {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crashed_child_reports_io_and_marks_dead() {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "exit 3"]);
        let mut c = RpcChild::spawn(cmd, 1024).unwrap();
        assert!(matches!(c.request("ping", json!({}), 2_000), Err(ClientError::Io(_))));
        assert!(c.is_dead());
    }

    #[test]
    fn flooding_child_cannot_outlive_the_deadline() {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "while :; do echo '{\"jsonrpc\":\"2.0\",\"id\":999}'; done"]);
        let mut c = RpcChild::spawn(cmd, 1024).unwrap();
        let t = Instant::now();
        assert_eq!(c.request("ping", json!({}), 200), Err(ClientError::Timeout));
        assert!(t.elapsed() < Duration::from_secs(2) && c.is_dead());
    }

    #[test]
    fn secrets_never_reach_children() {
        unsafe { std::env::set_var("PERTINAX_SECRET_RPCTEST", "hunter2") };
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "read l; printf '{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"v\":\"%s\"}}\\n' \"${PERTINAX_SECRET_RPCTEST:-absent}\"; sleep 1"]);
        let mut c = RpcChild::spawn(cmd, 1024).unwrap();
        assert_eq!(c.request("ping", json!({}), 2_000).unwrap()["v"], "absent");
        unsafe { std::env::remove_var("PERTINAX_SECRET_RPCTEST") };
    }

    #[test]
    fn silent_child_times_out() {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "exec sleep 5"]);
        let mut c = RpcChild::spawn(cmd, 1024).unwrap();
        let t = Instant::now();
        assert_eq!(c.request("ping", json!({}), 150), Err(ClientError::Timeout));
        assert!(t.elapsed() < Duration::from_secs(2) && c.is_dead());
    }
}
