use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::thread;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct ToolOutput {
    pub text: String,
    pub structured: Option<Value>,
    pub is_error: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ClientError {
    Spawn(String),
    Io(String),
    Timeout,
    Protocol(String),
}

impl std::fmt::Display for ClientError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ClientError::Spawn(e) => write!(f, "spawn: {e}"),
            ClientError::Io(e) => write!(f, "io: {e}"),
            ClientError::Timeout => write!(f, "timeout"),
            ClientError::Protocol(e) => write!(f, "protocol: {e}"),
        }
    }
}

pub struct BrowseClient {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<String>,
    next_id: u64,
}

pub fn browse_path() -> PathBuf {
    if let Ok(p) = std::env::var("DOMSTEP_BROWSE") {
        return PathBuf::from(p);
    }
    let home = std::env::var("HOME").unwrap_or_default();
    PathBuf::from(home).join(".local/bin/browse")
}

impl BrowseClient {
    pub fn spawn() -> Result<BrowseClient, ClientError> {
        let mut child = Command::new(browse_path())
            .args(["mcp", "--tools", "plain"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| ClientError::Spawn(e.to_string()))?;
        let stdin = child.stdin.take().ok_or_else(|| ClientError::Spawn("no stdin".into()))?;
        let stdout = child.stdout.take().ok_or_else(|| ClientError::Spawn("no stdout".into()))?;
        let (tx, rx) = channel();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let mut client = BrowseClient { child, stdin, rx, next_id: 0 };
        client.request(
            "initialize",
            json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "domstep", "version": env!("CARGO_PKG_VERSION")}}),
            15_000,
        )?;
        client.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))?;
        Ok(client)
    }

    fn send(&mut self, msg: &Value) -> Result<(), ClientError> {
        let mut line = msg.to_string();
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).map_err(|e| ClientError::Io(e.to_string()))?;
        self.stdin.flush().map_err(|e| ClientError::Io(e.to_string()))
    }

    fn request(&mut self, method: &str, params: Value, timeout_ms: u64) -> Result<Value, ClientError> {
        self.next_id += 1;
        let id = self.next_id;
        self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))?;
        let deadline = std::time::Instant::now() + Duration::from_millis(timeout_ms);
        loop {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            let line = match self.rx.recv_timeout(left) {
                Ok(l) => l,
                Err(RecvTimeoutError::Timeout) => return Err(ClientError::Timeout),
                Err(RecvTimeoutError::Disconnected) => return Err(ClientError::Io("browse exited".into())),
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

    pub fn call(&mut self, tool: &str, args: Value, timeout_ms: u64) -> Result<ToolOutput, ClientError> {
        let result = self.request("tools/call", json!({"name": tool, "arguments": args}), timeout_ms + 5_000)?;
        Ok(tool_output(&result))
    }

}

pub fn tool_output(result: &Value) -> ToolOutput {
    let text = result
        .get("content")
        .and_then(Value::as_array)
        .map(|parts| {
            parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();
    ToolOutput {
        text,
        structured: result.get("structuredContent").cloned(),
        is_error: result.get("isError").and_then(Value::as_bool).unwrap_or(false),
    }
}

impl Drop for BrowseClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_click_result_shape() {
        let raw = json!({"content": [{"type": "text", "text": "{\"clicked\": \"button\"}"}], "structuredContent": {"clicked": "button \"Refresh\" (e8)", "url": "http://127.0.0.1:18731/index.html"}});
        let out = tool_output(&raw);
        assert!(!out.is_error);
        assert_eq!(out.structured.unwrap()["url"], "http://127.0.0.1:18731/index.html");
    }

    #[test]
    fn parses_real_error_shape() {
        let raw = json!({"content": [{"type": "text", "text": "No dialog is open on this tab."}], "isError": true});
        let out = tool_output(&raw);
        assert!(out.is_error);
        assert_eq!(out.text, "No dialog is open on this tab.");
    }
}
