use crate::stdio_rpc::RpcChild;
use serde_json::{Value, json};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;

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
    rpc: RpcChild,
}

const MAX_LINE: usize = 8 * 1024 * 1024;

fn executable(p: &std::path::Path) -> bool {
    std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}

pub fn tool_path(env_key: &str, name: &str) -> PathBuf {
    if let Ok(p) = std::env::var(env_key) {
        return PathBuf::from(p);
    }
    let on_path = std::env::var_os("PATH")
        .into_iter()
        .flat_map(|p| std::env::split_paths(&p).collect::<Vec<_>>())
        .filter(|d| d.is_absolute())
        .map(|d| d.join(name))
        .find(|c| executable(c));
    on_path.unwrap_or_else(|| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".local/bin").join(name))
}

impl BrowseClient {
    pub fn spawn() -> Result<BrowseClient, ClientError> {
        let mut cmd = Command::new(tool_path("PERTINAX_BROWSE", "browse"));
        cmd.args(["mcp", "--tools", "plain"]);
        let mut rpc = RpcChild::spawn(cmd, MAX_LINE)?;
        rpc.initialize(15_000)?;
        Ok(BrowseClient { rpc })
    }

    pub fn is_dead(&self) -> bool {
        self.rpc.is_dead()
    }

    pub fn call(&mut self, tool: &str, args: Value, timeout_ms: u64) -> Result<ToolOutput, ClientError> {
        let result = self.rpc.request("tools/call", json!({"name": tool, "arguments": args}), timeout_ms + 5_000)?;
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
    fn executable_lookup_requires_exec_bit() {
        let dir = std::env::temp_dir().join(format!("pertinax-fakebrowse-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fake = dir.join("browse");
        std::fs::write(&fake, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(executable(&fake));
        assert!(!executable(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_real_error_shape() {
        let raw = json!({"content": [{"type": "text", "text": "No dialog is open on this tab."}], "isError": true});
        let out = tool_output(&raw);
        assert!(out.is_error);
        assert_eq!(out.text, "No dialog is open on this tab.");
    }
}
