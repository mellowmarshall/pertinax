use super::schema::{PROTOCOL_VERSION, tools};
use crate::browse::act;
use crate::browse::client::BrowseClient;
use crate::grammar::step::{Plan, Step};
use crate::handoff::packet::NoHint;
use crate::ledger::record::{FeedbackRecord, now_ms};
use crate::ledger::writer::Ledger;
use crate::pick::wire::connect_picker;
use crate::run::engine::Engine;
use serde_json::{Value, json};
use std::io::{BufRead, Write};

pub struct Server {
    ledger: Ledger,
    browse: Option<BrowseClient>,
}

const LABELS: &[&str] = &["correct", "wrong_target", "should_escalate", "should_not_escalate"];

impl Server {
    pub fn new(ledger: Ledger) -> Server {
        Server { ledger, browse: None }
    }

    pub fn serve(&mut self, input: impl BufRead, mut output: impl Write) -> std::io::Result<()> {
        for line in input.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            if let Some(resp) = self.handle_line(&line) {
                writeln!(output, "{resp}")?;
                output.flush()?;
            }
        }
        Ok(())
    }

    pub fn handle_line(&mut self, line: &str) -> Option<Value> {
        let msg: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => return Some(json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": e.to_string()}})),
        };
        let id = msg.get("id").cloned()?;
        let method = msg["method"].as_str().unwrap_or_default();
        let result = match method {
            "initialize" => Ok(json!({
                "protocolVersion": msg["params"]["protocolVersion"].as_str().unwrap_or(PROTOCOL_VERSION),
                "capabilities": {"tools": {"listChanged": false}},
                "serverInfo": {"name": "domstep", "version": env!("CARGO_PKG_VERSION")}
            })),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({"tools": tools()})),
            "tools/call" => Ok(self.call(msg["params"]["name"].as_str().unwrap_or_default(), &msg["params"]["arguments"])),
            _ => Err(json!({"code": -32601, "message": format!("unknown method {method}")})),
        };
        Some(match result {
            Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
            Err(e) => json!({"jsonrpc": "2.0", "id": id, "error": e}),
        })
    }

    fn call(&mut self, name: &str, args: &Value) -> Value {
        let out = match name {
            "web_run" => self.web_run(args),
            "web_resolve" => self.web_resolve(args),
            "web_feedback" => self.web_feedback(args),
            _ => Err(format!("unknown tool {name}")),
        };
        match out {
            Ok(v) => json!({"content": [{"type": "text", "text": v.to_string()}], "structuredContent": v, "isError": false}),
            Err(e) => json!({"content": [{"type": "text", "text": e}], "isError": true}),
        }
    }

    fn client(&mut self) -> Result<&mut BrowseClient, String> {
        if self.browse.is_none() {
            self.browse = Some(BrowseClient::spawn().map_err(|e| format!("browse unavailable: {e}"))?);
        }
        self.browse.as_mut().ok_or_else(|| "browse unavailable".into())
    }

    fn plan(args: &Value) -> Result<Plan, String> {
        let mut a = args.clone();
        if a.get("steps").is_none() {
            a["steps"] = json!([]);
        }
        serde_json::from_value(a).map_err(|e| format!("invalid arguments: {e}"))
    }

    fn web_run(&mut self, args: &Value) -> Result<Value, String> {
        let plan = Self::plan(args)?;
        let close = args["close_tab"].as_bool().unwrap_or(false);
        self.client()?;
        let mut picker = connect_picker();
        let client = self.browse.as_mut().ok_or("browse unavailable")?;
        let report = Engine::new(client, picker.as_mut(), &NoHint, Some(&mut self.ledger)).run(&plan);
        if close && let Some(t) = &report.tab {
            act::close_tab(client, t);
        }
        serde_json::to_value(report).map_err(|e| e.to_string())
    }

    fn web_resolve(&mut self, args: &Value) -> Result<Value, String> {
        let plan = Self::plan(args)?;
        let step: Step = serde_json::from_value(json!({"verb": args["verb"], "target": args["target"]})).map_err(|e| format!("invalid step: {e}"))?;
        let mut picker = connect_picker();
        let client = self.client()?;
        let mut engine = Engine::new(client, picker.as_mut(), &NoHint, None);
        engine.attach(&plan)?;
        serde_json::to_value(engine.resolve_only(&step)).map_err(|e| e.to_string())
    }

    fn web_feedback(&mut self, args: &Value) -> Result<Value, String> {
        let label = args["label"].as_str().unwrap_or_default();
        if !LABELS.contains(&label) {
            return Err(format!("label must be one of {LABELS:?}"));
        }
        let rec = FeedbackRecord {
            kind: "feedback",
            ts_ms: now_ms(),
            run_id: args["run_id"].as_str().ok_or("run_id required")?.chars().take(64).collect(),
            step_index: args["step_index"].as_u64().ok_or("step_index required")? as usize,
            label: label.to_string(),
            correct_ref: args["correct_ref"].as_str().map(|s| s.chars().take(16).collect()),
        };
        self.ledger.append(&rec).map_err(|e| e.to_string())?;
        Ok(json!({"recorded": true}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn server() -> (Server, std::path::PathBuf) {
        let root = std::env::temp_dir().join(format!("domstep-mcp-{}-{}", std::process::id(), now_ms()));
        (Server::new(Ledger::open(&root).unwrap()), root)
    }

    #[test]
    fn initialize_list_and_unknown() {
        let (mut s, root) = server();
        let init = s.handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}"#).unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "domstep");
        assert!(s.handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).is_none());
        let list = s.handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#).unwrap();
        assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 3);
        let bad = s.handle_line(r#"{"jsonrpc":"2.0","id":3,"method":"nope"}"#).unwrap();
        assert_eq!(bad["error"]["code"], -32601);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn feedback_validates_and_records() {
        let (mut s, root) = server();
        let bad = s.handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"web_feedback","arguments":{"run_id":"r","step_index":0,"label":"meh"}}}"#).unwrap();
        assert_eq!(bad["result"]["isError"], true);
        let ok = s.handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"web_feedback","arguments":{"run_id":"r","step_index":0,"label":"correct","correct_ref":"e5"}}}"#).unwrap();
        assert_eq!(ok["result"]["structuredContent"]["recorded"], true);
        let text = std::fs::read_to_string(&s.ledger.path).unwrap();
        assert!(text.contains(r#""kind":"feedback""#));
        let _ = std::fs::remove_dir_all(root);
    }
}
