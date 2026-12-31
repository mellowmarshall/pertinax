use super::reexec::BinaryStamp;
use super::schema::{PROTOCOL_VERSION, SERVER_INSTRUCTIONS, tools};
use super::signal::{install_term_handlers, term_requested};
use super::watch::WatchHook;
use crate::browse::act;
use crate::browse::client::BrowseClient;
use crate::desktop::gnome::GnomeDesktop;
use crate::framing::{Line, read_line_bounded};
use crate::grammar::step::Plan;
use crate::ledger::redact::parse_origin;
use crate::ledger::writer::Ledger;
use crate::run::engine::surface::plan_needs_web;
use crate::visual::deskdive::DeskDiveVisual;
use serde_json::{Value, json};
use std::collections::HashSet;
#[cfg(test)]
use std::io::BufRead;
use std::io::{BufReader, ErrorKind, Read, Write};
use std::time::Instant;

mod dispatch;
mod overlay;

pub const MAX_LINE: usize = 1024 * 1024;
pub const MAX_STEPS: usize = 32;

pub struct Server {
    ledger: Ledger,
    pub(super) browse: Option<BrowseClient>,
    pub(super) policy: Option<Vec<String>>,
    visual: Option<DeskDiveVisual>,
    pub(super) desktop: Option<GnomeDesktop>,
    pub(super) last_web_window_id: Option<u64>,
    pub(super) stopped_tabs: HashSet<String>,
    pub(super) stopped_until: Option<Instant>,
    pub(super) last_goal: Option<String>,
    pub(super) last_read_tab: Option<String>,
    pub(super) owned_tabs: HashSet<String>,
    watch: WatchHook,
}

pub fn policy_from_env() -> Option<Vec<String>> {
    let raw = std::env::var("PERTINAX_ALLOW_ORIGINS").ok()?;
    Some(
        raw.split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect(),
    )
}

fn same_entry(a: &str, b: &str) -> bool {
    match (parse_origin(a), parse_origin(b)) {
        (Some(x), Some(y)) => x == y,
        (None, None) => a.trim().eq_ignore_ascii_case(b.trim()),
        _ => false,
    }
}

fn server_allows(server: &[String], origin: &str) -> bool {
    server.iter().any(|s| {
        let s_trim = s.trim();
        same_entry(origin, s_trim)
            || s_trim == "*"
            || (s_trim.eq_ignore_ascii_case("https://*")
                && parse_origin(origin).is_some_and(|x| x.is_web() && x.scheme == "https"))
    })
}

fn error(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

impl Server {
    pub fn new(ledger: Ledger, policy: Option<Vec<String>>) -> Server {
        Server {
            ledger,
            browse: None,
            policy,
            visual: crate::visual::tier_from_env(),
            desktop: GnomeDesktop::from_env(),
            last_web_window_id: None,
            stopped_tabs: HashSet::new(),
            stopped_until: None,
            last_goal: None,
            last_read_tab: None,
            owned_tabs: HashSet::new(),
            watch: WatchHook::new(),
        }
    }

    fn can_reexec(&self) -> bool {
        self.owned_tabs.is_empty()
            && self.stopped_tabs.is_empty()
            && self.stopped_until.is_none_or(|u| Instant::now() >= u)
            && !crate::browse::overlay::panel::is_stopped()
            && !crate::browse::overlay::panel::is_dismissed()
            && !crate::browse::overlay::panel_proc::has_live_child()
            && !self.watch.is_busy()
    }

    fn shutdown_children(&mut self) {
        self.browse = None;
        if let Some(d) = self.desktop.as_ref() {
            d.shutdown();
        }
        if let Some(v) = self.visual.as_mut() {
            v.shutdown();
        }
    }

    #[cfg(test)]
    pub fn serve(&mut self, input: impl BufRead, output: impl Write) -> std::io::Result<()> {
        let mut reader = BufReader::new(input);
        self.serve_stdio(&mut reader, output, None)
    }

    pub fn serve_stdio<R: Read>(
        &mut self,
        input: &mut BufReader<R>,
        output: impl Write,
        replay: Option<String>,
    ) -> std::io::Result<()> {
        let mut stamp = (!cfg!(test)).then(BinaryStamp::current).flatten();
        install_term_handlers();
        let mut pending = replay;
        let mut out = output;
        loop {
            if term_requested() {
                break;
            }
            let (line, is_replay) = if let Some(t) = pending.take() {
                (Line::Text(t), true)
            } else {
                match read_line_bounded(input, MAX_LINE) {
                    Ok(Some(l)) => (l, false),
                    Ok(None) => break,
                    Err(e) if e.kind() == ErrorKind::Interrupted && term_requested() => break,
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) => {
                        self.cleanup_owned_tabs();
                        return Err(e);
                    }
                }
            };
            let resp = match line {
                Line::Oversize => Some(error(Value::Null, -32600, "request line too large")),
                Line::Text(t) if t.trim().is_empty() => None,
                Line::Text(t) => {
                    if !is_replay
                        && input.buffer().is_empty()
                        && self.can_reexec()
                        && BinaryStamp::can_replay_line(&t)
                        && let Some(ref mut s) = stamp
                        && s.is_replaced()
                    {
                        self.shutdown_children();
                        let e = s.exec_with_line(&t);
                        eprintln!("pertinax mcp: reexec failed: {e}");
                        s.mark_failed_current();
                    }
                    self.handle_line(&t)
                }
            };
            if let Some(resp) = resp {
                writeln!(out, "{resp}")?;
                out.flush()?;
            }
        }
        self.cleanup_owned_tabs();
        Ok(())
    }

    pub fn cleanup_owned_tabs(&mut self) {
        if self.owned_tabs.is_empty() {
            return;
        }
        let tabs: Vec<String> = self.owned_tabs.drain().collect();
        self.last_read_tab = None;
        if let Some(client) = self.browse.as_mut() {
            for t in &tabs {
                act::tabs::close_tab(client, t);
            }
            if !act::tabs::has_group_tab(client, "pertinax") {
                self.last_web_window_id = None;
                self.last_goal = None;
                crate::browse::overlay::panel::close();
            }
        }
    }

    pub fn handle_line(&mut self, line: &str) -> Option<Value> {
        let msg: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => return Some(error(Value::Null, -32700, &e.to_string())),
        };
        let id = msg.get("id").cloned();
        let Some(method) = msg.get("method").and_then(Value::as_str) else {
            return Some(error(id.unwrap_or(Value::Null), -32600, "missing method"));
        };
        let id = id?;
        let result = match method {
            "initialize" => json!({
                "protocolVersion": msg["params"]["protocolVersion"].as_str().unwrap_or(PROTOCOL_VERSION),
                "capabilities": {"tools": {"listChanged": false}},
                "serverInfo": {"name": "pertinax", "version": env!("CARGO_PKG_VERSION")},
                "instructions": SERVER_INSTRUCTIONS
            }),
            "ping" => json!({}),
            "tools/list" => json!({"tools": tools()}),
            "tools/call" => self.call(
                msg["params"]["name"].as_str().unwrap_or_default(),
                &msg["params"]["arguments"],
            ),
            _ => return Some(error(id, -32601, &format!("unknown method {method}"))),
        };
        Some(json!({"jsonrpc": "2.0", "id": id, "result": result}))
    }

    fn call(&mut self, name: &str, args: &Value) -> Value {
        if matches!(
            name,
            "computer_run"
                | "web_run"
                | "computer_observe"
                | "web_resolve"
                | "web_feedback"
                | "web_overlay"
        ) {
            self.watch.notify_open(name);
        }
        let out = match name {
            "computer_run" | "web_run" => self.web_run(args),
            "computer_observe" => self.computer_observe(args),
            "web_resolve" => self.web_resolve(args),
            "web_feedback" => self.web_feedback(args),
            "web_overlay" => self.web_overlay(args),
            _ => Err(format!("unknown tool {name}")),
        };
        if self.browse.as_ref().is_some_and(BrowseClient::is_dead) {
            self.browse = None;
        }
        match out {
            Ok(v) => json!({
                "content": [{"type": "text", "text": v.to_string()}],
                "structuredContent": v,
                "isError": false
            }),
            Err(e) => json!({"content": [{"type": "text", "text": e}], "isError": true}),
        }
    }

    pub(super) fn ensure_client(&mut self) -> Result<(), String> {
        if self.browse.is_none() {
            self.browse =
                Some(BrowseClient::spawn().map_err(|e| format!("browse unavailable: {e}"))?);
        }
        Ok(())
    }

    pub fn plan(&self, args: &Value) -> Result<Plan, String> {
        let default_auto =
            std::env::var("PERTINAX_DEFAULT_AUTO_ACCEPT").ok().as_deref() == Some("1");
        self.plan_with_default(args, default_auto)
    }

    fn plan_with_default(&self, args: &Value, default_auto: bool) -> Result<Plan, String> {
        let mut a = args.clone();
        if a.get("steps").is_none() {
            a["steps"] = json!([]);
        }
        let mut plan: Plan =
            serde_json::from_value(a).map_err(|e| format!("invalid arguments: {e}"))?;
        if plan.steps.len() > MAX_STEPS {
            return Err(format!("at most {MAX_STEPS} steps per call"));
        }
        if args.get("auto_accept").is_none() && default_auto {
            plan.auto_accept = true;
        }
        if args.get("foreground").is_none() {
            plan.foreground = crate::browse::overlay::prefs::effective_foreground(None);
        }
        if args.get("overlay").is_none()
            && std::env::var("PERTINAX_OVERLAY").ok().as_deref() == Some("1")
            && (plan.foreground || !plan_needs_web(&plan))
        {
            plan.overlay = true;
        }
        if args.get("max_retries").is_none() && !cfg!(test) && plan.auto_accept {
            plan.max_retries = 1;
        }
        match &self.policy {
            Some(server) => {
                if plan.allow_origins.is_empty()
                    && server.iter().any(|s| matches!(s.trim(), "*" | "https://*"))
                {
                    plan.allow_origins = server.clone();
                } else {
                    plan.allow_origins.retain(|o| server_allows(server, o));
                }
            }
            None => plan.auto_accept = false,
        }
        Ok(plan)
    }
}

#[cfg(test)]
mod tests;

impl Drop for Server {
    fn drop(&mut self) {
        self.cleanup_owned_tabs();
    }
}
