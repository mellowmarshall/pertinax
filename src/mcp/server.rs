use super::reexec::BinaryStamp;
use super::schema::{PROTOCOL_VERSION, SERVER_INSTRUCTIONS, tools};
use super::signal::{install_term_handlers, term_requested};
use super::watch::WatchHook;
use crate::browse::act::{self, Driver};
use crate::browse::client::BrowseClient;
use crate::desktop::gnome::GnomeDesktop;
use crate::framing::{Line, read_line_bounded};
use crate::grammar::step::{Plan, Step};
use crate::handoff::packet::NoHint;
use crate::ledger::record::{FeedbackRecord, now_ms};
use crate::ledger::redact::parse_origin;
use crate::ledger::writer::Ledger;
use crate::pick::policy::Policy;
use crate::pick::wire::connect_picker;
use crate::run::engine::Engine;
use crate::run::engine::surface::{NullDriver, plan_needs_web};
use crate::visual::VisualTier;
use crate::visual::deskdive::DeskDiveVisual;
use serde_json::{Value, json};
use std::collections::HashSet;
#[cfg(test)]
use std::io::BufRead;
use std::io::{ErrorKind, Write};
use std::time::Instant;

pub const MAX_LINE: usize = 1024 * 1024;
pub const MAX_STEPS: usize = 32;
const LABELS: &[&str] = &["correct", "wrong_target", "should_escalate", "should_not_escalate"];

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
    Some(raw.split(',').map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect())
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
            && !crate::browse::overlay::panel::has_live_child()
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
    pub fn serve(&mut self, mut input: impl BufRead, output: impl Write) -> std::io::Result<()> {
        self.serve_loop(&mut input, output, None, false, || false)
    }

    pub fn serve_stdio<R: std::io::Read>(&mut self, input: &mut std::io::BufReader<R>, output: impl Write, replay: Option<String>) -> std::io::Result<()> {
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
                    Err(e) => { self.cleanup_owned_tabs(); return Err(e); }
                }
            };
            let resp = match line {
                Line::Oversize => Some(error(Value::Null, -32600, "request line too large")),
                Line::Text(t) if t.trim().is_empty() => None,
                Line::Text(t) => {
                    if !is_replay && input.buffer().is_empty() && self.can_reexec() && BinaryStamp::can_replay_line(&t)
                        && let Some(ref mut s) = stamp && s.is_replaced()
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

    #[cfg(test)]
    fn serve_loop(&mut self, input: &mut impl BufRead, mut output: impl Write, mut pending: Option<String>, _reexec: bool, _buf_empty: impl Fn() -> bool) -> std::io::Result<()> {
        loop {
            let line = if let Some(t) = pending.take() { Line::Text(t) } else {
                match read_line_bounded(input, MAX_LINE)? { Some(l) => l, None => break }
            };
            let resp = match line {
                Line::Oversize => Some(error(Value::Null, -32600, "request line too large")),
                Line::Text(t) if t.trim().is_empty() => None,
                Line::Text(t) => self.handle_line(&t),
            };
            if let Some(resp) = resp { writeln!(output, "{resp}")?; output.flush()?; }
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
                act::close_tab(client, t);
            }
            if !act::has_group_tab(client, "pertinax") {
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
            "tools/call" => self.call(msg["params"]["name"].as_str().unwrap_or_default(), &msg["params"]["arguments"]),
            _ => return Some(error(id, -32601, &format!("unknown method {method}"))),
        };
        Some(json!({"jsonrpc": "2.0", "id": id, "result": result}))
    }

    fn call(&mut self, name: &str, args: &Value) -> Value {
        if matches!(name, "computer_run" | "web_run" | "computer_observe" | "web_resolve" | "web_feedback" | "web_overlay") {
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
            Ok(v) => json!({"content": [{"type": "text", "text": v.to_string()}], "structuredContent": v, "isError": false}),
            Err(e) => json!({"content": [{"type": "text", "text": e}], "isError": true}),
        }
    }

    pub(super) fn ensure_client(&mut self) -> Result<(), String> {
        if self.browse.is_none() {
            self.browse = Some(BrowseClient::spawn().map_err(|e| format!("browse unavailable: {e}"))?);
        }
        Ok(())
    }

    pub fn plan(&self, args: &Value) -> Result<Plan, String> {
        let default_auto = std::env::var("PERTINAX_DEFAULT_AUTO_ACCEPT").ok().as_deref() == Some("1");
        self.plan_with_default(args, default_auto)
    }

    fn plan_with_default(&self, args: &Value, default_auto: bool) -> Result<Plan, String> {
        let mut a = args.clone();
        if a.get("steps").is_none() {
            a["steps"] = json!([]);
        }
        let mut plan: Plan = serde_json::from_value(a).map_err(|e| format!("invalid arguments: {e}"))?;
        if plan.steps.len() > MAX_STEPS {
            return Err(format!("at most {MAX_STEPS} steps per call"));
        }
        if args.get("auto_accept").is_none() && default_auto {
            plan.auto_accept = true;
        }
        if args.get("foreground").is_none() {
            plan.foreground = crate::browse::overlay::prefs::effective_foreground(None);
        }
        if args.get("overlay").is_none() && std::env::var("PERTINAX_OVERLAY").ok().as_deref() == Some("1") && (plan.foreground || !plan_needs_web(&plan)) {
            plan.overlay = true;
        }
        if args.get("max_retries").is_none() && !cfg!(test) && plan.auto_accept {
            plan.max_retries = 1;
        }
        match &self.policy {
            Some(server) => {
                if plan.allow_origins.is_empty() && server.iter().any(|s| matches!(s.trim(), "*" | "https://*")) {
                    plan.allow_origins = server.clone();
                } else {
                    plan.allow_origins.retain(|o| server_allows(server, o));
                }
            }
            None => plan.auto_accept = false,
        }
        Ok(plan)
    }

    fn web_run(&mut self, args: &Value) -> Result<Value, String> {
        let plan = self.plan(args)?;
        let close = args["close_tab"].as_bool().unwrap_or(false);
        let clean_close = close && plan.steps.is_empty() && plan.tab.is_some();
        self.sync_and_check_stopped(plan.tab.as_deref(), clean_close)?;
        if clean_close && plan.tab.as_deref().is_some_and(|t| self.stopped_tabs.contains(t)) {
            if let (Some(t), Some(client)) = (plan.tab.as_deref(), self.browse.as_mut()) {
                act::close_tab(client, t);
                self.owned_tabs.remove(t);
                if self.last_read_tab.as_deref() == Some(t) {
                    self.last_read_tab = None;
                }
                if !act::has_group_tab(client, "pertinax") {
                    self.last_web_window_id = None;
                    self.last_goal = None;
                    crate::browse::overlay::panel::close();
                }
            }
            return Ok(json!({"run_id": "", "tab": plan.tab, "mode": "shadow", "completed": 0, "halted_at": null, "steps": [], "stopped": true}));
        }
        if plan.tab.is_none() && plan.url.is_some() {
            self.begin_new_session(true, plan.goal.as_deref());
        }
        let needs_web = plan_needs_web(&plan);
        if needs_web {
            self.ensure_client()?;
        }
        let policy = Policy::active();
        let mut picker = connect_picker(&policy.picker_mode);
        let mut null_driver = NullDriver;
        let driver: &mut dyn Driver = match (needs_web, self.browse.as_mut()) {
            (true, Some(c)) => c,
            (true, None) => return Err("browse unavailable".into()),
            (false, _) => &mut null_driver,
        };
        let mut engine = Engine::new(driver, picker.as_mut(), &NoHint, Some(&mut self.ledger), policy);
        let prefs = crate::browse::overlay::prefs::load();
        engine.full_auto = prefs.full_auto;
        engine.natural_input = prefs.input_mode == crate::browse::overlay::prefs::InputMode::Natural;
        engine.visual = self.visual.as_mut().map(|v| v as &mut dyn VisualTier);
        engine.desktop = self.desktop.clone().or_else(GnomeDesktop::from_env);
        engine.web_window_id = self.last_web_window_id;
        let mut report = engine.run(&plan);
        if engine.web_window_id.is_some() {
            self.last_web_window_id = engine.web_window_id;
        }
        let user_stopped = report
            .steps
            .iter()
            .any(|s| s.escalation.as_ref().is_some_and(|e| e.reason == crate::run::escalate::Reason::UserStopped))
            || crate::browse::overlay::panel::is_stopped();
        if user_stopped {
            let tab_ref = report.tab.as_deref().or(plan.tab.as_deref()).map(String::from);
            self.latch_stopped(tab_ref.as_deref());
            report.error = Some(super::guard::STOP_MSG.into());
        }
        if plan.tab.is_none()
            && let Some(t) = report.tab.as_deref()
            && !t.is_empty()
        {
            self.owned_tabs.insert(t.to_string());
        }
        if close && let Some(t) = report.tab.as_deref().or(plan.tab.as_deref()) {
            self.owned_tabs.remove(t);
            if self.last_read_tab.as_deref() == Some(t) {
                self.last_read_tab = None;
            }
            let mut empty = true;
            if let Some(client) = self.browse.as_mut() {
                act::close_tab(client, t);
                empty = !act::has_group_tab(client, "pertinax");
            }
            if empty {
                self.last_web_window_id = None;
                self.last_goal = None;
                crate::browse::overlay::panel::close();
            }
        }
        serde_json::to_value(report).map_err(|e| e.to_string())
    }

    fn web_resolve(&mut self, args: &Value) -> Result<Value, String> {
        let plan = self.plan(args)?;
        let step: Step = serde_json::from_value(json!({"verb": args["verb"], "target": args["target"], "value": args["value"]})).map_err(|e| format!("invalid step: {e}"))?;
        self.ensure_client()?;
        let policy = Policy::active();
        let mut picker = connect_picker(&policy.picker_mode);
        let client = self.browse.as_mut().ok_or("browse unavailable")?;
        let (report, opened) = {
            let mut engine = Engine::new(client, picker.as_mut(), &NoHint, None, policy);
            engine.attach(&plan)?;
            (engine.resolve_only(&step), engine.opened_tab().map(String::from))
        };
        if let Some(t) = opened {
            act::close_tab(client, &t);
        }
        serde_json::to_value(report).map_err(|e| e.to_string())
    }

    fn web_overlay(&mut self, args: &Value) -> Result<Value, String> {
        let state = args["state"].as_str().unwrap_or("thinking");
        if !["planning", "thinking", "active", "paused", "done", "failed", "confirm", "stopped", "visual", "clear"].contains(&state) {
            return Err(format!("invalid state `{state}`"));
        }
        let tab = args["tab"].as_str().map(str::trim).filter(|t| !t.is_empty());
        if state == "clear" {
            crate::browse::overlay::panel::close();
            return Ok(json!({"ok": true, "state": "clear"}));
        }
        self.sync_and_check_stopped(tab, false)?;
        let goal = args["goal"].as_str().map(str::trim).filter(|g| !g.is_empty());
        if state == "planning" && goal.is_some() && self.last_goal.as_deref() != goal {
            self.begin_new_session(false, goal);
        }
        if crate::browse::overlay::panel::is_dismissed() {
            return Ok(json!({"ok": true, "dismissed": true, "state": state}));
        }
        let tasks: Option<Vec<String>> = args["tasks"]
            .as_array()
            .or_else(|| args["upcoming"].as_array())
            .map(|arr| {
                arr.iter().filter_map(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect()
            });
        let active_task = args["task"].as_str().map(str::trim).filter(|t| !t.is_empty());
        let done_tasks: Option<Vec<String>> = args["done_tasks"].as_array().map(|arr| {
            arr.iter().filter_map(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect()
        });
        let failed_tasks: Option<Vec<String>> = args["failed_tasks"].as_array().map(|arr| {
            arr.iter().filter_map(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect()
        });
        if let Some(t) = tab
            && !matches!(state, "done" | "failed" | "stopped" | "clear")
            && crate::browse::overlay::prefs::effective_foreground(None)
        {
            self.focus_web_tab(t, true, None);
        }
        if (goal.is_some() || tasks.is_some() || active_task.is_some() || done_tasks.is_some() || failed_tasks.is_some())
            && crate::browse::overlay::panel::enabled()
        {
            crate::browse::overlay::panel::send_plan(goal, tasks.as_deref(), active_task, done_tasks.as_deref(), failed_tasks.as_deref());
        }
        let steer = if !matches!(state, "done" | "paused" | "stopped") {
            self.check_panel_pause_or_steer(tab)?
        } else {
            None
        };
        let mut resp = if let Some(t) = tab {
            self.ensure_client()?;
            let client = self.browse.as_mut().ok_or("browse unavailable")?;
            crate::browse::overlay::set_status(client, t, state, args["text"].as_str(), args["step"].as_str())?;
            json!({"ok": true, "tab": t, "state": state})
        } else if crate::browse::overlay::panel::enabled() {
            if state == "done" && self.last_web_window_id.is_none() {
                crate::browse::overlay::panel::close();
            } else if !crate::browse::overlay::panel::send_status(state, args["text"].as_str(), args["step"].as_str()) {
                return Err("persistent panel unavailable".into());
            }
            json!({"ok": true, "panel": true, "state": state})
        } else {
            return Err("tab required when native panel is unavailable".into());
        };
        if state == "paused" && args["wait_for_resume"].as_bool().unwrap_or(true) && crate::browse::overlay::panel::enabled() {
            return self.wait_for_panel_resume(tab, args["timeout_ms"].as_u64().unwrap_or(super::guard::DEFAULT_PAUSE_WAIT_MS), true);
        }
        super::guard::attach_steer(&mut resp, steer);
        Ok(resp)
    }

    fn web_feedback(&mut self, args: &Value) -> Result<Value, String> {
        let label = args["label"].as_str().unwrap_or_default();
        if !LABELS.contains(&label) {
            return Err(format!("label must be one of {LABELS:?}"));
        }
        let run_id: String = args["run_id"].as_str().unwrap_or_default().trim().chars().take(64).collect();
        if run_id.is_empty() {
            return Err("run_id required".into());
        }
        let rec = FeedbackRecord {
            kind: "feedback",
            ts_ms: now_ms(),
            run_id,
            step_index: args["step_index"].as_u64().ok_or("step_index required")? as usize,
            label: label.to_string(),
            correct_ref: args["correct_ref"].as_str().map(|s| s.chars().take(16).collect()),
        };
        self.ledger.append(&rec).map_err(|e| e.to_string())?;
        Ok(json!({"recorded": true}))
    }
}

#[cfg(test)]
mod tests;

impl Drop for Server {
    fn drop(&mut self) {
        self.cleanup_owned_tabs();
    }
}
