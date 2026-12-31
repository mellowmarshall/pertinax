pub mod popup_guard;
pub mod probe;
pub mod tabs;

use super::client::{BrowseClient, ClientError, ToolOutput};
use super::snapshot::Snapshot;
use crate::grammar::step::Verb;
use serde::Serialize;
use serde_json::{Value, json};

pub trait Driver {
    fn call(&mut self, tool: &str, args: Value, timeout_ms: u64) -> Result<ToolOutput, ClientError>;
}

impl Driver for BrowseClient {
    fn call(&mut self, tool: &str, args: Value, timeout_ms: u64) -> Result<ToolOutput, ClientError> {
        BrowseClient::call(self, tool, args, timeout_ms)
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct OpenedTab {
    pub tab: String,
    #[serde(skip_serializing_if = "Option::is_none", serialize_with = "stripped_url")]
    pub url: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Readback {
    pub ok: bool,
    #[serde(serialize_with = "stripped_url")]
    pub url: Option<String>,
    pub url_changed: bool,
    pub navigated: bool,
    #[serde(serialize_with = "untrusted_opt")]
    pub dialog: Option<String>,
    pub new_tabs: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub opened_tabs: Vec<OpenedTab>,
    #[serde(serialize_with = "untrusted_opt")]
    pub challenge: Option<String>,
    pub filled: bool,
    #[serde(skip)]
    pub selected: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none", serialize_with = "untrusted_opt")]
    pub error: Option<String>,
    pub timed_out: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub activation: Option<&'static str>,
    #[serde(skip)]
    pub user_stopped: bool,
    #[serde(skip)]
    pub popup_handoff: Option<(crate::run::escalate::Reason, String)>,
}

pub fn snapshot(d: &mut dyn Driver, tab: &str) -> Result<(Snapshot, String), String> {
    let out = d
        .call("snapshot", json!({"tab": tab, "within": "body", "maxItems": 200}), 10_000)
        .map_err(|e| e.to_string())?;
    if let Some(e) = popup_guard::blocked_ui_err(&out) {
        return Err(e);
    }
    if out.is_error {
        return Err(out.text);
    }
    Ok((Snapshot::parse(&out.text), out.text))
}

pub fn scoped_snapshot(d: &mut dyn Driver, tab: &str, scope: &Scope<'_>) -> Option<Snapshot> {
    let args = match scope {
        Scope::Ref(r) => json!({"tab": tab, "within": r, "maxItems": 200}),
        Scope::Find(t) => json!({"tab": tab, "within": "body", "find": t, "context": 4, "maxItems": 200}),
    };
    let out = d.call("snapshot", args, 10_000).ok()?;
    (!out.is_error && popup_guard::blocked_ui_err(&out).is_none()).then(|| Snapshot::parse(&out.text))
}

pub enum Scope<'a> {
    Ref(&'a str),
    Find(&'a str),
}

pub fn truncated(raw: &str) -> bool {
    raw.lines().any(|l| l.trim_start().starts_with("- ... truncated after"))
}

pub fn has_collapsed(raw: &str) -> bool {
    raw.lines().any(|l| l.contains("collapsed]"))
}

pub fn uncollapsed_snapshot(d: &mut dyn Driver, tab: &str) -> Option<Snapshot> {
    let out = d
        .call("snapshot", json!({"tab": tab, "within": "body", "compact": false, "maxItems": 200}), 10_000)
        .ok()?;
    (!out.is_error && popup_guard::blocked_ui_err(&out).is_none()).then(|| Snapshot::parse(&out.text))
}

pub fn current_url_result(d: &mut dyn Driver, tab: &str) -> Result<String, String> {
    let out = d.call("eval", json!({"tab": tab, "expression": "location.href"}), 5_000).map_err(|e| e.to_string())?;
    if let Some(e) = popup_guard::blocked_ui_err(&out) {
        return Err(e);
    }
    if out.is_error {
        return Err(out.text);
    }
    out.structured
        .as_ref()
        .and_then(|s| s.get("value"))
        .and_then(Value::as_str)
        .map(String::from)
        .ok_or_else(|| "could not read tab url".into())
}

pub fn current_url(d: &mut dyn Driver, tab: &str) -> Option<String> {
    current_url_result(d, tab).ok()
}

pub fn type_text(d: &mut dyn Driver, tab: &str, text: &str, delay_ms: Option<u64>, timeout_ms: u64, before_url: Option<&str>) -> Readback {
    let mut args = json!({"tab": tab, "text": text, "timeout": timeout_ms});
    if let Some(ms) = delay_ms.filter(|&m| m > 0) {
        args["delay"] = json!(ms);
    }
    let mut rb = readback(d.call("type", args, timeout_ms), before_url);
    rb.filled = rb.ok;
    rb
}

pub fn normalize_key(k: &str) -> &str {
    const MAP: &[(&str, &str)] = &[
        ("enter", "Enter"), ("return", "Enter"), ("esc", "Escape"), ("escape", "Escape"),
        ("tab", "Tab"), ("backspace", "Backspace"), ("delete", "Delete"), ("space", " "),
        ("up", "ArrowUp"), ("arrowup", "ArrowUp"), ("down", "ArrowDown"), ("arrowdown", "ArrowDown"),
        ("left", "ArrowLeft"), ("arrowleft", "ArrowLeft"), ("right", "ArrowRight"), ("arrowright", "ArrowRight"),
    ];
    MAP.iter().find(|(a, _)| k.eq_ignore_ascii_case(a)).map_or(k, |(_, v)| v)
}

pub fn press_key(d: &mut dyn Driver, tab: &str, key: &str, timeout_ms: u64, before_url: Option<&str>) -> Readback {
    readback(d.call("press", json!({"tab": tab, "key": normalize_key(key), "timeout": timeout_ms}), timeout_ms), before_url)
}

pub fn wait_for(d: &mut dyn Driver, tab: &str, text: Option<&str>, url: Option<&str>, timeout_ms: u64) -> Readback {
    let mut args = json!({"tab": tab, "timeout": timeout_ms});
    if let Some(t) = text {
        args["text"] = json!(t);
    }
    if let Some(u) = url {
        args["url"] = json!(u);
    }
    if text.is_none() && url.is_none() {
        args["load"] = json!("settle");
    }
    readback(d.call("wait_for", args, timeout_ms), None)
}

pub fn wait_load(d: &mut dyn Driver, tab: &str, timeout_ms: u64) {
    let _ = d.call("wait_for", json!({"tab": tab, "load": "domcontentloaded", "timeout": timeout_ms}), timeout_ms);
}

pub fn wait_url(d: &mut dyn Driver, tab: &str, want: &str, timeout_ms: u64) {
    let pattern: String = want.trim().chars().flat_map(|c| if "\\^$.*+?()[]{}|/".contains(c) { vec!['\\', c] } else { vec![c] }).collect();
    let _ = d.call("wait_for", json!({"tab": tab, "urlRegex": pattern, "timeout": timeout_ms}), timeout_ms);
}

pub struct Act<'a> {
    pub verb: Verb,
    pub ref_id: Option<&'a str>,
    pub value: Option<&'a str>,
    pub timeout_ms: u64,
    pub force: bool,
}

pub fn dispatch(d: &mut dyn Driver, tab: &str, a: Act<'_>, before_url: Option<&str>) -> Readback {
    let Act { verb, ref_id, value, timeout_ms, force } = a;
    let mut args = json!({"tab": tab, "timeout": timeout_ms});
    if let Some(r) = ref_id {
        args["ref"] = json!(r);
    }
    let tool = match verb {
        Verb::Click => {
            if force {
                args["force"] = json!(true);
            }
            "click"
        }
        Verb::Fill => {
            args["value"] = json!(value.unwrap_or_default());
            "fill"
        }
        Verb::Select => {
            args["values"] = json!(value.unwrap_or_default());
            "select"
        }
        Verb::Press => {
            args["key"] = json!(normalize_key(value.unwrap_or("Enter")));
            "press"
        }
        Verb::Scroll => {
            match value {
                Some(v) if v == "top" || v == "bottom" => args["to"] = json!(v),
                Some(v) => args["deltaY"] = json!(v.parse::<f64>().ok().filter(|d| d.is_finite() && d.abs() <= 100_000.0).unwrap_or(600.0)),
                None if ref_id.is_none() => args["deltaY"] = json!(600.0),
                None => {}
            }
            "scroll"
        }
        Verb::Wait | Verb::AssertUrl | Verb::AssertDom | Verb::LaunchApp | Verb::FocusApp | Verb::OpenUrl => {
            return Readback { ok: false, error: Some("not an action verb".into()), ..Readback::default() };
        }
    };
    readback(d.call(tool, args, timeout_ms), before_url)
}

pub fn readback(res: Result<ToolOutput, ClientError>, before_url: Option<&str>) -> Readback {
    let out = match res {
        Ok(o) => o,
        Err(ClientError::Timeout) => return Readback { timed_out: true, error: Some("timeout".into()), ..Readback::default() },
        Err(e) => return Readback { error: Some(e.to_string()), ..Readback::default() },
    };
    if let Some(e) = popup_guard::blocked_ui_err(&out) {
        return Readback { error: Some(e), ..Readback::default() };
    }
    if out.is_error {
        let lower = out.text.to_lowercase();
        let timed_out = lower.contains("timeout") || lower.contains("timed out");
        let dialog = lower.contains("dialog").then(|| first_line(&out.text));
        return Readback { error: Some(first_line(&out.text)), timed_out, dialog, ..Readback::default() };
    }
    let s = out.structured.unwrap_or(Value::Null);
    let url = s["url"].as_str().map(String::from);
    let url_changed = s["urlChanged"].as_bool().unwrap_or(false)
        || matches!((before_url, url.as_deref()), (Some(b), Some(a)) if b != a);
    let (new_tabs, opened_tabs) = tabs::parse_opened_tabs(&s["newTabs"]);
    Readback {
        ok: true,
        url,
        url_changed,
        navigated: s["navigated"].as_bool().unwrap_or(false),
        dialog: flag_text(&s["dialog"]),
        new_tabs,
        opened_tabs,
        challenge: flag_text(&s["challenge"]),
        filled: s["filled"].as_array().is_some_and(|a| !a.is_empty()),
        selected: s["selected"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
            .unwrap_or_default(),
        error: None,
        timed_out: false,
        activation: None,
        user_stopped: false,
        popup_handoff: None,
    }
}

fn untrusted_opt<S: serde::Serializer>(v: &Option<String>, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_some(&v.as_deref().map(crate::handoff::packet::Untrusted::new))
}

fn stripped_url<S: serde::Serializer>(url: &Option<String>, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_some(&url.as_deref().map(crate::ledger::redact::strip_url))
}

fn flag_text(v: &Value) -> Option<String> {
    match v {
        Value::Null | Value::Bool(false) => None,
        Value::String(s) => Some(s.chars().take(120).collect()),
        Value::Object(o) => Some(
            o.get("type")
                .or_else(|| o.get("kind"))
                .and_then(Value::as_str)
                .unwrap_or("present")
                .to_string(),
        ),
        _ => Some("present".into()),
    }
}

fn first_line(s: &str) -> String {
    crate::ledger::redact::scrub_urls(&s.lines().next().unwrap_or_default().chars().take(200).collect::<String>())
}

#[cfg(test)]
mod tests;
