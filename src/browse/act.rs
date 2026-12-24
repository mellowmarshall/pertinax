use super::client::{BrowseClient, ClientError, ToolOutput};
use super::snapshot::Snapshot;
use crate::grammar::step::Verb;
use crate::safety::confirm::FieldMeta;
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
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct OpaqueSurface {
    pub tag: String,
    pub label: String,
}

const OPAQUE_PROBE: &str = "Array.from(document.querySelectorAll('canvas,embed,object,iframe,video,svg[role=img]')).filter(e=>{const r=e.getBoundingClientRect();return r.width>8&&r.height>8}).slice(0,16).map(e=>({tag:e.tagName.toLowerCase(),label:(e.getAttribute('aria-label')||e.getAttribute('title')||e.getAttribute('name')||'').slice(0,80)}))";

pub fn open_tab(d: &mut dyn Driver, url: &str, allow: &[String]) -> Result<(String, String), String> {
    open_tab_opts(d, url, allow, false)
}

pub fn open_tab_opts(d: &mut dyn Driver, url: &str, allow: &[String], keep_visible: bool) -> Result<(String, String), String> {
    let mut args = json!({"url": url, "group": "domstep", "waitUntil": "settle"});
    if keep_visible {
        args["keepVisible"] = json!(true);
        args["newWindow"] = json!(true);
    }
    let web_allow: Vec<&str> = if allow.iter().any(|s| s.trim() == "*") {
        Vec::new()
    } else {
        allow
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && !s.to_ascii_lowercase().starts_with("app://"))
            .collect()
    };
    if !web_allow.is_empty() {
        args["allowedOrigins"] = json!(web_allow);
    }
    let out = d.call("navigate", args, 30_000).map_err(|e| e.to_string())?;
    if out.is_error {
        return Err(out.text);
    }
    let s = out.structured.unwrap_or(Value::Null);
    let tab = match &s["tab"] {
        Value::Number(n) => n.to_string(),
        Value::String(t) => t.clone(),
        _ => return Err("navigate returned no tab".into()),
    };
    let final_url = s["url"].as_str().unwrap_or(url).to_string();
    Ok((tab, final_url))
}

pub fn navigate_tab(d: &mut dyn Driver, tab: &str, url: &str) -> Result<String, String> {
    let args = json!({"tab": tab, "url": url, "waitUntil": "settle"});
    let out = d.call("navigate", args, 30_000).map_err(|e| e.to_string())?;
    if out.is_error {
        return Err(out.text);
    }
    let s = out.structured.unwrap_or(Value::Null);
    Ok(s["url"].as_str().unwrap_or(url).to_string())
}

pub fn close_tab(d: &mut dyn Driver, tab: &str) {
    let _ = d.call("tabs", json!({"action": "close", "tab": tab}), 5_000);
}

pub fn snapshot(d: &mut dyn Driver, tab: &str) -> Result<(Snapshot, String), String> {
    let out = d
        .call("snapshot", json!({"tab": tab, "within": "body", "maxItems": 200}), 10_000)
        .map_err(|e| e.to_string())?;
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
    (!out.is_error).then(|| Snapshot::parse(&out.text))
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
    (!out.is_error).then(|| Snapshot::parse(&out.text))
}

pub fn current_url_result(d: &mut dyn Driver, tab: &str) -> Result<String, String> {
    let out = d.call("eval", json!({"tab": tab, "expression": "location.href"}), 5_000).map_err(|e| e.to_string())?;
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

pub fn dismiss_extension_popup(
    d: &mut dyn Driver,
    tab: &str,
    desktop: Option<&crate::desktop::gnome::GnomeDesktop>,
    web_window_id: Option<u64>,
    foreground: bool,
) -> bool {
    let rb = press_key(d, tab, "Escape", 3_000, None);
    if !cfg!(test) {
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
    if current_url(d, tab).is_some() {
        return true;
    }
    if foreground && let Some(desk) = desktop {
        let desk_ok = desk.dismiss_extension_popup(web_window_id);
        let rb2 = press_key(d, tab, "Escape", 3_000, None);
        if !cfg!(test) {
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        return desk_ok || rb2.ok || current_url(d, tab).is_some();
    }
    rb.ok
}

pub fn field_value(d: &mut dyn Driver, tab: &str, ref_id: &str) -> Option<String> {
    let expr = "(e)=>String((e&&(e.value!==undefined?e.value:e.textContent))||'')";
    let out = d.call("eval", json!({"tab": tab, "ref": ref_id, "expression": expr}), 2_000).ok()?;
    if out.is_error {
        return None;
    }
    out.structured?.get("value")?.as_str().map(String::from)
}

pub fn active_field_value(d: &mut dyn Driver, tab: &str) -> Option<String> {
    let expr = "(()=>{const e=document.activeElement;return e&&'value' in e?String(e.value||''):'';})()";
    let out = d.call("eval", json!({"tab": tab, "expression": expr}), 2_000).ok()?;
    if out.is_error {
        return None;
    }
    out.structured?.get("value")?.as_str().map(String::from)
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

pub fn press_key(d: &mut dyn Driver, tab: &str, key: &str, timeout_ms: u64, before_url: Option<&str>) -> Readback {
    readback(d.call("press", json!({"tab": tab, "key": key, "timeout": timeout_ms}), timeout_ms), before_url)
}

pub fn opaque_surfaces(d: &mut dyn Driver, tab: &str) -> Vec<OpaqueSurface> {
    let Ok(out) = d.call("eval", json!({"tab": tab, "expression": OPAQUE_PROBE}), 5_000) else {
        return Vec::new();
    };
    let items = out.structured.and_then(|s| s.get("value").cloned()).unwrap_or(Value::Null);
    items
        .as_array()
        .map(|a| {
            a.iter()
                .map(|v| OpaqueSurface {
                    tag: v["tag"].as_str().unwrap_or_default().to_string(),
                    label: v["label"].as_str().unwrap_or_default().to_string(),
                })
                .collect()
        })
        .unwrap_or_default()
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
            args["key"] = json!(value.unwrap_or("Enter"));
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
    Readback {
        ok: true,
        url,
        url_changed,
        navigated: s["navigated"].as_bool().unwrap_or(false),
        dialog: flag_text(&s["dialog"]),
        new_tabs: match &s["newTabs"] {
            Value::Array(a) => a.len(),
            Value::Number(n) => n.as_u64().unwrap_or(0) as usize,
            _ => 0,
        },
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

const FIELD_PROBE: &str = "(e)=>({type:String(e.type||''),autocomplete:String(e.autocomplete||e.getAttribute('autocomplete')||''),name:String(e.name||e.getAttribute('name')||''),id:String(e.id||''),label:String(e.getAttribute('aria-label')||(e.labels&&e.labels[0]?e.labels[0].textContent:'')||'').slice(0,120),role:String(e.getAttribute('role')||''),form_method:String((e.form&&e.form.method)||''),form_action:String((e.form&&e.form.getAttribute('action'))||'').slice(0,160)})";

const ACTIVE_FIELD_PROBE: &str = "(()=>{const e=document.activeElement;if(!e)return null;const t=(e.tagName||'').toLowerCase();const r=String(e.getAttribute('role')||'').toLowerCase();if(t!=='input'&&t!=='textarea'&&r!=='searchbox'&&r!=='textbox'&&r!=='combobox')return null;return {type:String(e.type||''),autocomplete:String(e.autocomplete||e.getAttribute('autocomplete')||''),name:String(e.name||e.getAttribute('name')||''),id:String(e.id||''),label:String(e.getAttribute('aria-label')||(e.labels&&e.labels[0]?e.labels[0].textContent:'')||'').slice(0,120),role:r,form_method:String((e.form&&e.form.method)||''),form_action:String((e.form&&e.form.getAttribute('action'))||'').slice(0,160)};})()";

pub fn field_meta(d: &mut dyn Driver, tab: &str, ref_id: &str) -> Option<FieldMeta> {
    let out = d.call("eval", json!({"tab": tab, "ref": ref_id, "expression": FIELD_PROBE}), 5_000).ok()?;
    if out.is_error {
        return None;
    }
    serde_json::from_value(out.structured?.get("value")?.clone()).ok()
}

pub fn active_field_meta(d: &mut dyn Driver, tab: &str) -> Option<FieldMeta> {
    let out = d.call("eval", json!({"tab": tab, "expression": ACTIVE_FIELD_PROBE}), 2_000).ok()?;
    if out.is_error {
        return None;
    }
    let val = out.structured?.get("value")?.clone();
    if val.is_null() {
        return None;
    }
    serde_json::from_value(val).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(s: Value) -> Result<ToolOutput, ClientError> {
        Ok(ToolOutput { text: String::new(), structured: Some(s), is_error: false })
    }

    #[test]
    fn readback_from_real_fill_shape_hides_nothing_but_flags_fill() {
        let rb = readback(ok(json!({"filled": [{"target": "textbox \"Card holder\" (e3)", "value": "Ada"}], "url": "http://h/x?token=t0k"})), Some("http://h/x?token=t0k"));
        assert!(rb.ok && rb.filled && !rb.url_changed);
        let out = serde_json::to_string(&rb).unwrap();
        assert!(!out.contains("Ada") && !out.contains("t0k"), "{out}");
        let rb = readback(Ok(ToolOutput { text: "Navigation to https://h/p?sid=zz9 failed".into(), structured: None, is_error: true }), None);
        let out = serde_json::to_string(&rb).unwrap();
        assert!(out.contains(r#""error":{"untrusted":"Navigation to https://h/p failed"}"#), "{out}");
        let rb = readback(ok(json!({"url": "http://h/x", "dialog": {"type": "confirm"}})), None);
        assert!(serde_json::to_string(&rb).unwrap().contains(r#""dialog":{"untrusted":"confirm"}"#));
    }

    #[test]
    fn readback_detects_dialog_newtab_challenge_and_nav() {
        let rb = readback(ok(json!({"url": "http://h/y", "dialog": {"type": "confirm", "message": "x"}, "newTabs": [1], "challenge": "captcha"})), Some("http://h/x"));
        assert_eq!(rb.dialog.as_deref(), Some("confirm"));
        assert_eq!(rb.new_tabs, 1);
        assert_eq!(rb.challenge.as_deref(), Some("captcha"));
        assert!(rb.url_changed);
    }

    #[test]
    fn readback_classifies_tool_errors() {
        let rb = readback(Ok(ToolOutput { text: "Timeout 3000ms exceeded".into(), structured: None, is_error: true }), None);
        assert!(rb.timed_out && !rb.ok);
        let rb = readback(Err(ClientError::Timeout), None);
        assert!(rb.timed_out);
    }

    struct CaptureDriver(Option<Value>);
    impl Driver for CaptureDriver {
        fn call(&mut self, _tool: &str, args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
            self.0 = Some(args);
            Ok(ToolOutput { text: String::new(), structured: Some(json!({"tab": "7", "url": "https://httpbin.org/"})), is_error: false })
        }
    }

    #[test]
    fn open_tab_filters_desktop_and_star_origins() {
        let mut d = CaptureDriver(None);
        open_tab_opts(&mut d, "https://httpbin.org/", &["https://httpbin.org".into(), "app://org.gnome.calculator".into()], false).unwrap();
        assert_eq!(d.0.unwrap()["allowedOrigins"], json!(["https://httpbin.org"]));
        let mut d2 = CaptureDriver(None);
        open_tab_opts(&mut d2, "https://httpbin.org/", &["*".into(), "app://gnome-calculator".into()], true).unwrap();
        let captured = d2.0.unwrap();
        assert!(captured.get("allowedOrigins").is_none());
        assert_eq!(captured["keepVisible"], json!(true));
        assert_eq!(captured["newWindow"], json!(true));
    }

    #[test]
    fn navigate_tab_reuses_existing_tab_without_new_window() {
        let mut d = CaptureDriver(None);
        let final_url = navigate_tab(&mut d, "7", "https://docs.python.org/3/").unwrap();
        assert_eq!(final_url, "https://httpbin.org/");
        let captured = d.0.unwrap();
        assert_eq!(captured["tab"], json!("7"));
        assert_eq!(captured["url"], json!("https://docs.python.org/3/"));
        assert_eq!(captured["waitUntil"], json!("settle"));
        assert!(captured.get("newWindow").is_none());
    }
}
