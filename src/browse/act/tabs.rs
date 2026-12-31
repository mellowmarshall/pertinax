use super::{Driver, OpenedTab, probe};
use crate::browse::chrome_launch;
use serde_json::{Value, json};

pub fn open_tab(d: &mut dyn Driver, url: &str, allow: &[String]) -> Result<(String, String), String> {
    open_tab_opts(d, url, allow, false)
}

pub fn has_group_tab(d: &mut dyn Driver, group: &str) -> bool {
    let Ok(out) = d.call("tabs", json!({"action": "list", "group": group}), 3_000) else {
        return false;
    };
    !out.is_error
        && out
            .structured
            .as_ref()
            .and_then(|s| s.get("tabs"))
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty())
}

pub fn tab_title(d: &mut dyn Driver, tab: &str) -> Option<String> {
    let out = d.call("tabs", json!({"action": "list"}), 3_000).ok()?;
    if out.is_error {
        return None;
    }
    out.structured
        .as_ref()?
        .get("tabs")?
        .as_array()?
        .iter()
        .find(|t| tab_id_str(&t["tab"]).as_deref() == Some(tab))
        .and_then(|t| t["title"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
}

pub fn open_tab_opts(d: &mut dyn Driver, url: &str, allow: &[String], keep_visible: bool) -> Result<(String, String), String> {
    let mut args = json!({"url": url, "group": "pertinax", "waitUntil": "domcontentloaded"});
    if keep_visible {
        args["keepVisible"] = json!(true);
        if !has_group_tab(d, "pertinax") {
            args["newWindow"] = json!(true);
        }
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
    let out = chrome_launch::navigate_with_auto_launch(d, args).map_err(|e| e.to_string())?;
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
    probe::wait_page_ready(d, &tab, 5_000);
    Ok((tab, final_url))
}

pub fn navigate_tab(d: &mut dyn Driver, tab: &str, url: &str) -> Result<String, String> {
    let args = json!({"tab": tab, "url": url, "waitUntil": "domcontentloaded"});
    let out = chrome_launch::navigate_with_auto_launch(d, args).map_err(|e| e.to_string())?;
    if out.is_error {
        return Err(out.text);
    }
    let s = out.structured.unwrap_or(Value::Null);
    probe::wait_page_ready(d, tab, 5_000);
    Ok(s["url"].as_str().unwrap_or(url).to_string())
}

pub fn close_tab(d: &mut dyn Driver, tab: &str) {
    let _ = d.call("tabs", json!({"action": "close", "tab": tab}), 5_000);
}

fn tab_id_str(v: &Value) -> Option<String> {
    match v {
        Value::Number(n) => Some(n.to_string()),
        Value::String(s) if !s.trim().is_empty() => Some(s.clone()),
        _ => None,
    }
}

pub(super) fn parse_opened_tabs(v: &Value) -> (usize, Vec<OpenedTab>) {
    match v {
        Value::Array(a) => {
            let tabs = a
                .iter()
                .filter_map(|item| match item {
                    Value::Number(_) | Value::String(_) => tab_id_str(item).map(|tab| OpenedTab { tab, url: None }),
                    Value::Object(o) => {
                        let tab = o.get("tab").and_then(tab_id_str)?;
                        let url = o.get("url").and_then(Value::as_str).map(String::from);
                        Some(OpenedTab { tab, url })
                    }
                    _ => None,
                })
                .collect();
            (a.len(), tabs)
        }
        Value::Number(n) => (n.as_u64().unwrap_or(0) as usize, Vec::new()),
        _ => (0, Vec::new()),
    }
}

pub fn list_child_tabs(d: &mut dyn Driver, opener_tab: &str) -> Vec<OpenedTab> {
    let Ok(out) = d.call("tabs", json!({"action": "list", "group": "pertinax"}), 5_000) else {
        return Vec::new();
    };
    if out.is_error {
        return Vec::new();
    }
    let Some(arr) = out.structured.as_ref().and_then(|s| s.get("tabs")).and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|item| {
            let opener = item.get("opener").and_then(tab_id_str)?;
            if opener != opener_tab {
                return None;
            }
            let tab = item.get("tab").and_then(tab_id_str)?;
            let url = item.get("url").and_then(Value::as_str).map(String::from);
            Some(OpenedTab { tab, url })
        })
        .collect()
}
