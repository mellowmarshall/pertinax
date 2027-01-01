use super::keys::known_app_command;
use crate::browse::act::Driver;
use crate::desktop::gnome::{DesktopWindow, GnomeDesktop, is_chrome_window};
use crate::desktop::window_focus::tab_title_matches;
use serde_json::{Value, json};

#[derive(Debug, Clone)]
pub enum ActiveTarget {
    Web {
        tab: String,
        window_id: Option<u64>,
        geom: Option<[i64; 4]>,
    },
    Desktop(DesktopWindow),
    None,
}

#[derive(Debug, Clone)]
pub struct TabInfo {
    pub tab: String,
    pub title: String,
    pub active: bool,
}

fn id_str(v: &Value) -> Option<String> {
    match v {
        Value::Number(n) => Some(n.to_string()),
        Value::String(s) if !s.trim().is_empty() => Some(s.clone()),
        _ => None,
    }
}

pub fn list_tabs(driver: &mut dyn Driver) -> Vec<TabInfo> {
    let Ok(out) = driver.call("tabs", json!({"action": "list"}), 3_000) else {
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
            let tab = id_str(item.get("tab")?)?;
            Some(TabInfo {
                tab,
                title: item["title"].as_str().unwrap_or_default().trim().to_string(),
                active: item["active"].as_bool().unwrap_or(false),
            })
        })
        .collect()
}

pub fn pick_tab_for_window(tabs: &[TabInfo], win_title: &str, last_tab: Option<&str>) -> Option<String> {
    if let Some(t) = tabs.iter().find(|t| tab_title_matches(win_title, &t.title)) {
        return Some(t.tab.clone());
    }
    if let Some(t) = tabs.iter().find(|t| t.active) {
        return Some(t.tab.clone());
    }
    if let Some(prev) = last_tab
        && tabs.iter().any(|t| t.tab == prev)
    {
        return Some(prev.to_string());
    }
    tabs.last().map(|t| t.tab.clone())
}

fn is_panel_window(w: &DesktopWindow) -> bool {
    let title = w.title.to_ascii_lowercase();
    let app = w.app_name.to_ascii_lowercase();
    title == "pertinax-panel" || app.contains("pertinax_panel") || app.contains("pertinax-panel")
}

pub fn detect_active_target(
    browse: Option<&mut dyn Driver>,
    desktop: Option<&GnomeDesktop>,
    last_tab: Option<&str>,
    last_web_window_id: Option<u64>,
) -> ActiveTarget {
    if let Some(d) = desktop
        && let Ok(wins) = d.list_windows()
    {
        let non_panel: Vec<DesktopWindow> = wins.into_iter().filter(|w| !is_panel_window(w)).collect();
        let focused = non_panel.iter().find(|w| w.focused).cloned();
        if let Some(win) = focused {
            if is_chrome_window(&win) {
                let geom = Some([win.x, win.y, win.w, win.h]);
                if let Some(b) = browse {
                    let tabs = list_tabs(b);
                    if let Some(tab) = pick_tab_for_window(&tabs, &win.title, last_tab) {
                        return ActiveTarget::Web { tab, window_id: Some(win.window_id), geom };
                    }
                }
                if let Some(tab) = last_tab {
                    return ActiveTarget::Web { tab: tab.to_string(), window_id: Some(win.window_id), geom };
                }
                return ActiveTarget::Desktop(win);
            }
            return ActiveTarget::Desktop(win);
        }
        if let Some(wid) = last_web_window_id
            && let Some(win) = non_panel.iter().find(|w| w.window_id == wid && is_chrome_window(w))
            && let Some(tab) = last_tab
        {
            return ActiveTarget::Web {
                tab: tab.to_string(),
                window_id: Some(win.window_id),
                geom: Some([win.x, win.y, win.w, win.h]),
            };
        }
    }
    if let Some(b) = browse {
        let tabs = list_tabs(b);
        if let Some(tab) = pick_tab_for_window(&tabs, "", last_tab) {
            return ActiveTarget::Web { tab, window_id: last_web_window_id, geom: None };
        }
    }
    if let Some(tab) = last_tab {
        return ActiveTarget::Web { tab: tab.to_string(), window_id: last_web_window_id, geom: None };
    }
    ActiveTarget::None
}

pub fn open_or_focus_app(desktop: &GnomeDesktop, query: &str, launch_if_missing: bool) -> Result<DesktopWindow, String> {
    if let Some(w) = desktop.find_window(query)? {
        let _ = desktop.activate_window(w.window_id);
        return Ok(w);
    }
    if let Some(cmd) = known_app_command(query) {
        if let Some(w) = desktop.find_window(cmd)? {
            let _ = desktop.activate_window(w.window_id);
            return Ok(w);
        }
        if launch_if_missing {
            return desktop.launch_app(cmd, 8_000);
        }
    }
    if launch_if_missing {
        desktop.launch_app(query, 8_000)
    } else {
        Err(format!("no window matching `{query}`"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_tab_matching_window_title_then_active_then_last() {
        let tabs = vec![
            TabInfo { tab: "10".into(), title: "GitHub".into(), active: false },
            TabInfo { tab: "11".into(), title: "Pricing - Example".into(), active: true },
        ];
        assert_eq!(pick_tab_for_window(&tabs, "GitHub - Google Chrome", Some("11")).as_deref(), Some("10"));
        assert_eq!(pick_tab_for_window(&tabs, "Other - Google Chrome", Some("10")).as_deref(), Some("11"));
        let inactive = vec![
            TabInfo { tab: "10".into(), title: "A".into(), active: false },
            TabInfo { tab: "11".into(), title: "B".into(), active: false },
        ];
        assert_eq!(pick_tab_for_window(&inactive, "Other", Some("10")).as_deref(), Some("10"));
    }
}
