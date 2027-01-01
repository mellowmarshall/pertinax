use super::context::ActiveTarget;
use super::focus_dom::{clear_focus_state, press_enter_on_focused};
use super::keys::KeyCombo;
use super::parse::HistoryDir;
use super::cli::TurnOutcome;
use super::session::VoiceSession;
use crate::browse::act;
use crate::grammar::step::Verb;
use serde_json::json;

fn press_desktop_key(d: &crate::desktop::gnome::GnomeDesktop, window_id: Option<u64>, keys: &str) -> bool {
    let mut args = json!({"keys": keys});
    if let Some(wid) = window_id {
        args["window_id"] = json!(wid);
    }
    d.call("press_key", args, std::time::Duration::from_secs(5)).is_ok()
}

impl VoiceSession {
    pub(super) fn handle_scroll(&mut self, raw: &str, value: &str) -> TurnOutcome {
        self.clear_disambig();
        let target = self.active_target(true);
        self.set_panel("active", &format!("Scrolling ({value})"), None);
        match target {
            ActiveTarget::Web { tab, .. } => {
                let expr = match value {
                    "top" => "(()=>{window.scrollTo(0,0);return true;})()".to_string(),
                    "bottom" => "(()=>{const bh=(document.body&&document.body.scrollHeight)||0;const dh=(document.documentElement&&document.documentElement.scrollHeight)||0;window.scrollTo(0,Math.max(bh,dh));return true;})()".to_string(),
                    v => {
                        let dy = v.parse::<f64>().ok().filter(|d| d.is_finite() && d.abs() <= 100_000.0).unwrap_or(600.0);
                        format!("(()=>{{window.scrollBy(0,{dy});return true;}})()")
                    }
                };
                let ok = self
                    .browse
                    .as_mut()
                    .is_some_and(|b| b.call("eval", json!({"tab": tab, "expression": expr, "timeout": 2_000}), 3_000).is_ok_and(|o| !o.is_error));
                TurnOutcome::new(raw, ok, "direct", if ok { format!("Scrolled {value}") } else { "Scroll failed".into() }, Some(tab), None)
            }
            ActiveTarget::Desktop(win) => {
                let dir = if value.starts_with('-') || value == "top" { "up" } else { "down" };
                let ok = self.desktop.as_ref().is_some_and(|d| d.act(Verb::Scroll, &win, None, Some(dir)).is_ok());
                TurnOutcome::new(
                    raw,
                    ok,
                    "direct",
                    if ok { format!("Scrolled {dir} in {}", win.app_name) } else { "Scroll failed".into() },
                    None,
                    Some(win.app_name),
                )
            }
            ActiveTarget::None => TurnOutcome::new(raw, false, "direct", "No active browser tab or desktop window".into(), None, None),
        }
    }

    pub(super) fn handle_history(&mut self, raw: &str, dir: HistoryDir) -> TurnOutcome {
        self.clear_disambig();
        let target = self.active_target(true);
        let (expr, label, desk_key) = match dir {
            HistoryDir::Back => ("(()=>{history.back();return true;})()", "Went back", "alt+Left"),
            HistoryDir::Forward => ("(()=>{history.forward();return true;})()", "Went forward", "alt+Right"),
            HistoryDir::Reload => ("(()=>{location.reload();return true;})()", "Reloaded page", "ctrl+r"),
        };
        match target {
            ActiveTarget::Web { tab, window_id, .. } => {
                if let Some(b) = self.browse.as_mut()
                    && b.call("eval", json!({"tab": tab, "expression": expr, "timeout": 2_000}), 3_000).is_ok_and(|o| !o.is_error)
                {
                    return TurnOutcome::new(raw, true, "direct", label.into(), Some(tab), None);
                }
                if let Some(d) = self.desktop.as_ref()
                    && press_desktop_key(d, window_id.or(self.last_web_window_id), desk_key)
                {
                    return TurnOutcome::new(raw, true, "direct", label.into(), Some(tab), None);
                }
            }
            ActiveTarget::Desktop(win) => {
                if let Some(d) = self.desktop.as_ref()
                    && d.act(Verb::Press, &win, None, Some(desk_key)).is_ok()
                {
                    return TurnOutcome::new(raw, true, "direct", label.into(), None, Some(win.app_name));
                }
            }
            ActiveTarget::None => {
                let wid = self.last_desktop.as_ref().map(|w| w.window_id).or(self.last_web_window_id);
                if let (Some(d), Some(wid)) = (self.desktop.as_ref(), wid)
                    && press_desktop_key(d, Some(wid), desk_key)
                {
                    return TurnOutcome::new(raw, true, "direct", label.into(), self.last_tab.clone(), None);
                }
            }
        }
        TurnOutcome::new(raw, false, "direct", "History action failed".into(), self.last_tab.clone(), None)
    }

    pub(super) fn handle_press_key(&mut self, raw: &str, key: &KeyCombo) -> TurnOutcome {
        self.clear_disambig();
        let target = self.active_target(true);
        self.set_panel("active", &format!("Pressing {}", key.label), None);
        match target {
            ActiveTarget::Web { tab, window_id, .. } => {
                if key.web == "Enter"
                    && let Some(fh) = self.last_focused_hit.take()
                {
                    if fh.tab == tab {
                        if let Err(msg) = self.approve_dom_hit(Verb::Click, &tab, &fh.query, fh.within.as_deref(), &fh.hit) {
                            return TurnOutcome::new(raw, false, "confirm", msg, Some(tab), None);
                        }
                        let ok = self.browse.as_mut().is_some_and(|b| press_enter_on_focused(b, &tab, fh.hit.native_enter));
                        let msg = if ok { format!("Pressed {}", key.label) } else { format!("Failed to press {}", key.label) };
                        return TurnOutcome::new(raw, ok, "keyboard", msg, Some(tab), None);
                    }
                    if let Some(b) = self.browse.as_mut() {
                        clear_focus_state(b, &fh.tab);
                    }
                }
                let ok = if key.web.contains('+')
                    && let Some(d) = self.desktop.as_ref()
                {
                    press_desktop_key(d, window_id.or(self.last_web_window_id), &key.desktop)
                } else if let Some(b) = self.browse.as_mut() {
                    act::press_key(b, &tab, &key.web, 3_000, None).ok
                } else {
                    false
                };
                let msg = if ok { format!("Pressed {}", key.label) } else { format!("Failed to press {}", key.label) };
                TurnOutcome::new(raw, ok, "keyboard", msg, Some(tab), None)
            }
            ActiveTarget::Desktop(win) => {
                self.clear_focus_spotlight();
                let ok = self.desktop.as_ref().is_some_and(|d| d.act(Verb::Press, &win, None, Some(&key.desktop)).is_ok());
                let msg = if ok { format!("Pressed {}", key.label) } else { format!("Failed to press {}", key.label) };
                TurnOutcome::new(raw, ok, "keyboard", msg, None, Some(win.app_name))
            }
            ActiveTarget::None => {
                self.clear_focus_spotlight();
                let wid = self.last_desktop.as_ref().map(|w| w.window_id).or(self.last_web_window_id);
                let ok = self.desktop.as_ref().is_some_and(|d| press_desktop_key(d, wid, &key.desktop));
                let msg = if ok { format!("Pressed {}", key.label) } else { "No target for key press".into() };
                TurnOutcome::new(raw, ok, "keyboard", msg, None, None)
            }
        }
    }

    pub(super) fn handle_type_text(&mut self, raw: &str, text: &str) -> TurnOutcome {
        self.clear_disambig();
        let target = self.active_target(true);
        self.set_panel("active", &format!("Typing \"{}\"", text.chars().take(40).collect::<String>()), None);
        match target {
            ActiveTarget::Web { tab, .. } => {
                let ok = self.browse.as_mut().is_some_and(|b| act::type_text(b, &tab, text, None, 10_000, None).ok);
                TurnOutcome::new(raw, ok, "keyboard", if ok { "Typed text".into() } else { "Typing failed".into() }, Some(tab), None)
            }
            ActiveTarget::Desktop(win) => {
                let ok = self.desktop.as_ref().is_some_and(|d| d.type_focused(Some(win.window_id), text).is_ok());
                TurnOutcome::new(raw, ok, "keyboard", if ok { "Typed text".into() } else { "Typing failed".into() }, None, Some(win.app_name))
            }
            ActiveTarget::None => {
                let ok = self.desktop.as_ref().is_some_and(|d| d.type_focused(None, text).is_ok());
                TurnOutcome::new(raw, ok, "keyboard", if ok { "Typed text".into() } else { "No active window to type into".into() }, None, None)
            }
        }
    }
}
