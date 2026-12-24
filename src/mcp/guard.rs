use super::server::Server;
use crate::browse::act;
use crate::browse::overlay::panel;
use serde_json::{Value, json};
use std::time::{Duration, Instant};

pub(super) const STOP_LOCKOUT: Duration = Duration::from_secs(30);
pub(super) const STOP_MSG: &str = "Stopped by user — automation is halted for this session. Do not retry, observe, or continue.";
pub(super) const DEFAULT_PAUSE_WAIT_MS: u64 = 50_000;
const MAX_PAUSE_WAIT_MS: u64 = 300_000;
const PAUSE_POLL_INTERVAL: Duration = Duration::from_millis(150);

pub(super) fn attach_steer(val: &mut Value, steer: Option<String>) {
    if let Some(text) = steer
        && let Some(obj) = val.as_object_mut()
    {
        obj.insert("user_steer".into(), json!(text));
        obj.insert("steer_notice".into(), json!("User steered automation via overlay — follow user_steer now."));
    }
}

impl Server {
    pub(super) fn latch_stopped(&mut self, tab: Option<&str>) {
        self.stopped_until = Some(Instant::now() + STOP_LOCKOUT);
        if let Some(t) = tab {
            self.stopped_tabs.insert(t.to_string());
        }
        panel::close();
    }

    pub(super) fn sync_and_check_stopped(&mut self, tab: Option<&str>, allow_tab_close: bool) -> Result<(), String> {
        if panel::is_stopped() {
            self.latch_stopped(tab);
        }
        if allow_tab_close {
            return Ok(());
        }
        if tab.is_some_and(|t| self.stopped_tabs.contains(t))
            || self.stopped_until.is_some_and(|u| Instant::now() < u)
        {
            return Err(STOP_MSG.into());
        }
        Ok(())
    }

    pub(super) fn begin_new_session(&mut self, clear_window: bool, goal: Option<&str>) {
        panel::rotate_session();
        if clear_window {
            self.last_web_window_id = None;
        } else {
            crate::browse::overlay::latch::set_window_id(self.last_web_window_id);
        }
        self.last_goal = goal.map(String::from);
    }

    pub(super) fn focus_web_tab(
        &mut self,
        tab: &str,
        fg: bool,
        desktop_opt: Option<&crate::desktop::gnome::GnomeDesktop>,
    ) {
        if !fg {
            return;
        }
        let Some(d) = desktop_opt
            .cloned()
            .or_else(|| self.desktop.clone())
            .or_else(crate::desktop::gnome::GnomeDesktop::from_env)
        else {
            return;
        };
        let loc = self.browse.as_mut().and_then(|c| crate::browse::tabs::tab_location(c, tab));
        let wid = self.last_web_window_id.or_else(|| {
            let title = loc.as_ref().map(|l| l.title.as_str()).filter(|s| !s.is_empty());
            d.find_web_window(&std::collections::HashSet::new(), None, title, false)
                .map(|w| w.window_id)
        });
        if let Some(wid) = wid {
            let w = if let Some(ref l) = loc {
                d.focus_browser_tab(wid, l)
            } else {
                d.focus_window_if_unfocused(wid)
            };
            self.last_web_window_id = Some(wid);
            if panel::enabled() {
                panel::set_target_window(wid, w.map(|win| [win.x, win.y, win.w, win.h]));
            }
        }
    }

    pub(super) fn wait_for_panel_resume(&mut self, tab: Option<&str>, timeout_ms: u64, clear_on_timeout: bool) -> Result<Value, String> {
        let start_url = tab.and_then(|t| self.browse.as_mut().and_then(|c| act::current_url(c, t)));
        let deadline = Instant::now() + Duration::from_millis(timeout_ms.clamp(1_000, MAX_PAUSE_WAIT_MS));
        while Instant::now() < deadline {
            if panel::is_stopped() {
                self.latch_stopped(tab);
                return Err(STOP_MSG.into());
            }
            if panel::is_dismissed() {
                return Ok(json!({"ok": true, "tab": tab, "state": "paused", "resumed": false, "dismissed": true}));
            }
            let poll = panel::poll().unwrap_or_default();
            if poll.stopped {
                self.latch_stopped(tab);
                return Err(STOP_MSG.into());
            }
            if let Some(text) = poll.steer {
                panel::send_status("thinking", Some(&format!("Steering: {text}")), None);
                let live_url = tab.and_then(|t| self.browse.as_mut().and_then(|c| act::current_url(c, t)));
                let url_changed = matches!((start_url.as_deref(), live_url.as_deref()), (Some(a), Some(b)) if a != b);
                return Ok(json!({
                    "ok": true,
                    "tab": tab,
                    "state": "resumed",
                    "resumed": true,
                    "user_steer": text,
                    "steer_notice": "User steered automation via overlay — follow user_steer now.",
                    "url": live_url,
                    "url_changed": url_changed,
                }));
            }
            if !poll.paused {
                panel::send_status("thinking", Some("Resumed by user"), None);
                let live_url = tab.and_then(|t| self.browse.as_mut().and_then(|c| act::current_url(c, t)));
                let url_changed = matches!((start_url.as_deref(), live_url.as_deref()), (Some(a), Some(b)) if a != b);
                return Ok(json!({
                    "ok": true,
                    "tab": tab,
                    "state": "resumed",
                    "resumed": true,
                    "url": live_url,
                    "url_changed": url_changed,
                }));
            }
            std::thread::sleep(PAUSE_POLL_INTERVAL);
        }
        if clear_on_timeout {
            panel::clear_pause(Some("Pause timed out — continuing"));
        }
        Ok(json!({
            "ok": true,
            "tab": tab,
            "state": if clear_on_timeout { "thinking" } else { "paused" },
            "resumed": false,
            "timed_out": true,
        }))
    }

    pub(super) fn check_panel_pause_or_steer(&mut self, tab: Option<&str>) -> Result<Option<String>, String> {
        if !panel::enabled() || panel::is_dismissed() {
            return Ok(None);
        }
        let poll = panel::poll().unwrap_or_default();
        if poll.stopped {
            self.latch_stopped(tab);
            return Err(STOP_MSG.into());
        }
        if let Some(text) = poll.steer {
            panel::send_status("thinking", Some(&format!("Steering: {text}")), None);
            return Ok(Some(text));
        }
        if poll.paused {
            let r = self.wait_for_panel_resume(tab, DEFAULT_PAUSE_WAIT_MS, false)?;
            return Ok(r["user_steer"].as_str().map(String::from));
        }
        Ok(None)
    }
}
