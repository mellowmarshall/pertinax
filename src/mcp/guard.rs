use super::server::Server;
use crate::browse::overlay::panel;
use std::time::{Duration, Instant};

pub(super) const STOP_LOCKOUT: Duration = Duration::from_secs(30);
pub(super) const STOP_MSG: &str = "Stopped by user — automation is halted for this session. Do not retry, observe, or continue.";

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
        }
        self.last_goal = goal.map(String::from);
    }
}
