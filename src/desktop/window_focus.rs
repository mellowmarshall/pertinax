use super::gnome::{CALL_TIMEOUT, DesktopWindow, GnomeDesktop};
use crate::browse::tabs::TabLocation;
use serde_json::json;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub fn is_chrome_window(w: &DesktopWindow) -> bool {
    w.app_name.to_ascii_lowercase().contains("chrome") || w.wm_class.to_ascii_lowercase().contains("chrome")
}

pub fn tab_title_matches(win_title: &str, tab_title: &str) -> bool {
    let tab_clean = tab_title.trim().to_lowercase();
    if tab_clean.is_empty() {
        return false;
    }
    let mut win_clean = win_title.trim();
    for suffix in [" - Google Chrome", " - Chromium", " - Brave"] {
        if let Some(stripped) = win_clean.strip_suffix(suffix) {
            win_clean = stripped;
            break;
        }
    }
    let win_clean = win_clean.trim().to_lowercase();
    if win_clean.is_empty() {
        return false;
    }
    let prefix28: String = tab_clean.chars().take(28).collect();
    win_clean == tab_clean || win_clean.contains(&prefix28) || tab_clean.starts_with(&win_clean)
}

pub struct MaximizeWatcher {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<Option<DesktopWindow>>>,
}

impl MaximizeWatcher {
    pub fn finish(mut self) -> Option<DesktopWindow> {
        self.stop.store(true, Ordering::Relaxed);
        self.handle.take().and_then(|h| h.join().ok().flatten())
    }
}

impl GnomeDesktop {
    pub fn maximize_window(&self, window_id: u64) -> Option<DesktopWindow> {
        let (sw, sh) = self
            .call("get_screen_size", json!({}), CALL_TIMEOUT)
            .map(|v| (v["width"].as_i64().unwrap_or(2560), v["height"].as_i64().unwrap_or(1440)))
            .unwrap_or((2560, 1440));
        let is_max = |w: &DesktopWindow| w.w >= sw - 40 && w.h >= sh - 120;
        let mut last = None;
        for _ in 0..3 {
            let cur = self.list_windows().ok().and_then(|ws| ws.into_iter().find(|w| w.window_id == window_id));
            if let Some(ref w) = cur {
                if is_max(w) {
                    return Some(w.clone());
                }
                last = Some(w.clone());
            }
            let _ = self.activate_window(window_id);
            let _ = self.call("press_key", json!({"window_id": window_id, "keys": "alt+f10"}), CALL_TIMEOUT);
            let deadline = Instant::now() + Duration::from_millis(180);
            loop {
                if let Some(after) = self.list_windows().ok().and_then(|ws| ws.into_iter().find(|w| w.window_id == window_id)) {
                    if is_max(&after) {
                        return Some(after);
                    }
                    last = Some(after);
                }
                if Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
        }
        last
    }

    pub fn watch_maximize_new_chrome(&self, before: HashSet<u64>) -> MaximizeWatcher {
        let desktop = self.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let handle = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(15);
            while !stop_bg.load(Ordering::Relaxed) && Instant::now() < deadline {
                if let Ok(ws) = desktop.list_windows()
                    && let Some(found) = ws.into_iter().find(|w| is_chrome_window(w) && !before.contains(&w.window_id) && w.w > 0 && w.h > 0)
                {
                    let win = desktop.maximize_window(found.window_id).unwrap_or(found);
                    if crate::browse::overlay::panel::enabled() {
                        crate::browse::overlay::panel::set_target_window(win.window_id, Some([win.x, win.y, win.w, win.h]));
                    }
                    return Some(win);
                }
                std::thread::sleep(Duration::from_millis(35));
            }
            None
        });
        MaximizeWatcher { stop, handle: Some(handle) }
    }

    pub fn focus_window_if_unfocused(&self, window_id: u64) -> Option<DesktopWindow> {
        let win = self.list_windows().ok()?.into_iter().find(|w| w.window_id == window_id)?;
        if !win.focused || win.minimized {
            if !self.activate_window(window_id).unwrap_or(false) {
                std::thread::sleep(Duration::from_millis(60));
                let _ = self.activate_window(window_id);
            }
            return self.list_windows().ok().and_then(|ws| ws.into_iter().find(|w| w.window_id == window_id)).or(Some(win));
        }
        Some(win)
    }

    pub fn focus_browser_tab(&self, window_id: u64, loc: &TabLocation) -> Option<DesktopWindow> {
        let mut win = self.focus_window_if_unfocused(window_id)?;
        if loc.window_count <= 1 || tab_title_matches(&win.title, &loc.title) {
            return Some(win);
        }
        let jump_key = if (1..=8).contains(&loc.window_pos) {
            Some(format!("ctrl+KEY_{}", loc.window_pos))
        } else if loc.window_pos == loc.window_count {
            Some("ctrl+KEY_9".to_string())
        } else {
            None
        };
        if let Some(keys) = jump_key {
            let _ = self.call("press_key", json!({"window_id": window_id, "keys": keys}), CALL_TIMEOUT);
            let deadline = Instant::now() + Duration::from_millis(150);
            loop {
                if let Some(w) = self.list_windows().ok().and_then(|ws| ws.into_iter().find(|w| w.window_id == window_id)) {
                    win = w;
                    if loc.title.is_empty() || tab_title_matches(&win.title, &loc.title) {
                        return Some(win);
                    }
                }
                if Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
        }
        for _ in 0..loc.window_count.min(12) {
            let _ = self.call("press_key", json!({"window_id": window_id, "keys": "ctrl+pagedown"}), CALL_TIMEOUT);
            let prev_title = win.title.clone();
            let deadline = Instant::now() + Duration::from_millis(150);
            loop {
                if let Some(w) = self.list_windows().ok().and_then(|ws| ws.into_iter().find(|w| w.window_id == window_id)) {
                    win = w;
                    if tab_title_matches(&win.title, &loc.title) {
                        return Some(win);
                    }
                    if win.title != prev_title {
                        break;
                    }
                }
                if Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
        }
        Some(win)
    }

    pub fn find_web_window(
        &self,
        before_chrome: &HashSet<u64>,
        known_wid: Option<u64>,
        tab_title: Option<&str>,
        wait_for_new: bool,
    ) -> Option<DesktopWindow> {
        let title_lc = tab_title.map(str::trim).filter(|s| s.len() >= 4).map(str::to_ascii_lowercase);
        let deadline = Instant::now() + Duration::from_millis(if wait_for_new { 1_800 } else { 120 });
        loop {
            if let Ok(ws) = self.list_windows() {
                let pick = ws.iter().find(|w| is_chrome_window(w) && !before_chrome.contains(&w.window_id))
                    .or_else(|| known_wid.and_then(|id| ws.iter().find(|w| w.window_id == id)))
                    .or_else(|| title_lc.as_deref().and_then(|t| ws.iter().find(|w| is_chrome_window(w) && w.title.to_ascii_lowercase().contains(t))));
                if let Some(w) = pick {
                    return Some(w.clone());
                }
            }
            if Instant::now() >= deadline {
                return None;
            }
            std::thread::sleep(Duration::from_millis(if wait_for_new { 40 } else { 120 }));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_chrome_titles_accurately() {
        assert!(tab_title_matches("Cape Air - flights - Google Chrome", "Cape Air - flights"));
        assert!(tab_title_matches(
            "Search flights: Boston – Saranac Lake - Google Chrome",
            "Search flights: Boston – Saranac Lake – Booking.com",
        ));
        assert!(tab_title_matches("Search flights: Boston – Saranac Lake – Booking.com - Chromium", "Search flights: Boston – Saranac Lake – Booking.com"));
        assert!(!tab_title_matches("Round trip to Saranac Lake | Google Flights - Google Chrome", "Search flights: Boston – Saranac Lake – Booking.com"));
        assert!(!tab_title_matches("Cape Air - flights - Google Chrome", ""));
        assert!(!tab_title_matches(" - Google Chrome", "Cape Air"));
    }
}
