use super::context::{ActiveTarget, list_tabs, open_or_focus_app, pick_tab_for_window};
use super::focus_dom::{clear_focus_state, find_and_focus, mouse_click_current_cursor, mouse_click_dom_hit, press_enter_on_focused};
use super::keys::known_app_command;
use super::cli::TurnOutcome;
use super::session::{FocusedWebState, VoiceSession};
use crate::desktop::gnome::is_chrome_window;
use crate::grammar::step::{Step, Surface, ValueSpec, Verb};

fn is_browser_app_query(app: &str) -> bool {
    matches!(
        app.trim().to_ascii_lowercase().as_str(),
        "chrome" | "google chrome" | "chromium" | "browser" | "web" | "web browser" | "internet"
    )
}

impl VoiceSession {
    pub(super) fn handle_mouse_click(&mut self, raw: &str, target_q: Option<&str>, within: Option<&str>, double: bool, right: bool) -> TurnOutcome {
        self.clear_disambig();
        let button = if right { "right" } else { "left" };
        let count = if double { 2 } else { 1 };
        let Some(q) = target_q else {
            let res = mouse_click_current_cursor(double, right);
            let msg = match &res { Ok(()) => format!("Mouse {button} click"), Err(e) => e.clone() };
            return TurnOutcome::new(raw, res.is_ok(), "mouse", msg, self.last_tab.clone(), None);
        };
        let active = self.active_target(true);
        if let ActiveTarget::Web { tab, window_id, .. } = active {
            let hit_opt = self.browse.as_mut().and_then(|b| find_and_focus(b, &tab, q, None, within));
            if let Some(hit) = hit_opt {
                if let Err(msg) = self.approve_dom_hit(Verb::Click, &tab, q, within, &hit) {
                    return TurnOutcome::new(raw, false, "confirm", msg, Some(tab), None);
                }
                let res = match self.desktop.as_ref() {
                    Some(d) => mouse_click_dom_hit(d, window_id.or(self.last_web_window_id), &hit, button, count),
                    None => Err("Desktop backend unavailable".into()),
                };
                if let Some(b) = self.browse.as_mut() {
                    clear_focus_state(b, &tab);
                }
                let msg = match &res { Ok(()) => format!("Mouse clicked \"{}\"", hit.text), Err(e) => e.clone() };
                return TurnOutcome::new(raw, res.is_ok(), "mouse", msg, Some(tab), None);
            }
        }
        TurnOutcome::new(raw, false, "mouse", format!("Could not locate \"{q}\" for mouse click"), self.last_tab.clone(), None)
    }

    pub(super) fn handle_focus_dom(
        &mut self,
        raw: &str,
        query: &str,
        role_hint: Option<&str>,
        within: Option<&str>,
        press_enter: bool,
        explicit_find: bool,
    ) -> TurnOutcome {
        self.clear_disambig();
        if !explicit_find
            && !press_enter
            && role_hint.is_none()
            && within.is_none()
            && let Some(d) = self.desktop.as_ref()
        {
            let found_win = d
                .find_window(query)
                .ok()
                .flatten()
                .or_else(|| known_app_command(query).and_then(|cmd| d.find_window(cmd).ok().flatten()));
            if let Some(win) = found_win {
                let _ = d.activate_window(win.window_id);
                if is_chrome_window(&win) {
                    self.last_web_window_id = Some(win.window_id);
                } else {
                    self.last_desktop = Some(win.clone());
                }
                self.sync_panel_window(Some(win.window_id), Some([win.x, win.y, win.w, win.h]));
                return TurnOutcome::new(raw, true, "desktop", format!("Focused {}", win.app_name), self.last_tab.clone(), Some(win.app_name));
            }
        }
        let target = self.active_target(true);
        if let ActiveTarget::Web { tab, .. } = target {
            let hit_opt = self.browse.as_mut().and_then(|b| find_and_focus(b, &tab, query, role_hint, within));
            if let Some(hit) = hit_opt {
                if press_enter {
                    if let Err(msg) = self.approve_dom_hit(Verb::Click, &tab, query, within, &hit) {
                        return TurnOutcome::new(raw, false, "confirm", msg, Some(tab), None);
                    }
                    let ok = self.browse.as_mut().is_some_and(|b| press_enter_on_focused(b, &tab, hit.native_enter));
                    let msg = if ok {
                        format!("Focused \"{}\" and pressed Enter", hit.text)
                    } else {
                        format!("Focused \"{}\", Enter had no effect", hit.text)
                    };
                    return TurnOutcome::new(raw, ok, "dom_focus", msg, Some(tab), None);
                }
                let plural = if hit.match_count == 1 { "" } else { "es" };
                let msg = format!("Focused \"{}\" ({} match{plural}) — say Enter to activate", hit.text, hit.match_count);
                self.last_focused_hit = Some(FocusedWebState {
                    tab: tab.clone(),
                    query: query.to_string(),
                    within: within.map(String::from),
                    hit,
                });
                return TurnOutcome::new(raw, true, "dom_focus", msg, Some(tab), None);
            }
        }
        self.try_llm_fallback(raw, "no_candidate", Vec::new())
    }

    pub(super) fn handle_open_url(&mut self, raw: &str, url: &str) -> TurnOutcome {
        self.clear_disambig();
        self.set_panel("active", &format!("Opening {url}"), None);
        let step = Step {
            verb: Verb::OpenUrl,
            surface: Surface::Web,
            app: None,
            target: None,
            value: Some(ValueSpec::Literal(url.to_string())),
            expect: None,
            timeout_ms: None,
            confirmed: false,
        };
        let target = self.active_target(true);
        let mut plan = self.base_plan_for(&target, vec![step], &format!("Opening {url}"));
        if !matches!(target, ActiveTarget::Web { .. }) {
            let reusable = if self.ensure_browse().is_ok()
                && let Some(b) = self.browse.as_mut()
            {
                let tabs = list_tabs(b);
                pick_tab_for_window(&tabs, "", self.last_tab.as_deref())
            } else {
                None
            };
            plan.tab = reusable;
            plan.app = None;
            plan.surface = Surface::Web;
        }
        match self.run_plan(plan) {
            Ok(rep) if rep.halted_at.is_none() && rep.error.is_none() => TurnOutcome::new(raw, true, "direct", format!("Opened {url}"), rep.tab, None),
            Ok(rep) => TurnOutcome::new(raw, false, "direct", rep.error.unwrap_or_else(|| format!("Failed to open {url}")), rep.tab, None),
            Err(e) => TurnOutcome::new(raw, false, "direct", e, self.last_tab.clone(), None),
        }
    }

    pub(super) fn handle_app_action(&mut self, raw: &str, launch: bool, app: &str) -> TurnOutcome {
        self.clear_disambig();
        if is_browser_app_query(app) {
            let existing = if self.ensure_browse().is_ok()
                && let Some(b) = self.browse.as_mut()
            {
                let tabs = list_tabs(b);
                pick_tab_for_window(&tabs, "", self.last_tab.as_deref())
                    .and_then(|id| tabs.into_iter().find(|t| t.tab == id))
            } else {
                None
            };
            if let Some(tab_info) = existing {
                self.last_tab = Some(tab_info.tab.clone());
                if let Some(d) = self.desktop.clone() {
                    let matched = d
                        .list_windows()
                        .ok()
                        .and_then(|ws| {
                            ws.into_iter().find(|w| {
                                is_chrome_window(w)
                                    && crate::desktop::window_focus::tab_title_matches(&w.title, &tab_info.title)
                            })
                        })
                        .or_else(|| d.find_window("chrome").ok().flatten());
                    if let Some(win) = matched {
                        let _ = d.activate_window(win.window_id);
                        self.last_web_window_id = Some(win.window_id);
                        self.sync_panel_window(Some(win.window_id), Some([win.x, win.y, win.w, win.h]));
                    }
                }
                return TurnOutcome::new(raw, true, "direct", "Using browser tab".into(), Some(tab_info.tab), Some("Google Chrome".into()));
            }
            if launch {
                return self.handle_open_url(raw, "https://www.google.com");
            }
        }
        self.set_panel("active", &format!("Opening {app}"), None);
        let Some(d) = self.desktop.clone() else {
            return TurnOutcome::new(raw, false, "desktop", "Desktop backend unavailable".into(), None, None);
        };
        match open_or_focus_app(&d, app, launch) {
            Ok(win) => {
                self.sync_panel_window(Some(win.window_id), Some([win.x, win.y, win.w, win.h]));
                if is_chrome_window(&win) {
                    self.last_web_window_id = Some(win.window_id);
                    if self.ensure_browse().is_ok()
                        && let Some(b) = self.browse.as_mut()
                    {
                        let tabs = list_tabs(b);
                        self.last_tab = pick_tab_for_window(&tabs, &win.title, self.last_tab.as_deref());
                    } else {
                        self.last_tab = None;
                    }
                } else {
                    self.last_desktop = Some(win.clone());
                }
                let msg = if is_chrome_window(&win) && self.last_tab.is_none() {
                    format!("Focused {} — no Browse tab attached (click Browse extension or say 'open <site>')", win.app_name)
                } else {
                    format!("Focused {}", win.app_name)
                };
                TurnOutcome::new(raw, true, "desktop", msg, self.last_tab.clone(), Some(win.app_name))
            }
            Err(e) => TurnOutcome::new(raw, false, "desktop", e, self.last_tab.clone(), None),
        }
    }
}
