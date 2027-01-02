use super::{Engine, StepReport};
use crate::browse::act::{self, Driver};
use crate::browse::client::{ClientError, ToolOutput};
use crate::desktop::gnome::DesktopWindow;
use crate::desktop::step::{DesktopExec, app_url, desktop_mode, run_desktop_step};
use crate::dom::diff::Outcome;
use crate::grammar::step::{Plan, Step, Surface, Verb};
use crate::handoff::packet::{self, PacketInput};
use crate::pick::gate::Mode;
use crate::run::escalate::Reason;
use crate::run::report::{self, StepCtx};
use serde_json::Value;
use std::collections::HashSet;
use std::time::Instant;

#[derive(Debug, Clone)]
pub enum ActiveSurface {
    None,
    Web,
    Desktop(DesktopWindow),
}

pub struct NullDriver;

impl Driver for NullDriver {
    fn call(&mut self, _tool: &str, _args: Value, _timeout_ms: u64) -> Result<ToolOutput, ClientError> {
        Err(ClientError::Protocol("web surface not attached".into()))
    }
}

pub fn plan_needs_web(plan: &Plan) -> bool {
    plan.url.is_some()
        || plan.tab.is_some()
        || plan.surface == Surface::Web
        || plan.steps.iter().any(|s| {
            s.surface == Surface::Web || matches!(s.verb, Verb::OpenUrl | Verb::AssertUrl | Verb::AssertDom)
        })
}

pub fn resolve_step_surface(
    step: &Step,
    current: &ActiveSurface,
    has_web_tab: bool,
    plan_surface: Surface,
) -> Surface {
    if step.surface != Surface::Auto {
        return step.surface;
    }
    if matches!(step.verb, Verb::LaunchApp | Verb::FocusApp) || step.app.is_some() {
        return Surface::Desktop;
    }
    if matches!(step.verb, Verb::OpenUrl | Verb::AssertUrl | Verb::AssertDom) {
        return Surface::Web;
    }
    match current {
        ActiveSurface::Desktop(_) => Surface::Desktop,
        ActiveSurface::Web => Surface::Web,
        ActiveSurface::None => {
            if plan_surface != Surface::Auto {
                plan_surface
            } else if has_web_tab {
                Surface::Web
            } else {
                Surface::Desktop
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn switch_report(
    engine: &mut Engine<'_>,
    index: usize,
    step: &Step,
    surface_name: &'static str,
    origin: Option<String>,
    mode: Mode,
    res: Result<(Outcome, Option<String>), (Reason, String)>,
    ms: u64,
) -> StepReport {
    let ctx = StepCtx {
        pre_url: origin.clone(),
        mode: Some(mode),
        bundle_id: engine.policy.bundle_id.clone(),
        surface: Some(surface_name),
        ..StepCtx::default()
    };
    let (outcome, accepted_ref, reason, escalation) = match res {
        Ok((o, r)) => (Some(o), r, None, None),
        Err((r, detail)) => {
            let pkt = packet::build(
                PacketInput {
                    run_id: &engine.run_id,
                    step_index: index,
                    reason: r,
                    verb: step.verb.as_str(),
                    query: None,
                    within: None,
                    detail: Some(detail),
                    page_text: None,
                    url: origin.as_deref(),
                    tab: &engine.tab,
                    candidates: &[],
                    probs: &[],
                    would_pick: None,
                    opaque: &[],
                },
                engine.hints,
            );
            (None, None, Some(r), Some(pkt))
        }
    };
    let mut rep = StepReport {
        index,
        verb: step.verb.as_str(),
        outcome,
        accepted_ref,
        picker: None,
        top_p: None,
        margin: None,
        pick_timing: None,
        readback: None,
        diff: None,
        escalation,
        latency_ms: ms,
        ledger_error: None,
        visual: None,
        attempts: None,
    };
    let rec = report::record(&engine.run_id, step, &rep, reason, &ctx, true);
    if let Some(l) = engine.ledger.as_deref_mut()
        && let Err(e) = l.append(&rec)
    {
        rep.ledger_error = Some(e.to_string());
    }
    rep
}

impl Engine<'_> {
    pub(super) fn open_and_raise_web(&mut self, url: &str) -> Result<(String, String), String> {
        let before_chrome: HashSet<u64> = if self.foreground {
            self.desktop
                .as_ref()
                .and_then(|d| d.list_windows().ok())
                .map(|ws| {
                    ws.into_iter()
                        .filter(crate::desktop::gnome::is_chrome_window)
                        .map(|w| w.window_id)
                        .collect()
                })
                .unwrap_or_default()
        } else {
            HashSet::new()
        };
        if self.overlay {
            let note = self.brain_summary.as_deref().unwrap_or("Opening browser and preparing steps");
            let _ = crate::browse::overlay::panel::send_status("planning", Some(note), Some("Opening browser"));
        }
        let had_group = self.foreground && act::tabs::has_group_tab(self.driver, "pertinax");
        let watcher = (self.foreground && !had_group)
            .then(|| self.desktop.as_ref().map(|d| d.watch_maximize_new_chrome(before_chrome.clone())))
            .flatten();
        let opened = act::tabs::open_tab_opts(self.driver, url, &self.allow_origins, self.foreground);
        let watched = watcher.and_then(|w| w.finish());
        let (tab, final_url) = opened?;
        if self.foreground && let Some(d) = self.desktop.clone() {
            let win = watched.or_else(|| {
                let title = act::tabs::tab_title(self.driver, &tab);
                d.find_web_window(&before_chrome, self.web_window_id, title.as_deref(), !had_group)
                    .map(|found| d.maximize_window(found.window_id).unwrap_or(found))
            });
            if let Some(w) = win {
                self.web_window_id = Some(w.window_id);
                if self.overlay {
                    crate::browse::overlay::panel::set_target_window(w.window_id, Some([w.x, w.y, w.w, w.h]));
                }
            }
        }
        if self.overlay {
            let note = self.brain_summary.as_deref().unwrap_or("Inspecting page and preparing steps");
            let _ = crate::browse::overlay::set_status(self.driver, &tab, "planning", Some(note), Some("Preparing plan"));
        }
        Ok((tab, final_url))
    }

    pub(super) fn raise_web_window(&mut self) {
        if !self.foreground {
            return;
        }
        let Some(d) = self.desktop.clone() else { return };
        let loc = (!self.tab.is_empty())
            .then(|| crate::browse::tabs::tab_location(self.driver, &self.tab))
            .flatten();
        let wid = self.web_window_id.or_else(|| {
            let title = loc.as_ref().map(|l| l.title.as_str()).filter(|s| !s.is_empty());
            d.find_web_window(&HashSet::new(), None, title, false).map(|w| w.window_id)
        });
        if let Some(wid) = wid {
            let w = if let Some(ref l) = loc {
                d.focus_browser_tab(wid, l)
            } else {
                d.focus_window_if_unfocused(wid)
            };
            self.web_window_id = Some(wid);
            if self.overlay {
                crate::browse::overlay::panel::set_target_window(wid, w.map(|win| [win.x, win.y, win.w, win.h]));
            }
        }
    }

    pub(super) fn run_surface_switch(&mut self, index: usize, step: &Step) -> StepReport {
        let t0 = Instant::now();
        let Some(val) = step.value.as_ref().and_then(|v| v.resolve()).filter(|s| !s.trim().is_empty()) else {
            return switch_report(
                self,
                index,
                step,
                "control",
                self.url.clone(),
                self.mode(),
                Err((Reason::NeedsValue, format!("{} requires a value", step.verb.as_str()))),
                t0.elapsed().as_millis() as u64,
            );
        };
        match step.verb {
            Verb::OpenUrl => {
                let res = if !self.tab.is_empty() {
                    if matches!(self.active_surface, ActiveSurface::Desktop(_)) {
                        self.raise_web_window();
                    }
                    act::tabs::navigate_tab(self.driver, &self.tab, &val).map(|url| (self.tab.clone(), url))
                } else {
                    self.open_and_raise_web(&val).inspect(|_| self.opened = true)
                };
                match res {
                    Ok((tab, url)) => {
                        self.tab = tab.clone();
                        self.set_url(url.clone());
                        self.active_surface = ActiveSurface::Web;
                        let mode = self.mode();
                        switch_report(self, index, step, "web_dom", Some(url), mode, Ok((Outcome::Confirmed, Some(tab))), t0.elapsed().as_millis() as u64)
                    }
                    Err(e) => switch_report(self, index, step, "web_dom", Some(val), self.mode(), Err((Reason::ToolError, e)), t0.elapsed().as_millis() as u64),
                }
            }
            Verb::LaunchApp | Verb::FocusApp => {
                let origin = app_url(&val);
                let mode = desktop_mode(self.auto_accept, &origin, &self.allow_origins);
                let Some(desktop) = self.desktop.as_ref() else {
                    return switch_report(self, index, step, "desktop_atspi", Some(origin), mode, Err((Reason::ToolError, "desktop backend unavailable".into())), t0.elapsed().as_millis() as u64);
                };
                let found = if step.verb == Verb::LaunchApp {
                    desktop.launch_app(&val, step.timeout())
                } else {
                    desktop.find_window(&val).and_then(|o| o.ok_or_else(|| format!("window not found for `{val}`"))).inspect(|w| {
                        let _ = desktop.activate_window(w.window_id);
                    })
                };
                match found {
                    Ok(win) => {
                        let win_id = win.window_id.to_string();
                        self.active_surface = ActiveSurface::Desktop(win);
                        switch_report(self, index, step, "desktop_atspi", Some(origin), mode, Ok((Outcome::Confirmed, Some(win_id))), t0.elapsed().as_millis() as u64)
                    }
                    Err(e) => {
                        let r = if step.verb == Verb::FocusApp { Reason::NoCandidate } else { Reason::ToolError };
                        switch_report(self, index, step, "desktop_atspi", Some(origin), mode, Err((r, e)), t0.elapsed().as_millis() as u64)
                    }
                }
            }
            _ => switch_report(self, index, step, "control", self.url.clone(), self.mode(), Err((Reason::ToolError, "not a surface switch".into())), 0),
        }
    }

    pub(super) fn run_desktop_step(&mut self, index: usize, step: &Step) -> StepReport {
        let Some(desktop) = self.desktop.clone() else {
            return switch_report(self, index, step, "desktop_atspi", None, Mode::Shadow, Err((Reason::ToolError, "desktop AT-SPI socket unavailable".into())), 0);
        };
        let win = if let Some(app) = step.app.as_deref() {
            match desktop.find_window(app) {
                Ok(Some(w)) => {
                    self.active_surface = ActiveSurface::Desktop(w.clone());
                    w
                }
                Ok(None) => {
                    return switch_report(self, index, step, "desktop_atspi", Some(app_url(app)), Mode::Shadow, Err((Reason::NoCandidate, format!("no window matching `{app}`"))), 0);
                }
                Err(e) => {
                    return switch_report(self, index, step, "desktop_atspi", Some(app_url(app)), Mode::Shadow, Err((Reason::ToolError, e)), 0);
                }
            }
        } else if let ActiveSurface::Desktop(ref w) = self.active_surface {
            w.clone()
        } else {
            match desktop.list_windows().ok().and_then(|ws| ws.into_iter().next()) {
                Some(w) => {
                    self.active_surface = ActiveSurface::Desktop(w.clone());
                    w
                }
                None => {
                    return switch_report(self, index, step, "desktop_atspi", Some("app://desktop".into()), Mode::Shadow, Err((Reason::NoCandidate, "no desktop window active".into())), 0);
                }
            }
        };
        run_desktop_step(
            DesktopExec {
                run_id: &self.run_id,
                index,
                desktop: &desktop,
                win: &win,
                picker: self.picker,
                hints: self.hints,
                policy: &self.policy,
                auto_accept: self.auto_accept,
                allow_origins: &self.allow_origins,
                ledger: self.ledger.as_deref_mut(),
            },
            step,
            self.visual.as_deref_mut(),
        )
    }
}
