use super::{Engine, surface};
use crate::browse::act;
use crate::grammar::step::Plan;
use crate::pick::gate::{self, Mode};
use crate::run::report::RunReport;

impl Engine<'_> {
    pub fn opened_tab(&self) -> Option<&str> {
        self.opened.then_some(self.tab.as_str())
    }

    pub fn attach(&mut self, plan: &Plan) -> Result<(), String> {
        self.allow_origins = plan.allow_origins.clone();
        self.auto_accept = plan.auto_accept;
        self.max_retries = plan.retries();
        self.overlay = plan.overlay;
        self.foreground = plan.foreground;
        self.brain_summary = plan.brain_summary.clone();
        self.plan_goal = plan.goal.clone();
        self.overlay_hold_ms = if plan.overlay_hold_ms.is_none() && !self.natural_input {
            0
        } else {
            plan.overlay_hold()
        };
        self.send_plan_goal(plan);
        match (&plan.tab, &plan.url, &plan.app) {
            (Some(t), _, _) => {
                self.tab = t.clone();
                match act::current_url(self.driver, t) {
                    Some(u) => self.set_url(u),
                    None => self.clear_url(false),
                }
                self.active_surface = surface::ActiveSurface::Web;
                self.raise_web_window();
                Ok(())
            }
            (None, Some(u), _) => {
                let (tab, url) = self.open_and_raise_web(u)?;
                self.tab = tab;
                self.opened = true;
                self.set_url(url);
                self.active_surface = surface::ActiveSurface::Web;
                Ok(())
            }
            (None, None, Some(app)) => {
                let d = self.desktop.as_ref().ok_or("desktop AT-SPI socket unavailable")?;
                let win = match d.find_window(app)? {
                    Some(w) => w,
                    None => d.launch_app(app, 8_000)?,
                };
                self.active_surface = surface::ActiveSurface::Desktop(win);
                Ok(())
            }
            (None, None, None) if plan.steps.first().is_some_and(|s| s.verb.is_surface_switch()) => Ok(()),
            (None, None, None) => Err("plan needs `url`, `tab`, `app`, or a leading open_url/launch_app/focus_app step".into()),
        }
    }

    pub fn mode(&self) -> Mode {
        gate::mode_for(self.auto_accept, self.url.as_deref(), &self.allow_origins)
    }

    pub(super) fn set_url(&mut self, url: String) {
        self.last_known_url = (!self.tab.is_empty()).then(|| (self.tab.clone(), url.clone()));
        self.url = Some(url);
    }

    pub(super) fn clear_url(&mut self, keep_last_known: bool) {
        self.url = None;
        if !keep_last_known {
            self.last_known_url = None;
        }
    }

    pub(super) fn refresh_url(&mut self) {
        match act::current_url_result(self.driver, &self.tab) {
            Ok(u) => self.set_url(u),
            Err(e) if crate::desktop::session_env::is_extension_popup_err(&e) => {
                self.clear_url(true);
            }
            Err(_) => {
                self.clear_url(false);
            }
        }
    }

    pub fn run(&mut self, plan: &Plan) -> RunReport {
        let mut report = RunReport { run_id: self.run_id.clone(), tab: None, mode: Mode::Shadow, completed: 0, halted_at: None, steps: Vec::new(), ledger: None, error: None, user_steer: None, page_text: None };
        if let Err(e) = self.attach(plan) {
            report.error = Some(crate::ledger::redact::scrub_urls(&e));
            return report;
        }
        report.tab = (!self.tab.is_empty()).then(|| self.tab.clone());
        report.mode = self.mode();
        self.run_steps(plan, &mut report);
        if !self.tab.is_empty() {
            report.tab = Some(self.tab.clone());
        }
        if report.mode == Mode::Shadow {
            report.mode = self.mode();
        }
        if plan.include_text && !self.tab.is_empty() && report.halted_at.is_none() {
            report.page_text = act::probe::page_text(self.driver, &self.tab);
        }
        report.ledger = self.ledger.as_ref().map(|l| l.path.display().to_string());
        report
    }
}
