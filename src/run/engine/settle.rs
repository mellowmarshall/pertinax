use super::recover::{pick_web_window, screen_point_for};
use super::{Engine, Halt, halt};
use crate::browse::act::{self, Readback, Scope};
use crate::browse::activate::{self, Activation};
use crate::browse::overlay;
use crate::browse::snapshot::Snapshot;
use crate::dom::diff::{self, Outcome, SnapshotDiff};
use crate::grammar::step::{Step, Verb};
use crate::ledger::redact::{origin, strip_url};
use crate::run::deliver::Delivery;
use crate::run::escalate::Reason;

impl Engine<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn settle_async_effect(
        &mut self,
        step: &Step,
        before: &Snapshot,
        scoped: Option<&(Scope<'_>, Snapshot)>,
        truncated: bool,
        before_url: Option<&str>,
        before_held: bool,
        rb: &mut Readback,
        after: &mut Snapshot,
        d: &mut SnapshotDiff,
        outcome: &mut Outcome,
    ) -> Result<(), Box<Halt>> {
        if *outcome != Outcome::NoEffect || !d.is_empty() || rb.url_changed || !rb.ok || !matches!(step.verb, Verb::Click | Verb::Press) {
            return Ok(());
        }
        let delays: &[u64] = if cfg!(test) { &[0] } else { &[350, 550, 700] };
        let expect = step.expect();
        for &ms in delays {
            if crate::browse::overlay::panel::is_stopped() {
                return Err(halt(Reason::UserStopped, "stopped by user"));
            }
            let mut left = ms;
            while left > 0 {
                let slice = left.min(50);
                std::thread::sleep(std::time::Duration::from_millis(slice));
                if crate::browse::overlay::panel::is_stopped() {
                    return Err(halt(Reason::UserStopped, "stopped by user"));
                }
                left -= slice;
            }
            if let Some(now) = act::current_url(self.driver, &self.tab) {
                let url_changed = before_url.is_some_and(|b| b != now.as_str());
                if url_changed && expect.url.is_none() && before_url.and_then(origin) != origin(&now) && !self.click_nav_allowed(step.verb, before_url, Some(&now)) {
                    return Err(halt(Reason::UnexpectedNav, &format!("navigated to {}", strip_url(&now))));
                }
                self.set_url(now.clone());
                rb.url = Some(now);
                rb.url_changed |= url_changed;
            }
            let cur_url = self.url.clone();
            let (next_after, next_d) = self.observe(before, scoped, truncated, (before_url, cur_url.as_deref()))?;
            let next_out = diff::classify_with_before(step.verb, &expect, before_held, &next_d, rb, &next_after, cur_url.as_deref());
            *after = next_after;
            *d = next_d;
            *outcome = next_out;
            if *outcome != Outcome::NoEffect {
                return Ok(());
            }
        }
        Ok(())
    }

    pub(super) fn try_label_click(&mut self, job: &Delivery<'_>, force: bool) -> Option<Readback> {
        if job.verb != Verb::Click || !activate::is_label_choice_role(job.role) {
            return None;
        }
        let r = job.ref_id?;
        if job.probe.is_some_and(|p| !p.enabled) {
            return None;
        }
        if !force && !job.probe.is_some_and(|p| p.connected && (!p.visible || !p.uncovered)) {
            return None;
        }
        if overlay::panel::is_stopped() {
            return Some(Readback { ok: false, user_stopped: true, error: Some("stopped by user".into()), ..Readback::default() });
        }
        if self.foreground
            && let Some(desktop) = self.desktop.clone()
            && let Ok(wins) = desktop.list_windows()
            && let Some(win) = pick_web_window(&wins, self.web_window_id)
            && let Some(pos) = activate::label_viewport_pos(self.driver, &self.tab, r)
            && let Some((sx, sy)) = screen_point_for(&win, pos)
            && !overlay::panel::covers_point(sx, sy)
        {
            self.web_window_id = Some(win.window_id);
            let bounds = (win.x, win.y, win.w, win.h);
            if desktop.click_point(Some(win.window_id), sx, sy, Some(bounds)).is_ok() {
                if !cfg!(test) {
                    let mut left = 120u64;
                    while left > 0 {
                        let slice = left.min(50);
                        std::thread::sleep(std::time::Duration::from_millis(slice));
                        if overlay::panel::is_stopped() {
                            return Some(Readback { ok: false, user_stopped: true, activation: Some("label_pointer"), error: Some("stopped by user".into()), ..Readback::default() });
                        }
                        left -= slice;
                    }
                }
                return Some(Readback { ok: true, activation: Some("label_pointer"), ..Readback::default() });
            }
        }
        match activate::dom_click_label(self.driver, &self.tab, r) {
            Activation::Done => Some(Readback { ok: true, activation: Some("label_dom"), ..Readback::default() }),
            Activation::Dialog(t) => Some(Readback { ok: true, dialog: Some(t), activation: Some("label_dom"), ..Readback::default() }),
            Activation::NotActionable | Activation::Error(_) => None,
        }
    }

    fn is_blank_url(url: Option<&str>) -> bool {
        matches!(url.map(str::trim), None | Some("") | Some("about:blank"))
    }

    pub(super) fn resolve_new_tab(&mut self, job: &Delivery<'_>, before_url: Option<&str>, rb: &mut Readback) {
        if !rb.ok || rb.new_tabs == 0 || rb.user_stopped || rb.dialog.is_some() || rb.challenge.is_some() {
            return;
        }
        let children = act::tabs::list_child_tabs(self.driver, &self.tab);
        if rb.opened_tabs.is_empty() && !children.is_empty() {
            let skip = children.len().saturating_sub(rb.new_tabs);
            rb.opened_tabs = children.into_iter().skip(skip).collect();
        } else if !children.is_empty() {
            for opened in &mut rb.opened_tabs {
                if Self::is_blank_url(opened.url.as_deref())
                    && let Some(matched) = children.iter().find(|c| c.tab == opened.tab)
                    && !Self::is_blank_url(matched.url.as_deref())
                {
                    opened.url = matched.url.clone();
                }
            }
        }
        if rb.opened_tabs.len() == 1 && Self::is_blank_url(rb.opened_tabs[0].url.as_deref()) {
            let tid = rb.opened_tabs[0].tab.clone();
            act::wait_load(self.driver, &tid, 3_000);
            if let Some(u) = act::current_url(self.driver, &tid) {
                rb.opened_tabs[0].url = Some(u);
            }
        }
        if job.verb == Verb::Click
            && self.mode() == crate::pick::gate::Mode::AutoAccept
            && rb.new_tabs == 1
            && rb.opened_tabs.len() == 1
        {
            let child = rb.opened_tabs[0].clone();
            if !Self::is_blank_url(child.url.as_deref())
                && self.click_nav_allowed(job.verb, before_url, child.url.as_deref())
            {
                self.tab = child.tab;
                if let Some(u) = child.url.clone() {
                    self.set_url(u);
                } else {
                    self.clear_url(false);
                }
                self.raise_web_window();
                rb.new_tabs = 0;
                rb.url = child.url;
                rb.url_changed = true;
                rb.navigated = true;
                rb.activation = Some("follow_new_tab");
                return;
            }
        }
        if !rb.opened_tabs.is_empty() {
            let summary = rb
                .opened_tabs
                .iter()
                .map(|t| match t.url.as_deref() {
                    Some(u) if !u.is_empty() => format!("{} ({})", t.tab, strip_url(u)),
                    _ => t.tab.clone(),
                })
                .collect::<Vec<_>>()
                .join(", ");
            rb.error = Some(format!("opened tabs: {summary}"));
        }
    }
}
