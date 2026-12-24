use super::recover::{pick_web_window, screen_point_for};
use super::resolve;
use super::{Engine, Halt, halt};
use crate::browse::act::{self, Readback, Scope};
use crate::browse::activate::{self, Activation};
use crate::browse::overlay;
use crate::browse::snapshot::Snapshot;
use crate::desktop::session_env;
use crate::dom::diff::{self, Outcome, SnapshotDiff};
use crate::grammar::step::{Step, TargetSpec, Verb};
use crate::ledger::redact::{origin, strip_url};
use crate::run::deliver::{self, Delivery};
use crate::run::escalate::Reason;
use crate::run::report::{ResolveReport, StepCtx};
use crate::safety::confirm;
use std::time::{Duration, Instant};

impl Engine<'_> {
    pub(super) fn rename_active_trail(&mut self, name: &str, verb: Verb) {
        if let Some(label) = super::trail::format_ref_label(verb, name)
            && let Some(t) = self.trail.as_mut()
            && let Some(s) = t.steps.get_mut(t.active_index)
        {
            s.label = label;
        }
    }

    pub(super) fn paint_current_trail(&mut self, target_ref: Option<&str>, target_prob: Option<f64>) {
        if !self.overlay {
            return;
        }
        let Some(trail) = self.trail.as_ref() else { return };
        let mut final_state = trail.to_state(None, target_ref.map(String::from), target_prob);
        final_state.target_rect = target_ref.and_then(|r| overlay::fetch_rect(self.driver, &self.tab, r));
        overlay::paint_trail(self.driver, &self.tab, &final_state);
    }

    pub(super) fn persist_trail(&mut self) {
        if self.overlay
            && let Some(trail) = self.trail.as_ref()
        {
            overlay::write_prior_trail(self.driver, &self.tab, &trail.done_labels());
        }
    }

    pub(super) fn resolve_only_impl(&mut self, step: &Step) -> ResolveReport {
        self.refresh_url();
        let mut ctx = StepCtx::default();
        let outcome = resolve::pre_snapshot_confirm_for(step, self.full_auto).map(Err).unwrap_or_else(|| {
            let snap = self.snapshot()?;
            let snap = self.scoped(step, &snap).map_or(snap, |s| s.1);
            resolve::resolve_with_mode(self.driver, &self.tab, &snap, step, self.picker, crate::pick::gate::Mode::AutoAccept, &self.policy, self.full_auto)
        });
        let mut rep = ResolveReport { run_id: self.run_id.clone(), tab: self.tab.clone(), shadow: self.mode() == crate::pick::gate::Mode::Shadow, accepted_ref: None, verdict: None, pick_timing: None, escalation: None };
        let h = match outcome {
            Ok(r) => {
                rep.accepted_ref = r.ref_id;
                rep.verdict = r.verdict;
                rep.pick_timing = r.timing;
                let probs = rep.verdict.as_ref().map(|v| v.probs.clone()).unwrap_or_default();
                Box::new(Halt { candidates: r.candidates, probs, picker: r.picker, ..Halt::new(Reason::ShadowHold, "resolve only; no action taken".to_string()) })
            }
            Err(h) => {
                rep.pick_timing = h.timing.clone();
                h
            }
        };
        ctx.candidates = h.candidates.clone();
        ctx.probs = h.probs.clone();
        rep.escalation = Some(self.packet(0, step, &h, &ctx));
        rep
    }
    pub(super) fn hydrate_trail_labels(&mut self, snap: &Snapshot) {
        if let Some(t) = self.trail.as_mut()
            && t.hydrate_from_snapshot(snap)
            && self.overlay
        {
            self.paint_current_trail(None, None);
        }
    }

    pub(super) fn resolve_with_stale_ref_recovery(
        &mut self,
        snap: &Snapshot,
        step: &Step,
        mode: crate::pick::gate::Mode,
    ) -> Result<resolve::Resolved, Box<Halt>> {
        match resolve::resolve_with_mode(self.driver, &self.tab, snap, step, self.picker, mode, &self.policy, self.full_auto) {
            Ok(r) => Ok(r),
            Err(h) if h.reason == Reason::NoCandidate && mode == crate::pick::gate::Mode::AutoAccept => {
                let Some(TargetSpec::Ref(r)) = step.target.as_ref() else { return Err(h); };
                let Some((role, name)) = self.trail.as_ref().and_then(|t| t.ref_labels.get(r).cloned()) else {
                    return Err(h);
                };
                let mut qstep = step.clone();
                qstep.target = Some(TargetSpec::Query {
                    text: name,
                    role: (!role.is_empty()).then_some(role),
                    within: None,
                });
                let fresh = act::snapshot(self.driver, &self.tab).map(|(s, _)| s).unwrap_or_else(|_| snap.clone());
                resolve::resolve_with_mode(self.driver, &self.tab, &fresh, &qstep, self.picker, mode, &self.policy, self.full_auto)
            }
            Err(h) => Err(h),
        }
    }

    pub(super) fn pulse_target_spotlight(&mut self, ref_id: Option<&str>, verb: Verb) {
        if !self.overlay || !overlay::panel::enabled() || !matches!(verb, Verb::Click | Verb::Fill | Verb::Select) {
            return;
        }
        let Some(r) = ref_id else { return };
        if let Some(rect) = overlay::fetch_rect(self.driver, &self.tab, r) {
            let status = self.trail.as_ref().map(|t| t.status.as_str()).unwrap_or("active");
            overlay::spotlight::paint_spotlight(self.driver, &self.tab, &rect, status, true);
        }
    }

    pub(super) fn is_human_gate_step(&self, step: &Step, h: &Halt) -> bool {
        let q = step.target.as_ref().and_then(TargetSpec::query_text);
        let w = step.target.as_ref().and_then(TargetSpec::within);
        q.is_some_and(|s| confirm::detect_human_gate(s).is_some())
            || w.is_some_and(|s| confirm::detect_human_gate(s).is_some())
            || h.detail.as_deref().is_some_and(|s| confirm::detect_human_gate(s).is_some())
            || h.would_pick.as_ref().and_then(|p| h.candidates.iter().find(|c| c.id == p.id))
                .is_some_and(|c| confirm::detect_human_gate(&c.name).is_some() || confirm::detect_human_gate(&c.ancestor).is_some())
    }

    pub(super) fn wait_inline_confirm(&mut self, trail_idx: usize, step: &Step, h: &Halt) -> bool {
        if self.full_auto || !self.overlay || !overlay::panel::enabled() || self.is_human_gate_step(step, h) {
            return false;
        }
        let label = self.trail.as_ref()
            .and_then(|t| t.steps.get(trail_idx))
            .map(|s| s.label.clone())
            .unwrap_or_else(|| overlay::format_step_label(step, None));
        let detail = h.detail.as_deref().unwrap_or("Confirm this action?");
        if !overlay::panel::prompt_confirm(&label, detail) {
            return false;
        }
        let deadline = Instant::now() + Duration::from_secs(120);
        while Instant::now() < deadline {
            if let Some(p) = overlay::panel::poll() {
                if let Some(fa) = p.full_auto {
                    self.full_auto = fa;
                    if fa {
                        let _ = overlay::panel::clear_pause(Some("Switched to Full Auto"));
                        return true;
                    }
                }
                if p.stopped || p.confirm_decision == Some(false) {
                    return false;
                }
                if p.confirm_decision == Some(true) {
                    return true;
                }
            }
            std::thread::sleep(Duration::from_millis(150));
        }
        false
    }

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
                self.url = Some(now.clone());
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

    pub(super) fn try_dismiss_extension_popup(&mut self) -> bool {
        act::dismiss_extension_popup(
            self.driver,
            &self.tab,
            self.desktop.as_ref(),
            self.web_window_id,
            self.foreground,
        )
    }

    fn try_label_click(&mut self, job: &Delivery<'_>, force: bool) -> Option<Readback> {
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

    fn resolve_new_tab(&mut self, job: &Delivery<'_>, before_url: Option<&str>, rb: &mut Readback) {
        if !rb.ok || rb.new_tabs == 0 || rb.user_stopped || rb.dialog.is_some() || rb.challenge.is_some() {
            return;
        }
        let children = act::list_child_tabs(self.driver, &self.tab);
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
                self.url = child.url.clone();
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

    pub(super) fn deliver_with_popup_retry(&mut self, job: &Delivery<'_>, before_url: Option<&str>) -> Readback {
        if let Some(mut rb) = self.try_label_click(job, false) {
            self.resolve_new_tab(job, before_url, &mut rb);
            return rb;
        }
        let mut rb = deliver::send(self.driver, &self.tab, job, before_url);
        if !rb.ok
            && rb.error.as_deref().is_some_and(session_env::is_extension_popup_err)
            && self.try_dismiss_extension_popup()
        {
            let mut rb2 = deliver::send(self.driver, &self.tab, job, before_url);
            if rb2.ok || rb2.user_stopped || rb2.dialog.is_some() || rb2.challenge.is_some() {
                self.resolve_new_tab(job, before_url, &mut rb2);
                return rb2;
            }
            let mut final_rb = self.try_label_click(job, true).unwrap_or(rb2);
            self.resolve_new_tab(job, before_url, &mut final_rb);
            return final_rb;
        }
        if !rb.ok
            && !rb.user_stopped
            && rb.dialog.is_none()
            && rb.challenge.is_none()
            && let Some(mut lrb) = self.try_label_click(job, true)
        {
            self.resolve_new_tab(job, before_url, &mut lrb);
            return lrb;
        }
        self.resolve_new_tab(job, before_url, &mut rb);
        rb
    }

    pub(super) fn snapshot(&mut self) -> Result<Snapshot, Box<Halt>> {
        let res = match act::snapshot(self.driver, &self.tab) {
            Ok(ok) => Ok(ok),
            Err(e) if session_env::is_extension_popup_err(&e) && self.try_dismiss_extension_popup() => {
                act::snapshot(self.driver, &self.tab)
            }
            Err(e) if super::is_transient_snapshot_err(&e) => {
                if self.retry_settle_ms > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(self.retry_settle_ms));
                }
                act::snapshot(self.driver, &self.tab)
            }
            Err(e) => Err(e),
        };
        let (s, raw) = res.map_err(|e| Box::new(Halt { page_text: Some(e), ..Halt::new(Reason::ToolError, "snapshot failed".to_string()) }))?;
        self.truncated = act::truncated(&raw);
        self.has_collapsed = act::has_collapsed(&raw);
        self.last_snap = Some(s.clone());
        Ok(s)
    }

    pub(super) fn scope_for<'s>(&self, step: &'s Step, full: &Snapshot) -> Option<Scope<'s>> {
        let has_within = |w: &str| full.elements.iter().any(|e| e.ancestor.to_lowercase().contains(&w.to_lowercase()));
        match step.target.as_ref()? {
            TargetSpec::Ref(r) if full.by_ref(r).is_none() => Some(Scope::Ref(r)),
            TargetSpec::Query { within: Some(w), .. } if self.truncated && !has_within(w) => Some(Scope::Find(w)),
            TargetSpec::Query { text, .. } if !full.contains_text(text) => Some(Scope::Find(text)),
            TargetSpec::Query { text, .. } if self.has_collapsed && !full.has_exact_name(text) => Some(Scope::Find(text)),
            _ => None,
        }
    }

    pub(super) fn scoped<'s>(&mut self, step: &'s Step, full: &Snapshot) -> Option<(Scope<'s>, Snapshot)> {
        let scope = self.scope_for(step, full)?;
        let merge_needed = matches!((&scope, step.target.as_ref()), (Scope::Find(t), Some(TargetSpec::Query { text, .. })) if t == text && full.contains_text(text) && self.has_collapsed);
        let found = act::scoped_snapshot(self.driver, &self.tab, &scope).filter(|s| !s.elements.is_empty())?;
        if merge_needed {
            let mut merged = full.clone();
            merged.merge_elements(found);
            Some((scope, merged))
        } else {
            Some((scope, found))
        }
    }

    pub(super) fn observe(&mut self, before: &Snapshot, scoped: Option<&(Scope<'_>, Snapshot)>, truncated: bool, urls: (Option<&str>, Option<&str>)) -> Result<(Snapshot, SnapshotDiff), Box<Halt>> {
        let mut after = self.snapshot()?;
        let mut d = diff::diff(before, &after, urls.0, urls.1);
        if d.is_empty()
            && truncated
            && let Some((scope, sb)) = scoped
            && let Some(sa) = act::scoped_snapshot(self.driver, &self.tab, scope)
        {
            let sd = diff::diff(sb, &sa, urls.0, urls.1);
            if !sd.is_empty() {
                d = sd;
                after.lines.extend(sa.lines);
            }
        }
        Ok((after, d))
    }

    pub(super) fn assert(&mut self, step: &Step, value: Option<&str>) -> Result<Outcome, Box<Halt>> {
        let expect = step.expect();
        match step.verb {
            Verb::Wait => {
                if expect.is_empty()
                    && let Some(raw) = value.map(str::trim)
                    && !raw.is_empty()
                    && raw.bytes().all(|b| b.is_ascii_digit())
                    && let Ok(ms) = raw.parse::<u64>()
                {
                    std::thread::sleep(std::time::Duration::from_millis(ms.min(5_000)));
                    return Ok(Outcome::Confirmed);
                }
                let text = expect.text.as_deref().or(value);
                let rb = act::wait_for(self.driver, &self.tab, text, expect.url.as_deref(), step.timeout());
                if rb.timed_out || !rb.ok {
                    let r = if rb.timed_out { Reason::Timeout } else { Reason::ToolError };
                    return Err(Box::new(Halt { page_text: rb.error, ..Halt::new(r, "wait failed".to_string()) }));
                }
                if let Some(u) = rb.url {
                    self.url = Some(u);
                }
                Ok(Outcome::Confirmed)
            }
            Verb::AssertUrl => {
                let want = expect.url.as_deref().or(value).unwrap_or_default().to_string();
                let now = self.url.clone().ok_or_else(|| halt(Reason::ToolError, "could not read url"))?;
                if diff::url_matches(&now, &want) {
                    Ok(Outcome::Confirmed)
                } else {
                    Err(Box::new(Halt::new(Reason::Contradicted, format!("url is {}", strip_url(&now)))))
                }
            }
            _ => {
                let snap = self.snapshot()?;
                let holds = match value {
                    Some(v) if expect.is_empty() => snap.contains_text(v),
                    _ => diff::expect_holds(&expect, &snap, self.url.as_deref()).unwrap_or(false),
                };
                if holds { Ok(Outcome::Confirmed) } else { Err(halt(Reason::Contradicted, "dom assertion failed")) }
            }
        }
    }
}
