use super::deliver::{self, Delivery};
use super::escalate::{self, Reason};
use super::report::{self, ResolveReport, RunReport, StepCtx, StepReport};
use super::resolve::{self, Halt};
use super::retry;
use crate::browse::act::{self, Driver, Readback};
use crate::browse::overlay::{self, TrailState};
use crate::browse::snapshot::Snapshot;
use crate::desktop::gnome::GnomeDesktop;
use crate::dom::diff::{self, Outcome, SnapshotDiff};
use crate::grammar::step::{Plan, Step, TargetSpec, Verb};
use crate::handoff::packet::{self, HintEncoder, Packet, PacketInput};
use crate::ledger::record;
use crate::ledger::redact::{origin, strip_url};
use crate::ledger::writer::Ledger;
use crate::pick::gate::{self, Mode};
use crate::pick::policy::Policy;
use crate::pick::wire::Picker;
use crate::visual::VisualTier;
use trail::TrailSession;
use std::time::Instant;

pub struct Engine<'a> {
    pub driver: &'a mut dyn Driver,
    pub picker: &'a mut dyn Picker,
    pub hints: &'a dyn HintEncoder,
    pub ledger: Option<&'a mut Ledger>,
    pub run_id: String,
    pub allow_origins: Vec<String>,
    pub auto_accept: bool,
    pub full_auto: bool,
    pub policy: Policy,
    pub visual: Option<&'a mut dyn VisualTier>,
    pub desktop: Option<GnomeDesktop>,
    pub web_window_id: Option<u64>,
    pub max_retries: u8,
    pub retry_settle_ms: u64,
    pub overlay: bool,
    pub foreground: bool,
    pub natural_input: bool,
    pub brain_summary: Option<String>,
    pub overlay_hold_ms: u64,
    pub(super) tab: String,
    url: Option<String>,
    opened: bool,
    truncated: bool,
    has_collapsed: bool,
    last_filled_search: bool,
    last_snap: Option<Snapshot>,
    pending_poll: Option<overlay::ControlPoll>,
    trail: Option<TrailSession>,
    pub(super) active_surface: surface::ActiveSurface,
}

type StepOk = (Outcome, Option<String>, Option<Readback>, Option<SnapshotDiff>);
type StepErr = Box<(Box<Halt>, Option<Readback>, Option<SnapshotDiff>)>;

fn halt(reason: Reason, detail: &str) -> Box<Halt> {
    Box::new(Halt::new(reason, detail.to_string()))
}

fn is_transient_snapshot_err(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    !lower.contains("no tab") && !lower.contains("tab not found") && !lower.contains("closed")
}

pub fn new_run_id() -> String {
    format!("r{:x}{:04x}", record::now_ms(), std::process::id() & 0xffff)
}

impl<'a> Engine<'a> {
    pub fn new(driver: &'a mut dyn Driver, picker: &'a mut dyn Picker, hints: &'a dyn HintEncoder, ledger: Option<&'a mut Ledger>, policy: Policy) -> Engine<'a> {
        Engine {
            driver,
            picker,
            hints,
            ledger,
            run_id: new_run_id(),
            allow_origins: Vec::new(),
            auto_accept: false,
            full_auto: false,
            policy,
            visual: None,
            desktop: None,
            web_window_id: None,
            max_retries: 0,
            retry_settle_ms: retry::SETTLE_MS,
            overlay: false,
            foreground: false, natural_input: false,
            brain_summary: None,
            overlay_hold_ms: 250,
            tab: String::new(),
            url: None,
            opened: false,
            truncated: false,
            has_collapsed: false,
            last_filled_search: false,
            last_snap: None,
            pending_poll: None,
            trail: None,
            active_surface: surface::ActiveSurface::None,
        }
    }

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
        self.overlay_hold_ms = plan.overlay_hold(); self.send_plan_goal(plan);
        match (&plan.tab, &plan.url, &plan.app) {
            (Some(t), _, _) => {
                self.tab = t.clone();
                self.url = act::current_url(self.driver, t);
                self.active_surface = surface::ActiveSurface::Web;
                self.raise_web_window();
                Ok(())
            }
            (None, Some(u), _) => {
                let (tab, url) = self.open_and_raise_web(u)?;
                self.tab = tab;
                self.opened = true;
                self.url = Some(url);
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

    fn refresh_url(&mut self) {
        self.url = act::current_url(self.driver, &self.tab);
    }

    pub fn run(&mut self, plan: &Plan) -> RunReport {
        let mut report = RunReport { run_id: self.run_id.clone(), tab: None, mode: Mode::Shadow, completed: 0, halted_at: None, steps: Vec::new(), ledger: None, error: None, user_steer: None };
        if let Err(e) = self.attach(plan) {
            report.error = Some(crate::ledger::redact::scrub_urls(&e));
            return report;
        }
        report.tab = (!self.tab.is_empty()).then(|| self.tab.clone());
        report.mode = self.mode();
        self.run_steps(plan, &mut report);
        if !self.tab.is_empty() { report.tab = Some(self.tab.clone()); }
        if report.mode == Mode::Shadow { report.mode = self.mode(); }
        report.ledger = self.ledger.as_ref().map(|l| l.path.display().to_string());
        report
    }

    pub(super) fn step_at(&mut self, index: usize, trail_idx: usize, step: &Step) -> StepReport {
        let t0 = Instant::now();
        let mut attempt = 0u8;
        let mut confirmed_once = false;
        let mut confirm_declined = false;
        let (mut ctx, result) = loop {
            self.refresh_url();
            let mut ctx = StepCtx { pre_url: self.url.clone(), mode: Some(self.mode()), bundle_id: self.policy.bundle_id.clone(), surface: Some("web_dom"), ..StepCtx::default() };
            let cur_step = if confirmed_once { let mut s = step.clone(); s.confirmed = true; std::borrow::Cow::Owned(s) } else { std::borrow::Cow::Borrowed(step) };
            let result = self.execute(&cur_step, &mut ctx);
            let result = self.visual_fallback(&cur_step, result, &mut ctx);
            if !confirmed_once && let Err(e) = &result && e.0.reason == Reason::ConfirmRequired {
                match self.wait_inline_confirm(trail_idx, &cur_step, &e.0) {
                    confirm_gate::ConfirmOutcome::Approved => { confirmed_once = true; continue; }
                    confirm_gate::ConfirmOutcome::Declined => confirm_declined = true,
                    confirm_gate::ConfirmOutcome::NotPrompted => {}
                }
            }
            let retry = match &result {
                Err(e) => retry::within_budget(t0.elapsed().as_millis() as u64, step.timeout()) && retry::should_retry(e.0.reason, &e.0, self.mode(), attempt, self.max_retries),
                Ok(_) => false,
            };
            if !retry {
                break (ctx, result);
            }
            attempt = attempt.saturating_add(1);
            if let Err(e) = &result {
                self.paint_internal_retry(trail_idx, e.0.reason);
            }
            if self.retry_settle_ms > 0 {
                std::thread::sleep(std::time::Duration::from_millis(self.retry_settle_ms));
            }
        };
        let mut rep = StepReport {
            index,
            verb: step.verb.as_str(),
            outcome: None,
            accepted_ref: None,
            picker: None,
            top_p: None,
            margin: None,
            pick_timing: None,
            readback: None,
            diff: None,
            escalation: None,
            latency_ms: t0.elapsed().as_millis() as u64,
            ledger_error: None,
            visual: None,
            attempts: (attempt > 0).then_some(attempt as usize + 1),
        };
        let secret = report::sensitive_value(step);
        let reason = match result {
            Ok((outcome, r, rb, d)) => {
                rep.outcome = Some(outcome);
                rep.accepted_ref = r;
                rep.readback = rb;
                rep.diff = d;
                if self.overlay && ctx.visual.is_some() {
                    if let Some(t) = self.trail.as_mut() {
                        t.status = "visual".into();
                        t.llm_text = Some("handled by Dexter visual tier".into());
                        t.set_active(trail_idx, TrailState::Done);
                    }
                    self.paint_current_trail(None, None);
                }
                None
            }
            Err(e) => {
                let (h, rb, d) = *e;
                rep.readback = rb;
                rep.diff = d;
                if ctx.candidates.is_empty() {
                    ctx.candidates = h.candidates.clone();
                    ctx.probs = h.probs.clone();
                }
                if !h.picker.is_empty() {
                    ctx.picker = h.picker.clone();
                }
                if h.timing.is_some() {
                    ctx.timing = h.timing.clone();
                }
                if h.response.is_some() {
                    ctx.response = h.response.clone();
                }
                ctx.confirm_source = h.confirm_source;
                ctx.top_p = h.would_pick.as_ref().map(|p| p.p);
                ctx.margin = h.would_pick.as_ref().map(|p| p.margin);
                ctx.would_pick = h.would_pick.as_ref().map(|p| p.id.clone());
                if confirm_declined && h.reason == Reason::ConfirmRequired {
                    self.paint_escalation(trail_idx, Reason::LowScore, Some("Declined. The assistant is choosing another way."), ctx.would_pick.as_deref(), ctx.top_p, secret.as_deref());
                } else {
                    self.paint_escalation(trail_idx, h.reason, h.detail.as_deref(), ctx.would_pick.as_deref(), ctx.top_p, secret.as_deref());
                }
                rep.escalation = Some(self.packet(index, step, &h, &ctx));
                Some(h.reason)
            }
        };
        rep.picker = (!ctx.picker.is_empty()).then(|| ctx.picker.clone());
        rep.top_p = ctx.top_p;
        rep.margin = ctx.margin;
        rep.pick_timing = ctx.timing.clone();
        rep.visual = ctx.visual.clone();
        if let Some(v) = secret {
            report::scrub(&mut rep, &v);
        }
        let text_ok = ctx.pre_url.as_deref().is_some_and(|u| gate::origin_allowed(u, &self.allow_origins));
        let rec = report::record(&self.run_id, step, &rep, reason, &ctx, text_ok);
        if let Some(l) = self.ledger.as_deref_mut()
            && let Err(e) = l.append(&rec)
        {
            rep.ledger_error = Some(e.to_string());
        }
        rep
    }

    pub(super) fn packet(&self, index: usize, step: &Step, h: &Halt, ctx: &StepCtx) -> Packet {
        let target = step.target.as_ref();
        packet::build(
            PacketInput {
                run_id: &self.run_id,
                step_index: index,
                reason: h.reason,
                verb: step.verb.as_str(),
                query: target.and_then(TargetSpec::query_text),
                within: target.and_then(TargetSpec::within),
                detail: h.detail.clone(),
                page_text: h.page_text.as_deref(),
                url: self.url.as_deref(),
                tab: &self.tab,
                candidates: &ctx.candidates,
                probs: &ctx.probs,
                would_pick: h.would_pick.clone(),
                opaque: &h.opaque,
            },
            self.hints,
        )
    }

    fn execute(&mut self, step: &Step, ctx: &mut StepCtx) -> Result<StepOk, StepErr> {
        let bare = |h: Box<Halt>| Box::new((h, None, None));
        let allow_targetless_search = resolve::resolve_targetless_search_enter(self.driver, &self.tab, step, self.last_filled_search);
        if !allow_targetless_search
            && let Some(h) = resolve::pre_snapshot_confirm_for(step, self.full_auto)
        {
            return Err(bare(h));
        }
        let value = step.value.as_ref().and_then(|v| v.resolve());
        if step.verb.needs_value() && value.is_none() {
            let detail = match &step.value {
                Some(v) => format!("{} value unavailable", v.class()),
                None => "step has no value".into(),
            };
            return Err(bare(Box::new(Halt::new(Reason::NeedsValue, detail))));
        }
        let expect = step.expect();
        if step.verb.is_assertion() {
            return self.assert(step, value.as_deref()).map(|o| (o, None, None, None)).map_err(bare);
        }
        let before = self.snapshot().map_err(bare)?;
        self.hydrate_trail_labels(&before);
        let truncated = self.truncated;
        let has_collapsed = self.has_collapsed;
        let mode = self.mode();
        let scoped = self.scoped(step, &before);
        let initial_snap = scoped.as_ref().map_or(&before, |s| &s.1);
        let resolved = match self.resolve_with_stale_ref_recovery(initial_snap, step, mode) {
            Ok(r) => r,
            Err(h) if has_collapsed && h.reason == Reason::NoCandidate => {
                if let Some(full_uncollapsed) = act::uncollapsed_snapshot(self.driver, &self.tab) {
                    match self.resolve_with_stale_ref_recovery(&full_uncollapsed, step, mode) {
                        Ok(r) => r,
                        Err(h2) => {
                            if step.verb == Verb::Click
                                && mode == Mode::AutoAccept
                                && matches!(h2.reason, Reason::NoCandidate | Reason::LowScore)
                                && let Some(TargetSpec::Query { text, within, .. }) = step.target.as_ref()
                                && let Some(res) = self.try_dom_click_fallback(step, text, within.as_deref(), &before, scoped.as_ref(), truncated, &expect, ctx)
                            {
                                return res;
                            }
                            return Err(bare(h2));
                        }
                    }
                } else {
                    if step.verb == Verb::Click
                        && mode == Mode::AutoAccept
                        && let Some(TargetSpec::Query { text, within, .. }) = step.target.as_ref()
                        && let Some(res) = self.try_dom_click_fallback(step, text, within.as_deref(), &before, scoped.as_ref(), truncated, &expect, ctx)
                    {
                        return res;
                    }
                    return Err(bare(h));
                }
            }
            Err(h) => {
                if step.verb == Verb::Click
                    && mode == Mode::AutoAccept
                    && matches!(h.reason, Reason::NoCandidate | Reason::LowScore)
                    && let Some(TargetSpec::Query { text, within, .. }) = step.target.as_ref()
                    && let Some(res) = self.try_dom_click_fallback(step, text, within.as_deref(), &before, scoped.as_ref(), truncated, &expect, ctx)
                {
                    return res;
                }
                return Err(bare(h));
            }
        };
        ctx.candidates = resolved.candidates;
        ctx.picker = resolved.picker;
        ctx.timing = resolved.timing;
        ctx.response = resolved.response;
        ctx.auto_accepted = resolved.verdict.is_some();
        if let Some(v) = &resolved.verdict {
            ctx.probs = v.probs.clone();
            ctx.top_p = v.would_pick.as_ref().map(|p| p.p);
            ctx.margin = v.would_pick.as_ref().map(|p| p.margin);
            ctx.would_pick = v.would_pick.as_ref().map(|p| p.id.clone());
        }
        let picked = resolved.ref_id.as_deref().and_then(|r| ctx.candidates.iter().find(|c| c.id == r));
        let role = picked.map(|c| c.role.clone()).unwrap_or_default();
        if let (Some(TargetSpec::Ref(_)), Some(c)) = (step.target.as_ref(), picked) { self.rename_active_trail(&c.name, step.verb); }
        if self.overlay {
            self.paint_current_trail(resolved.ref_id.as_deref(), ctx.top_p);
            if self.overlay_hold_ms > 0
                && let Some(p) = self.hold_with_controls(self.overlay_hold_ms)
            {
                self.pending_poll = Some(p);
            }
        }
        let before_url = self.url.clone();
        if self.overlay {
            self.glide_mouse_to_ref(resolved.ref_id.as_deref());
            self.pulse_target_spotlight(resolved.ref_id.as_deref(), step.verb);
            overlay::set_acting(self.driver, &self.tab, true);
        }
        let probe = deliver::probe_for(self.driver, &self.tab, step.verb, resolved.ref_id.as_deref(), &role);
        let job = Delivery { verb: step.verb, ref_id: resolved.ref_id.as_deref(), value: value.as_deref(), role: &role, probe, timeout_ms: step.timeout(), expect_url: expect.url.as_deref(), natural: self.natural_input };
        let mut rb = self.deliver_with_popup_retry(&job, before_url.as_deref());
        if let Some(r) = escalate::from_readback(&rb) {
            if self.overlay {
                overlay::set_acting(self.driver, &self.tab, false);
            }
            self.last_filled_search = false;
            let page = rb.error.clone().or(rb.dialog.clone()).or(rb.challenge.clone());
            let h = Halt { page_text: page, ..Halt::new(r, format!("browse readback: {}", r.as_str())) };
            return Err(Box::new((Box::new(h), Some(rb), None)));
        }
        if rb.url.is_none() && rb.dialog.is_none() {
            rb.url = act::current_url(self.driver, &self.tab);
            rb.url_changed |= matches!((before_url.as_deref(), rb.url.as_deref()), (Some(b), Some(a)) if a != b);
        }
        if let Some(u) = &rb.url {
            self.url = Some(u.clone());
        }
        deliver::check_fill(self.driver, &self.tab, &job, &mut rb);
        if self.overlay {
            overlay::set_acting(self.driver, &self.tab, false);
        }
        let mut after_url = self.url.clone();
        let cross_origin = before_url.as_deref().and_then(origin) != after_url.as_deref().and_then(origin);
        if rb.url_changed && expect.url.is_none() && (!(step.verb == Verb::Click || (step.verb == Verb::Press && self.last_filled_search)) || (cross_origin && !self.click_nav_allowed(step.verb, before_url.as_deref(), after_url.as_deref()))) {
            self.last_filled_search = false;
            let to = after_url.as_deref().map(strip_url).unwrap_or_default();
            return Err(Box::new((Box::new(Halt::new(Reason::UnexpectedNav, format!("navigated to {to}"))), Some(rb), None)));
        }
        let (mut after, mut d) = self.observe(&before, scoped.as_ref(), truncated, (before_url.as_deref(), after_url.as_deref())).map_err(|h| Box::new((h, Some(rb.clone()), None)))?;
        let recheck = match expect.url.as_deref() {
            Some(w) => !after_url.as_deref().is_some_and(|u| diff::url_matches(u, w)),
            None => rb.activation == Some("dom_direct"),
        };
        if recheck
            && let Some(now) = act::current_url(self.driver, &self.tab)
            && after_url.as_deref() != Some(now.as_str())
        {
            d.url_changed = before_url.as_deref() != Some(now.as_str());
            rb.url_changed |= d.url_changed;
            rb.url = Some(now.clone());
            self.url = Some(now.clone());
            if expect.url.is_none() && before_url.as_deref().and_then(origin) != origin(&now) && !self.click_nav_allowed(step.verb, before_url.as_deref(), Some(&now)) {
                self.last_filled_search = false;
                return Err(Box::new((halt(Reason::UnexpectedNav, &format!("navigated to {}", strip_url(&now))), Some(rb), Some(d))));
            }
            after_url = Some(now);
        }
        let before_held = diff::expect_holds(&expect, &before, before_url.as_deref()) == Some(true);
        let mut outcome = diff::classify_with_before(step.verb, &expect, before_held, &d, &rb, &after, after_url.as_deref());
        if let Err(h) = self.settle_async_effect(step, &before, scoped.as_ref(), truncated, before_url.as_deref(), before_held, &mut rb, &mut after, &mut d, &mut outcome) {
            self.last_filled_search = false;
            return Err(Box::new((h, Some(rb), Some(d))));
        }
        if let Err(h) = self.recover_no_effect(step, &job, &before, scoped.as_ref(), truncated, before_url.as_deref(), before_held, &mut rb, &mut after, &mut d, &mut outcome) {
            self.last_filled_search = false;
            return Err(Box::new((h, Some(rb), Some(d))));
        }
        match outcome {
            Outcome::NoEffect => {
                self.last_filled_search = false;
                Err(Box::new((halt(Reason::NoEffect, "no dom, url or readback change"), Some(rb), Some(d))))
            }
            Outcome::Contradicted => {
                self.last_filled_search = false;
                Err(Box::new((halt(Reason::Contradicted, "page changed but expectation failed"), Some(rb), Some(d))))
            }
            o => {
                self.last_filled_search = step.verb == Verb::Fill
                    && !rb.url_changed
                    && resolve::is_search_fill(self.driver, &self.tab, step, resolved.ref_id.as_deref(), &ctx.candidates);
                Ok((o, resolved.ref_id, Some(rb), Some(d)))
            }
        }
    }

    pub fn resolve_only(&mut self, step: &Step) -> ResolveReport {
        self.resolve_only_impl(step)
    }
}

mod batch;
mod confirm_gate;
mod control;
mod dom_fallback;
mod recover;
mod scope;
pub mod surface;
mod takeover;
mod trail;
mod visual_step;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_visual;
