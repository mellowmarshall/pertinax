use super::escalate::Reason;
use super::report::{self, ResolveReport, StepCtx, StepReport};
use super::resolve::Halt;
use super::retry;
use crate::browse::act::{Driver, Readback};
use crate::browse::overlay::{self, TrailState};
use crate::browse::snapshot::Snapshot;
use crate::desktop::gnome::GnomeDesktop;
use crate::dom::diff::{Outcome, SnapshotDiff};
use crate::grammar::step::{Step, TargetSpec};
use crate::handoff::packet::{self, HintEncoder, Packet, PacketInput};
use crate::ledger::record;
use crate::ledger::writer::Ledger;
use crate::pick::gate;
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
    pub(super) plan_goal: Option<String>,
    pub overlay_hold_ms: u64,
    pub(super) tab: String,
    url: Option<String>,
    last_known_url: Option<(String, String)>,
    opened: bool,
    truncated: bool,
    has_collapsed: bool,
    last_filled_search: bool,
    last_snap: Option<Snapshot>,
    pending_poll: Option<overlay::ControlPoll>,
    last_polled_focus: Option<bool>,
    watch_installed_for: Option<(String, String)>,
    cached_viewport_h: Option<f64>,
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
            plan_goal: None,
            overlay_hold_ms: 250,
            tab: String::new(),
            url: None,
            last_known_url: None,
            opened: false,
            truncated: false,
            has_collapsed: false,
            last_filled_search: false,
            last_snap: None,
            pending_poll: None,
            last_polled_focus: None,
            watch_installed_for: None,
            cached_viewport_h: None,
            trail: None,
            active_surface: surface::ActiveSurface::None,
        }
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
            if !confirmed_once
                && let Err(e) = &result
                && e.0.reason == Reason::ConfirmRequired
                && e.0.confirm_source != Some("extension_popup")
            {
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
                if !cfg!(test) && !self.tab.is_empty() {
                    crate::browse::activate::wait_dom_mutation(self.driver, &self.tab, self.retry_settle_ms);
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(self.retry_settle_ms));
                }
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

    pub fn resolve_only(&mut self, step: &Step) -> ResolveReport {
        self.resolve_only_impl(step)
    }
}

mod batch;
mod batch_pick;
mod confirm_gate;
mod control;
mod dom_fallback;
mod execute;
mod popup;
pub(crate) mod recover;
mod scope;
mod session;
mod settle;
mod step_loop;
pub mod surface;
mod takeover;
mod trail;
mod visual_step;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_visual;
