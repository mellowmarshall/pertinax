use super::escalate::{self, Reason};
use super::report::{self, ResolveReport, RunReport, StepCtx, StepReport};
use super::resolve::{self, Halt};
use super::deliver::{self, Delivery};
use super::retry;
use crate::browse::act::{self, Driver, Readback, Scope};
use crate::browse::activate::Activation;
use crate::browse::overlay;
use crate::browse::snapshot::Snapshot;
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
use std::time::Instant;

pub struct Engine<'a> {
    pub driver: &'a mut dyn Driver,
    pub picker: &'a mut dyn Picker,
    pub hints: &'a dyn HintEncoder,
    pub ledger: Option<&'a mut Ledger>,
    pub run_id: String,
    pub allow_origins: Vec<String>,
    pub auto_accept: bool,
    pub policy: Policy,
    pub visual: Option<&'a mut dyn VisualTier>,
    pub max_retries: u8,
    pub retry_settle_ms: u64,
    pub overlay: bool,
    pub foreground: bool,
    pub brain_summary: Option<String>,
    pub overlay_hold_ms: u64,
    tab: String,
    url: Option<String>,
    opened: bool,
    truncated: bool,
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
        Engine { driver, picker, hints, ledger, run_id: new_run_id(), allow_origins: Vec::new(), auto_accept: false, policy, visual: None, max_retries: 0, retry_settle_ms: retry::SETTLE_MS, overlay: false, foreground: false, brain_summary: None, overlay_hold_ms: 250, tab: String::new(), url: None, opened: false, truncated: false }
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
        self.overlay_hold_ms = plan.overlay_hold();
        match (&plan.tab, &plan.url) {
            (Some(t), _) => {
                self.tab = t.clone();
                self.url = act::current_url(self.driver, t);
                Ok(())
            }
            (None, Some(u)) => {
                let (tab, url) = act::open_tab_opts(self.driver, u, &self.allow_origins, self.foreground)?;
                self.tab = tab;
                self.opened = true;
                self.url = Some(url);
                Ok(())
            }
            (None, None) => Err("plan needs `url` or `tab`".into()),
        }
    }

    pub fn mode(&self) -> Mode {
        gate::mode_for(self.auto_accept, self.url.as_deref(), &self.allow_origins)
    }

    fn refresh_url(&mut self) {
        self.url = act::current_url(self.driver, &self.tab);
    }

    pub fn run(&mut self, plan: &Plan) -> RunReport {
        let mut report = RunReport { run_id: self.run_id.clone(), tab: None, mode: Mode::Shadow, completed: 0, halted_at: None, steps: Vec::new(), ledger: None, error: None };
        if let Err(e) = self.attach(plan) {
            report.error = Some(crate::ledger::redact::scrub_urls(&e));
            return report;
        }
        report.tab = Some(self.tab.clone());
        report.mode = self.mode();
        for (i, step) in plan.steps.iter().enumerate() {
            let s = self.step(i, step);
            let halted = s.escalation.is_some();
            report.steps.push(s);
            if halted {
                report.halted_at = Some(i);
                break;
            }
            report.completed += 1;
        }
        report.ledger = self.ledger.as_ref().map(|l| l.path.display().to_string());
        report
    }

    pub fn step(&mut self, index: usize, step: &Step) -> StepReport {
        let t0 = Instant::now();
        let mut attempt = 0u8;
        let (mut ctx, result) = loop {
            self.refresh_url();
            let mut ctx = StepCtx { pre_url: self.url.clone(), mode: Some(self.mode()), bundle_id: self.policy.bundle_id.clone(), ..StepCtx::default() };
            let result = self.execute(step, &mut ctx);
            let result = self.visual_fallback(step, result, &mut ctx);
            let retry = match &result {
                Err(e) => retry::should_retry(e.0.reason, &e.0, self.mode(), attempt, self.max_retries),
                Ok(_) => false,
            };
            if !retry {
                break (ctx, result);
            }
            attempt = attempt.saturating_add(1);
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
                    overlay::paint_step(self.driver, &self.tab, step, &ctx, "visual", None, None, self.brain_summary.as_deref(), secret.as_deref(), self.overlay_hold_ms);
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
                if self.overlay {
                    let st = match h.reason {
                        Reason::ConfirmRequired => "confirm",
                        Reason::ShadowHold => "held",
                        _ => "escalated",
                    };
                    overlay::paint_step(self.driver, &self.tab, step, &ctx, st, h.would_pick.as_ref().map(|p| p.id.as_str()), h.detail.as_deref(), self.brain_summary.as_deref(), secret.as_deref(), self.overlay_hold_ms);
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

    fn packet(&self, index: usize, step: &Step, h: &Halt, ctx: &StepCtx) -> Packet {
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

    fn snapshot(&mut self) -> Result<Snapshot, Box<Halt>> {
        let res = match act::snapshot(self.driver, &self.tab) {
            Ok(ok) => Ok(ok),
            Err(e) if is_transient_snapshot_err(&e) => {
                if self.retry_settle_ms > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(self.retry_settle_ms));
                }
                act::snapshot(self.driver, &self.tab)
            }
            Err(e) => Err(e),
        };
        let (s, raw) = res.map_err(|e| Box::new(Halt { page_text: Some(e), ..Halt::new(Reason::ToolError, "snapshot failed".to_string()) }))?;
        self.truncated = act::truncated(&raw);
        Ok(s)
    }

    fn scope_for<'s>(&self, step: &'s Step, full: &Snapshot) -> Option<Scope<'s>> {
        let has_within = |w: &str| full.elements.iter().any(|e| e.ancestor.to_lowercase().contains(&w.to_lowercase()));
        match step.target.as_ref()? {
            TargetSpec::Ref(r) if full.by_ref(r).is_none() => Some(Scope::Ref(r)),
            TargetSpec::Query { within: Some(w), .. } if self.truncated && !has_within(w) => Some(Scope::Find(w)),
            TargetSpec::Query { text, .. } if !full.contains_text(text) => Some(Scope::Find(text)),
            _ => None,
        }
    }

    fn scoped<'s>(&mut self, step: &'s Step, full: &Snapshot) -> Option<(Scope<'s>, Snapshot)> {
        let scope = self.scope_for(step, full)?;
        act::scoped_snapshot(self.driver, &self.tab, &scope).filter(|s| !s.elements.is_empty()).map(|s| (scope, s))
    }

    fn observe(&mut self, before: &Snapshot, scoped: Option<&(Scope<'_>, Snapshot)>, truncated: bool, urls: (Option<&str>, Option<&str>)) -> Result<(Snapshot, SnapshotDiff), Box<Halt>> {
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

    fn execute(&mut self, step: &Step, ctx: &mut StepCtx) -> Result<StepOk, StepErr> {
        let bare = |h: Box<Halt>| Box::new((h, None, None));
        if let Some(h) = resolve::pre_snapshot_confirm(step) {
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
        let truncated = self.truncated;
        let mode = self.mode();
        let scoped = self.scoped(step, &before);
        let resolved = resolve::resolve(self.driver, &self.tab, scoped.as_ref().map_or(&before, |s| &s.1), step, self.picker, mode, &self.policy).map_err(bare)?;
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
        if self.overlay {
            let secret = report::sensitive_value(step);
            overlay::paint_step(self.driver, &self.tab, step, ctx, "picked", resolved.ref_id.as_deref(), None, self.brain_summary.as_deref(), secret.as_deref(), self.overlay_hold_ms);
        }
        let before_url = self.url.clone();
        let role = resolved.ref_id.as_deref().and_then(|r| ctx.candidates.iter().find(|c| c.id == r)).map(|c| c.role.clone()).unwrap_or_default();
        let probe = deliver::probe_for(self.driver, &self.tab, step.verb, resolved.ref_id.as_deref(), &role);
        let job = Delivery { verb: step.verb, ref_id: resolved.ref_id.as_deref(), value: value.as_deref(), role: &role, probe, timeout_ms: step.timeout(), expect_url: expect.url.as_deref() };
        let mut rb = deliver::send(self.driver, &self.tab, &job, before_url.as_deref());
        if let Some(r) = escalate::from_readback(&rb) {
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
        let mut after_url = self.url.clone();
        let cross_origin = before_url.as_deref().and_then(origin) != after_url.as_deref().and_then(origin);
        if rb.url_changed && expect.url.is_none() && (step.verb != Verb::Click || cross_origin) {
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
            if expect.url.is_none() && before_url.as_deref().and_then(origin) != origin(&now) {
                return Err(Box::new((halt(Reason::UnexpectedNav, &format!("navigated to {}", strip_url(&now))), Some(rb), Some(d))));
            }
            after_url = Some(now);
        }
        let before_held = diff::expect_holds(&expect, &before, before_url.as_deref()) == Some(true);
        let mut outcome = diff::classify_with_before(step.verb, &expect, before_held, &d, &rb, &after, after_url.as_deref());
        if outcome == Outcome::NoEffect
            && d.is_empty()
            && !rb.url_changed
            && let Some(act) = deliver::redeliver(self.driver, &self.tab, &job, &rb)
        {
            match act {
                Activation::NotActionable => {}
                Activation::Error(e) => {
                    rb.activation = Some("dom_fallback");
                    let h = Halt { page_text: Some(e), ..Halt::new(Reason::ToolError, "dom fallback failed; not retried".to_string()) };
                    return Err(Box::new((Box::new(h), Some(rb), Some(d))));
                }
                Activation::Dialog(t) => {
                    rb.activation = Some("dom_fallback");
                    rb.dialog = Some(t.clone());
                    let h = Halt { page_text: Some(t), ..Halt::new(Reason::JsDialog, "dom fallback opened a dialog".to_string()) };
                    return Err(Box::new((Box::new(h), Some(rb), Some(d))));
                }
                Activation::Done => {
                    rb.activation = Some("dom_fallback");
                    self.refresh_url();
                    let now = self.url.clone();
                    if expect.url.is_none() && before_url.as_deref().and_then(origin) != now.as_deref().and_then(origin) {
                        let to = now.as_deref().map(strip_url).unwrap_or_default();
                        return Err(Box::new((halt(Reason::UnexpectedNav, &format!("navigated to {to}")), Some(rb), None)));
                    }
                    (after, d) = self.observe(&before, scoped.as_ref(), truncated, (before_url.as_deref(), now.as_deref())).map_err(|h| Box::new((h, Some(rb.clone()), None)))?;
                    rb.url_changed = d.url_changed;
                    outcome = diff::classify_with_before(step.verb, &expect, before_held, &d, &rb, &after, now.as_deref());
                }
            }
        }
        match outcome {
            Outcome::NoEffect => Err(Box::new((halt(Reason::NoEffect, "no dom, url or readback change"), Some(rb), Some(d)))),
            Outcome::Contradicted => Err(Box::new((halt(Reason::Contradicted, "page changed but expectation failed"), Some(rb), Some(d)))),
            o => Ok((o, resolved.ref_id, Some(rb), Some(d))),
        }
    }

    pub fn resolve_only(&mut self, step: &Step) -> ResolveReport {
        self.refresh_url();
        let mut ctx = StepCtx::default();
        let outcome = resolve::pre_snapshot_confirm(step).map(Err).unwrap_or_else(|| {
            let snap = self.snapshot()?;
            let snap = self.scoped(step, &snap).map_or(snap, |s| s.1);
            resolve::resolve(self.driver, &self.tab, &snap, step, self.picker, Mode::AutoAccept, &self.policy)
        });
        let mut rep = ResolveReport { run_id: self.run_id.clone(), tab: self.tab.clone(), shadow: self.mode() == Mode::Shadow, accepted_ref: None, verdict: None, pick_timing: None, escalation: None };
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

    fn assert(&mut self, step: &Step, value: Option<&str>) -> Result<Outcome, Box<Halt>> {
        let expect = step.expect();
        match step.verb {
            Verb::Wait => {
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

mod visual_step;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod tests_visual;
