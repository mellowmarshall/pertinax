use crate::run::deliver::{self, Delivery};
use crate::run::escalate::{self, Reason};
use super::report::StepCtx;
use crate::run::resolve::{self, Halt};
use super::{Engine, StepErr, StepOk, halt};
use crate::browse::act;
use crate::browse::overlay;
use crate::dom::diff::{self, Outcome};
use crate::grammar::step::{Step, TargetSpec, Verb};
use crate::ledger::redact::{origin, strip_url};
use std::time::Instant;

impl Engine<'_> {
    pub(super) fn execute(&mut self, step: &Step, ctx: &mut StepCtx) -> Result<StepOk, StepErr> {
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
        let t_snap = Instant::now();
        let before = self.snapshot().map_err(bare)?;
        if ctx.pre_url.is_none() && self.url.is_some() {
            ctx.pre_url = self.url.clone();
            ctx.mode = Some(self.mode());
        }
        ctx.snap_ms = Some(t_snap.elapsed().as_millis() as u64);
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
                            if matches!(h2.reason, Reason::NoCandidate | Reason::LowScore)
                                && let Some(res) = self.try_query_click_fallback(step, mode, &before, scoped.as_ref(), truncated, &expect, ctx)
                            {
                                return res;
                            }
                            return Err(bare(h2));
                        }
                    }
                } else {
                    if matches!(h.reason, Reason::NoCandidate | Reason::LowScore)
                        && let Some(res) = self.try_query_click_fallback(step, mode, &before, scoped.as_ref(), truncated, &expect, ctx)
                    {
                        return res;
                    }
                    return Err(bare(h));
                }
            }
            Err(h) => {
                if matches!(h.reason, Reason::NoCandidate | Reason::LowScore)
                    && let Some(res) = self.try_query_click_fallback(step, mode, &before, scoped.as_ref(), truncated, &expect, ctx)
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
        if let (Some(TargetSpec::Ref(_)), Some(c)) = (step.target.as_ref(), picked) {
            self.rename_active_trail(&c.name, step.verb);
        }
        let t_probe = Instant::now();
        let probe = match self.probe_click_or_fallback(step, mode, resolved.ref_id.as_deref(), &role, &before, scoped.as_ref(), truncated, &expect, ctx) {
            Ok(p) => p,
            Err(res) => return *res,
        };
        ctx.probe_ms = Some(t_probe.elapsed().as_millis() as u64);
        let will_pulse = self.overlay && overlay::panel::enabled() && resolved.ref_id.is_some() && matches!(step.verb, Verb::Click | Verb::Fill | Verb::Select);
        if self.overlay {
            self.paint_current_trail_opts(resolved.ref_id.as_deref(), ctx.top_p, !will_pulse);
            if self.overlay_hold_ms > 0
                && let Some(p) = self.hold_with_controls(self.overlay_hold_ms)
            {
                self.pending_poll = Some(p);
            }
        }
        let before_url = self.url.clone();
        if self.overlay {
            self.glide_mouse_to_ref(resolved.ref_id.as_deref());
            if !self.pulse_target_spotlight(resolved.ref_id.as_deref(), step.verb, true) {
                overlay::set_acting(self.driver, &self.tab, true);
            }
        }
        let t_act = Instant::now();
        let job = Delivery { verb: step.verb, ref_id: resolved.ref_id.as_deref(), value: value.as_deref(), role: &role, probe, timeout_ms: step.timeout(), expect_url: expect.url.as_deref(), natural: self.natural_input };
        let mut rb = self.deliver_with_popup_retry(&job, before_url.as_deref());
        ctx.act_ms = Some(t_act.elapsed().as_millis() as u64);
        if let Some(r) = escalate::from_readback(&rb) {
            if self.overlay && rb.activation != Some("dom_direct") {
                overlay::set_acting(self.driver, &self.tab, false);
            }
            return self.readback_err_or_fallback(step, mode, r, rb, &before, scoped.as_ref(), truncated, &expect, ctx);
        }
        if rb.url.is_none() && rb.dialog.is_none() {
            rb.url = act::current_url(self.driver, &self.tab);
            rb.url_changed |= matches!((before_url.as_deref(), rb.url.as_deref()), (Some(b), Some(a)) if a != b);
        }
        if let Some(u) = &rb.url {
            self.set_url(u.clone());
        }
        deliver::check_fill(self.driver, &self.tab, &job, &mut rb);
        if self.overlay && rb.activation != Some("dom_direct") {
            overlay::set_acting(self.driver, &self.tab, false);
        }
        let mut after_url = self.url.clone();
        let cross_origin = before_url.as_deref().and_then(origin) != after_url.as_deref().and_then(origin);
        let press_search_allowed = step.verb == Verb::Press && (self.last_filled_search || allow_targetless_search || (role == "searchbox" && value.as_deref().is_some_and(crate::safety::confirm::is_enter_key)));
        if rb.url_changed && expect.url.is_none() && (!(step.verb == Verb::Click || press_search_allowed) || (cross_origin && !self.click_nav_allowed(step.verb, before_url.as_deref(), after_url.as_deref()))) {
            self.last_filled_search = false;
            let to = after_url.as_deref().map(strip_url).unwrap_or_default();
            return Err(Box::new((Box::new(Halt::new(Reason::UnexpectedNav, format!("navigated to {to}"))), Some(rb), None)));
        }
        let t_post = Instant::now();
        let (mut after, mut d) = self.observe(&before, scoped.as_ref(), truncated, (before_url.as_deref(), after_url.as_deref())).map_err(|h| Box::new((h, Some(rb.clone()), None)))?;
        ctx.post_snap_ms = Some(t_post.elapsed().as_millis() as u64);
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
            self.set_url(now.clone());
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
}
