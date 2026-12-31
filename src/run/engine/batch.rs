use super::control::ControlAction;
use super::trail::format_takeover_detail;
use super::{Engine, deliver::{self, Delivery}, escalate, report::{self, StepCtx, StepReport}};
use crate::browse::act;
use crate::browse::overlay::{self, TrailState};
use crate::dom::candidates::{self, Candidate, picker_query};
use crate::dom::diff::Outcome;
use crate::grammar::step::{Step, Surface, TargetSpec, Verb};
use crate::handoff::packet::{self, PacketInput};
use crate::ledger::redact::{origin, strip_url};
use crate::pick::gate::{self, Mode, Verdict};
use crate::pick::wire::BatchQuery;
use crate::run::escalate::Reason;
use crate::run::resolve::{PickTiming, query_confirm_hit};
use crate::safety::confirm;
use std::collections::HashSet;
use std::time::Instant;

pub fn batchable_web_len(steps: &[Step], mode: Mode) -> usize {
    if mode != Mode::AutoAccept {
        return 0;
    }
    let mut n = 0usize;
    for s in steps {
        let ok_surface = matches!(s.surface, Surface::Auto | Surface::Web);
        let ok_verb = matches!(s.verb, Verb::Fill | Verb::Select);
        let ok_target = matches!(s.target, Some(TargetSpec::Query { within: None, .. }));
        let ok_expect = s.expect.as_ref().is_none_or(|e| e.is_empty());
        if ok_surface && !s.verb.is_surface_switch() && s.app.is_none() && ok_verb && ok_target && ok_expect && !s.confirmed && query_confirm_hit(s).is_none() {
            n += 1;
        } else {
            break;
        }
    }
    if n >= 2 { n } else { 0 }
}

struct ApprovedWeb {
    idx: usize,
    pos: usize,
    ref_id: String,
    role: String,
    value: Option<String>,
    ctx: StepCtx,
    rep: StepReport,
}

impl Engine<'_> {
    pub(super) fn run_desktop_batch_step(&mut self, index: usize, steps: &[Step]) -> Vec<StepReport> {
        let Some(desktop) = self.desktop.clone() else {
            return vec![self.run_desktop_step(index, &steps[0])];
        };
        let win = match &self.active_surface {
            super::surface::ActiveSurface::Desktop(w) => w.clone(),
            _ => return vec![self.run_desktop_step(index, &steps[0])],
        };
        crate::desktop::batch::run_desktop_batch(
            crate::desktop::batch::DesktopBatchExec {
                run_id: &self.run_id,
                start_idx: index,
                desktop: &desktop,
                win: &win,
                picker: self.picker,
                hints: self.hints,
                policy: &self.policy,
                auto_accept: self.auto_accept,
                allow_origins: &self.allow_origins,
                ledger: self.ledger.as_deref_mut(),
            },
            steps,
        )
    }

    fn finish_web_record(&mut self, step: &Step, mut rep: StepReport, ctx: &StepCtx, reason: Option<Reason>) -> StepReport {
        if let Some(v) = report::sensitive_value(step) {
            report::scrub(&mut rep, &v);
        }
        let text_ok = ctx.pre_url.as_deref().is_some_and(|u| gate::origin_allowed(u, &self.allow_origins));
        let rec = report::record(&self.run_id, step, &rep, reason, ctx, text_ok);
        if let Some(l) = self.ledger.as_deref_mut()
            && let Err(e) = l.append(&rec)
        {
            rep.ledger_error = Some(e.to_string());
        }
        rep
    }

    fn web_halt_pkt(&self, idx: usize, step: &Step, reason: Reason, detail: String, ctx: &StepCtx, would_pick: Option<gate::Pick>) -> packet::Packet {
        let t = step.target.as_ref();
        packet::build(
            PacketInput {
                run_id: &self.run_id,
                step_index: idx,
                reason,
                verb: step.verb.as_str(),
                query: t.and_then(TargetSpec::query_text),
                within: None,
                detail: Some(detail),
                page_text: None,
                url: self.url.as_deref(),
                tab: &self.tab,
                candidates: &ctx.candidates,
                probs: &ctx.probs,
                would_pick,
                opaque: &[],
            },
            self.hints,
        )
    }

    pub(super) fn run_web_batch(&mut self, start_idx: usize, trail_start: usize, steps: &[Step]) -> Vec<StepReport> {
        let t0 = Instant::now();
        self.refresh_url();
        let before_url = self.url.clone();
        let mode = self.mode();
        let before = match self.snapshot() {
            Ok(s) => s,
            Err(h) => {
                let ctx = StepCtx { pre_url: before_url, mode: Some(mode), bundle_id: self.policy.bundle_id.clone(), surface: Some("web_dom"), ..StepCtx::default() };
                let mut rep = StepReport::empty(start_idx, &steps[0]);
                rep.latency_ms = t0.elapsed().as_millis() as u64;
                rep.escalation = Some(self.web_halt_pkt(start_idx, &steps[0], h.reason, h.detail.unwrap_or_else(|| h.reason.as_str().into()), &ctx, None));
                return vec![self.finish_web_record(&steps[0], rep, &ctx, Some(h.reason))];
            }
        };
        let truncated = self.truncated;

        let mut seen: HashSet<String> = HashSet::new();
        let mut cands: Vec<Candidate> = Vec::new();
        for s in steps {
            if let Some(t) = s.target.as_ref() {
                for c in candidates::prune(&before, s.verb, t) {
                    if seen.insert(c.id.clone()) {
                        cands.push(c);
                    }
                }
            }
        }
        if cands.is_empty() {
            return vec![self.step_at(start_idx, trail_start, &steps[0])];
        }

        let queries_owned: Vec<String> = steps
            .iter()
            .map(|s| picker_query(s.target.as_ref().and_then(TargetSpec::query_text).unwrap_or_default(), None))
            .collect();
        let wire_queries: Vec<BatchQuery<'_>> = queries_owned
            .iter()
            .zip(steps.iter())
            .map(|(q, s)| BatchQuery { query: q.as_str(), verb: Some(s.verb.as_str()) })
            .collect();

        let pt0 = Instant::now();
        let resps = match self.picker.pick_batch(&wire_queries, &cands) {
            Ok(r) => r,
            Err(_) => return vec![self.step_at(start_idx, trail_start, &steps[0])],
        };
        let batch_wall_ms = pt0.elapsed().as_secs_f64() * 1000.0;
        let picker_name = self.picker.name();

        let mut approved: Vec<ApprovedWeb> = Vec::new();
        let mut halted_tail: Option<(StepReport, StepCtx, Reason, usize)> = None;
        for (pos, (step, resp)) in steps.iter().zip(resps.into_iter()).enumerate() {
            let idx = start_idx + pos;
            let mut ctx = StepCtx {
                pre_url: before_url.clone(),
                mode: Some(mode),
                bundle_id: self.policy.bundle_id.clone(),
                surface: Some("web_dom"),
                candidates: cands.clone(),
                picker: picker_name.clone(),
                timing: Some(PickTiming { wall_ms: batch_wall_ms / steps.len() as f64, model_ms: resp.latency_ms }),
                response: Some(resp.clone()),
                ..StepCtx::default()
            };
            let mut rep = StepReport::empty(idx, step);
            rep.picker = Some(picker_name.clone());
            rep.pick_timing = ctx.timing.clone();

            let value = step.value.as_ref().and_then(|v| v.resolve());
            if step.verb.needs_value() && value.is_none() {
                rep.escalation = Some(self.web_halt_pkt(idx, step, Reason::NeedsValue, "step has no value".into(), &ctx, None));
                halted_tail = Some((rep, ctx, Reason::NeedsValue, pos));
                break;
            }
            let v: Verdict = gate::decide(&cands, &resp, false, &self.policy);
            ctx.probs = v.probs.clone();
            ctx.top_p = v.would_pick.as_ref().map(|p| p.p);
            ctx.margin = v.would_pick.as_ref().map(|p| p.margin);
            ctx.would_pick = v.would_pick.as_ref().map(|p| p.id.clone());
            rep.top_p = ctx.top_p;
            rep.margin = ctx.margin;
            if !v.accept {
                let r = v.reason.unwrap_or(Reason::LowScore);
                let msg = v.detail.unwrap_or_else(|| r.as_str().into());
                rep.escalation = Some(self.web_halt_pkt(idx, step, r, msg, &ctx, v.would_pick));
                halted_tail = Some((rep, ctx, r, pos));
                break;
            }
            let Some(pick) = v.would_pick.as_ref() else {
                rep.escalation = Some(self.web_halt_pkt(idx, step, Reason::NoCandidate, "target not found".into(), &ctx, None));
                halted_tail = Some((rep, ctx, Reason::NoCandidate, pos));
                break;
            };
            let Some(cand) = cands.iter().find(|c| c.id == pick.id) else {
                rep.escalation = Some(self.web_halt_pkt(idx, step, Reason::NoCandidate, "target not found".into(), &ctx, v.would_pick));
                halted_tail = Some((rep, ctx, Reason::NoCandidate, pos));
                break;
            };
            let ask = confirm::Ask { query: step.target.as_ref().and_then(TargetSpec::query_text), within: None, key: None, explicit_ref: false, secret: false };
            let ct = confirm::Target { name: &cand.name, role: &cand.role, ancestor: &cand.ancestor, state: &cand.state };
            let human_gate = confirm::detect_human_gate(&cand.name).is_some() || confirm::detect_human_gate(&cand.ancestor).is_some();
            if (!self.full_auto || human_gate)
                && let Some(hit) = confirm::check(step.verb, ask, Some(ct))
            {
                ctx.confirm_source = Some(hit.source);
                rep.escalation = Some(self.web_halt_pkt(idx, step, Reason::ConfirmRequired, format!("{} matched `{}`", hit.source, hit.term), &ctx, v.would_pick));
                halted_tail = Some((rep, ctx, Reason::ConfirmRequired, pos));
                break;
            }
            if !self.full_auto
                && step.verb == Verb::Fill
                && let Some(fm) = act::probe::field_meta(self.driver, &self.tab, &cand.id)
                && let Some(hit) = confirm::check_field(ask, &fm)
            {
                ctx.confirm_source = Some(hit.source);
                rep.escalation = Some(self.web_halt_pkt(idx, step, Reason::ConfirmRequired, format!("{} matched `{}`", hit.source, hit.term), &ctx, v.would_pick));
                halted_tail = Some((rep, ctx, Reason::ConfirmRequired, pos));
                break;
            }
            ctx.auto_accepted = true;
            rep.accepted_ref = Some(cand.id.clone());
            approved.push(ApprovedWeb { idx, pos, ref_id: cand.id.clone(), role: cand.role.clone(), value, ctx, rep });
        }

        let mut out = Vec::new();
        let mut pending_last: Option<ApprovedWeb> = None;
        for mut item in approved {
            if let Some(prev) = pending_last.take() {
                let prev_step = &steps[prev.pos];
                out.push(self.finish_web_record(prev_step, prev.rep, &prev.ctx, None));
                if let Some(t) = self.trail.as_mut() {
                    t.set_active(trail_start + prev.pos, TrailState::Done);
                }
            }
            let step = &steps[item.pos];
            if self.overlay && !self.tab.is_empty() {
                let mut batch_trail = trail_start + item.pos;
                match self.check_controls(&mut batch_trail, None) {
                    ControlAction::Continue => {}
                    ControlAction::Halt(r, detail) => {
                        let secret = report::sensitive_value(step);
                        self.paint_escalation(batch_trail, r, Some(&detail), Some(&item.ref_id), item.ctx.top_p, secret.as_deref());
                        item.rep.escalation = Some(self.web_halt_pkt(item.idx, step, r, detail, &item.ctx, None));
                        out.push(self.finish_web_record(step, item.rep, &item.ctx, Some(r)));
                        return out;
                    }
                    ControlAction::Takeover(actions, after_url) => {
                        self.record_takeover(item.idx, step, &actions, after_url.as_deref());
                        if let Some(u) = &after_url {
                            self.last_known_url = Some((self.tab.clone(), u.clone()));
                            self.url = Some(u.clone());
                        }
                        let detail = format_takeover_detail(&actions, after_url.as_deref());
                        let secret = report::sensitive_value(step);
                        self.paint_escalation(batch_trail, Reason::UserTakeover, Some(&detail), Some(&item.ref_id), item.ctx.top_p, secret.as_deref());
                        item.rep.escalation = Some(self.web_halt_pkt(item.idx, step, Reason::UserTakeover, detail, &item.ctx, None));
                        out.push(self.finish_web_record(step, item.rep, &item.ctx, Some(Reason::UserTakeover)));
                        return out;
                    }
                }
            } else if overlay::panel::is_stopped() {
                item.rep.escalation = Some(self.web_halt_pkt(item.idx, step, Reason::UserStopped, "stopped by user".into(), &item.ctx, None));
                out.push(self.finish_web_record(step, item.rep, &item.ctx, Some(Reason::UserStopped)));
                return out;
            }
            let step_t0 = Instant::now();
            if let Some(t) = self.trail.as_mut() {
                t.status = "running".into();
                t.set_active(trail_start + item.pos, TrailState::Active);
            }
            if self.overlay {
                let will_pulse = overlay::panel::enabled() && matches!(step.verb, Verb::Click | Verb::Fill | Verb::Select);
                self.paint_current_trail_opts(Some(&item.ref_id), item.ctx.top_p, !will_pulse);
                self.glide_mouse_to_ref(Some(&item.ref_id));
                if !self.pulse_target_spotlight(Some(&item.ref_id), step.verb, true) {
                    overlay::set_acting(self.driver, &self.tab, true);
                }
            }
            let probe = deliver::probe_for(self.driver, &self.tab, step.verb, Some(&item.ref_id), &item.role);
            let job = Delivery { verb: step.verb, ref_id: Some(&item.ref_id), value: item.value.as_deref(), role: &item.role, probe, timeout_ms: step.timeout(), expect_url: None, natural: self.natural_input };
            let url_now = self.url.clone();
            let mut rb = self.deliver_with_popup_retry(&job, url_now.as_deref());
            deliver::check_fill(self.driver, &self.tab, &job, &mut rb);
            if self.overlay && rb.activation != Some("dom_direct") {
                overlay::set_acting(self.driver, &self.tab, false);
            }
            if let Some(r) = escalate::from_readback(&rb) {
                let detail = rb
                    .popup_handoff
                    .as_ref()
                    .map(|(_, d)| d.clone())
                    .unwrap_or_else(|| format!("browse readback: {}", r.as_str()));
                if r == Reason::ConfirmRequired && rb.popup_handoff.is_some() {
                    item.ctx.confirm_source = Some("extension_popup");
                }
                let secret = report::sensitive_value(step);
                self.paint_escalation(trail_start + item.pos, r, Some(&detail), Some(&item.ref_id), item.ctx.top_p, secret.as_deref());
                item.rep.readback = Some(rb.clone());
                item.rep.latency_ms = step_t0.elapsed().as_millis() as u64;
                item.rep.escalation = Some(self.web_halt_pkt(item.idx, step, r, detail, &item.ctx, None));
                out.push(self.finish_web_record(step, item.rep, &item.ctx, Some(r)));
                return out;
            }
            if let Some(u) = &rb.url {
                self.last_known_url = Some((self.tab.clone(), u.clone()));
                self.url = Some(u.clone());
            }
            if rb.url_changed && before_url.as_deref().and_then(origin) != self.url.as_deref().and_then(origin) && !self.click_nav_allowed(step.verb, before_url.as_deref(), self.url.as_deref()) {
                let to = self.url.as_deref().map(strip_url).unwrap_or_default();
                let detail = format!("navigated to {to}");
                let secret = report::sensitive_value(step);
                self.paint_escalation(trail_start + item.pos, Reason::UnexpectedNav, Some(&detail), Some(&item.ref_id), item.ctx.top_p, secret.as_deref());
                item.rep.readback = Some(rb);
                item.rep.latency_ms = step_t0.elapsed().as_millis() as u64;
                item.rep.escalation = Some(self.web_halt_pkt(item.idx, step, Reason::UnexpectedNav, detail, &item.ctx, None));
                out.push(self.finish_web_record(step, item.rep, &item.ctx, Some(Reason::UnexpectedNav)));
                return out;
            }
            item.rep.outcome = Some(Outcome::Changed);
            item.rep.readback = Some(rb);
            item.rep.latency_ms = step_t0.elapsed().as_millis() as u64;
            pending_last = Some(item);
        }
        if let Some(mut last) = pending_last.take() {
            let after_url = self.url.clone();
            let last_step = &steps[last.pos];
            if let Err(h) = self.observe(&before, None, truncated, (before_url.as_deref(), after_url.as_deref())) {
                let detail = h.detail.clone().unwrap_or_else(|| h.reason.as_str().into());
                if h.confirm_source == Some("extension_popup") {
                    last.ctx.confirm_source = Some("extension_popup");
                }
                let secret = report::sensitive_value(last_step);
                self.paint_escalation(trail_start + last.pos, h.reason, Some(&detail), Some(&last.ref_id), last.ctx.top_p, secret.as_deref());
                last.rep.outcome = None;
                last.rep.escalation = Some(self.web_halt_pkt(last.idx, last_step, h.reason, detail, &last.ctx, None));
                out.push(self.finish_web_record(last_step, last.rep, &last.ctx, Some(h.reason)));
                return out;
            }
            out.push(self.finish_web_record(last_step, last.rep, &last.ctx, None));
            if let Some(t) = self.trail.as_mut() {
                t.set_active(trail_start + last.pos, TrailState::Done);
            }
            if self.overlay && !self.tab.is_empty() {
                self.persist_trail();
                self.paint_current_trail(None, None);
            }
        }
        if let Some((mut rep, ctx, reason, pos)) = halted_tail {
            if reason == Reason::ConfirmRequired && self.overlay && !self.full_auto && overlay::panel::enabled() {
                out.push(self.step_at(start_idx + pos, trail_start + pos, &steps[pos]));
                return out;
            }
            let detail = rep.escalation.as_ref().and_then(|e| e.detail.clone());
            let wp = rep.escalation.as_ref().and_then(|e| e.would_pick.as_ref().map(|p| p.id.clone()));
            let secret = report::sensitive_value(&steps[pos]);
            self.paint_escalation(trail_start + pos, reason, detail.as_deref(), wp.as_deref(), ctx.top_p, secret.as_deref());
            rep.latency_ms = t0.elapsed().as_millis() as u64;
            out.push(self.finish_web_record(&steps[pos], rep, &ctx, Some(reason)));
        }
        out
    }
}

#[cfg(test)]
mod tests;
