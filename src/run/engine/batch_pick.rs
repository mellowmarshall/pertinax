use super::Engine;
use super::report::{StepCtx, StepReport};
use crate::browse::act;
use crate::browse::snapshot::Snapshot;
use crate::dom::candidates::{self, Candidate, picker_query};
use crate::grammar::step::{Step, TargetSpec, Verb};
use crate::pick::gate::{self, Mode, Verdict};
use crate::pick::wire::BatchQuery;
use crate::run::escalate::Reason;
use crate::run::resolve::PickTiming;
use crate::safety::confirm;
use std::collections::HashSet;
use std::time::Instant;

pub(super) struct ApprovedWeb {
    pub(super) idx: usize,
    pub(super) pos: usize,
    pub(super) ref_id: String,
    pub(super) role: String,
    pub(super) value: Option<String>,
    pub(super) ctx: StepCtx,
    pub(super) rep: StepReport,
}

pub(super) enum BatchPick {
    Fallback(Box<StepReport>),
    Approved(Vec<ApprovedWeb>, Option<Box<(StepReport, StepCtx, Reason, usize)>>),
}

impl Engine<'_> {
    pub(super) fn pick_web_batch(
        &mut self,
        start_idx: usize,
        trail_start: usize,
        steps: &[Step],
        before: &Snapshot,
        before_url: Option<&str>,
        mode: Mode,
    ) -> BatchPick {
        let mut seen: HashSet<String> = HashSet::new();
        let mut cands: Vec<Candidate> = Vec::new();
        for s in steps {
            if let Some(t) = s.target.as_ref() {
                for c in candidates::prune(before, s.verb, t) {
                    if seen.insert(c.id.clone()) {
                        cands.push(c);
                    }
                }
            }
        }
        if cands.is_empty() {
            return BatchPick::Fallback(Box::new(self.step_at(start_idx, trail_start, &steps[0])));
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
            Err(_) => return BatchPick::Fallback(Box::new(self.step_at(start_idx, trail_start, &steps[0]))),
        };
        let batch_wall_ms = pt0.elapsed().as_secs_f64() * 1000.0;
        let picker_name = self.picker.name();

        let mut approved: Vec<ApprovedWeb> = Vec::new();
        let mut halted_tail: Option<Box<(StepReport, StepCtx, Reason, usize)>> = None;
        for (pos, (step, resp)) in steps.iter().zip(resps).enumerate() {
            let idx = start_idx + pos;
            let mut ctx = StepCtx {
                pre_url: before_url.map(String::from),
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
                halted_tail = Some(Box::new((rep, ctx, Reason::NeedsValue, pos)));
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
                halted_tail = Some(Box::new((rep, ctx, r, pos)));
                break;
            }
            let Some(pick) = v.would_pick.as_ref() else {
                rep.escalation = Some(self.web_halt_pkt(idx, step, Reason::NoCandidate, "target not found".into(), &ctx, None));
                halted_tail = Some(Box::new((rep, ctx, Reason::NoCandidate, pos)));
                break;
            };
            let Some(cand) = cands.iter().find(|c| c.id == pick.id) else {
                rep.escalation = Some(self.web_halt_pkt(idx, step, Reason::NoCandidate, "target not found".into(), &ctx, v.would_pick));
                halted_tail = Some(Box::new((rep, ctx, Reason::NoCandidate, pos)));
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
                halted_tail = Some(Box::new((rep, ctx, Reason::ConfirmRequired, pos)));
                break;
            }
            if !self.full_auto
                && step.verb == Verb::Fill
                && let Some(fm) = act::probe::field_meta(self.driver, &self.tab, &cand.id)
                && let Some(hit) = confirm::check_field(ask, &fm)
            {
                ctx.confirm_source = Some(hit.source);
                rep.escalation = Some(self.web_halt_pkt(idx, step, Reason::ConfirmRequired, format!("{} matched `{}`", hit.source, hit.term), &ctx, v.would_pick));
                halted_tail = Some(Box::new((rep, ctx, Reason::ConfirmRequired, pos)));
                break;
            }
            ctx.auto_accepted = true;
            rep.accepted_ref = Some(cand.id.clone());
            approved.push(ApprovedWeb { idx, pos, ref_id: cand.id.clone(), role: cand.role.clone(), value, ctx, rep });
        }
        BatchPick::Approved(approved, halted_tail)
    }
}
