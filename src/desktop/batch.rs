use super::gnome::{DesktopWindow, GnomeDesktop};
use super::step::{app_url, desktop_mode};
use crate::dom::candidates::{Candidate, picker_query};
use crate::dom::diff::Outcome;
use crate::grammar::step::{Step, Surface, TargetSpec, Verb};
use crate::handoff::packet::{self, HintEncoder, Packet, PacketInput};
use crate::ledger::writer::Ledger;
use crate::pick::gate::{self, Mode, Verdict};
use crate::pick::lexical;
use crate::pick::policy::Policy;
use crate::pick::wire::{BatchQuery, Picker};
use crate::run::escalate::Reason;
use crate::run::report::{self, StepCtx, StepReport};
use crate::run::resolve::{PickTiming, query_confirm_hit};
use crate::safety::confirm;
use std::time::Instant;

pub fn batchable_desktop_len(steps: &[Step]) -> usize {
    let mut n = 0usize;
    for s in steps {
        let ok_surface = matches!(s.surface, Surface::Auto | Surface::Desktop);
        let ok_verb = matches!(s.verb, Verb::Click | Verb::Fill | Verb::Select);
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

fn empty_report(index: usize, step: &Step) -> StepReport {
    StepReport {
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
        latency_ms: 0,
        ledger_error: None,
        visual: None,
        attempts: None,
    }
}

fn build_pkt(
    run_id: &str,
    index: usize,
    reason: Reason,
    step: &Step,
    detail: String,
    origin: &str,
    tab_label: &str,
    ctx: &StepCtx,
    would_pick: Option<gate::Pick>,
    hints: &dyn HintEncoder,
) -> Packet {
    let target = step.target.as_ref();
    packet::build(
        PacketInput {
            run_id,
            step_index: index,
            reason,
            verb: step.verb.as_str(),
            query: target.and_then(TargetSpec::query_text),
            within: target.and_then(TargetSpec::within),
            detail: Some(detail),
            page_text: None,
            url: Some(origin),
            tab: tab_label,
            candidates: &ctx.candidates,
            probs: &ctx.probs,
            would_pick,
            opaque: &[],
        },
        hints,
    )
}

fn finalize_record(
    run_id: &str,
    step: &Step,
    mode: Mode,
    mut rep: StepReport,
    ctx: &StepCtx,
    reason: Option<Reason>,
    ledger: &mut Option<&mut Ledger>,
) -> StepReport {
    if let Some(v) = report::sensitive_value(step) {
        report::scrub(&mut rep, &v);
    }
    let rec = report::record(run_id, step, &rep, reason, ctx, mode == Mode::AutoAccept);
    if let Some(l) = ledger.as_deref_mut()
        && let Err(e) = l.append(&rec)
    {
        rep.ledger_error = Some(e.to_string());
    }
    rep
}

pub struct DesktopBatchExec<'a> {
    pub run_id: &'a str,
    pub start_idx: usize,
    pub desktop: &'a GnomeDesktop,
    pub win: &'a DesktopWindow,
    pub picker: &'a mut dyn Picker,
    pub hints: &'a dyn HintEncoder,
    pub policy: &'a Policy,
    pub auto_accept: bool,
    pub allow_origins: &'a [String],
    pub ledger: Option<&'a mut Ledger>,
}

struct PlannedDesktop {
    idx: usize,
    step_pos: usize,
    cand_id: String,
    value: Option<String>,
    ctx: StepCtx,
    rep: StepReport,
}

pub fn run_desktop_batch(mut exec: DesktopBatchExec<'_>, steps: &[Step]) -> Vec<StepReport> {
    let t0 = Instant::now();
    let origin = app_url(&exec.win.app_name);
    let mode = desktop_mode(exec.auto_accept, &origin, exec.allow_origins);
    let tab_label = format!("desktop:{}", exec.win.window_id);
    let base_ctx = || StepCtx {
        pre_url: Some(origin.clone()),
        mode: Some(mode),
        bundle_id: exec.policy.bundle_id.clone(),
        surface: Some("desktop_atspi"),
        ..StepCtx::default()
    };

    let snap = match exec.desktop.snapshot_window(exec.win) {
        Ok(s) => s,
        Err(e) => {
            let ctx = base_ctx();
            let mut rep = empty_report(exec.start_idx, &steps[0]);
            rep.latency_ms = t0.elapsed().as_millis() as u64;
            rep.escalation = Some(build_pkt(exec.run_id, exec.start_idx, Reason::ToolError, &steps[0], e, &origin, &tab_label, &ctx, None, exec.hints));
            return vec![finalize_record(exec.run_id, &steps[0], mode, rep, &ctx, Some(Reason::ToolError), &mut exec.ledger)];
        }
    };

    let mut cands: Vec<Candidate> = snap.candidates;
    if cands.is_empty() {
        let ctx = base_ctx();
        let mut rep = empty_report(exec.start_idx, &steps[0]);
        rep.latency_ms = t0.elapsed().as_millis() as u64;
        rep.escalation = Some(build_pkt(exec.run_id, exec.start_idx, Reason::NoCandidate, &steps[0], "no AT-SPI candidates".into(), &origin, &tab_label, &ctx, None, exec.hints));
        return vec![finalize_record(exec.run_id, &steps[0], mode, rep, &ctx, Some(Reason::NoCandidate), &mut exec.ledger)];
    }

    let queries_owned: Vec<String> = steps
        .iter()
        .map(|s| picker_query(s.target.as_ref().and_then(TargetSpec::query_text).unwrap_or_default(), None))
        .collect();
    if let Some(q0) = steps[0].target.as_ref().and_then(TargetSpec::query_text) {
        for c in &mut cands {
            c.lexical = lexical::score(q0, None, None, &c.role, &c.name, &c.ancestor);
        }
    }
    let wire_queries: Vec<BatchQuery<'_>> = queries_owned
        .iter()
        .zip(steps.iter())
        .map(|(q, s)| BatchQuery { query: q.as_str(), verb: Some(s.verb.as_str()) })
        .collect();

    let pt0 = Instant::now();
    let resps = match exec.picker.pick_batch(&wire_queries, &cands) {
        Ok(r) => r,
        Err(e) => {
            let mut ctx = base_ctx();
            ctx.candidates = cands;
            let mut rep = empty_report(exec.start_idx, &steps[0]);
            rep.latency_ms = t0.elapsed().as_millis() as u64;
            rep.escalation = Some(build_pkt(exec.run_id, exec.start_idx, Reason::ToolError, &steps[0], format!("picker batch unavailable: {e}"), &origin, &tab_label, &ctx, None, exec.hints));
            return vec![finalize_record(exec.run_id, &steps[0], mode, rep, &ctx, Some(Reason::ToolError), &mut exec.ledger)];
        }
    };
    let batch_wall_ms = pt0.elapsed().as_secs_f64() * 1000.0;
    let picker_name = exec.picker.name();

    let mut approved: Vec<PlannedDesktop> = Vec::new();
    let mut halted_tail: Option<(StepReport, StepCtx, Reason, usize)> = None;

    for (pos, (step, resp)) in steps.iter().zip(resps.into_iter()).enumerate() {
        let step_idx = exec.start_idx + pos;
        let mut ctx = base_ctx();
        ctx.candidates = cands.clone();
        ctx.picker = picker_name.clone();
        ctx.timing = Some(PickTiming { wall_ms: batch_wall_ms / steps.len() as f64, model_ms: resp.latency_ms });
        ctx.response = Some(resp.clone());

        let mut rep = empty_report(step_idx, step);
        rep.picker = Some(picker_name.clone());
        rep.pick_timing = ctx.timing.clone();

        let value = step.value.as_ref().and_then(|v| v.resolve());
        if step.verb.needs_value() && value.is_none() {
            rep.escalation = Some(build_pkt(exec.run_id, step_idx, Reason::NeedsValue, step, "step has no value".into(), &origin, &tab_label, &ctx, None, exec.hints));
            halted_tail = Some((rep, ctx, Reason::NeedsValue, pos));
            break;
        }
        let v: Verdict = gate::decide(&cands, &resp, false, exec.policy);
        ctx.probs = v.probs.clone();
        ctx.top_p = v.would_pick.as_ref().map(|p| p.p);
        ctx.margin = v.would_pick.as_ref().map(|p| p.margin);
        ctx.would_pick = v.would_pick.as_ref().map(|p| p.id.clone());
        rep.top_p = ctx.top_p;
        rep.margin = ctx.margin;

        if !v.accept {
            let r = v.reason.unwrap_or(Reason::LowScore);
            let msg = v.detail.unwrap_or_else(|| r.as_str().into());
            rep.escalation = Some(build_pkt(exec.run_id, step_idx, r, step, msg, &origin, &tab_label, &ctx, v.would_pick, exec.hints));
            halted_tail = Some((rep, ctx, r, pos));
            break;
        }
        if mode != Mode::AutoAccept {
            rep.escalation = Some(build_pkt(exec.run_id, step_idx, Reason::ShadowHold, step, "shadow mode: desktop pick held".into(), &origin, &tab_label, &ctx, v.would_pick, exec.hints));
            halted_tail = Some((rep, ctx, Reason::ShadowHold, pos));
            break;
        }
        let Some(pick) = v.would_pick.as_ref() else {
            rep.escalation = Some(build_pkt(exec.run_id, step_idx, Reason::NoCandidate, step, "desktop target not found".into(), &origin, &tab_label, &ctx, None, exec.hints));
            halted_tail = Some((rep, ctx, Reason::NoCandidate, pos));
            break;
        };
        let Some(cand) = cands.iter().find(|c| c.id == pick.id) else {
            rep.escalation = Some(build_pkt(exec.run_id, step_idx, Reason::NoCandidate, step, "desktop target not found".into(), &origin, &tab_label, &ctx, v.would_pick, exec.hints));
            halted_tail = Some((rep, ctx, Reason::NoCandidate, pos));
            break;
        };
        let target = step.target.as_ref();
        let ask = confirm::Ask { query: target.and_then(TargetSpec::query_text), within: None, key: None, explicit_ref: false, secret: false };
        let ct = confirm::Target { name: &cand.name, role: &cand.role, ancestor: &cand.ancestor, state: &cand.state };
        if let Some(hit) = confirm::check(step.verb, ask, Some(ct)) {
            ctx.confirm_source = Some(hit.source);
            rep.escalation = Some(build_pkt(exec.run_id, step_idx, Reason::ConfirmRequired, step, format!("{} matched `{}`", hit.source, hit.term), &origin, &tab_label, &ctx, v.would_pick, exec.hints));
            halted_tail = Some((rep, ctx, Reason::ConfirmRequired, pos));
            break;
        }
        ctx.auto_accepted = true;
        rep.accepted_ref = Some(cand.id.clone());
        approved.push(PlannedDesktop { idx: step_idx, step_pos: pos, cand_id: cand.id.clone(), value, ctx, rep });
    }

    let mut out = Vec::with_capacity(approved.len() + usize::from(halted_tail.is_some()));
    if !approved.is_empty() {
        if crate::browse::overlay::panel::is_stopped() {
            if let Some(mut first) = approved.into_iter().next() {
                first.rep.latency_ms = t0.elapsed().as_millis() as u64;
                first.rep.escalation = Some(build_pkt(exec.run_id, first.idx, Reason::UserStopped, &steps[first.step_pos], "stopped by user".into(), &origin, &tab_label, &first.ctx, None, exec.hints));
                out.push(finalize_record(exec.run_id, &steps[first.step_pos], mode, first.rep, &first.ctx, Some(Reason::UserStopped), &mut exec.ledger));
            }
            return out;
        }
        let act_args: Vec<(Verb, Option<String>, Option<String>)> = approved
            .iter()
            .map(|p| (steps[p.step_pos].verb, Some(p.cand_id.clone()), p.value.clone()))
            .collect();
        let exec_res = exec.desktop.run_actions(exec.win, &act_args);
        let total_ms = t0.elapsed().as_millis() as u64;
        let per_ms = (total_ms / approved.len() as u64).max(1);
        match exec_res {
            Ok(val) if val["ok"].as_bool() != Some(false) => {
                for mut p in approved {
                    p.rep.outcome = Some(Outcome::Changed);
                    p.rep.latency_ms = per_ms;
                    out.push(finalize_record(exec.run_id, &steps[p.step_pos], mode, p.rep, &p.ctx, None, &mut exec.ledger));
                }
            }
            Ok(val) => {
                let err_msg = val["results"].as_array().and_then(|arr| arr.iter().find(|r| r["ok"].as_bool() == Some(false))).and_then(|r| r["error"].as_str()).unwrap_or("desktop batch action failed").to_string();
                let fail_idx = approved.len().saturating_sub(1);
                for (k, mut p) in approved.into_iter().enumerate() {
                    p.rep.latency_ms = per_ms;
                    if k < fail_idx {
                        p.rep.outcome = Some(Outcome::Changed);
                        out.push(finalize_record(exec.run_id, &steps[p.step_pos], mode, p.rep, &p.ctx, None, &mut exec.ledger));
                    } else {
                        p.rep.escalation = Some(build_pkt(exec.run_id, p.idx, Reason::ToolError, &steps[p.step_pos], err_msg.clone(), &origin, &tab_label, &p.ctx, None, exec.hints));
                        out.push(finalize_record(exec.run_id, &steps[p.step_pos], mode, p.rep, &p.ctx, Some(Reason::ToolError), &mut exec.ledger));
                        return out;
                    }
                }
            }
            Err(e) => {
                if let Some(mut first) = approved.into_iter().next() {
                    first.rep.latency_ms = total_ms;
                    first.rep.escalation = Some(build_pkt(exec.run_id, first.idx, Reason::ToolError, &steps[first.step_pos], e, &origin, &tab_label, &first.ctx, None, exec.hints));
                    out.push(finalize_record(exec.run_id, &steps[first.step_pos], mode, first.rep, &first.ctx, Some(Reason::ToolError), &mut exec.ledger));
                    return out;
                }
            }
        }
    }
    if let Some((mut rep, ctx, reason, pos)) = halted_tail {
        rep.latency_ms = t0.elapsed().as_millis() as u64;
        out.push(finalize_record(exec.run_id, &steps[pos], mode, rep, &ctx, Some(reason), &mut exec.ledger));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pick::wire::PickResponse;
    use serde_json::json;

    #[test]
    fn batchable_desktop_len_counts_safe_query_prefix() {
        let mk = |v: Verb, text: &str| serde_json::from_value::<Step>(json!({"verb": v, "target": {"text": text}})).unwrap();
        let steps = vec![mk(Verb::Click, "7"), mk(Verb::Click, "+"), mk(Verb::Click, "Delete account"), mk(Verb::Click, "5")];
        assert_eq!(batchable_desktop_len(&steps), 2);
        let one = vec![mk(Verb::Click, "7")];
        assert_eq!(batchable_desktop_len(&one), 0);
        let _ = PickResponse::default();
    }
}
