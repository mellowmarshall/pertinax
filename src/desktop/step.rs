use super::gnome::{DesktopSnapshot, DesktopWindow, GnomeDesktop};
use crate::dom::candidates::{Candidate, picker_query};
use crate::dom::diff::Outcome;
use crate::grammar::step::{Step, TargetSpec, Verb};
use crate::handoff::packet::{self, HintEncoder, Packet, PacketInput};
use crate::ledger::redact::parse_origin;
use crate::ledger::writer::Ledger;
use crate::pick::gate::{self, Mode, Verdict};
use crate::pick::lexical;
use crate::pick::policy::Policy;
use crate::pick::wire::Picker;
use crate::run::escalate::Reason;
use crate::run::report::{self, StepCtx, StepReport};
use crate::run::resolve::{PickTiming, pre_snapshot_confirm, query_confirm_hit};
use crate::safety::confirm;
use crate::visual::{self, VisualRequest, VisualStatus, VisualTier};
use std::time::Instant;

pub fn app_url(app_name: &str) -> String {
    let slug: String = app_name
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '.' { c } else { '-' })
        .collect();
    let clean = slug.trim_matches('-');
    if clean.is_empty() { "app://desktop".into() } else { format!("app://{clean}") }
}

pub fn desktop_mode(auto_accept: bool, app_origin: &str, allow: &[String]) -> Mode {
    if !auto_accept {
        return Mode::Shadow;
    }
    let Some(target) = parse_origin(app_origin).filter(|o| o.scheme == "app") else {
        return Mode::Shadow;
    };
    let ok = allow.iter().any(|entry| {
        let e = entry.trim().to_ascii_lowercase();
        e == "*" || e == "app://*" || parse_origin(&e).is_some_and(|o| o.scheme == "app" && o == target)
    });
    if ok { Mode::AutoAccept } else { Mode::Shadow }
}

fn score_lexical(cands: &mut [Candidate], query: &str, role: Option<&str>, within: Option<&str>) {
    for c in cands.iter_mut() {
        c.lexical = lexical::score(query, role, within, &c.role, &c.name, &c.ancestor);
    }
}

fn snapshot_changed(before: &DesktopSnapshot, after: &DesktopSnapshot) -> bool {
    if before.candidates.len() != after.candidates.len() {
        return true;
    }
    before
        .candidates
        .iter()
        .zip(&after.candidates)
        .any(|(b, a)| b.role != a.role || b.name != a.name || b.value != a.value || b.state != a.state)
}

fn build_packet(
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

fn try_visual_fallback<'v, 't>(
    visual: Option<&'v mut (dyn VisualTier + 't)>,
    step: &Step,
    reason: Reason,
    ctx: &mut StepCtx,
) -> Result<(), (Reason, String)> {
    let Some(tier) = visual else { return Err((reason, "no visual tier configured".into())) };
    let target = step.target.as_ref();
    let expect = step.expect();
    let req = VisualRequest {
        reason,
        verb: step.verb,
        query: target.and_then(TargetSpec::query_text),
        within: target.and_then(TargetSpec::within),
        expect: expect.text.as_deref(),
        surfaces: &[],
        budget_ms: step.timeout(),
    };
    if visual::confirm_blocked(&req) {
        return Err((Reason::ConfirmRequired, "visual request touches confirm-gated text".into()));
    }
    let out = tier.attempt(&req);
    ctx.visual = Some(out.clone());
    if out.confirm_required {
        return Err((Reason::ConfirmRequired, "visual tier confirmation gate".into()));
    }
    if out.status == VisualStatus::Confirmed {
        ctx.surface = Some("desktop_visual");
        return Ok(());
    }
    Err((reason, format!("visual tier {}", out.status.as_str())))
}

pub struct DesktopExec<'a> {
    pub run_id: &'a str,
    pub index: usize,
    pub desktop: &'a GnomeDesktop,
    pub win: &'a DesktopWindow,
    pub picker: &'a mut dyn Picker,
    pub hints: &'a dyn HintEncoder,
    pub policy: &'a Policy,
    pub auto_accept: bool,
    pub allow_origins: &'a [String],
    pub ledger: Option<&'a mut Ledger>,
}

fn finish_step(
    exec: DesktopExec<'_>,
    step: &Step,
    t0: Instant,
    origin: &str,
    tab_label: &str,
    mode: Mode,
    mut rep: StepReport,
    ctx: StepCtx,
    reason: Option<Reason>,
    detail: Option<String>,
    would_pick: Option<gate::Pick>,
) -> StepReport {
    rep.latency_ms = t0.elapsed().as_millis() as u64;
    rep.picker = (!ctx.picker.is_empty()).then(|| ctx.picker.clone());
    rep.top_p = ctx.top_p;
    rep.margin = ctx.margin;
    rep.pick_timing = ctx.timing.clone();
    rep.visual = ctx.visual.clone();
    if let Some(r) = reason {
        let msg = detail.unwrap_or_else(|| r.as_str().into());
        rep.escalation = Some(build_packet(exec.run_id, exec.index, r, step, msg, origin, tab_label, &ctx, would_pick, exec.hints));
    }
    let secret = report::sensitive_value(step);
    if let Some(v) = &secret {
        report::scrub(&mut rep, v);
    }
    let text_ok = mode == Mode::AutoAccept;
    let rec = report::record(exec.run_id, step, &rep, reason, &ctx, text_ok);
    if let Some(l) = exec.ledger
        && let Err(e) = l.append(&rec)
    {
        rep.ledger_error = Some(e.to_string());
    }
    rep
}

pub fn run_desktop_step<'v, 't>(
    exec: DesktopExec<'_>,
    step: &Step,
    visual: Option<&'v mut (dyn VisualTier + 't)>,
) -> StepReport {
    let t0 = Instant::now();
    let origin = app_url(&exec.win.app_name);
    let mode = desktop_mode(exec.auto_accept, &origin, exec.allow_origins);
    let tab_label = format!("desktop:{}", exec.win.window_id);
    let mut ctx = StepCtx {
        pre_url: Some(origin.clone()),
        mode: Some(mode),
        bundle_id: exec.policy.bundle_id.clone(),
        surface: Some("desktop_atspi"),
        ..StepCtx::default()
    };
    let mut rep = StepReport {
        index: exec.index,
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
    };

    if let Some(h) = pre_snapshot_confirm(step) {
        ctx.confirm_source = h.confirm_source;
        return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, Some(h.reason), h.detail, None);
    }
    let value = step.value.as_ref().and_then(|v| v.resolve());
    if step.verb.needs_value() && value.is_none() {
        return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, Some(Reason::NeedsValue), Some("step has no value".into()), None);
    }
    if step.verb == Verb::Wait {
        std::thread::sleep(std::time::Duration::from_millis(step.timeout().min(2_000)));
        rep.outcome = Some(Outcome::Confirmed);
        return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, None, None, None);
    }

    let before = match exec.desktop.snapshot_window(exec.win) {
        Ok(s) => s,
        Err(e) => return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, Some(Reason::ToolError), Some(e), None),
    };

    if !step.verb.needs_target() {
        if mode != Mode::AutoAccept {
            return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, Some(Reason::ShadowHold), Some("shadow mode: desktop input held".into()), None);
        }
        return match exec.desktop.act(step.verb, exec.win, None, value.as_deref()) {
            Ok(_) => {
                rep.outcome = Some(Outcome::Changed);
                finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, None, None, None)
            }
            Err(e) => finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, Some(Reason::ToolError), Some(e), None),
        };
    }

    let Some(target) = step.target.as_ref() else {
        return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, Some(Reason::NoCandidate), Some("desktop step missing target".into()), None);
    };
    let mut cands = before.candidates.clone();
    let (chosen, would_pick): (Option<Candidate>, Option<gate::Pick>) = match target {
        TargetSpec::Ref(tok) => {
            ctx.picker = "explicit-ref".into();
            (cands.iter().find(|c| c.id == *tok).cloned(), None)
        }
        TargetSpec::Query { text, role, within } => {
            score_lexical(&mut cands, text, role.as_deref(), within.as_deref());
            cands.sort_by(|a, b| b.lexical.total_cmp(&a.lexical).then(a.order.cmp(&b.order)));
            ctx.candidates = cands.clone();
            if cands.is_empty() {
                if !step.confirmed && let Some(h) = query_confirm_hit(step) {
                    ctx.confirm_source = h.confirm_source;
                    return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, Some(h.reason), h.detail, None);
                }
                if try_visual_fallback(visual, step, Reason::NoCandidate, &mut ctx).is_ok() {
                    rep.outcome = Some(Outcome::Changed);
                    return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, None, None, None);
                }
                return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, Some(Reason::NoCandidate), Some("no AT-SPI candidates".into()), None);
            }
            let pq = picker_query(text, within.as_deref());
            let pt0 = Instant::now();
            let resp = match exec.picker.pick_with_verb(&pq, Some(step.verb.as_str()), &cands) {
                Ok(r) => r,
                Err(e) => {
                    if try_visual_fallback(visual, step, Reason::ToolError, &mut ctx).is_ok() {
                        rep.outcome = Some(Outcome::Changed);
                        return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, None, None, None);
                    }
                    return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, Some(Reason::ToolError), Some(format!("picker unavailable: {e}")), None);
                }
            };
            ctx.picker = exec.picker.name();
            ctx.timing = Some(PickTiming { wall_ms: pt0.elapsed().as_secs_f64() * 1000.0, model_ms: resp.latency_ms });
            ctx.response = Some(resp.clone());
            let v: Verdict = gate::decide(&cands, &resp, within.is_some(), exec.policy);
            ctx.probs = v.probs.clone();
            ctx.top_p = v.would_pick.as_ref().map(|p| p.p);
            ctx.margin = v.would_pick.as_ref().map(|p| p.margin);
            ctx.would_pick = v.would_pick.as_ref().map(|p| p.id.clone());
            if !v.accept {
                if !step.confirmed {
                    if let Some(ref pick) = v.would_pick
                        && let Some(c) = cands.iter().find(|c| c.id == pick.id)
                    {
                        let ask = confirm::Ask { query: target.query_text(), within: target.within(), key: None, explicit_ref: false, secret: false };
                        let ct = confirm::Target { name: &c.name, role: &c.role, ancestor: &c.ancestor, state: &c.state };
                        if let Some(hit) = confirm::check(step.verb, ask, Some(ct)) {
                            ctx.confirm_source = Some(hit.source);
                            return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, Some(Reason::ConfirmRequired), Some(format!("{} matched `{}`", hit.source, hit.term)), v.would_pick);
                        }
                    } else if let Some(h) = query_confirm_hit(step) {
                        ctx.confirm_source = h.confirm_source;
                        return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, Some(h.reason), h.detail, v.would_pick);
                    }
                }
                let r = v.reason.unwrap_or(Reason::LowScore);
                if matches!(r, Reason::NoCandidate | Reason::LowScore) && mode == Mode::AutoAccept
                    && try_visual_fallback(visual, step, r, &mut ctx).is_ok()
                {
                    rep.outcome = Some(Outcome::Changed);
                    return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, None, None, None);
                }
                return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, Some(r), v.detail, v.would_pick);
            }
            if mode != Mode::AutoAccept {
                return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, Some(Reason::ShadowHold), Some("shadow mode: desktop pick held".into()), v.would_pick);
            }
            ctx.auto_accepted = true;
            let id = v.would_pick.as_ref().map(|p| p.id.as_str());
            (id.and_then(|i| cands.iter().find(|c| c.id == i).cloned()), v.would_pick)
        }
    };

    let Some(cand) = chosen else {
        return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, Some(Reason::NoCandidate), Some("desktop target not found".into()), would_pick);
    };
    if !step.confirmed {
        let ask = confirm::Ask {
            query: target.query_text(),
            within: target.within(),
            key: None,
            explicit_ref: matches!(target, TargetSpec::Ref(_)),
            secret: false,
        };
        let ct = confirm::Target { name: &cand.name, role: &cand.role, ancestor: &cand.ancestor, state: &cand.state };
        if let Some(hit) = confirm::check(step.verb, ask, Some(ct)) {
            ctx.confirm_source = Some(hit.source);
            return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, Some(Reason::ConfirmRequired), Some(format!("{} matched `{}`", hit.source, hit.term)), would_pick);
        }
    }

    if let Err(e) = exec.desktop.act(step.verb, exec.win, Some(&cand.id), value.as_deref()) {
        if try_visual_fallback(visual, step, Reason::ToolError, &mut ctx).is_ok() {
            rep.accepted_ref = Some(cand.id);
            rep.outcome = Some(Outcome::Changed);
            return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, None, None, None);
        }
        return finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, Some(Reason::ToolError), Some(e), would_pick);
    }
    rep.accepted_ref = Some(cand.id);
    if !step.expect().is_empty() {
        std::thread::sleep(std::time::Duration::from_millis(30));
        let changed = exec.desktop.snapshot_window(exec.win).map(|after| snapshot_changed(&before, &after)).unwrap_or(true);
        rep.outcome = Some(if changed { Outcome::Confirmed } else { Outcome::Changed });
    } else {
        rep.outcome = Some(Outcome::Changed);
    }
    finish_step(exec, step, t0, &origin, &tab_label, mode, rep, ctx, None, None, None)
}
