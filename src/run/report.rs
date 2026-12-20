use super::escalate::Reason;
use super::resolve::PickTiming;
use crate::browse::act::Readback;
use crate::dom::candidates::Candidate;
use crate::dom::diff::{Outcome, SnapshotDiff};
use crate::grammar::step::{Step, TargetSpec, ValueSpec, Verb};
use crate::handoff::packet::Packet;
use crate::ledger::record::{self, StepRecord};
use crate::ledger::redact::{redact_lines, value_shape};
use crate::pick::gate::{Mode, Verdict};
use crate::pick::wire::PickResponse;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct StepReport {
    pub index: usize,
    pub verb: &'static str,
    pub outcome: Option<Outcome>,
    pub accepted_ref: Option<String>,
    pub picker: Option<String>,
    pub top_p: Option<f64>,
    pub margin: Option<f64>,
    pub pick_timing: Option<PickTiming>,
    pub readback: Option<Readback>,
    pub diff: Option<SnapshotDiff>,
    pub escalation: Option<Packet>,
    pub latency_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ledger_error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RunReport {
    pub run_id: String,
    pub tab: Option<String>,
    pub mode: Mode,
    pub completed: usize,
    pub halted_at: Option<usize>,
    pub steps: Vec<StepReport>,
    pub ledger: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ResolveReport {
    pub run_id: String,
    pub tab: String,
    pub shadow: bool,
    pub accepted_ref: Option<String>,
    pub verdict: Option<Verdict>,
    pub pick_timing: Option<PickTiming>,
    pub escalation: Option<Packet>,
}

#[derive(Default)]
pub struct StepCtx {
    pub candidates: Vec<Candidate>,
    pub probs: Vec<f64>,
    pub picker: String,
    pub top_p: Option<f64>,
    pub margin: Option<f64>,
    pub would_pick: Option<String>,
    pub timing: Option<PickTiming>,
    pub pre_url: Option<String>,
    pub mode: Option<Mode>,
    pub response: Option<PickResponse>,
    pub auto_accepted: bool,
    pub bundle_id: Option<String>,
}

pub fn sensitive_value(step: &Step) -> Option<String> {
    let secret = matches!(step.value, Some(ValueSpec::Secret { .. }));
    if secret || step.verb == Verb::Fill {
        step.value.as_ref().and_then(ValueSpec::resolve).filter(|v| !v.is_empty())
    } else {
        None
    }
}

fn scrub_text(t: &mut String, value: &str) {
    if t.contains(value) {
        *t = t.replace(value, "[redacted]");
    }
}

pub fn scrub(rep: &mut StepReport, value: &str) {
    if let Some(d) = rep.diff.as_mut() {
        redact_lines(&mut d.added, value);
        redact_lines(&mut d.removed, value);
    }
    if let Some(e) = rep.readback.as_mut().and_then(|r| r.error.as_mut()) {
        scrub_text(e, value);
    }
    if let Some(p) = rep.escalation.as_mut() {
        if let Some(d) = p.detail.as_mut() {
            scrub_text(d, value);
        }
        if let Some(t) = p.page_text.as_mut() {
            scrub_text(&mut t.untrusted, value);
        }
        for c in p.candidates.iter_mut() {
            scrub_text(&mut c.name.untrusted, value);
            scrub_text(&mut c.state.untrusted, value);
        }
    }
}

fn loggable(text: Option<&str>, step: &Step, text_ok: bool) -> Option<String> {
    let secret = sensitive_value(step);
    text.filter(|t| text_ok && secret.as_deref().is_none_or(|v| !t.contains(v))).map(|t| t.chars().take(256).collect())
}

pub fn record(run_id: &str, step: &Step, rep: &StepReport, reason: Option<Reason>, ctx: &StepCtx, text_ok: bool) -> StepRecord {
    let target = step.target.as_ref();
    StepRecord {
        kind: "step",
        ts_ms: record::now_ms(),
        run_id: run_id.to_string(),
        step_index: rep.index,
        verb: step.verb.as_str(),
        target_kind: match &step.target {
            Some(TargetSpec::Ref(_)) => "ref",
            Some(TargetSpec::Query { .. }) => "query",
            None => "none",
        },
        url: record::clean_url(ctx.pre_url.as_deref()),
        mode: ctx.mode.unwrap_or(Mode::Shadow),
        picker: ctx.picker.clone(),
        outcome: rep.outcome.map(Outcome::as_str),
        reason: reason.map(Reason::as_str),
        accepted_ref: rep.accepted_ref.clone(),
        would_pick: ctx.would_pick.clone(),
        top_p: ctx.top_p,
        margin: ctx.margin,
        pick_ms: ctx.timing.as_ref().map(|t| t.wall_ms),
        model_ms: ctx.timing.as_ref().and_then(|t| t.model_ms),
        value: step.value.as_ref().map(|v| value_shape(v.class(), v.resolve().as_deref())),
        candidates: record::candidate_log(&ctx.candidates, ctx.top_p, text_ok),
        latency_ms: rep.latency_ms,
        bundle_id: ctx.bundle_id.clone(),
        auto_accepted: ctx.auto_accepted,
        query: loggable(target.and_then(TargetSpec::query_text), step, text_ok),
        within: loggable(target.and_then(TargetSpec::within), step, text_ok),
        pick: ctx.response.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handoff::packet::{NoHint, PacketInput, build};

    #[test]
    fn secret_plaintext_never_survives_in_report() {
        let step: Step = serde_json::from_value(serde_json::json!({"verb": "fill", "target": "e3", "value": "Ada QX7 Lovelace"})).unwrap();
        let v = sensitive_value(&step).unwrap();
        let c = Candidate { id: "e3".into(), role: "textbox".into(), name: "Holder".into(), ancestor: "Billing".into(), state: "Ada QX7 Lovelace".into(), value: None, lexical: 1.0, order: 0 };
        let packet = build(
            PacketInput { run_id: "r", step_index: 0, reason: Reason::NoEffect, verb: "fill", query: None, within: None, detail: Some("typed Ada QX7 Lovelace".into()), page_text: Some("echo Ada QX7 Lovelace"), url: None, tab: "1", candidates: &[c], probs: &[], would_pick: None, opaque: &[] },
            &NoHint,
        );
        let mut rep = StepReport {
            index: 0,
            verb: "fill",
            outcome: None,
            accepted_ref: None,
            picker: None,
            top_p: None,
            margin: None,
            pick_timing: None,
            readback: Some(Readback { error: Some("x Ada QX7 Lovelace".into()), ..Readback::default() }),
            diff: Some(SnapshotDiff { added: vec!["- textbox \"Holder\": Ada QX7 Lovelace".into()], removed: vec!["- textbox \"Holder\"".into()], url_changed: false }),
            escalation: Some(packet),
            latency_ms: 0,
            ledger_error: None,
        };
        scrub(&mut rep, &v);
        let out = serde_json::to_string(&rep).unwrap();
        assert!(!out.contains("QX7"), "{out}");
        assert!(out.contains("[redacted]"));
    }

    #[test]
    fn non_fill_literal_values_are_not_treated_as_secret() {
        let step: Step = serde_json::from_value(serde_json::json!({"verb": "select", "target": "e4", "value": "Mexico"})).unwrap();
        assert!(sensitive_value(&step).is_none());
    }
}
