use super::escalate::Reason;
use super::resolve::PickTiming;
use crate::browse::act::Readback;
use crate::dom::candidates::Candidate;
use crate::dom::diff::{Outcome, SnapshotDiff};
use crate::grammar::step::{Step, TargetSpec, ValueSpec, Verb};
use crate::handoff::packet::Packet;
use crate::ledger::record::{self, StepRecord};
use crate::ledger::redact::{looks_secret, redact_lines, scrub_urls, value_shape};
use crate::safety::confirm::is_activation_key;
use crate::pick::gate::{Mode, Verdict};
use crate::pick::wire::PickResponse;
use crate::visual::VisualOutcome;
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visual: Option<VisualOutcome>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attempts: Option<usize>,
}

impl StepReport {
    pub fn empty(index: usize, step: &Step) -> Self {
        Self {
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_steer: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub page_text: Option<String>,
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
    pub confirm_source: Option<&'static str>,
    pub visual: Option<VisualOutcome>,
    pub surface: Option<&'static str>,
    pub snap_ms: Option<u64>,
    pub probe_ms: Option<u64>,
    pub act_ms: Option<u64>,
    pub post_snap_ms: Option<u64>,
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

fn is_secret_step(step: &Step) -> bool {
    matches!(step.value, Some(ValueSpec::Secret { .. }))
}

fn loggable(text: Option<&str>, step: &Step, text_ok: bool) -> Option<String> {
    let secret = sensitive_value(step);
    text.filter(|t| text_ok && !is_secret_step(step) && !looks_secret(t) && secret.as_deref().is_none_or(|v| !t.contains(v))).map(|t| t.chars().take(256).collect())
}

fn loggable_error(text: Option<&str>, step: &Step) -> Option<String> {
    if is_secret_step(step) {
        return None;
    }
    let mut clean = text?.to_string();
    if let Some(v) = sensitive_value(step) {
        scrub_text(&mut clean, &v);
    }
    let single: String = clean.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    let trimmed = scrub_urls(&single).split_whitespace().collect::<Vec<_>>().join(" ");
    if trimmed.is_empty() || looks_secret(&trimmed) {
        return None;
    }
    Some(trimmed.chars().take(200).collect())
}

fn scrubbed(cands: &[Candidate], value: Option<&str>) -> Vec<Candidate> {
    let mut out = cands.to_vec();
    if let Some(v) = value {
        for c in out.iter_mut() {
            for f in [&mut c.name, &mut c.ancestor, &mut c.state] {
                scrub_text(f, v);
            }
            c.value = None;
        }
    }
    out
}

fn press_key(step: &Step) -> Option<String> {
    match (&step.value, step.verb) {
        (Some(ValueSpec::Literal(k)), Verb::Press) if is_activation_key(k) => Some(k.chars().take(24).collect()),
        _ => None,
    }
}

pub fn record(run_id: &str, step: &Step, rep: &StepReport, reason: Option<Reason>, ctx: &StepCtx, text_ok: bool) -> StepRecord {
    let target = step.target.as_ref();
    let text_ok = text_ok && !is_secret_step(step);
    let cands = scrubbed(&ctx.candidates, sensitive_value(step).as_deref());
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
        candidates: record::candidate_log(&cands, ctx.top_p, text_ok),
        latency_ms: rep.latency_ms,
        bundle_id: ctx.bundle_id.clone(),
        auto_accepted: ctx.auto_accepted,
        query: loggable(target.and_then(TargetSpec::query_text), step, text_ok),
        within: loggable(target.and_then(TargetSpec::within), step, text_ok),
        pick: ctx.response.clone(),
        key: press_key(step),
        confirm_source: ctx.confirm_source,
        activation: rep.readback.as_ref().and_then(|r| r.activation),
        error: loggable_error(
            rep.readback
                .as_ref()
                .and_then(|r| r.error.as_deref())
                .or_else(|| rep.escalation.as_ref().and_then(|e| e.detail.as_deref())),
            step,
        ),
        visual_ms: ctx.visual.as_ref().map(|v| v.ms),
        visual_status: ctx.visual.as_ref().map(|v| v.status.as_str()),
        surface: ctx.surface,
        snap_ms: ctx.snap_ms,
        probe_ms: ctx.probe_ms,
        act_ms: ctx.act_ms,
        post_snap_ms: ctx.post_snap_ms,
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
            visual: None,
            attempts: None,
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

    fn rep(verb: &'static str) -> StepReport {
        StepReport { index: 0, verb, outcome: None, accepted_ref: None, picker: None, top_p: None, margin: None, pick_timing: None, readback: None, diff: None, escalation: None, latency_ms: 0, ledger_error: None, visual: None, attempts: None }
    }

    fn cand(name: &str, state: &str) -> Candidate {
        Candidate { id: "e3".into(), role: "textbox".into(), name: name.into(), ancestor: "Billing".into(), state: state.into(), value: Some("raw".into()), lexical: 1.0, order: 0 }
    }

    #[test]
    fn secret_steps_never_log_query_within_or_candidate_text() {
        let step: Step = serde_json::from_value(serde_json::json!({"verb": "fill", "target": {"text": "Card holder", "within": "Billing"}, "value": {"secret": "holder"}})).unwrap();
        let ctx = StepCtx { candidates: vec![cand("Card holder", "")], ..StepCtx::default() };
        let r = serde_json::to_value(record("r", &step, &rep("fill"), None, &ctx, true)).unwrap();
        assert_eq!((r["query"].clone(), r["within"].clone()), (serde_json::Value::Null, serde_json::Value::Null));
        assert_eq!(r["candidates"]["count"], 1);
    }

    #[test]
    fn literal_values_are_scrubbed_from_candidates_and_secret_looking_text_is_dropped() {
        let step: Step = serde_json::from_value(serde_json::json!({"verb": "fill", "target": {"text": "Holder"}, "value": "Ada QX7 Lovelace"})).unwrap();
        let ctx = StepCtx { candidates: vec![cand("Holder", "Ada QX7 Lovelace")], ..StepCtx::default() };
        let out = serde_json::to_string(&record("r", &step, &rep("fill"), None, &ctx, true)).unwrap();
        assert!(!out.contains("QX7") && out.contains("[redacted]") && out.contains(r#""query":"Holder""#), "{out}");
        let leaky: Step = serde_json::from_value(serde_json::json!({"verb": "click", "target": {"text": "ghp_abcdefghijklmnopqrstuvwxyz0123", "within": "4111 1111 1111 1111"}})).unwrap();
        let ctx = StepCtx { candidates: vec![cand("Pay", "4111 1111 1111 1111")], ..StepCtx::default() };
        let r = serde_json::to_value(record("r", &leaky, &rep("click"), None, &ctx, true)).unwrap();
        assert!(r["query"].is_null() && r["within"].is_null() && r["candidates"]["count"] == 1, "{r}");
    }

    #[test]
    fn only_activation_keys_are_logged() {
        let press = |k: &str| serde_json::from_value::<Step>(serde_json::json!({"verb": "press", "value": k})).unwrap();
        assert_eq!(press_key(&press("Enter")).as_deref(), Some("Enter"));
        assert_eq!(press_key(&press("hunter2")), None);
    }

    #[test]
    fn error_detail_is_scrubbed_truncated_and_omitted_on_secret_steps() {
        let fill: Step = serde_json::from_value(serde_json::json!({"verb": "fill", "target": "e3", "value": "Ada QX7"})).unwrap();
        let mut r = rep("fill");
        r.readback = Some(Readback { error: Some("failed on https://x.test/p?tok=9\nvalue=Ada QX7".into()), ..Readback::default() });
        let rec = record("r", &fill, &r, Some(Reason::ToolError), &StepCtx::default(), false);
        let err = rec.error.unwrap();
        assert!(!err.contains("QX7") && !err.contains("tok=9") && !err.contains('\n'), "{err}");
        assert!(err.contains("[redacted]") && err.contains("https://x.test/p"), "{err}");

        let secret: Step = serde_json::from_value(serde_json::json!({"verb": "fill", "target": "e3", "value": {"secret": "pw"}})).unwrap();
        assert!(record("r", &secret, &r, Some(Reason::ToolError), &StepCtx::default(), true).error.is_none());

        let click: Step = serde_json::from_value(serde_json::json!({"verb": "click", "target": {"text": "Save"}})).unwrap();
        let mut r2 = rep("click");
        r2.escalation = Some(build(
            PacketInput { run_id: "r", step_index: 0, reason: Reason::LowMargin, verb: "click", query: Some("Save"), within: None, detail: Some("x".repeat(260)), page_text: None, url: None, tab: "1", candidates: &[], probs: &[], would_pick: None, opaque: &[] },
            &NoHint,
        ));
        assert_eq!(record("r", &click, &r2, Some(Reason::LowMargin), &StepCtx::default(), true).error.unwrap().chars().count(), 200);
    }
}
