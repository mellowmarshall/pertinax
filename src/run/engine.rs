use super::escalate::{self, Reason};
use super::resolve::{self, Halt};
use crate::browse::act::{self, Driver, Readback};
use crate::browse::snapshot::Snapshot;
use crate::dom::candidates::Candidate;
use crate::dom::diff::{self, Outcome, SnapshotDiff};
use crate::grammar::step::{Plan, Step, TargetSpec, Verb};
use crate::handoff::packet::{self, HintEncoder, Packet, PacketInput};
use crate::ledger::record::{self, StepRecord};
use crate::ledger::redact::{origin, value_shape};
use crate::ledger::writer::Ledger;
use crate::pick::gate::{self, Mode};
use crate::pick::wire::Picker;
use serde::Serialize;
use std::time::Instant;

#[derive(Debug, Clone, Serialize)]
pub struct StepReport {
    pub index: usize,
    pub verb: &'static str,
    pub outcome: Option<Outcome>,
    pub accepted_ref: Option<String>,
    pub readback: Option<Readback>,
    pub diff: Option<SnapshotDiff>,
    pub escalation: Option<Packet>,
    pub latency_ms: u64,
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
    pub verdict: Option<crate::pick::gate::Verdict>,
    pub escalation: Option<Packet>,
}

pub struct Engine<'a> {
    pub driver: &'a mut dyn Driver,
    pub picker: &'a mut dyn Picker,
    pub hints: &'a dyn HintEncoder,
    pub ledger: Option<&'a mut Ledger>,
    pub run_id: String,
    pub allow_origins: Vec<String>,
    pub auto_accept: bool,
    tab: String,
    url: Option<String>,
}

type StepOk = (Outcome, Option<String>, Option<Readback>, Option<SnapshotDiff>);
type StepErr = Box<(Box<Halt>, Option<Readback>, Option<SnapshotDiff>)>;

struct StepCtx {
    candidates: Vec<Candidate>,
    probs: Vec<f64>,
    picker: String,
    top_p: Option<f64>,
    margin: Option<f64>,
    would_pick: Option<String>,
}

pub fn new_run_id() -> String {
    format!("r{:x}{:04x}", record::now_ms(), std::process::id() & 0xffff)
}

impl<'a> Engine<'a> {
    pub fn new(driver: &'a mut dyn Driver, picker: &'a mut dyn Picker, hints: &'a dyn HintEncoder, ledger: Option<&'a mut Ledger>) -> Engine<'a> {
        Engine { driver, picker, hints, ledger, run_id: new_run_id(), allow_origins: Vec::new(), auto_accept: false, tab: String::new(), url: None }
    }

    pub fn attach(&mut self, plan: &Plan) -> Result<(), String> {
        self.allow_origins = plan.allow_origins.clone();
        self.auto_accept = plan.auto_accept;
        match (&plan.tab, &plan.url) {
            (Some(t), _) => {
                self.tab = t.clone();
                self.url = act::current_url(self.driver, t);
                Ok(())
            }
            (None, Some(u)) => {
                let (tab, url) = act::open_tab(self.driver, u, &self.allow_origins)?;
                self.tab = tab;
                self.url = Some(url);
                Ok(())
            }
            (None, None) => Err("plan needs `url` or `tab`".into()),
        }
    }

    pub fn mode(&self) -> Mode {
        let o = self.url.as_deref().and_then(origin);
        gate::mode_for(self.auto_accept, o.as_deref(), &self.allow_origins)
    }

    pub fn run(&mut self, plan: &Plan) -> RunReport {
        let mut report = RunReport { run_id: self.run_id.clone(), tab: None, mode: Mode::Shadow, completed: 0, halted_at: None, steps: Vec::new(), ledger: None, error: None };
        if let Err(e) = self.attach(plan) {
            report.error = Some(e);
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
        let mut ctx = StepCtx { candidates: Vec::new(), probs: Vec::new(), picker: String::new(), top_p: None, margin: None, would_pick: None };
        let result = self.execute(step, &mut ctx);
        let latency_ms = t0.elapsed().as_millis() as u64;
        let mut rep = StepReport { index, verb: step.verb.as_str(), outcome: None, accepted_ref: None, readback: None, diff: None, escalation: None, latency_ms };
        let reason = match result {
            Ok((outcome, r, rb, d)) => {
                rep.outcome = Some(outcome);
                rep.accepted_ref = r;
                rep.readback = rb;
                rep.diff = d;
                None
            }
            Err(e) => {
                let (halt, rb, d) = *e;
                rep.readback = rb;
                rep.diff = d;
                if ctx.candidates.is_empty() {
                    ctx.candidates = halt.candidates.clone();
                    ctx.probs = halt.probs.clone();
                }
                if !halt.picker.is_empty() {
                    ctx.picker = halt.picker.clone();
                }
                ctx.top_p = halt.would_pick.as_ref().map(|p| p.p);
                ctx.margin = halt.would_pick.as_ref().map(|p| p.margin);
                ctx.would_pick = halt.would_pick.as_ref().map(|p| p.id.clone());
                rep.escalation = Some(self.packet(index, step, &halt, &ctx));
                Some(halt.reason)
            }
        };
        self.log(index, step, &rep, reason, &ctx);
        rep
    }

    fn packet(&self, index: usize, step: &Step, halt: &Halt, ctx: &StepCtx) -> Packet {
        let target = step.target.as_ref();
        packet::build(
            PacketInput {
                run_id: &self.run_id,
                step_index: index,
                reason: halt.reason,
                verb: step.verb.as_str(),
                query: target.and_then(TargetSpec::query_text),
                within: target.and_then(TargetSpec::within),
                detail: halt.detail.clone(),
                url: self.url.as_deref(),
                tab: &self.tab,
                candidates: &ctx.candidates,
                probs: &ctx.probs,
                would_pick: halt.would_pick.clone(),
                opaque: &halt.opaque,
            },
            self.hints,
        )
    }

    fn log(&mut self, index: usize, step: &Step, rep: &StepReport, reason: Option<Reason>, ctx: &StepCtx) {
        let text_ok = self.url.as_deref().and_then(origin).is_some_and(|o| gate::origin_allowed(&o, &self.allow_origins));
        let rec = StepRecord {
            kind: "step",
            ts_ms: record::now_ms(),
            run_id: self.run_id.clone(),
            step_index: index,
            verb: step.verb.as_str(),
            target_kind: match &step.target {
                Some(TargetSpec::Ref(_)) => "ref",
                Some(TargetSpec::Query { .. }) => "query",
                None => "none",
            },
            url: record::clean_url(self.url.as_deref()),
            mode: self.mode(),
            picker: ctx.picker.clone(),
            outcome: rep.outcome.map(Outcome::as_str),
            reason: reason.map(Reason::as_str),
            accepted_ref: rep.accepted_ref.clone(),
            would_pick: ctx.would_pick.clone(),
            top_p: ctx.top_p,
            margin: ctx.margin,
            value: step.value.as_ref().map(|v| value_shape(v.class(), v.resolve().as_deref())),
            candidates: record::candidate_log(&ctx.candidates, ctx.top_p, text_ok),
            latency_ms: rep.latency_ms,
        };
        if let Some(l) = self.ledger.as_deref_mut() {
            let _ = l.append(&rec);
        }
    }

    fn snapshot(&mut self) -> Result<Snapshot, Box<Halt>> {
        act::snapshot(self.driver, &self.tab).map(|(s, _)| s).map_err(|e| Box::new(Halt::new(Reason::ToolError, e)))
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
        let mode = self.mode();
        let resolved = resolve::resolve(self.driver, &self.tab, &before, step, self.picker, mode).map_err(bare)?;
        ctx.candidates = resolved.candidates;
        ctx.picker = resolved.picker;
        if let Some(v) = &resolved.verdict {
            ctx.probs = v.probs.clone();
            ctx.top_p = v.would_pick.as_ref().map(|p| p.p);
            ctx.margin = v.would_pick.as_ref().map(|p| p.margin);
        }
        let before_url = self.url.clone();
        let rb = act::dispatch(self.driver, &self.tab, step.verb, resolved.ref_id.as_deref(), value.as_deref(), step.timeout(), before_url.as_deref());
        if let Some(r) = escalate::from_readback(&rb) {
            let detail = rb.error.clone().or(rb.dialog.clone()).or(rb.challenge.clone());
            return Err(Box::new((Box::new(Halt::new(r, detail)), Some(rb), None)));
        }
        if let Some(u) = &rb.url {
            self.url = Some(u.clone());
        }
        let after_url = self.url.clone();
        let cross_origin = before_url.as_deref().and_then(origin) != after_url.as_deref().and_then(origin);
        if rb.url_changed && expect.url.is_none() && (step.verb != Verb::Click || cross_origin) {
            return Err(Box::new((Box::new(Halt::new(Reason::UnexpectedNav, after_url.as_deref().map(crate::ledger::redact::strip_url))), Some(rb), None)));
        }
        let after = self.snapshot().map_err(|h| Box::new((h, Some(rb.clone()), None)))?;
        let d = diff::diff(&before, &after, before_url.as_deref(), after_url.as_deref());
        let outcome = diff::classify(step.verb, &expect, &d, &rb, &after, after_url.as_deref());
        match outcome {
            Outcome::NoEffect => Err(Box::new((Box::new(Halt::new(Reason::NoEffect, "no dom, url or readback change".to_string())), Some(rb), Some(d)))),
            Outcome::Contradicted => Err(Box::new((Box::new(Halt::new(Reason::Contradicted, "page changed but expectation failed".to_string())), Some(rb), Some(d)))),
            o => Ok((o, resolved.ref_id, Some(rb), Some(d))),
        }
    }

    pub fn resolve_only(&mut self, step: &Step) -> ResolveReport {
        let mut ctx = StepCtx { candidates: Vec::new(), probs: Vec::new(), picker: String::new(), top_p: None, margin: None, would_pick: None };
        let outcome = resolve::pre_snapshot_confirm(step).map(Err).unwrap_or_else(|| {
            let snap = self.snapshot()?;
            resolve::resolve(self.driver, &self.tab, &snap, step, self.picker, Mode::AutoAccept)
        });
        let mut rep = ResolveReport { run_id: self.run_id.clone(), tab: self.tab.clone(), shadow: self.mode() == Mode::Shadow, accepted_ref: None, verdict: None, escalation: None };
        match outcome {
            Ok(r) => {
                rep.accepted_ref = r.ref_id;
                rep.verdict = r.verdict;
                ctx.candidates = r.candidates;
                ctx.picker = r.picker;
                let probs = rep.verdict.as_ref().map(|v| v.probs.clone()).unwrap_or_default();
                let halt = Halt { candidates: ctx.candidates.clone(), probs: probs.clone(), picker: ctx.picker.clone(), ..Halt::new(Reason::ShadowHold, "resolve only; no action taken".to_string()) };
                ctx.probs = probs;
                rep.escalation = Some(self.packet(0, step, &halt, &ctx));
            }
            Err(h) => {
                ctx.candidates = h.candidates.clone();
                ctx.probs = h.probs.clone();
                rep.escalation = Some(self.packet(0, step, &h, &ctx));
            }
        }
        rep
    }

    fn assert(&mut self, step: &Step, value: Option<&str>) -> Result<Outcome, Box<Halt>> {
        let expect = step.expect();
        match step.verb {
            Verb::Wait => {
                let text = expect.text.as_deref().or(value);
                let rb = act::wait_for(self.driver, &self.tab, text, expect.url.as_deref(), step.timeout());
                if rb.timed_out {
                    return Err(Box::new(Halt::new(Reason::Timeout, rb.error)));
                }
                if !rb.ok {
                    return Err(Box::new(Halt::new(Reason::ToolError, rb.error)));
                }
                if let Some(u) = rb.url {
                    self.url = Some(u);
                }
                Ok(Outcome::Confirmed)
            }
            Verb::AssertUrl => {
                let want = expect.url.as_deref().or(value).unwrap_or_default().to_string();
                let now = act::current_url(self.driver, &self.tab).ok_or_else(|| Box::new(Halt::new(Reason::ToolError, "could not read url".to_string())))?;
                self.url = Some(now.clone());
                if diff::url_matches(&now, &want) {
                    Ok(Outcome::Confirmed)
                } else {
                    Err(Box::new(Halt::new(Reason::Contradicted, format!("url is {}", crate::ledger::redact::strip_url(&now)))))
                }
            }
            _ => {
                let snap = self.snapshot()?;
                let holds = match value {
                    Some(v) if expect.is_empty() => snap.contains_text(v),
                    _ => diff::expect_holds(&expect, &snap, self.url.as_deref()).unwrap_or(false),
                };
                if holds { Ok(Outcome::Confirmed) } else { Err(Box::new(Halt::new(Reason::Contradicted, "dom assertion failed".to_string()))) }
            }
        }
    }
}
