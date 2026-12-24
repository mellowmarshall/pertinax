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

fn empty_web_rep(index: usize, step: &Step) -> StepReport {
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
                let mut rep = empty_web_rep(start_idx, &steps[0]);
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
            let mut rep = empty_web_rep(idx, step);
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
            if let Some(hit) = confirm::check(step.verb, ask, Some(ct)) {
                ctx.confirm_source = Some(hit.source);
                rep.escalation = Some(self.web_halt_pkt(idx, step, Reason::ConfirmRequired, format!("{} matched `{}`", hit.source, hit.term), &ctx, v.would_pick));
                halted_tail = Some((rep, ctx, Reason::ConfirmRequired, pos));
                break;
            }
            if step.verb == Verb::Fill
                && let Some(fm) = act::field_meta(self.driver, &self.tab, &cand.id)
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
        for mut item in approved {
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
                self.paint_current_trail(Some(&item.ref_id), item.ctx.top_p);
                overlay::set_acting(self.driver, &self.tab, true);
            }
            let probe = deliver::probe_for(self.driver, &self.tab, step.verb, Some(&item.ref_id), &item.role);
            let job = Delivery { verb: step.verb, ref_id: Some(&item.ref_id), value: item.value.as_deref(), role: &item.role, probe, timeout_ms: step.timeout(), expect_url: None, natural: self.foreground };
            let url_now = self.url.clone();
            let mut rb = self.deliver_with_popup_retry(&job, url_now.as_deref());
            deliver::check_fill(self.driver, &self.tab, &job, &mut rb);
            if self.overlay {
                overlay::set_acting(self.driver, &self.tab, false);
            }
            if let Some(r) = escalate::from_readback(&rb) {
                let detail = format!("browse readback: {}", r.as_str());
                let secret = report::sensitive_value(step);
                self.paint_escalation(trail_start + item.pos, r, Some(&detail), Some(&item.ref_id), item.ctx.top_p, secret.as_deref());
                item.rep.readback = Some(rb.clone());
                item.rep.latency_ms = step_t0.elapsed().as_millis() as u64;
                item.rep.escalation = Some(self.web_halt_pkt(item.idx, step, r, detail, &item.ctx, None));
                out.push(self.finish_web_record(step, item.rep, &item.ctx, Some(r)));
                return out;
            }
            if let Some(u) = &rb.url {
                self.url = Some(u.clone());
            }
            if rb.url_changed && before_url.as_deref().and_then(origin) != self.url.as_deref().and_then(origin) {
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
            out.push(self.finish_web_record(step, item.rep, &item.ctx, None));
            if let Some(t) = self.trail.as_mut() {
                t.set_active(trail_start + item.pos, TrailState::Done);
            }
        }
        if !out.is_empty() {
            let after_url = self.url.clone();
            let _ = self.observe(&before, None, truncated, (before_url.as_deref(), after_url.as_deref()));
            if self.overlay && !self.tab.is_empty() {
                self.persist_trail();
                self.paint_current_trail(None, None);
            }
        }
        if let Some((mut rep, ctx, reason, pos)) = halted_tail {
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
mod tests {
    use super::*;
    use crate::browse::client::{ClientError, ToolOutput};
    use crate::handoff::packet::NoHint;
    use crate::pick::policy::Policy;
    use crate::pick::wire::PickResponse;
    use serde_json::{Value, json};

    struct BatchMockPicker(usize);
    impl crate::pick::wire::Picker for BatchMockPicker {
        fn pick(&mut self, _: &str, _: &[Candidate]) -> Result<PickResponse, String> { panic!("should batch") }
        fn pick_batch(&mut self, queries: &[BatchQuery<'_>], cands: &[Candidate]) -> Result<Vec<PickResponse>, String> {
            self.0 += 1;
            Ok(queries.iter().map(|q| {
                let logits = cands.iter().map(|c| if c.name.contains(q.query) { 6.0 } else { -6.0 }).collect();
                PickResponse { scores: Vec::new(), logits, abstention: None, model: "mock-batch".into(), latency_ms: Some(5.0) }
            }).collect())
        }
        fn name(&self) -> String { "mock-batch".into() }
    }

    struct FormMockDriver { fills: usize }
    impl act::Driver for FormMockDriver {
        fn call(&mut self, tool: &str, args: Value, _: u64) -> Result<ToolOutput, ClientError> {
            match tool {
                "snapshot" => Ok(ToolOutput {
                    text: "- textbox \"Name\" [ref=e1]\n- textbox \"Email\" [ref=e2]\n".into(),
                    structured: None,
                    is_error: false,
                }),
                "fill" => {
                    self.fills += 1;
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"filled": [{"target": "x"}], "url": "https://form.test/"})), is_error: false })
                }
                "eval" => {
                    let expr = args["expression"].as_str().unwrap_or_default();
                    let val = if expr.contains("location.href") { json!("https://form.test/") }
                        else if expr.contains("requestAnimationFrame") || expr.contains("frames") { json!({"visible": true, "frames": true, "disabled": false, "inert": false}) }
                        else if expr.contains("autocomplete") { json!({"type": "text", "autocomplete": "", "name": "f", "id": "", "label": "", "role": "textbox", "form_method": "", "form_action": ""}) }
                        else { json!(null) };
                    Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": val})), is_error: false })
                }
                _ => Ok(ToolOutput { text: String::new(), structured: Some(json!({})), is_error: false }),
            }
        }
    }

    #[test]
    fn web_batch_calls_picker_once_for_multiple_fills_and_stops_on_confirm() {
        let mut drv = FormMockDriver { fills: 0 };
        let mut pk = BatchMockPicker(0);
        let mut eng = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin());
        eng.tab = "1".into();
        eng.url = Some("https://form.test/".into());
        eng.auto_accept = true;
        eng.allow_origins = vec!["https://form.test".into()];
        let steps: Vec<Step> = serde_json::from_value(json!([
            {"verb": "fill", "target": {"text": "Name"}, "value": "Ada"},
            {"verb": "fill", "target": {"text": "Email"}, "value": "ada@example.org"}
        ])).unwrap();
        assert_eq!(batchable_web_len(&steps, Mode::AutoAccept), 2);
        let reps = eng.run_web_batch(0, 0, &steps);
        assert_eq!(pk.0, 1);
        assert_eq!(reps.len(), 2);
        assert!(reps.iter().all(|r| r.escalation.is_none() && r.outcome == Some(Outcome::Changed)));
        assert_eq!(drv.fills, 2);

        let risky: Vec<Step> = serde_json::from_value(json!([
            {"verb": "fill", "target": {"text": "Name"}, "value": "Ada"},
            {"verb": "fill", "target": {"text": "Password"}, "value": "secret"},
            {"verb": "fill", "target": {"text": "Email"}, "value": "ada@example.org"}
        ])).unwrap();
        assert_eq!(batchable_web_len(&risky, Mode::AutoAccept), 1.min(0));
    }

    #[test]
    fn web_batch_aborts_between_fields_when_stopped() {
        struct StopOnFillDriver {
            fills: usize,
            guard: Option<crate::browse::overlay::latch::TestLatchGuard>,
        }
        impl act::Driver for StopOnFillDriver {
            fn call(&mut self, tool: &str, args: Value, _: u64) -> Result<ToolOutput, ClientError> {
                match tool {
                    "snapshot" => Ok(ToolOutput { text: "- textbox \"Name\" [ref=e1]\n- textbox \"Email\" [ref=e2]\n".into(), structured: None, is_error: false }),
                    "fill" => {
                        self.fills += 1;
                        self.guard = Some(crate::browse::overlay::latch::TestLatchGuard::stopped());
                        Ok(ToolOutput { text: String::new(), structured: Some(json!({"filled": [{"target": "x"}], "url": "https://form.test/"})), is_error: false })
                    }
                    "eval" => {
                        let expr = args["expression"].as_str().unwrap_or_default();
                        let val = if expr.contains("location.href") { json!("https://form.test/") }
                            else if expr.contains("requestAnimationFrame") || expr.contains("frames") { json!({"visible": true, "frames": true, "disabled": false, "inert": false}) }
                            else if expr.contains("autocomplete") { json!({"type": "text", "autocomplete": "", "name": "f", "id": "", "label": "", "role": "textbox", "form_method": "", "form_action": ""}) }
                            else { json!(null) };
                        Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": val})), is_error: false })
                    }
                    _ => Ok(ToolOutput { text: String::new(), structured: Some(json!({})), is_error: false }),
                }
            }
        }
        let mut drv = StopOnFillDriver { fills: 0, guard: None };
        let mut pk = BatchMockPicker(0);
        let mut eng = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin());
        eng.tab = "1".into();
        eng.url = Some("https://form.test/".into());
        eng.auto_accept = true;
        eng.allow_origins = vec!["https://form.test".into()];
        let steps: Vec<Step> = serde_json::from_value(json!([
            {"verb": "fill", "target": {"text": "Name"}, "value": "Ada"},
            {"verb": "fill", "target": {"text": "Email"}, "value": "ada@example.org"}
        ])).unwrap();
        let reps = eng.run_web_batch(0, 0, &steps);
        assert_eq!(drv.fills, 1);
        assert_eq!(reps.len(), 2);
        assert_eq!(reps[1].escalation.as_ref().unwrap().reason, Reason::UserStopped);
    }

    #[test]
    fn web_batch_halts_with_user_steer_instead_of_dropping_it() {
        struct SteerOnFillDriver {
            fills: usize,
            steered: bool,
        }
        impl act::Driver for SteerOnFillDriver {
            fn call(&mut self, tool: &str, args: Value, _: u64) -> Result<ToolOutput, ClientError> {
                match tool {
                    "snapshot" => Ok(ToolOutput { text: "- textbox \"Name\" [ref=e1]\n- textbox \"Email\" [ref=e2]\n".into(), structured: None, is_error: false }),
                    "fill" => {
                        self.fills += 1;
                        self.steered = true;
                        Ok(ToolOutput { text: String::new(), structured: Some(json!({"filled": [{"target": "x"}], "url": "https://form.test/"})), is_error: false })
                    }
                    "eval" => {
                        let expr = args["expression"].as_str().unwrap_or_default();
                        let val = if expr.contains("window.__domstepCtrl") {
                            let s = if self.steered { json!("pick west coast store") } else { json!(null) };
                            self.steered = false;
                            json!({"paused": false, "auto_paused": false, "stopped": false, "steer": s, "human_actions": []})
                        } else if expr.contains("location.href") { json!("https://form.test/") }
                        else if expr.contains("requestAnimationFrame") || expr.contains("frames") { json!({"visible": true, "frames": true, "disabled": false, "inert": false}) }
                        else if expr.contains("autocomplete") { json!({"type": "text", "autocomplete": "", "name": "f", "id": "", "label": "", "role": "textbox", "form_method": "", "form_action": ""}) }
                        else { json!(null) };
                        Ok(ToolOutput { text: String::new(), structured: Some(json!({"value": val})), is_error: false })
                    }
                    _ => Ok(ToolOutput { text: String::new(), structured: Some(json!({})), is_error: false }),
                }
            }
        }
        let mut drv = SteerOnFillDriver { fills: 0, steered: false };
        let mut pk = BatchMockPicker(0);
        let mut eng = Engine::new(&mut drv, &mut pk, &NoHint, None, Policy::builtin());
        eng.tab = "1".into();
        eng.url = Some("https://form.test/".into());
        eng.auto_accept = true;
        eng.overlay = true;
        eng.allow_origins = vec!["https://form.test".into()];
        let steps: Vec<Step> = serde_json::from_value(json!([
            {"verb": "fill", "target": {"text": "Name"}, "value": "Ada"},
            {"verb": "fill", "target": {"text": "Email"}, "value": "ada@example.org"}
        ])).unwrap();
        let reps = eng.run_web_batch(0, 0, &steps);
        assert_eq!(drv.fills, 1);
        assert_eq!(reps.len(), 2);
        let esc = reps[1].escalation.as_ref().unwrap();
        assert_eq!(esc.reason, Reason::UserSteer);
        assert_eq!(esc.detail.as_deref(), Some("pick west coast store"));
    }
}
