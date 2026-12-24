pub use super::trail::TrailSession;
use super::trail::{format_takeover_detail, merge_polls, safe_text, verb_from_str};
use super::{Engine, Halt};
use crate::browse::act;
use crate::browse::overlay::{self, ControlPoll, HumanAction, TrailState};
use crate::dom::candidates;
use crate::grammar::step::{Plan, Step, TargetSpec, Verb};
use crate::ledger::record::{self, HumanTakeoverRecord};
use crate::ledger::redact::same_site;
use crate::pick::gate;
use crate::run::escalate::Reason;
use crate::run::report::{self, StepCtx, StepReport};
use std::time::{Duration, Instant};

const POLL_INTERVAL: Duration = Duration::from_millis(150);
const AUTO_HANDBACK_IDLE_MS: u64 = 2_000;
const MAX_PAUSE_WAIT: Duration = Duration::from_secs(600);

pub enum ControlAction {
    Continue,
    Takeover(Vec<HumanAction>, Option<String>),
    Halt(Reason, String),
}

impl Engine<'_> {
    pub(super) fn click_nav_allowed(&self, verb: Verb, before_url: Option<&str>, after_url: Option<&str>) -> bool {
        verb == Verb::Click
            && after_url.is_some_and(|u| {
                gate::origin_allowed(u, &self.allow_origins)
                    || before_url.is_some_and(|b| same_site(b, u))
            })
    }

    pub(super) fn rename_active_trail(&mut self, name: &str, verb: Verb) {
        let clean = overlay::scrub_text(name, None, 36);
        if clean.is_empty() { return; }
        let label = match verb { Verb::Click => format!("Click \"{clean}\""), Verb::Fill => format!("Fill {clean}"), Verb::Select => format!("Select \"{clean}\""), _ => return };
        if let Some(t) = self.trail.as_mut() && let Some(s) = t.steps.get_mut(t.active_index) { s.label = label; }
    }

    pub(super) fn paint_current_trail(&mut self, target_ref: Option<&str>, target_prob: Option<f64>) {
        if !self.overlay {
            return;
        }
        let Some(trail) = self.trail.as_ref() else { return };
        let mut final_state = trail.to_state(None, target_ref.map(String::from), target_prob);
        final_state.target_rect = target_ref.and_then(|r| overlay::fetch_rect(self.driver, &self.tab, r));
        overlay::paint_trail(self.driver, &self.tab, &final_state);
    }

    pub(super) fn persist_trail(&mut self) {
        if self.overlay
            && let Some(trail) = self.trail.as_ref()
        {
            overlay::write_prior_trail(self.driver, &self.tab, &trail.done_labels());
        }
    }

    pub(super) fn paint_escalation(&mut self, step_idx: usize, reason: Reason, detail: Option<&str>, would_pick: Option<&str>, top_p: Option<f64>, secret: Option<&str>) {
        if !self.overlay {
            return;
        }
        let (trail_state, status_name) = match reason {
            Reason::ConfirmRequired => (TrailState::Confirm, "confirm"),
            Reason::UserStopped => (TrailState::Stopped, "stopped"),
            Reason::ShadowHold => (TrailState::Paused, "paused"),
            Reason::NoEffect
            | Reason::Contradicted
            | Reason::Timeout
            | Reason::ToolError
            | Reason::NoCandidate
            | Reason::UnexpectedNav
            | Reason::NeedsValue
            | Reason::JsDialog
            | Reason::Challenge => (TrailState::Failed, "failed"),
            _ => (TrailState::Thinking, "thinking"),
        };
        let step_label = self.trail.as_ref().and_then(|t| t.steps.get(step_idx)).map(|s| s.label.as_str());
        let note = match (self.brain_summary.as_deref().map(str::trim).filter(|s| !s.is_empty()), trail_state, step_label, detail) {
            (Some(b), _, _, Some(d)) if matches!(reason, Reason::UserSteer | Reason::UserTakeover) => format!("{b} ({d})"),
            (Some(b), _, _, _) => b.to_string(),
            (None, TrailState::Failed, Some(lbl), Some(d)) => format!("{lbl} failed: {d}"),
            (None, TrailState::Failed, Some(lbl), None) => format!("{lbl} failed ({})", reason.as_str()),
            (None, _, _, Some(d)) => d.to_string(),
            (None, _, _, None) => format!("{} — asking LLM", reason.as_str()),
        };
        if let Some(trail) = self.trail.as_mut() {
            trail.set_active(step_idx, trail_state);
            trail.status = status_name.to_string();
            trail.llm_text = Some(overlay::scrub_text(&note, secret, 280));
            trail.steer_error = None;
        }
        self.paint_current_trail(would_pick, top_p);
        self.persist_trail();
    }

    pub(super) fn hold_with_controls(&mut self, ms: u64) -> Option<ControlPoll> {
        if !self.overlay || ms == 0 {
            return None;
        }
        if overlay::panel::is_stopped() {
            return Some(ControlPoll { stopped: true, ..ControlPoll::default() });
        }
        let deadline = Instant::now() + Duration::from_millis(ms.min(10_000));
        while Instant::now() < deadline {
            let chunk = deadline.saturating_duration_since(Instant::now()).min(Duration::from_millis(50));
            std::thread::sleep(chunk);
            if overlay::panel::is_stopped() {
                return Some(ControlPoll { stopped: true, ..ControlPoll::default() });
            }
            if let Ok(poll) = overlay::poll_control(self.driver, &self.tab)
                && (poll.stopped || poll.paused || poll.steer.is_some() || !poll.human_actions.is_empty())
            {
                return Some(poll);
            }
        }
        None
    }

    pub(super) fn check_controls(&mut self, trail_idx: &mut usize, initial: Option<ControlPoll>) -> ControlAction {
        if !self.overlay {
            return ControlAction::Continue;
        }
        if overlay::panel::is_stopped() {
            return ControlAction::Halt(Reason::UserStopped, "stopped by user".into());
        }
        let start_url = self.url.clone();
        let pause_start = Instant::now();
        let mut painted_paused = false;
        let mut collected: Vec<HumanAction> = Vec::new();
        let mut pending_poll = initial;
        let mut from_cache = pending_poll.is_some();
        loop {
            let mut poll = match pending_poll.take() {
                Some(p) => p,
                None => match overlay::poll_control(self.driver, &self.tab) {
                    Ok(p) => p,
                    Err(_) => return ControlAction::Continue,
                },
            };
            if from_cache
                && poll.paused
                && !poll.stopped
                && poll.steer.is_none()
                && poll.human_actions.is_empty()
                && overlay::panel::enabled()
                && let Some(live) = overlay::panel::poll()
            {
                poll = live;
            }
            from_cache = false;
            if poll.stopped {
                return ControlAction::Halt(Reason::UserStopped, "stopped by user".into());
            }
            if let Some(text) = poll.steer {
                return ControlAction::Halt(Reason::UserSteer, text);
            }
            if !poll.human_actions.is_empty() {
                for a in poll.human_actions {
                    if let Some(t) = self.trail.as_mut() {
                        t.insert_done(*trail_idx, a.display_label());
                    }
                    *trail_idx += 1;
                    collected.push(a);
                }
                self.persist_trail();
            }
            let live_url = act::current_url(self.driver, &self.tab);
            let url_changed = matches!((start_url.as_deref(), live_url.as_deref()), (Some(a), Some(b)) if a != b);
            let moved_url = url_changed.then_some(live_url).flatten();
            if !poll.paused {
                if !collected.is_empty() || (painted_paused && moved_url.is_some()) {
                    return ControlAction::Takeover(collected, moved_url);
                }
                if let Some(u) = moved_url {
                    self.url = Some(u);
                }
                if painted_paused && let Some(trail) = self.trail.as_mut() {
                    trail.status = "running".into();
                    trail.steer_error = None;
                    trail.set_active(*trail_idx, TrailState::Active);
                }
                return ControlAction::Continue;
            }
            let auto_handback = poll.auto_paused
                && (!collected.is_empty() || moved_url.is_some())
                && poll.idle_ms.is_some_and(|ms| ms >= AUTO_HANDBACK_IDLE_MS);
            if auto_handback {
                let _ = self.driver.call("eval", serde_json::json!({"tab": self.tab, "expression": "(()=>{if(window.__domstepCtrl){window.__domstepCtrl.paused=false;window.__domstepCtrl.autoPaused=false;}return true;})()"}), 2_000);
                return ControlAction::Takeover(collected, moved_url);
            }
            if !painted_paused {
                if let Some(trail) = self.trail.as_mut() {
                    trail.status = "paused".into();
                    let note = if !collected.is_empty() {
                        format!("Recorded {} action(s) — act more, wait 2s, or click Resume", collected.len())
                    } else {
                        "Paused — act on the page, steer, or click Resume".into()
                    };
                    trail.llm_text = Some(note);
                    trail.set_active(*trail_idx, TrailState::Paused);
                }
                self.paint_current_trail(None, None);
                painted_paused = true;
            }
            if pause_start.elapsed() >= MAX_PAUSE_WAIT {
                return ControlAction::Halt(Reason::Timeout, "pause timed out".into());
            }
            std::thread::sleep(POLL_INTERVAL);
        }
    }

    pub(super) fn record_takeover(&mut self, step_idx: usize, step: &Step, actions: &[HumanAction], after_url: Option<&str>) {
        let Some(first) = actions.first() else { return };
        let pre_url = self.url.clone();
        let text_ok = pre_url.as_deref().is_some_and(|u| gate::origin_allowed(u, &self.allow_origins));
        let (target_ref, cands) = if actions.len() == 1
            && let Some(snap) = self.last_snap.as_ref()
        {
            let matched = snap
                .elements
                .iter()
                .find(|e| e.role.eq_ignore_ascii_case(&first.role) && !first.name.is_empty() && e.name.eq_ignore_ascii_case(&first.name) && (first.ancestor.is_empty() || e.ancestor.eq_ignore_ascii_case(&first.ancestor)))
                .or_else(|| snap.elements.iter().find(|e| e.role.eq_ignore_ascii_case(&first.role) && !first.name.is_empty() && e.name.eq_ignore_ascii_case(&first.name)))
                .or_else(|| (!first.name.is_empty()).then(|| snap.elements.iter().find(|e| e.name.eq_ignore_ascii_case(&first.name))).flatten())
                .map(|e| e.ref_id.clone());
            let spec = TargetSpec::Query {
                text: step.target.as_ref().and_then(TargetSpec::query_text).unwrap_or(&first.name).to_string(),
                role: None,
                within: step.target.as_ref().and_then(TargetSpec::within).map(String::from),
            };
            (matched, candidates::prune(snap, verb_from_str(&first.verb), &spec))
        } else {
            (None, Vec::new())
        };
        let target = step.target.as_ref();
        let rec = HumanTakeoverRecord {
            kind: "human_takeover",
            ts_ms: record::now_ms(),
            run_id: self.run_id.clone(),
            step_index: step_idx,
            planned_verb: step.verb.as_str(),
            planned_query: safe_text(target.and_then(TargetSpec::query_text), text_ok),
            planned_within: safe_text(target.and_then(TargetSpec::within), text_ok),
            human_verb: first.verb.clone(),
            actions_count: actions.len(),
            url: record::clean_url(pre_url.as_deref()),
            after_url: record::clean_url(after_url),
            target_ref,
            target_role: first.role.clone(),
            target_name: safe_text(Some(&first.name), text_ok),
            target_ancestor: safe_text(Some(&first.ancestor), text_ok),
            candidates: record::candidate_log(&cands, None, text_ok),
            bundle_id: self.policy.bundle_id.clone(),
        };
        if let Some(l) = self.ledger.as_deref_mut() {
            let _ = l.append(&rec);
        }
    }

    pub(super) fn synthetic_halt_report(&mut self, step_idx: usize, trail_idx: usize, step: &Step, reason: Reason, detail: String) -> StepReport {
        let h = Halt::new(reason, detail.clone());
        let ctx = StepCtx { pre_url: self.url.clone(), mode: Some(self.mode()), bundle_id: self.policy.bundle_id.clone(), ..StepCtx::default() };
        self.paint_escalation(trail_idx, reason, Some(&detail), None, None, None);
        let pkt = self.packet(step_idx, step, &h, &ctx);
        let mut rep = StepReport {
            index: step_idx,
            verb: step.verb.as_str(),
            outcome: None,
            accepted_ref: None,
            picker: None,
            top_p: None,
            margin: None,
            pick_timing: None,
            readback: None,
            diff: None,
            escalation: Some(pkt),
            latency_ms: 0,
            ledger_error: None,
            visual: None,
            attempts: None,
        };
        let text_ok = ctx.pre_url.as_deref().is_some_and(|u| gate::origin_allowed(u, &self.allow_origins));
        let rec = report::record(&self.run_id, step, &rep, Some(reason), &ctx, text_ok);
        if let Some(l) = self.ledger.as_deref_mut()
            && let Err(e) = l.append(&rec)
        {
            rep.ledger_error = Some(e.to_string());
        }
        rep
    }

    pub(super) fn send_plan_goal(&self, plan: &Plan) {
        if self.overlay
            && (plan.goal.is_some()
                || !plan.tasks.is_empty()
                || plan.task.is_some()
                || !plan.done_tasks.is_empty()
                || !plan.failed_tasks.is_empty())
        {
            overlay::panel::send_plan(
                plan.goal.as_deref(),
                (!plan.tasks.is_empty()).then_some(plan.tasks.as_slice()),
                plan.task.as_deref(),
                (!plan.done_tasks.is_empty()).then_some(plan.done_tasks.as_slice()),
                (!plan.failed_tasks.is_empty()).then_some(plan.failed_tasks.as_slice()),
            );
        }
    }

    pub(super) fn run_steps(&mut self, plan: &Plan, report: &mut super::RunReport) {
        if self.overlay && !plan.steps.is_empty() && !self.tab.is_empty() {
            self.trail = Some(TrailSession::init(self.driver, &self.tab, plan, &self.run_id));
        }
        self.send_plan_goal(plan);
        if self.overlay && let Some(wid) = self.web_window_id {
            overlay::panel::set_target_window(wid);
        }
        if plan.steps.is_empty() { return; }
        if self.overlay && !self.tab.is_empty() {
            self.paint_current_trail(None, None);
        }
        let mut trail_idx = self.trail.as_ref().map_or(0, |t| t.prior_count);
        let mut carried_poll: Option<ControlPoll> = None;
        let mut i = 0usize;
        while i < plan.steps.len() {
            let step = &plan.steps[i];
            if self.overlay && !self.tab.is_empty() {
                let init_poll = merge_polls(carried_poll.take(), self.pending_poll.take());
                match self.check_controls(&mut trail_idx, init_poll) {
                    ControlAction::Continue => {}
                    ControlAction::Halt(r, detail) => {
                        report.steps.push(self.synthetic_halt_report(i, trail_idx, step, r, detail));
                        report.halted_at = Some(i);
                        break;
                    }
                    ControlAction::Takeover(actions, after_url) => {
                        self.record_takeover(i, step, &actions, after_url.as_deref());
                        if let Some(u) = &after_url {
                            self.url = Some(u.clone());
                        }
                        let detail = format_takeover_detail(&actions, after_url.as_deref());
                        report.steps.push(self.synthetic_halt_report(i, trail_idx, step, Reason::UserTakeover, detail));
                        report.halted_at = Some(i);
                        break;
                    }
                }
            }
            if let Some(t) = self.trail.as_mut() {
                t.status = "running".into();
                t.set_active(trail_idx, TrailState::Active);
                let label = t.steps.get(trail_idx).map(|s| s.label.as_str()).unwrap_or(step.verb.as_str());
                t.llm_text = Some(label.to_string());
            }
            self.paint_current_trail(None, None);
            let batch_reps = if !step.verb.is_surface_switch() {
                match super::surface::resolve_step_surface(step, &self.active_surface, !self.tab.is_empty(), plan.surface) {
                    crate::grammar::step::Surface::Desktop | crate::grammar::step::Surface::Visual => {
                        let k = crate::desktop::batch::batchable_desktop_len(&plan.steps[i..]);
                        if k >= 2 && matches!(self.active_surface, super::surface::ActiveSurface::Desktop(_)) {
                            Some(self.run_desktop_batch_step(i, &plan.steps[i..i + k]))
                        } else {
                            None
                        }
                    }
                    _ => {
                        let k = super::batch::batchable_web_len(&plan.steps[i..], self.mode());
                        if k >= 2 && !matches!(self.active_surface, super::surface::ActiveSurface::Desktop(_)) {
                            Some(self.run_web_batch(i, trail_idx, &plan.steps[i..i + k]))
                        } else {
                            None
                        }
                    }
                }
            } else {
                None
            };
            if let Some(reps) = batch_reps {
                let mut halted = false;
                for s in reps {
                    let s_idx = s.index;
                    let esc = s.escalation.is_some();
                    report.steps.push(s);
                    if esc {
                        report.halted_at = Some(s_idx);
                        halted = true;
                        break;
                    }
                    report.completed += 1;
                    if let Some(t) = self.trail.as_mut() {
                        t.set_active(trail_idx, TrailState::Done);
                    }
                    trail_idx += 1;
                    i += 1;
                }
                if halted {
                    break;
                }
                if i < plan.steps.len() && self.overlay_hold_ms > 0 && self.overlay && !self.tab.is_empty() {
                    carried_poll = self.hold_with_controls(self.overlay_hold_ms);
                }
                continue;
            }
            let s = if step.verb.is_surface_switch() {
                self.run_surface_switch(i, step)
            } else {
                match super::surface::resolve_step_surface(step, &self.active_surface, !self.tab.is_empty(), plan.surface) {
                    crate::grammar::step::Surface::Desktop | crate::grammar::step::Surface::Visual => self.run_desktop_step(i, step),
                    _ => {
                        if matches!(self.active_surface, super::surface::ActiveSurface::Desktop(_)) {
                            self.raise_web_window();
                        }
                        self.active_surface = super::surface::ActiveSurface::Web;
                        self.step_at(i, trail_idx, step)
                    }
                }
            };
            if report.tab.is_none() && !self.tab.is_empty() {
                report.tab = Some(self.tab.clone());
            }
            let halted = s.escalation.is_some();
            report.steps.push(s);
            if halted {
                report.halted_at = Some(i);
                break;
            }
            report.completed += 1;
            if let Some(t) = self.trail.as_mut() {
                t.set_active(trail_idx, TrailState::Done);
            }
            if self.overlay && !self.tab.is_empty() {
                self.persist_trail();
                self.paint_current_trail(None, None);
            }
            trail_idx += 1;
            if i + 1 < plan.steps.len() && self.overlay_hold_ms > 0 && self.overlay && !self.tab.is_empty() {
                carried_poll = self.hold_with_controls(self.overlay_hold_ms);
            }
            i += 1;
        }
        if report.halted_at.is_none() && self.overlay && !self.tab.is_empty() && !overlay::panel::is_stopped() {
            if let Some(poll) = carried_poll.take().or_else(|| overlay::poll_control(self.driver, &self.tab).ok()) {
                if poll.stopped {
                    return;
                }
                if let Some(text) = poll.steer {
                    report.user_steer = Some(text.clone());
                    if let Some(t) = self.trail.as_mut() {
                        t.status = "thinking".into();
                        t.llm_text = Some(overlay::scrub_text(&format!("Steering: {text}"), None, 280));
                    }
                    self.paint_current_trail(None, None);
                    return;
                }
                if poll.paused {
                    match self.check_controls(&mut trail_idx, Some(poll)) {
                        ControlAction::Halt(Reason::UserSteer, text) => {
                            report.user_steer = Some(text.clone());
                            if let Some(t) = self.trail.as_mut() {
                                t.status = "thinking".into();
                                t.llm_text = Some(overlay::scrub_text(&format!("Steering: {text}"), None, 280));
                            }
                            self.paint_current_trail(None, None);
                            return;
                        }
                        ControlAction::Halt(Reason::UserStopped, _) => return,
                        ControlAction::Takeover(_, after_url) => {
                            if let Some(u) = after_url {
                                self.url = Some(u);
                            }
                            if let Some(t) = self.trail.as_mut() {
                                t.status = "thinking".into();
                                t.llm_text = Some("Resumed after user action".into());
                            }
                            self.paint_current_trail(None, None);
                            return;
                        }
                        ControlAction::Halt(_, _) | ControlAction::Continue => {}
                    }
                }
            }
            if let Some(t) = self.trail.as_mut() {
                t.status = "done".into();
                t.llm_text = self.brain_summary.as_deref().map(|b| overlay::scrub_text(b, None, 280));
            }
            self.paint_current_trail(None, None);
        }
    }
}
