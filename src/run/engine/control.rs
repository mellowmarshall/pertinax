use super::{Engine, Halt};
use crate::browse::overlay::{self, OverlayState, SteerMode, TrailState, TrailStep};
use crate::grammar::step::{Plan, Step};
use crate::run::escalate::Reason;
use crate::run::report::{self, StepCtx, StepReport};
use std::time::{Duration, Instant};

const POLL_INTERVAL: Duration = Duration::from_millis(150);
const MAX_PAUSE_WAIT: Duration = Duration::from_secs(600);

pub struct TrailSession {
    pub steps: Vec<TrailStep>,
    pub prior_count: usize,
    pub active_index: usize,
    pub status: String,
    pub llm_text: Option<String>,
    pub steer_error: Option<String>,
}

impl TrailSession {
    pub fn init(d: &mut dyn crate::browse::act::Driver, tab: &str, plan: &Plan) -> TrailSession {
        let prior = if plan.tab.is_some() {
            overlay::read_prior_trail(d, tab)
        } else {
            overlay::clear_prior_trail(d, tab);
            Vec::new()
        };
        let prior_count = prior.len();
        let mut steps: Vec<TrailStep> = prior
            .into_iter()
            .map(|label| TrailStep { label, state: TrailState::Done })
            .collect();
        for s in &plan.steps {
            let secret = report::sensitive_value(s);
            steps.push(TrailStep {
                label: overlay::format_step_label(s, secret.as_deref()),
                state: TrailState::Pending,
            });
        }
        let llm_text = plan.brain_summary.as_deref().map(|b| overlay::scrub_text(b, None, 280));
        TrailSession {
            steps,
            prior_count,
            active_index: prior_count,
            status: "running".into(),
            llm_text,
            steer_error: None,
        }
    }

    pub fn set_active(&mut self, idx: usize, state: TrailState) {
        if idx < self.steps.len() {
            self.active_index = idx;
            self.steps[idx].state = state;
        }
    }

    pub fn insert_manual(&mut self, idx: usize, label: String) {
        let pos = idx.min(self.steps.len());
        self.steps.insert(pos, TrailStep { label, state: TrailState::Active });
        self.active_index = pos;
    }

    pub fn done_labels(&self) -> Vec<String> {
        self.steps
            .iter()
            .filter(|s| s.state == TrailState::Done)
            .map(|s| s.label.clone())
            .collect()
    }

    pub fn to_state(&self, target_rect: Option<overlay::Rect>, target_ref: Option<String>, target_prob: Option<f64>) -> OverlayState {
        OverlayState {
            steps: self.steps.clone(),
            active_index: self.active_index,
            status: self.status.clone(),
            llm_text: self.llm_text.clone(),
            steer_error: self.steer_error.clone(),
            target_rect,
            target_ref,
            target_prob,
        }
    }
}

pub enum ControlAction {
    Continue,
    ManualStep(Step),
    Halt(Reason, String),
}

impl Engine<'_> {
    pub(super) fn paint_current_trail(&mut self, target_ref: Option<&str>, target_prob: Option<f64>) {
        if !self.overlay {
            return;
        }
        let Some(trail) = self.trail.as_ref() else {
            return;
        };
        let state_snapshot = trail.to_state(None, target_ref.map(String::from), target_prob);
        let rect = target_ref.and_then(|r| overlay::fetch_rect(self.driver, &self.tab, r));
        let mut final_state = state_snapshot;
        final_state.target_rect = rect;
        overlay::paint_trail(self.driver, &self.tab, &final_state);
    }

    pub(super) fn persist_trail(&mut self) {
        if !self.overlay {
            return;
        }
        if let Some(trail) = self.trail.as_ref() {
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
            _ => (TrailState::Thinking, "thinking"),
        };
        let note = match (self.brain_summary.as_deref().map(str::trim).filter(|s| !s.is_empty()), detail) {
            (Some(b), Some(d)) if reason == Reason::UserSteer => format!("{b} ({d})"),
            (Some(b), _) => b.to_string(),
            (None, Some(d)) => d.to_string(),
            (None, None) => format!("{} — asking LLM", reason.as_str()),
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

    pub(super) fn hold_with_controls(&mut self, ms: u64) -> Option<ControlAction> {
        if !self.overlay || ms == 0 {
            return None;
        }
        let deadline = Instant::now() + Duration::from_millis(ms.min(10_000));
        while Instant::now() < deadline {
            let chunk = deadline.saturating_duration_since(Instant::now()).min(Duration::from_millis(100));
            std::thread::sleep(chunk);
            if let Ok(poll) = overlay::poll_control(self.driver, &self.tab)
                && (poll.stopped || poll.paused || poll.steer.is_some())
            {
                return Some(self.handle_poll(poll));
            }
        }
        None
    }

    fn handle_poll(&mut self, poll: overlay::ControlPoll) -> ControlAction {
        if poll.stopped {
            return ControlAction::Halt(Reason::UserStopped, "stopped by user".into());
        }
        if let Some(cmd) = poll.steer {
            match cmd.mode {
                SteerMode::Llm => {
                    return ControlAction::Halt(Reason::UserSteer, cmd.text);
                }
                SteerMode::Step => match overlay::parse_manual_step(&cmd.text) {
                    Ok(manual) => {
                        if let Some(trail) = self.trail.as_mut() {
                            trail.steer_error = None;
                            trail.status = "running".into();
                        }
                        return ControlAction::ManualStep(manual);
                    }
                    Err(err) => {
                        if let Some(trail) = self.trail.as_mut() {
                            trail.steer_error = Some(err);
                            trail.status = "paused".into();
                        }
                        self.paint_current_trail(None, None);
                    }
                },
            }
        }
        ControlAction::Continue
    }

    pub(super) fn check_controls(&mut self, trail_idx: usize) -> ControlAction {
        if !self.overlay {
            return ControlAction::Continue;
        }
        let pause_start = Instant::now();
        let mut painted_paused = false;
        loop {
            let Ok(poll) = overlay::poll_control(self.driver, &self.tab) else {
                return ControlAction::Continue;
            };
            if poll.stopped {
                return ControlAction::Halt(Reason::UserStopped, "stopped by user".into());
            }
            if let Some(cmd) = poll.steer {
                let act = self.handle_poll(overlay::ControlPoll { paused: poll.paused, stopped: false, steer: Some(cmd) });
                if !matches!(act, ControlAction::Continue) {
                    return act;
                }
                painted_paused = true;
            }
            if !poll.paused {
                if painted_paused && let Some(trail) = self.trail.as_mut() {
                    trail.status = "running".into();
                    trail.steer_error = None;
                    trail.set_active(trail_idx, TrailState::Active);
                }
                return ControlAction::Continue;
            }
            if !painted_paused {
                if let Some(trail) = self.trail.as_mut() {
                    trail.status = "paused".into();
                    trail.llm_text = Some("Paused by user — click Resume or Steer".into());
                    trail.set_active(trail_idx, TrailState::Paused);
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
        let text_ok = ctx.pre_url.as_deref().is_some_and(|u| crate::pick::gate::origin_allowed(u, &self.allow_origins));
        let rec = report::record(&self.run_id, step, &rep, Some(reason), &ctx, text_ok);
        if let Some(l) = self.ledger.as_deref_mut()
            && let Err(e) = l.append(&rec)
        {
            rep.ledger_error = Some(e.to_string());
        }
        rep
    }

    pub(super) fn run_steps(&mut self, plan: &Plan, report: &mut super::RunReport) {
        if self.overlay {
            self.trail = Some(TrailSession::init(self.driver, &self.tab, plan));
            self.paint_current_trail(None, None);
        }
        let mut trail_idx = self.trail.as_ref().map_or(0, |t| t.prior_count);
        'run: for (i, step) in plan.steps.iter().enumerate() {
            loop {
                match self.check_controls(trail_idx) {
                    ControlAction::Continue => break,
                    ControlAction::Halt(r, detail) => {
                        report.steps.push(self.synthetic_halt_report(i, trail_idx, step, r, detail));
                        report.halted_at = Some(i);
                        break 'run;
                    }
                    ControlAction::ManualStep(manual) => {
                        let secret = report::sensitive_value(&manual);
                        let label = overlay::format_step_label(&manual, secret.as_deref());
                        if let Some(t) = self.trail.as_mut() {
                            t.insert_manual(trail_idx, label);
                            t.status = "running".into();
                            t.llm_text = Some("Running manual step".into());
                        }
                        self.paint_current_trail(None, None);
                        let ms = self.step_at(i, trail_idx, &manual);
                        let halted = ms.escalation.is_some();
                        report.steps.push(ms);
                        if halted {
                            report.halted_at = Some(i);
                            break 'run;
                        }
                        if let Some(t) = self.trail.as_mut() {
                            t.set_active(trail_idx, TrailState::Done);
                        }
                        self.persist_trail();
                        self.paint_current_trail(None, None);
                        trail_idx += 1;
                    }
                }
            }
            if let Some(t) = self.trail.as_mut() {
                t.status = "running".into();
                t.set_active(trail_idx, TrailState::Active);
            }
            let s = self.step_at(i, trail_idx, step);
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
            self.persist_trail();
            self.paint_current_trail(None, None);
            trail_idx += 1;
            if i + 1 < plan.steps.len() && self.overlay_hold_ms > 0 {
                let _ = self.hold_with_controls(self.overlay_hold_ms);
            }
        }
        if report.halted_at.is_none() && self.overlay {
            if let Some(t) = self.trail.as_mut() {
                t.status = "done".into();
                t.llm_text = self.brain_summary.as_deref().map(|b| overlay::scrub_text(b, None, 280));
            }
            self.paint_current_trail(None, None);
        }
    }
}
