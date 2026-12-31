use super::{Engine, Halt};
use crate::browse::act;
use crate::browse::overlay::{self, ControlPoll, HumanAction, TrailState};
use crate::grammar::step::{Plan, Step, Verb};
use crate::ledger::redact::same_site;
use crate::pick::gate;
use crate::run::escalate::Reason;
use crate::run::report::{self, StepCtx, StepReport};
use std::time::{Duration, Instant};

const POLL_INTERVAL: Duration = Duration::from_millis(150);
const AUTO_HANDBACK_IDLE_MS: u64 = 2_500;
const MAX_PAUSE_WAIT: Duration = Duration::from_secs(600);

pub enum ControlAction {
    Continue,
    Takeover(Vec<HumanAction>, Option<String>),
    Halt(Reason, String),
}

impl Engine<'_> {
    pub(super) fn click_nav_allowed(&self, verb: Verb, before_url: Option<&str>, after_url: Option<&str>) -> bool {
        matches!(verb, Verb::Click | Verb::Press)
            && after_url.is_some_and(|u| {
                gate::origin_allowed(u, &self.allow_origins)
                    || before_url.is_some_and(|b| same_site(b, u))
            })
    }

    pub(super) fn paint_escalation(&mut self, step_idx: usize, reason: Reason, detail: Option<&str>, would_pick: Option<&str>, top_p: Option<f64>, secret: Option<&str>) {
        if !self.overlay {
            return;
        }
        let (trail_state, status_name) = match reason {
            Reason::ConfirmRequired => (TrailState::Confirm, "confirm"),
            Reason::UserStopped => (TrailState::Stopped, "stopped"),
            Reason::Challenge => (TrailState::Failed, "failed"),
            _ => (TrailState::Thinking, "thinking"),
        };
        let clean_detail = detail
            .map(str::trim)
            .filter(|d| !d.is_empty() && !d.contains("browse readback:") && !d.contains("no dom, url"));
        let human_note = match reason {
            Reason::NoEffect => Some("No change on page — trying another way"),
            Reason::ToolError if clean_detail.is_some_and(|d| d.to_ascii_lowercase().contains("hidden")) => None,
            Reason::ToolError => Some("Control didn't respond — adjusting"),
            Reason::Timeout => Some("Page taking longer — checking state"),
            Reason::Contradicted | Reason::UnexpectedNav => Some("Page navigated — checking new view"),
            Reason::JsDialog => Some("Browser dialog appeared — checking"),
            Reason::NewTab => Some("New tab opened — switching view"),
            Reason::Challenge => Some("Site requires human verification"),
            _ => None,
        };
        let note = match (self.brain_summary.as_deref().map(str::trim).filter(|s| !s.is_empty()), reason, human_note, clean_detail) {
            (Some(b), Reason::UserSteer | Reason::UserTakeover, _, Some(d)) => format!("{b} ({d})"),
            (Some(b), _, _, _) => b.to_string(),
            (None, _, Some(h), _) => h.to_string(),
            (None, _, None, Some(d)) => d.to_string(),
            (None, _, None, None) => "Choosing next step".to_string(),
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
        let mut last_painted_actions = 0usize;
        let mut saw_panel_paused = false;
        let mut auto_from_page = false;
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
            if let Some(fa) = poll.full_auto { self.full_auto = fa; }
            if let Some(fg) = poll.focus_mode {
                if self.last_polled_focus.is_some_and(|prev| prev != fg) {
                    self.foreground = fg;
                }
                self.last_polled_focus = Some(fg);
            }
            if let Some(nat) = poll.natural_input { self.natural_input = nat; }
            if poll.stopped {
                overlay::spotlight::clear_human_pause(self.driver, &self.tab);
                return ControlAction::Halt(Reason::UserStopped, "stopped by user".into());
            }
            if let Some(text) = poll.steer {
                overlay::spotlight::clear_human_pause(self.driver, &self.tab);
                if overlay::panel::enabled() && (auto_from_page || poll.auto_paused) {
                    let _ = overlay::panel::clear_pause(Some("Following your steering note"));
                }
                return ControlAction::Halt(Reason::UserSteer, text);
            }
            if !poll.human_actions.is_empty() {
                auto_from_page = true;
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
            let panel_state = if overlay::panel::enabled() { overlay::panel::peek() } else { None };
            if auto_from_page && let Some(ps) = panel_state.as_ref() && ps.paused {
                saw_panel_paused = true;
            }
            let panel_manual_pause = panel_state.as_ref().is_some_and(|ps| ps.paused && !ps.auto_paused);
            let user_resumed_panel = auto_from_page && saw_panel_paused && panel_state.as_ref().is_some_and(|ps| !ps.paused);
            if !poll.paused || user_resumed_panel {
                overlay::spotlight::clear_human_pause(self.driver, &self.tab);
                if !collected.is_empty() || (painted_paused && moved_url.is_some()) {
                    return ControlAction::Takeover(collected, moved_url);
                }
                if let Some(u) = moved_url {
                    self.set_url(u);
                }
                if painted_paused && let Some(trail) = self.trail.as_mut() {
                    trail.status = "running".into();
                    trail.steer_error = None;
                    trail.set_active(*trail_idx, TrailState::Active);
                }
                return ControlAction::Continue;
            }
            let is_auto = (auto_from_page || poll.auto_paused) && !panel_manual_pause;
            let auto_handback = is_auto
                && (!collected.is_empty() || moved_url.is_some())
                && poll.idle_ms.is_some_and(|ms| ms >= AUTO_HANDBACK_IDLE_MS);
            if auto_handback {
                overlay::spotlight::clear_human_pause(self.driver, &self.tab);
                if overlay::panel::enabled() { let _ = overlay::panel::clear_pause(Some("Resuming after your assist")); }
                return ControlAction::Takeover(collected, moved_url);
            }
            if !painted_paused || collected.len() != last_painted_actions {
                if let Some(trail) = self.trail.as_mut() {
                    let takeover_mode = is_auto && (!collected.is_empty() || moved_url.is_some() || poll.auto_paused);
                    trail.status = if takeover_mode { "takeover".into() } else { "paused".into() };
                    let note = if !collected.is_empty() {
                        format!("Recorded {} action(s) — wait 2.5s or click Resume now", collected.len())
                    } else {
                        "Paused — act on the page, steer, or click Resume".into()
                    };
                    trail.llm_text = Some(note);
                    trail.set_active(*trail_idx, TrailState::Paused);
                }
                self.paint_current_trail(None, None);
                painted_paused = true;
                last_painted_actions = collected.len();
            }
            if pause_start.elapsed() >= MAX_PAUSE_WAIT {
                overlay::spotlight::clear_human_pause(self.driver, &self.tab);
                if overlay::panel::enabled() && is_auto {
                    let _ = overlay::panel::clear_pause(Some("Pause timed out"));
                }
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
}
