use super::{Engine, Halt};
use crate::browse::overlay;
use crate::grammar::step::{Step, TargetSpec, Verb};
use crate::safety::confirm;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ConfirmOutcome {
    Approved,
    Declined,
    NotPrompted,
}

impl Engine<'_> {
    pub(super) fn pulse_target_spotlight(&mut self, ref_id: Option<&str>, verb: Verb) {
        if !self.overlay || !overlay::panel::enabled() || !matches!(verb, Verb::Click | Verb::Fill | Verb::Select) {
            return;
        }
        let Some(r) = ref_id else { return };
        if let Some(rect) = overlay::fetch_rect(self.driver, &self.tab, r) {
            let status = self.trail.as_ref().map(|t| t.status.as_str()).unwrap_or("active");
            overlay::spotlight::paint_spotlight(self.driver, &self.tab, &rect, status, true);
        }
    }

    pub(super) fn is_human_gate_step(&self, step: &Step, h: &Halt) -> bool {
        let q = step.target.as_ref().and_then(TargetSpec::query_text);
        let w = step.target.as_ref().and_then(TargetSpec::within);
        q.is_some_and(|s| confirm::detect_human_gate(s).is_some())
            || w.is_some_and(|s| confirm::detect_human_gate(s).is_some())
            || h.detail.as_deref().is_some_and(|s| confirm::detect_human_gate(s).is_some())
            || h.would_pick
                .as_ref()
                .and_then(|p| h.candidates.iter().find(|c| c.id == p.id))
                .is_some_and(|c| confirm::detect_human_gate(&c.name).is_some() || confirm::detect_human_gate(&c.ancestor).is_some())
    }

    pub(super) fn wait_inline_confirm(&mut self, trail_idx: usize, step: &Step, h: &Halt) -> ConfirmOutcome {
        if self.full_auto || !self.overlay || !overlay::panel::enabled() || self.is_human_gate_step(step, h) {
            return ConfirmOutcome::NotPrompted;
        }
        if let Some(pick) = h.would_pick.as_ref()
            && let Some(rect) = overlay::fetch_rect(self.driver, &self.tab, &pick.id)
        {
            overlay::spotlight::paint_spotlight(self.driver, &self.tab, &rect, "confirm", false);
        }
        let label = self
            .trail
            .as_ref()
            .and_then(|t| t.steps.get(trail_idx))
            .map(|s| s.label.clone())
            .unwrap_or_else(|| overlay::format_step_label(step, None));
        let detail = h.detail.as_deref().unwrap_or("Confirm this action?");
        if !overlay::panel::prompt_confirm(&label, detail) {
            return ConfirmOutcome::NotPrompted;
        }
        let deadline = Instant::now() + Duration::from_secs(120);
        while Instant::now() < deadline {
            if let Some(p) = overlay::panel::peek() {
                if p.full_auto == Some(true) {
                    self.full_auto = true;
                    let _ = overlay::panel::clear_pause(Some("Switched to Full Auto"));
                    return ConfirmOutcome::Approved;
                }
                if p.stopped || p.steer.is_some() {
                    return ConfirmOutcome::Declined;
                }
                if let Some(allow) = p.confirm_decision {
                    let _ = overlay::panel::poll_consume_confirm();
                    return if allow { ConfirmOutcome::Approved } else { ConfirmOutcome::Declined };
                }
            }
            std::thread::sleep(Duration::from_millis(150));
        }
        ConfirmOutcome::Declined
    }
}
