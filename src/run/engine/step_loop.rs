use super::Engine;
use super::control::ControlAction;
use super::trail::{TrailSession, format_takeover_detail, merge_polls};
use crate::browse::overlay::{self, ControlPoll, TrailState};
use crate::grammar::step::Plan;
use crate::run::escalate::Reason;

impl Engine<'_> {
    pub(super) fn run_steps(&mut self, plan: &Plan, report: &mut crate::run::report::RunReport) {
        if self.overlay && !plan.steps.is_empty() && !self.tab.is_empty() {
            self.trail = Some(TrailSession::init(self.driver, &self.tab, plan, &self.run_id));
        }
        if self.overlay && let Some(wid) = self.web_window_id {
            overlay::panel::set_target_window(wid, None);
        }
        if plan.steps.is_empty() {
            return;
        }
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
                        if r == Reason::UserSteer {
                            report.user_steer = Some(detail.clone());
                        }
                        report.steps.push(self.synthetic_halt_report(i, trail_idx, step, r, detail));
                        report.halted_at = Some(i);
                        break;
                    }
                    ControlAction::Takeover(actions, after_url) => {
                        self.record_takeover(i, step, &actions, after_url.as_deref());
                        if let Some(u) = &after_url {
                            self.set_url(u.clone());
                        }
                        let detail = format_takeover_detail(&actions, after_url.as_deref());
                        report.steps.push(self.synthetic_halt_report(i, trail_idx, step, Reason::UserTakeover, detail));
                        report.halted_at = Some(i);
                        break;
                    }
                }
            }
            if self.foreground
                && !self.tab.is_empty()
                && super::surface::resolve_step_surface(step, &self.active_surface, true, plan.surface)
                    == crate::grammar::step::Surface::Web
            {
                self.raise_web_window();
            }
            if let Some(t) = self.trail.as_mut() {
                t.status = "running".into();
                t.set_active(trail_idx, TrailState::Active);
                if let Some(b) = self.brain_summary.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    t.llm_text = Some(overlay::scrub_text(b, None, 280));
                } else {
                    let label = t.steps.get(trail_idx).map(|s| s.label.as_str()).unwrap_or(step.verb.as_str());
                    t.llm_text = Some(label.to_string());
                }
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
                                self.set_url(u);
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
        } else if report.halted_at.is_some()
            && report.user_steer.is_none()
            && self.overlay
            && !overlay::panel::is_stopped()
            && let Some(poll) = overlay::panel::poll()
            && let Some(text) = poll.steer
        {
            report.user_steer = Some(text);
        }
    }
}
