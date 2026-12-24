use crate::browse::act;
use crate::browse::overlay::{self, ControlPoll, HumanAction, TrailState, TrailStep};
use crate::grammar::step::{Plan, Verb};
use crate::ledger::redact::{looks_secret, strip_url};
use crate::run::report;
use crate::safety::confirm;

pub(super) fn merge_polls(a: Option<ControlPoll>, b: Option<ControlPoll>) -> Option<ControlPoll> {
    match (a, b) {
        (None, None) => None,
        (Some(x), None) | (None, Some(x)) => Some(x),
        (Some(mut x), Some(y)) => {
            x.paused |= y.paused;
            x.auto_paused |= y.auto_paused;
            x.stopped |= y.stopped;
            if x.steer.is_none() {
                x.steer = y.steer;
            }
            x.human_actions.extend(y.human_actions);
            x.idle_ms = x.idle_ms.or(y.idle_ms);
            Some(x)
        }
    }
}

pub(super) fn safe_text(s: Option<&str>, text_ok: bool) -> Option<String> {
    s.filter(|t| text_ok && !t.trim().is_empty() && !looks_secret(t) && confirm::detect_sensitive(t).is_none())
        .map(|t| overlay::scrub_text(t, None, 160))
}

pub(super) fn verb_from_str(s: &str) -> Verb {
    match s {
        "fill" => Verb::Fill,
        "select" => Verb::Select,
        "press" => Verb::Press,
        "scroll" => Verb::Scroll,
        _ => Verb::Click,
    }
}

pub(super) fn format_takeover_detail(actions: &[HumanAction], after_url: Option<&str>) -> String {
    let mut parts: Vec<String> = actions
        .iter()
        .map(|a| {
            let safe_name = (!a.name.is_empty() && !looks_secret(&a.name) && confirm::detect_sensitive(&a.name).is_none())
                .then_some(a.name.as_str());
            match safe_name {
                Some(n) if a.verb == "click" => format!("clicked \"{n}\""),
                Some(n) if a.verb == "fill" => format!("filled {n}"),
                Some(n) if a.verb == "select" => format!("selected \"{n}\""),
                Some(n) => format!("{} {n}", a.verb),
                None => format!("{} {}", a.verb, a.role),
            }
        })
        .collect();
    if let Some(u) = after_url {
        parts.push(format!("navigated to {}", strip_url(u)));
    }
    if parts.is_empty() {
        "user acted on page — handing back to LLM".into()
    } else {
        format!("User {} — handing back to LLM", parts.join(", "))
    }
}

pub struct TrailSession {
    pub steps: Vec<TrailStep>,
    pub prior_count: usize,
    pub active_index: usize,
    pub status: String,
    pub llm_text: Option<String>,
    pub steer_error: Option<String>,
    pub run_id: Option<String>,
    pub task: Option<String>,
}

impl TrailSession {
    pub fn init(d: &mut dyn act::Driver, tab: &str, plan: &Plan, run_id: &str) -> TrailSession {
        let panel_on = overlay::panel::enabled();
        let prior = if panel_on {
            if plan.tab.is_none() {
                overlay::panel::clear_ctrl(false);
            }
            Vec::new()
        } else if plan.tab.is_some() {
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
            run_id: Some(run_id.to_string()),
            task: plan.task.clone(),
        }
    }

    pub fn set_active(&mut self, idx: usize, state: TrailState) {
        if idx < self.steps.len() {
            self.active_index = idx;
            self.steps[idx].state = state;
        }
    }

    pub fn insert_done(&mut self, idx: usize, label: String) {
        let pos = idx.min(self.steps.len());
        self.steps.insert(pos, TrailStep { label, state: TrailState::Done });
        self.active_index = (pos + 1).min(self.steps.len().saturating_sub(1));
    }

    pub fn done_labels(&self) -> Vec<String> {
        self.steps.iter().filter(|s| s.state == TrailState::Done).map(|s| s.label.clone()).collect()
    }

    pub fn to_state(&self, target_rect: Option<overlay::Rect>, target_ref: Option<String>, target_prob: Option<f64>) -> overlay::OverlayState {
        overlay::OverlayState {
            steps: self.steps.clone(),
            active_index: self.active_index,
            status: self.status.clone(),
            llm_text: self.llm_text.clone(),
            steer_error: self.steer_error.clone(),
            target_rect,
            target_ref,
            target_prob,
            run_id: self.run_id.clone(),
            task: self.task.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_polls_preserves_steer_stop_and_pause_without_dropping_either() {
        let a = ControlPoll { paused: true, ..ControlPoll::default() };
        let b = ControlPoll { paused: true, steer: Some("go west".into()), ..ControlPoll::default() };
        let m = merge_polls(Some(a), Some(b)).unwrap();
        assert!(m.paused && !m.stopped && m.steer.as_deref() == Some("go west"));
        assert!(merge_polls(None, None).is_none());
    }
}
