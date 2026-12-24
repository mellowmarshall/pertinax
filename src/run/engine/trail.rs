use crate::browse::act;
use crate::browse::overlay::{self, TrailState, TrailStep};
use crate::grammar::step::Plan;
use crate::run::report;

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
