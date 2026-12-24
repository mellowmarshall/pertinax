use crate::browse::act;
use crate::browse::overlay::{self, ControlPoll, HumanAction, TrailState, TrailStep};
use crate::browse::snapshot::Snapshot;
use crate::grammar::step::{Plan, TargetSpec, Verb};
use crate::ledger::redact::{looks_secret, strip_url};
use crate::run::report;
use crate::safety::confirm;
use std::collections::HashMap;

pub(super) fn format_ref_label(verb: Verb, name: &str) -> Option<String> {
    let clean = overlay::clean_aria_label(name, 40);
    if clean.is_empty() {
        return None;
    }
    match verb {
        Verb::Click => Some(format!("Click \"{clean}\"")),
        Verb::Fill => Some(format!("Fill {clean}")),
        Verb::Select => Some(format!("Select \"{clean}\"")),
        _ => None,
    }
}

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
    pub ref_labels: HashMap<String, (String, String)>,
    pub(super) plan_refs: Vec<(usize, Verb, String)>,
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
        let mut plan_refs = Vec::new();
        for s in &plan.steps {
            let secret = report::sensitive_value(s);
            let idx = steps.len();
            if let Some(TargetSpec::Ref(r)) = s.target.as_ref() {
                plan_refs.push((idx, s.verb, r.clone()));
            }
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
            ref_labels: HashMap::new(),
            plan_refs,
        }
    }

    pub fn hydrate_from_snapshot(&mut self, snap: &Snapshot) -> bool {
        let mut changed = false;
        for (idx, verb, ref_id) in &self.plan_refs {
            let Some(el) = snap.by_ref(ref_id) else { continue };
            let clean = overlay::clean_aria_label(&el.name, 40);
            if clean.is_empty() {
                continue;
            }
            self.ref_labels.insert(ref_id.clone(), (el.role.clone(), clean.clone()));
            if let Some(label) = format_ref_label(*verb, &clean)
                && let Some(step) = self.steps.get_mut(*idx)
                && step.label != label
            {
                step.label = label;
                changed = true;
            }
        }
        changed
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
            viewport_h: None,
        }
    }
}

impl super::Engine<'_> {
    pub(super) fn paint_internal_retry(&mut self, trail_idx: usize, reason: crate::run::escalate::Reason) {
        if !self.overlay {
            return;
        }
        let msg = match reason {
            crate::run::escalate::Reason::NoEffect => "No effect. Trying again",
            crate::run::escalate::Reason::Contradicted => "Page changed. Trying again",
            _ => "Trying again",
        };
        if let Some(t) = self.trail.as_mut() {
            t.status = "retrying".into();
            t.llm_text = Some(msg.into());
            t.set_active(trail_idx, TrailState::Thinking);
        }
        self.paint_current_trail(None, None);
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

    #[test]
    fn hydrate_from_snapshot_replaces_raw_refs_with_clean_labels() {
        let p: Plan = serde_json::from_value(serde_json::json!({
            "tab": "1",
            "steps": [
                {"verb": "fill", "target": "e37", "value": "01/01/1990"},
                {"verb": "click", "target": "e259"}
            ]
        })).unwrap();
        let snap = Snapshot::parse("- textbox \"Applicant Date of Birth\" [ref=e37]\n- button \"Model A Exterior Swatch – Crimson\" [ref=e259]\n");
        let mut t = TrailSession {
            steps: vec![
                TrailStep { label: "Fill e37".into(), state: TrailState::Pending },
                TrailStep { label: "Click e259".into(), state: TrailState::Pending },
            ],
            prior_count: 0,
            active_index: 0,
            status: "running".into(),
            llm_text: None,
            steer_error: None,
            run_id: None,
            task: None,
            ref_labels: HashMap::new(),
            plan_refs: vec![(0, Verb::Fill, "e37".into()), (1, Verb::Click, "e259".into())],
        };
        assert!(t.hydrate_from_snapshot(&snap));
        assert_eq!(t.steps[0].label, "Fill Applicant Date of Birth");
        assert_eq!(t.steps[1].label, "Click \"Exterior: Crimson\"");
        assert_eq!(t.ref_labels.get("e37").unwrap().1, "Applicant Date of Birth");
        let _ = p;
    }
}
