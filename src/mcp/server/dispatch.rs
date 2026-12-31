use super::Server;
use crate::browse::act::{self, Driver};
use crate::desktop::gnome::GnomeDesktop;
use crate::grammar::step::Step;
use crate::handoff::packet::NoHint;
use crate::ledger::record::{FeedbackRecord, now_ms};
use crate::pick::policy::Policy;
use crate::pick::wire::connect_picker;
use crate::run::engine::Engine;
use crate::run::engine::surface::{NullDriver, plan_needs_web};
use crate::visual::VisualTier;
use serde_json::{Value, json};

const LABELS: &[&str] = &[
    "correct",
    "wrong_target",
    "should_escalate",
    "should_not_escalate",
];

impl Server {
    pub(super) fn web_run(&mut self, args: &Value) -> Result<Value, String> {
        let plan = self.plan(args)?;
        let close = args["close_tab"].as_bool().unwrap_or(false);
        let clean_close = close && plan.steps.is_empty() && plan.tab.is_some();
        self.sync_and_check_stopped(plan.tab.as_deref(), clean_close)?;
        if clean_close && plan.tab.as_deref().is_some_and(|t| self.stopped_tabs.contains(t)) {
            if let (Some(t), Some(client)) = (plan.tab.as_deref(), self.browse.as_mut()) {
                act::tabs::close_tab(client, t);
                self.owned_tabs.remove(t);
                if self.last_read_tab.as_deref() == Some(t) {
                    self.last_read_tab = None;
                }
                if !act::tabs::has_group_tab(client, "pertinax") {
                    self.last_web_window_id = None;
                    self.last_goal = None;
                    crate::browse::overlay::panel::close();
                }
            }
            return Ok(json!({
                "run_id": "",
                "tab": plan.tab,
                "mode": "shadow",
                "completed": 0,
                "halted_at": null,
                "steps": [],
                "stopped": true
            }));
        }
        if plan.tab.is_none() && plan.url.is_some() {
            self.begin_new_session(true, plan.goal.as_deref());
        }
        let needs_web = plan_needs_web(&plan);
        if needs_web {
            self.ensure_client()?;
        }
        let policy = Policy::active();
        let mut picker = connect_picker(&policy.picker_mode);
        let mut null_driver = NullDriver;
        let driver: &mut dyn Driver = match (needs_web, self.browse.as_mut()) {
            (true, Some(c)) => c,
            (true, None) => return Err("browse unavailable".into()),
            (false, _) => &mut null_driver,
        };
        let mut engine = Engine::new(
            driver,
            picker.as_mut(),
            &NoHint,
            Some(&mut self.ledger),
            policy,
        );
        let prefs = crate::browse::overlay::prefs::load();
        engine.full_auto = prefs.full_auto;
        engine.natural_input =
            prefs.input_mode == crate::browse::overlay::prefs::InputMode::Natural;
        engine.visual = self.visual.as_mut().map(|v| v as &mut dyn VisualTier);
        engine.desktop = self.desktop.clone().or_else(GnomeDesktop::from_env);
        engine.web_window_id = self.last_web_window_id;
        let mut report = engine.run(&plan);
        if engine.web_window_id.is_some() {
            self.last_web_window_id = engine.web_window_id;
        }
        let user_stopped = report.steps.iter().any(|s| {
            s.escalation
                .as_ref()
                .is_some_and(|e| e.reason == crate::run::escalate::Reason::UserStopped)
        }) || crate::browse::overlay::panel::is_stopped();
        if user_stopped {
            let tab_ref = report.tab.as_deref().or(plan.tab.as_deref()).map(String::from);
            self.latch_stopped(tab_ref.as_deref());
            report.error = Some(crate::mcp::guard::STOP_MSG.into());
        }
        if plan.tab.is_none()
            && let Some(t) = report.tab.as_deref()
            && !t.is_empty()
        {
            self.owned_tabs.insert(t.to_string());
        }
        if close && let Some(t) = report.tab.as_deref().or(plan.tab.as_deref()) {
            self.owned_tabs.remove(t);
            if self.last_read_tab.as_deref() == Some(t) {
                self.last_read_tab = None;
            }
            let mut empty = true;
            if let Some(client) = self.browse.as_mut() {
                act::tabs::close_tab(client, t);
                empty = !act::tabs::has_group_tab(client, "pertinax");
            }
            if empty {
                self.last_web_window_id = None;
                self.last_goal = None;
                crate::browse::overlay::panel::close();
            }
        }
        serde_json::to_value(report).map_err(|e| e.to_string())
    }

    pub(super) fn web_resolve(&mut self, args: &Value) -> Result<Value, String> {
        let plan = self.plan(args)?;
        let step: Step = serde_json::from_value(
            json!({"verb": args["verb"], "target": args["target"], "value": args["value"]}),
        )
        .map_err(|e| format!("invalid step: {e}"))?;
        self.ensure_client()?;
        let policy = Policy::active();
        let mut picker = connect_picker(&policy.picker_mode);
        let client = self.browse.as_mut().ok_or("browse unavailable")?;
        let (report, opened) = {
            let mut engine = Engine::new(client, picker.as_mut(), &NoHint, None, policy);
            engine.attach(&plan)?;
            (engine.resolve_only(&step), engine.opened_tab().map(String::from))
        };
        if let Some(t) = opened {
            act::tabs::close_tab(client, &t);
        }
        serde_json::to_value(report).map_err(|e| e.to_string())
    }

    pub(super) fn web_feedback(&mut self, args: &Value) -> Result<Value, String> {
        let label = args["label"].as_str().unwrap_or_default();
        if !LABELS.contains(&label) {
            return Err(format!("label must be one of {LABELS:?}"));
        }
        let run_id: String = args["run_id"]
            .as_str()
            .unwrap_or_default()
            .trim()
            .chars()
            .take(64)
            .collect();
        if run_id.is_empty() {
            return Err("run_id required".into());
        }
        let rec = FeedbackRecord {
            kind: "feedback",
            ts_ms: now_ms(),
            run_id,
            step_index: args["step_index"].as_u64().ok_or("step_index required")? as usize,
            label: label.to_string(),
            correct_ref: args["correct_ref"]
                .as_str()
                .map(|s| s.chars().take(16).collect()),
        };
        self.ledger.append(&rec).map_err(|e| e.to_string())?;
        Ok(json!({"recorded": true}))
    }
}
