use super::cli::TurnOutcome;
use super::context::ActiveTarget;
use super::fallback::{self, FallbackRequest};
use super::fallback_ctx;
use super::focus_dom::{find_and_focus, press_enter_on_focused};
use super::session::VoiceSession;
use crate::desktop::gnome::is_chrome_window;
use crate::grammar::step::{Step, Surface, TargetSpec, ValueSpec, Verb};
use crate::run::escalate::Reason;
use serde_json::{Value, json};

fn target_changed(before: &ActiveTarget, after: &ActiveTarget) -> bool {
    match (before, after) {
        (ActiveTarget::Web { tab: t1, .. }, ActiveTarget::Web { tab: t2, .. }) => t1 != t2,
        (ActiveTarget::Desktop(w1), ActiveTarget::Desktop(w2)) => w1.window_id != w2.window_id,
        (ActiveTarget::Web { .. }, ActiveTarget::Desktop(_)) | (ActiveTarget::Desktop(_), ActiveTarget::Web { .. }) => true,
        _ => false,
    }
}

impl VoiceSession {
    pub(super) fn handle_fill(
        &mut self,
        raw: &str,
        target_q: &str,
        role_hint: Option<&str>,
        within: Option<&str>,
        value: &str,
        submit: bool,
    ) -> TurnOutcome {
        self.clear_disambig();
        let target = self.active_target(true);
        let mut steps = vec![Step {
            verb: Verb::Fill,
            surface: Surface::Auto,
            app: None,
            target: Some(TargetSpec::Query {
                text: target_q.to_string(),
                role: role_hint.map(String::from),
                within: within.map(String::from),
            }),
            value: Some(ValueSpec::Literal(value.to_string())),
            expect: None,
            timeout_ms: None,
            confirmed: false,
        }];
        if submit {
            steps.push(Step {
                verb: Verb::Press,
                surface: Surface::Auto,
                app: None,
                target: None,
                value: Some(ValueSpec::Literal("Enter".into())),
                expect: None,
                timeout_ms: None,
                confirmed: false,
            });
        }
        self.set_panel("active", &format!("Filling \"{target_q}\""), None);
        self.run_picker_steps(raw, target, steps, Verb::Fill, target_q, role_hint, within)
    }

    pub(super) fn handle_select(&mut self, raw: &str, target_q: &str, within: Option<&str>, value: &str) -> TurnOutcome {
        self.clear_disambig();
        let target = self.active_target(true);
        let steps = vec![Step {
            verb: Verb::Select,
            surface: Surface::Auto,
            app: None,
            target: Some(TargetSpec::Query { text: target_q.to_string(), role: None, within: within.map(String::from) }),
            value: Some(ValueSpec::Literal(value.to_string())),
            expect: None,
            timeout_ms: None,
            confirmed: false,
        }];
        self.set_panel("active", &format!("Selecting \"{value}\" in \"{target_q}\""), None);
        self.run_picker_steps(raw, target, steps, Verb::Select, target_q, None, within)
    }

    pub(super) fn handle_click_target(&mut self, raw: &str, target_q: &str, role_hint: Option<&str>, within: Option<&str>) -> TurnOutcome {
        self.clear_disambig();
        let target = self.active_target(true);
        let steps = vec![Step {
            verb: Verb::Click,
            surface: Surface::Auto,
            app: None,
            target: Some(TargetSpec::Query {
                text: target_q.to_string(),
                role: role_hint.map(String::from),
                within: within.map(String::from),
            }),
            value: None,
            expect: None,
            timeout_ms: None,
            confirmed: false,
        }];
        self.set_panel("active", &format!("Finding \"{target_q}\""), None);
        self.run_picker_steps(raw, target, steps, Verb::Click, target_q, role_hint, within)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_picker_steps(
        &mut self,
        raw: &str,
        target: ActiveTarget,
        steps: Vec<Step>,
        verb: Verb,
        target_q: &str,
        role_hint: Option<&str>,
        within: Option<&str>,
    ) -> TurnOutcome {
        if matches!(target, ActiveTarget::None) {
            return self.try_llm_fallback(raw, "no_active_surface", Vec::new());
        }
        let step_value = steps.first().and_then(|s| s.value.clone());
        let step_submit = steps.len() > 1 && steps[1].verb == Verb::Press;
        let plan = self.base_plan_for(&target, steps, &format!("{} \"{target_q}\"", verb.as_str()));
        let rep = match self.run_plan(plan) {
            Ok(r) => r,
            Err(e) => return TurnOutcome::new(raw, false, "picker", e, self.last_tab.clone(), None),
        };
        let app_name = match &target {
            ActiveTarget::Desktop(w) => Some(w.app_name.clone()),
            _ => None,
        };
        if rep.halted_at.is_none() && rep.error.is_none() {
            return TurnOutcome::new(raw, true, "picker", format!("Done: {raw}"), rep.tab, app_name);
        }

        let esc = rep.steps.last().and_then(|s| s.escalation.as_ref());
        let reason = esc.map(|e| e.reason).unwrap_or(Reason::NoCandidate);
        if reason == Reason::ConfirmRequired {
            let msg = esc
                .and_then(|e| e.detail.clone())
                .unwrap_or_else(|| format!("Confirmation required for \"{target_q}\""));
            return TurnOutcome::new(raw, false, "confirm", msg, rep.tab, app_name);
        }
        let cands_json: Vec<Value> = esc
            .map(|e| {
                e.candidates
                    .iter()
                    .take(5)
                    .map(|c| {
                        json!({
                            "id": c.id,
                            "role": c.role,
                            "name": c.name.untrusted,
                            "ancestor": c.ancestor.untrusted,
                            "p": c.p
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();

        if reason == Reason::LowMargin && let Some(e) = esc && !e.candidates.is_empty() {
            return self.present_disambiguation(
                raw,
                &target,
                verb,
                target_q,
                step_value,
                step_submit,
                &e.candidates,
                cands_json,
                rep.tab,
                app_name,
            );
        }

        if verb == Verb::Click
            && matches!(reason, Reason::NoCandidate | Reason::LowScore | Reason::NoEffect)
            && let ActiveTarget::Web { tab, .. } = &target
        {
            let hit_opt = self.browse.as_mut().and_then(|b| find_and_focus(b, tab, target_q, role_hint, within));
            if let Some(hit) = hit_opt {
                if let Err(msg) = self.approve_dom_hit(Verb::Click, tab, target_q, within, &hit) {
                    return TurnOutcome::new(raw, false, "confirm", msg, Some(tab.clone()), None);
                }
                if self.browse.as_mut().is_some_and(|b| press_enter_on_focused(b, tab, hit.native_enter)) {
                    return TurnOutcome::new(
                        raw,
                        true,
                        "dom_focus_fallback",
                        format!("Focused and activated \"{}\"", hit.text),
                        Some(tab.clone()),
                        None,
                    );
                }
            }
        }

        self.try_llm_fallback_on(raw, reason.as_str(), cands_json, target)
    }

    pub(super) fn try_llm_fallback(&mut self, raw: &str, reason: &str, candidates: Vec<Value>) -> TurnOutcome {
        let active = self.active_target(true);
        self.try_llm_fallback_on(raw, reason, candidates, active)
    }

    pub(super) fn try_llm_fallback_on(&mut self, raw: &str, reason: &str, candidates: Vec<Value>, active: ActiveTarget) -> TurnOutcome {
        let app_opt = self.last_desktop.as_ref().map(|w| w.app_name.clone());
        let url_opt = self.cfg.fallback_url.clone();
        let cmd_opt = self.cfg.fallback_cmd.clone();
        let chrome_unattached = matches!(&active, ActiveTarget::Desktop(w) if is_chrome_window(w)) && candidates.is_empty();
        if url_opt.is_none() && cmd_opt.is_none() {
            let msg = if chrome_unattached {
                "Chrome tab not attached to Browse — click the Browse extension icon or say 'open <site>'".into()
            } else {
                format!("Could not find \"{raw}\" ({reason})")
            };
            return TurnOutcome::new(raw, false, "miss", msg, self.last_tab.clone(), app_opt);
        }
        self.set_panel("thinking", &format!("Asking fallback for \"{raw}\""), None);
        let ctx = fallback_ctx::collect(
            &active,
            self.browse.as_mut(),
            self.desktop.as_ref(),
            self.last_tab.as_deref(),
            self.last_desktop.as_ref(),
            candidates,
            reason,
        );
        let pinned_target = match (&active, &ctx.tab, self.last_desktop.as_ref()) {
            (ActiveTarget::None, Some(tab), _) => ActiveTarget::Web { tab: tab.clone(), window_id: self.last_web_window_id, geom: None },
            (ActiveTarget::None, None, Some(win)) => ActiveTarget::Desktop(win.clone()),
            _ => active.clone(),
        };
        let req = FallbackRequest {
            utterance: raw.into(),
            surface: ctx.surface,
            url: ctx.url,
            tab: ctx.tab.clone(),
            app: ctx.app.clone(),
            reason: reason.into(),
            candidates: ctx.candidates,
            page_text: ctx.page_text,
        };
        let call_res = if let Some(fb_url) = url_opt.as_deref() {
            match fallback::invoke_http(fb_url, &self.cfg.fallback_model, &req) {
                Ok(resp) => Ok(resp),
                Err(local_err) => match cmd_opt.as_deref() {
                    Some(cmd) => fallback::invoke(cmd, &req),
                    None => Err(local_err),
                },
            }
        } else {
            fallback::invoke(cmd_opt.as_deref().unwrap_or_default(), &req)
        };
        let resp_app = ctx.app.or(app_opt);
        let no_desktop_cands = req.surface == "desktop" && req.candidates.is_empty() && resp_app.is_some();
        let resp_tab = ctx.tab.or_else(|| self.last_tab.clone());
        match call_res {
            Ok(resp) if !resp.steps.is_empty() => {
                let uses_ref = resp.steps.iter().any(|s| matches!(s.target, Some(TargetSpec::Ref(_))));
                if uses_ref {
                    let current = self.active_target(false);
                    if target_changed(&pinned_target, &current) {
                        return TurnOutcome::new(
                            raw,
                            false,
                            "llm_fallback",
                            "Focus changed during fallback — skipped stale action".into(),
                            resp_tab,
                            resp_app,
                        );
                    }
                }
                let plan = self.base_plan_for(&pinned_target, resp.steps, &format!("Fallback: {raw}"));
                match self.run_plan(plan) {
                    Ok(rep) if rep.halted_at.is_none() && rep.error.is_none() => {
                        TurnOutcome::new(raw, true, "llm_fallback", resp.reply.unwrap_or_else(|| format!("Fallback completed: {raw}")), rep.tab.or(resp_tab), resp_app)
                    }
                    Ok(rep) => {
                        let msg = if chrome_unattached {
                            "Chrome tab not attached to Browse — click the Browse extension icon or say 'open <site>'".into()
                        } else {
                            rep.error.unwrap_or_else(|| {
                                rep.steps
                                    .last()
                                    .and_then(|s| s.escalation.as_ref())
                                    .map(|e| format!("Fallback halted ({})", e.reason.as_str()))
                                    .unwrap_or_else(|| "Fallback steps halted".into())
                            })
                        };
                        TurnOutcome::new(raw, false, "llm_fallback", msg, rep.tab.or(resp_tab), resp_app)
                    }
                    Err(e) => TurnOutcome::new(raw, false, "llm_fallback", e, resp_tab, resp_app),
                }
            }
            Ok(resp) => {
                let msg = if chrome_unattached {
                    "Chrome tab not attached to Browse — click the Browse extension icon or say 'open <site>'".into()
                } else {
                    resp.reply.unwrap_or_else(|| format!("No action for \"{raw}\""))
                };
                TurnOutcome::new(raw, false, "llm_fallback", msg, resp_tab, resp_app)
            }
            Err(e) => {
                let msg = if chrome_unattached {
                    format!("Chrome tab not attached to Browse — click the Browse extension icon or say 'open <site>' ({e})")
                } else if no_desktop_cands {
                    let app_label = resp_app.as_deref().unwrap_or("focused app");
                    format!("No accessible controls in {app_label} (AT-SPI empty); {e}")
                } else {
                    e
                };
                TurnOutcome::new(raw, false, "llm_fallback", msg, resp_tab, resp_app)
            }
        }
    }
}
