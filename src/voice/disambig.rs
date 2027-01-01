use super::context::ActiveTarget;
use super::hints;
use super::cli::TurnOutcome;
use super::session::VoiceSession;
use crate::grammar::step::{Step, Surface, TargetSpec, ValueSpec, Verb};
use crate::handoff::packet::PacketCandidate;
use serde_json::{Value, json};

#[derive(Debug, Clone)]
pub(super) struct ChoiceItem {
    pub(super) id: String,
    pub(super) label: String,
    pub(super) verb: Verb,
    pub(super) value: Option<ValueSpec>,
    pub(super) submit: bool,
    pub(super) surface: Surface,
    pub(super) tab: Option<String>,
    pub(super) app: Option<String>,
}

#[derive(Debug, Clone)]
pub(super) struct DisambigState {
    pub(super) utterance: String,
    pub(super) surface: Surface,
    pub(super) tab: Option<String>,
    pub(super) window_id: Option<u64>,
    pub(super) candidates: Vec<Value>,
    pub(super) choices: Vec<ChoiceItem>,
}

fn norm_tokens(s: &str) -> Vec<String> {
    s.to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(String::from)
        .collect()
}

pub(super) fn match_choice_by_label(choices: &[ChoiceItem], utterance: &str) -> Option<usize> {
    let q_toks = norm_tokens(utterance);
    if q_toks.is_empty() {
        return None;
    }
    let mut best: Option<(usize, usize)> = None;
    let mut tie = false;
    for (idx, choice) in choices.iter().enumerate() {
        let c_toks = norm_tokens(&choice.label);
        if c_toks.is_empty() {
            continue;
        }
        let score = if c_toks == q_toks {
            100
        } else if q_toks.iter().all(|t| c_toks.contains(t)) {
            let base = 50usize.saturating_add(q_toks.len().saturating_mul(10)).min(99);
            let penalty = c_toks.len().saturating_sub(q_toks.len());
            base.saturating_sub(penalty).clamp(1, 99)
        } else {
            0
        };
        if score == 0 {
            continue;
        }
        match best {
            None => {
                best = Some((idx, score));
                tie = false;
            }
            Some((_, bs)) if score > bs => {
                best = Some((idx, score));
                tie = false;
            }
            Some((_, bs)) if score == bs => {
                tie = true;
            }
            _ => {}
        }
    }
    if tie { None } else { best.map(|(i, _)| i) }
}

pub(super) fn build_choice_steps(choice: &ChoiceItem) -> Vec<Step> {
    let mut steps = vec![Step {
        verb: choice.verb,
        surface: choice.surface,
        app: choice.app.clone(),
        target: Some(TargetSpec::Ref(choice.id.clone())),
        value: choice.value.clone(),
        expect: None,
        timeout_ms: None,
        confirmed: false,
    }];
    if choice.submit {
        steps.push(Step {
            verb: Verb::Press,
            surface: choice.surface,
            app: choice.app.clone(),
            target: None,
            value: Some(ValueSpec::Literal("Enter".into())),
            expect: None,
            timeout_ms: None,
            confirmed: false,
        });
    }
    steps
}

pub(super) fn disambig_matches_active(prev: &DisambigState, active: &ActiveTarget) -> bool {
    match (prev.surface, active) {
        (Surface::Web, ActiveTarget::Web { tab, .. }) => prev.tab.as_deref() == Some(tab.as_str()),
        (Surface::Desktop, ActiveTarget::Desktop(w)) => prev.window_id.is_none_or(|id| id == w.window_id),
        (Surface::Auto, _) => true,
        _ => false,
    }
}

impl VoiceSession {
    pub(super) fn clear_disambig(&mut self) {
        if let Some(prev) = self.last_disambig.take()
            && let Some(tab) = prev.tab.as_deref()
            && let Some(b) = self.browse.as_mut()
        {
            hints::clear_choice_hints(b, tab);
        }
    }

    pub(super) fn handle_escalate_fallback(&mut self, raw: &str, clarification: Option<&str>) -> TurnOutcome {
        let prev = self.last_disambig.take();
        if let Some(tab) = prev.as_ref().and_then(|p| p.tab.as_deref())
            && let Some(b) = self.browse.as_mut()
        {
            hints::clear_choice_hints(b, tab);
        }
        let active = self.active_target(true);
        let (query, reason, candidates) = match prev {
            Some(p) => {
                let q = match clarification {
                    Some(c) if !c.trim().is_empty() => format!("{} (user clarification: {})", p.utterance, c.trim()),
                    _ => p.utterance.clone(),
                };
                if disambig_matches_active(&p, &active) {
                    let r = if clarification.is_some() { "user_clarified_choice" } else { "user_rejected_choices" };
                    (q, r, p.candidates)
                } else {
                    (q, "user_requested_fallback", Vec::new())
                }
            }
            None => {
                let q = clarification.unwrap_or(raw).to_string();
                (q, "user_requested_fallback", Vec::new())
            }
        };
        self.try_llm_fallback_on(&query, reason, candidates, active)
    }

    pub(super) fn handle_pick_choice(&mut self, raw: &str, index: usize, choice_raw: &str) -> TurnOutcome {
        let active = self.active_target(false);
        let picked = match self.last_disambig.as_ref() {
            Some(d) if disambig_matches_active(d, &active) => d.choices.get(index).cloned().map(|c| (c, d.window_id)),
            Some(_) => {
                self.clear_disambig();
                None
            }
            None => None,
        };
        let Some((choice, win_id)) = picked else {
            return self.handle_click_target(raw, choice_raw, None, None);
        };
        self.clear_disambig();
        let steps = build_choice_steps(&choice);
        let target = match (choice.tab.clone(), choice.app.clone()) {
            (Some(tab), _) => ActiveTarget::Web { tab, window_id: self.last_web_window_id, geom: None },
            (None, Some(app)) => self
                .desktop
                .as_ref()
                .and_then(|d| {
                    win_id
                        .and_then(|wid| d.list_windows().ok()?.into_iter().find(|w| w.window_id == wid))
                        .or_else(|| d.find_window(&app).ok().flatten())
                })
                .map(ActiveTarget::Desktop)
                .unwrap_or(ActiveTarget::None),
            _ => ActiveTarget::None,
        };
        let plan = self.base_plan_for(&target, steps, &format!("Picking {}", choice.label));
        self.set_panel("active", &format!("Selecting {}", choice.label), None);
        match self.run_plan(plan) {
            Ok(rep) if rep.halted_at.is_none() && rep.error.is_none() => {
                TurnOutcome::new(raw, true, "choice", format!("Selected {}", choice.label), rep.tab, choice.app)
            }
            Ok(rep) => {
                let esc = rep.steps.last().and_then(|s| s.escalation.as_ref());
                if esc.is_some_and(|e| e.reason == crate::run::escalate::Reason::ConfirmRequired) {
                    let msg = esc
                        .and_then(|e| e.detail.clone())
                        .unwrap_or_else(|| format!("Confirmation required for {}", choice.label));
                    return TurnOutcome::new(raw, false, "confirm", msg, rep.tab, choice.app);
                }
                TurnOutcome::new(
                    raw,
                    false,
                    "choice",
                    rep.error.unwrap_or_else(|| format!("Could not activate {}", choice.label)),
                    rep.tab,
                    choice.app,
                )
            }
            Err(e) => TurnOutcome::new(raw, false, "choice", e, self.last_tab.clone(), choice.app),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn present_disambiguation(
        &mut self,
        raw: &str,
        target: &ActiveTarget,
        verb: Verb,
        target_q: &str,
        step_value: Option<ValueSpec>,
        step_submit: bool,
        cands: &[PacketCandidate],
        mut enriched_cands: Vec<Value>,
        rep_tab: Option<String>,
        app_name: Option<String>,
    ) -> TurnOutcome {
        let (surf, tab_opt, win_opt) = match target {
            ActiveTarget::Web { tab, window_id, .. } => (Surface::Web, Some(tab.clone()), *window_id),
            ActiveTarget::Desktop(w) => (Surface::Desktop, None, Some(w.window_id)),
            ActiveTarget::None => (Surface::Auto, None, None),
        };
        let mut ranked = cands.to_vec();
        ranked.sort_by(|a, b| b.p.unwrap_or(0.0).total_cmp(&a.p.unwrap_or(0.0)));
        let top_p = ranked.first().and_then(|c| c.p).unwrap_or(0.0);
        let min_p = (top_p * 0.25).max(0.05);
        let q_low = target_q.trim().to_ascii_lowercase();
        let filtered: Vec<_> = ranked
            .iter()
            .filter(|c| c.p.is_none_or(|p| p >= min_p) || (!q_low.is_empty() && c.name.untrusted.trim().eq_ignore_ascii_case(&q_low)))
            .take(5)
            .collect();
        let pick_list: Vec<_> = if filtered.len() >= 2 { filtered } else { ranked.iter().take(3).collect() };
        let mut choices: Vec<ChoiceItem> = pick_list
            .into_iter()
            .map(|c| {
                let lbl = if c.ancestor.untrusted.is_empty() {
                    c.name.untrusted.clone()
                } else {
                    format!("{} ({})", c.name.untrusted, c.ancestor.untrusted)
                };
                ChoiceItem {
                    id: c.id.clone(),
                    label: lbl,
                    verb,
                    value: step_value.clone(),
                    submit: step_submit,
                    surface: surf,
                    tab: tab_opt.clone(),
                    app: app_name.clone(),
                }
            })
            .collect();
        if let Some(tab) = tab_opt.as_deref()
            && let Some(b) = self.browse.as_mut()
        {
            let metas = hints::paint_choice_hints(b, tab, &choices);
            for (choice, meta) in choices.iter_mut().zip(metas.iter()) {
                let mut tags: Vec<&str> = Vec::new();
                if let Some(r) = meta.region.as_deref()
                    && !choice.label.to_ascii_lowercase().contains(r)
                {
                    tags.push(r);
                }
                if let Some(p) = meta.pos_hint.as_deref() {
                    tags.push(p);
                }
                if !tags.is_empty() {
                    choice.label = format!("{} [{}]", choice.label, tags.join(", "));
                }
                if let Some(cand) = enriched_cands
                    .iter_mut()
                    .find(|v| v.get("id").and_then(Value::as_str) == Some(choice.id.as_str()))
                    && let Some(obj) = cand.as_object_mut()
                {
                    obj.insert("visible".into(), json!(meta.visible));
                    if let Some(r) = meta.region.as_deref() {
                        obj.insert("region".into(), json!(r));
                    }
                    if let Some(y) = meta.y {
                        obj.insert("y".into(), json!(y));
                    }
                    if let Some(p) = meta.pos_hint.as_deref() {
                        obj.insert("position".into(), json!(p));
                    }
                }
            }
        }
        let list = choices
            .iter()
            .enumerate()
            .map(|(i, c)| format!("{}: {}", i + 1, c.label))
            .collect::<Vec<_>>()
            .join(" · ");
        self.last_disambig = Some(DisambigState {
            utterance: raw.to_string(),
            surface: surf,
            tab: tab_opt,
            window_id: win_opt,
            candidates: enriched_cands,
            choices,
        });
        TurnOutcome::new(
            raw,
            false,
            "disambiguate",
            format!("Say number, name, or 'fallback': {list}"),
            rep_tab,
            app_name,
        )
    }
}

#[cfg(test)]
mod tests;
