use super::trail::{safe_text, verb_from_str};
use super::Engine;
use crate::browse::overlay::HumanAction;
use crate::dom::candidates;
use crate::grammar::step::{Step, TargetSpec};
use crate::ledger::record::{self, HumanTakeoverRecord};
use crate::pick::gate;

impl Engine<'_> {
    pub(super) fn record_takeover(&mut self, step_idx: usize, step: &Step, actions: &[HumanAction], after_url: Option<&str>) {
        let Some(first) = actions.first() else { return };
        let pre_url = self.url.clone();
        let text_ok = pre_url.as_deref().is_some_and(|u| gate::origin_allowed(u, &self.allow_origins));
        let (target_ref, cands) = if actions.len() == 1
            && let Some(snap) = self.last_snap.as_ref()
        {
            let matched = snap
                .elements
                .iter()
                .find(|e| e.role.eq_ignore_ascii_case(&first.role) && !first.name.is_empty() && e.name.eq_ignore_ascii_case(&first.name) && (first.ancestor.is_empty() || e.ancestor.eq_ignore_ascii_case(&first.ancestor)))
                .or_else(|| snap.elements.iter().find(|e| e.role.eq_ignore_ascii_case(&first.role) && !first.name.is_empty() && e.name.eq_ignore_ascii_case(&first.name)))
                .or_else(|| (!first.name.is_empty()).then(|| snap.elements.iter().find(|e| e.name.eq_ignore_ascii_case(&first.name))).flatten())
                .map(|e| e.ref_id.clone());
            let spec = TargetSpec::Query {
                text: step.target.as_ref().and_then(TargetSpec::query_text).unwrap_or(&first.name).to_string(),
                role: None,
                within: step.target.as_ref().and_then(TargetSpec::within).map(String::from),
            };
            (matched, candidates::prune(snap, verb_from_str(&first.verb), &spec))
        } else {
            (None, Vec::new())
        };
        let target = step.target.as_ref();
        let rec = HumanTakeoverRecord {
            kind: "human_takeover",
            ts_ms: record::now_ms(),
            run_id: self.run_id.clone(),
            step_index: step_idx,
            planned_verb: step.verb.as_str(),
            planned_query: safe_text(target.and_then(TargetSpec::query_text), text_ok),
            planned_within: safe_text(target.and_then(TargetSpec::within), text_ok),
            human_verb: first.verb.clone(),
            actions_count: actions.len(),
            url: record::clean_url(pre_url.as_deref()),
            after_url: record::clean_url(after_url),
            target_ref,
            target_role: first.role.clone(),
            target_name: safe_text(Some(&first.name), text_ok),
            target_ancestor: safe_text(Some(&first.ancestor), text_ok),
            candidates: record::candidate_log(&cands, None, text_ok),
            bundle_id: self.policy.bundle_id.clone(),
        };
        if let Some(l) = self.ledger.as_deref_mut() {
            let _ = l.append(&rec);
        }
    }
}
