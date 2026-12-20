use super::escalate::Reason;
use crate::browse::act::{self, Driver, OpaqueSurface};
use crate::browse::snapshot::Snapshot;
use crate::dom::candidates::{self, Candidate};
use crate::grammar::step::{Step, TargetSpec};
use crate::pick::gate::{self, Mode, Pick, Verdict};
use crate::pick::lexical;
use crate::pick::wire::{Picker, lexical_response};
use crate::safety::confirm;

pub struct Resolved {
    pub ref_id: Option<String>,
    pub candidates: Vec<Candidate>,
    pub verdict: Option<Verdict>,
    pub picker: String,
}

pub struct Halt {
    pub reason: Reason,
    pub detail: Option<String>,
    pub candidates: Vec<Candidate>,
    pub probs: Vec<f64>,
    pub would_pick: Option<Pick>,
    pub opaque: Vec<OpaqueSurface>,
    pub picker: String,
}

impl Halt {
    pub fn new(reason: Reason, detail: impl Into<Option<String>>) -> Halt {
        Halt { reason, detail: detail.into(), candidates: Vec::new(), probs: Vec::new(), would_pick: None, opaque: Vec::new(), picker: String::new() }
    }
}

pub fn pre_snapshot_confirm(step: &Step) -> Option<Box<Halt>> {
    let query = step.target.as_ref().and_then(TargetSpec::query_text);
    confirm::check(step.verb, query, None, None)
        .map(|h| Box::new(Halt::new(Reason::ConfirmRequired, format!("{} matched `{}`", h.source, h.term))))
}

const CONFIRM_LEXICAL_FLOOR: f64 = 0.5;

pub fn resolve(d: &mut dyn Driver, tab: &str, snap: &Snapshot, step: &Step, picker: &mut dyn Picker, mode: Mode) -> Result<Resolved, Box<Halt>> {
    let Some(target) = step.target.as_ref() else {
        return if step.verb.needs_target() {
            Err(Box::new(Halt::new(Reason::NoCandidate, "step has no target".to_string())))
        } else {
            Ok(Resolved { ref_id: None, candidates: Vec::new(), verdict: None, picker: String::new() })
        };
    };
    let cands = candidates::prune(snap, step.verb, target);
    if let TargetSpec::Ref(r) = target {
        let Some(c) = cands.first() else {
            let detail = match snap.by_ref(r) {
                Some(e) => format!("ref {r} is a {} which `{}` may not target", e.role, step.verb.as_str()),
                None => format!("ref {r} not in snapshot"),
            };
            return Err(Box::new(Halt::new(Reason::NoCandidate, detail)));
        };
        if let Some(h) = confirm::check(step.verb, None, Some(&c.name), Some(&c.role)) {
            return Err(Box::new(Halt { candidates: cands.clone(), ..Halt::new(Reason::ConfirmRequired, format!("{} matched `{}`", h.source, h.term)) }));
        }
        return Ok(Resolved { ref_id: Some(r.clone()), candidates: cands, verdict: None, picker: "explicit-ref".into() });
    }
    let query = target.query_text().unwrap_or_default();
    if let Some((c, h)) = cands
        .iter()
        .filter(|c| c.lexical >= CONFIRM_LEXICAL_FLOOR)
        .find_map(|c| confirm::check(step.verb, None, Some(&c.name), Some(&c.role)).map(|h| (c, h)))
    {
        return Err(Box::new(Halt { candidates: cands.clone(), ..Halt::new(Reason::ConfirmRequired, format!("candidate {} matched `{}`", c.id, h.term)) }));
    }
    if cands.is_empty() {
        let opaque = act::opaque_surfaces(d, tab);
        let hit = opaque.iter().any(|o| lexical::similarity(query, &o.label) >= 0.5);
        if !opaque.is_empty() && (hit || snap.interactive_count() == 0) {
            return Err(Box::new(Halt { opaque, ..Halt::new(Reason::OpaqueSurface, format!("`{query}` not in accessibility tree; opaque surface present")) }));
        }
        return Err(Box::new(Halt::new(Reason::NoCandidate, format!("no `{}` candidate for `{query}`", step.verb.as_str()))));
    }
    let (resp, picker_name) = match picker.pick(query, &cands) {
        Ok(r) => (r, picker.name()),
        Err(e) => (lexical_response(&cands), format!("lexical-v1 (fallback: {e})")),
    };
    let verdict = gate::decide(&cands, &resp.scores, resp.abstention, &resp.model, target.within().is_some());
    let halt_with = |reason: Reason, detail: Option<String>| Halt {
        candidates: cands.clone(),
        probs: verdict.probs.clone(),
        would_pick: verdict.would_pick.clone(),
        picker: picker_name.clone(),
        ..Halt::new(reason, detail)
    };
    if !verdict.accept {
        return Err(Box::new(halt_with(verdict.reason.unwrap_or(Reason::NoCandidate), verdict.detail.clone())));
    }
    let chosen = verdict.would_pick.as_ref().map(|p| p.id.clone()).unwrap_or_default();
    if let Some(c) = cands.iter().find(|c| c.id == chosen)
        && let Some(h) = confirm::check(step.verb, None, Some(&c.name), Some(&c.role))
    {
        return Err(Box::new(halt_with(Reason::ConfirmRequired, Some(format!("picked {} matched `{}`", c.id, h.term)))));
    }
    if mode == Mode::Shadow {
        return Err(Box::new(halt_with(Reason::ShadowHold, Some(format!("shadow mode: would pick {chosen}; pass ref or auto_accept on an allowlisted origin")))));
    }
    Ok(Resolved { ref_id: Some(chosen), candidates: cands, verdict: Some(verdict), picker: picker_name })
}
