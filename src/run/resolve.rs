use super::escalate::Reason;
use crate::browse::act::{self, Driver, probe::{self, OpaqueSurface}};
use crate::browse::snapshot::Snapshot;
use crate::dom::candidates::{self, Candidate};
use crate::grammar::step::{Step, TargetSpec, ValueSpec, Verb};
use crate::pick::gate::{self, Mode, Pick, Verdict};
use crate::pick::lexical;
use crate::pick::policy::Policy;
use crate::pick::wire::{PickResponse, Picker, lexical_response};
use crate::safety::confirm::{self, Ask, ConfirmHit, Target};
use serde::Serialize;
use std::time::Instant;

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct PickTiming {
    pub wall_ms: f64,
    pub model_ms: Option<f64>,
}

pub struct Resolved {
    pub ref_id: Option<String>,
    pub candidates: Vec<Candidate>,
    pub verdict: Option<Verdict>,
    pub picker: String,
    pub timing: Option<PickTiming>,
    pub response: Option<PickResponse>,
}

pub struct Halt {
    pub reason: Reason,
    pub detail: Option<String>,
    pub page_text: Option<String>,
    pub candidates: Vec<Candidate>,
    pub probs: Vec<f64>,
    pub would_pick: Option<Pick>,
    pub opaque: Vec<OpaqueSurface>,
    pub picker: String,
    pub timing: Option<PickTiming>,
    pub response: Option<PickResponse>,
    pub confirm_source: Option<&'static str>,
}

impl Halt {
    pub fn new(reason: Reason, detail: impl Into<Option<String>>) -> Halt {
        Halt { reason, detail: detail.into(), page_text: None, candidates: Vec::new(), probs: Vec::new(), would_pick: None, opaque: Vec::new(), picker: String::new(), timing: None, response: None, confirm_source: None }
    }

    fn confirm(h: ConfirmHit, candidates: &[Candidate]) -> Box<Halt> {
        Box::new(Halt { candidates: candidates.to_vec(), confirm_source: Some(h.source), ..Halt::new(Reason::ConfirmRequired, format!("{} matched `{}` (re-run with confirmed: true only if user authorized)", h.source, h.term)) })
    }
}

fn ask(step: &Step, with_key: bool) -> Ask<'_> {
    let target = step.target.as_ref();
    Ask {
        query: target.and_then(TargetSpec::query_text),
        within: target.and_then(TargetSpec::within),
        key: match (&step.value, with_key) {
            (Some(ValueSpec::Literal(k)), true) => Some(k.as_str()),
            (Some(ValueSpec::Secret { .. }), true) => Some("Enter"),
            _ => None,
        },
        explicit_ref: matches!(target, Some(TargetSpec::Ref(_))),
        secret: matches!(step.value, Some(ValueSpec::Secret { .. })),
    }
}

fn as_target(c: &Candidate) -> Target<'_> {
    Target { name: &c.name, role: &c.role, ancestor: &c.ancestor, state: &c.state }
}

pub fn query_confirm_hit(step: &Step) -> Option<Box<Halt>> {
    let targetless = step.target.is_none();
    let a = ask(step, targetless);
    let a = if targetless || step.verb != Verb::Press { a } else { Ask { key: None, ..a } };
    confirm::check(step.verb, a, None).map(|h| Halt::confirm(h, &[]))
}

fn human_gate_hit(step: &Step, target: Option<Target<'_>>) -> Option<ConfirmHit> {
    let target_spec = step.target.as_ref();
    let checks = [
        ("query", target_spec.and_then(TargetSpec::query_text)),
        ("context", target_spec.and_then(TargetSpec::within)),
        ("target", target.map(|t| t.name)),
        ("context", target.map(|t| t.ancestor)),
    ];
    for (source, text) in checks {
        if let Some(s) = text
            && let Some(term) = confirm::detect_human_gate(s)
        {
            return Some(ConfirmHit { term, source });
        }
    }
    None
}

pub fn pre_snapshot_confirm_for(step: &Step, full_auto: bool) -> Option<Box<Halt>> {
    if step.confirmed || step.target.is_some() {
        return None;
    }
    if full_auto {
        return human_gate_hit(step, None).map(|h| Halt::confirm(h, &[]));
    }
    query_confirm_hit(step)
}

pub fn pre_snapshot_confirm(step: &Step) -> Option<Box<Halt>> {
    pre_snapshot_confirm_for(step, false)
}

pub fn resolve_targetless_search_enter(d: &mut dyn Driver, tab: &str, step: &Step, last_filled_search: bool) -> bool {
    if step.verb != Verb::Press || step.target.is_some() {
        return false;
    }
    let is_enter = matches!(&step.value, Some(ValueSpec::Literal(k)) if confirm::is_enter_key(k));
    if !is_enter {
        return false;
    }
    let Some(meta) = probe::active_field_meta(d, tab) else {
        return false;
    };
    if confirm::check_field(Ask::default(), &meta).is_some() {
        return false;
    }
    let any_destructive = [&meta.label, &meta.name, &meta.id, &meta.form_action]
        .into_iter()
        .any(|s| confirm::detect_text(s).is_some());
    if any_destructive {
        return false;
    }
    confirm::is_safe_search_meta(&meta) || last_filled_search
}

pub fn is_search_fill(d: &mut dyn Driver, tab: &str, step: &Step, ref_id: Option<&str>, cands: &[Candidate]) -> bool {
    if step.verb != Verb::Fill {
        return false;
    }
    let a = ask(step, false);
    if let Some(r) = ref_id
        && let Some(c) = cands.iter().find(|c| c.id == r)
        && confirm::is_safe_search_target(a, as_target(c))
    {
        return true;
    }
    ref_id
        .and_then(|r| probe::field_meta(d, tab, r))
        .is_some_and(|m| confirm::is_safe_search_meta(&m))
}

fn post_pick_confirm_for(d: &mut dyn Driver, tab: &str, step: &Step, c: &Candidate, cands: &[Candidate], full_auto: bool) -> Option<Box<Halt>> {
    if step.confirmed {
        return None;
    }
    if full_auto {
        return human_gate_hit(step, Some(as_target(c))).map(|h| Halt::confirm(h, cands));
    }
    let a = ask(step, true);
    let hit = confirm::check(step.verb, a, Some(as_target(c)));
    if step.verb == Verb::Press && a.key.is_some_and(confirm::is_activation_key) && confirm::is_input_role(&c.role) {
        let meta = probe::field_meta(d, tab, &c.id);
        if let Some(ref m) = meta
            && let Some(fh) = confirm::check_field(a, m)
        {
            return Some(Halt::confirm(fh, cands));
        }
        if let Some(ref h) = hit {
            let safe_unknown_form = h.source == "activation_in_input"
                && h.term == "unknown form"
                && meta.as_ref().is_some_and(confirm::is_safe_search_meta);
            if !safe_unknown_form {
                return Some(Halt::confirm(h.clone(), cands));
            }
        }
        return None;
    }
    if let Some(h) = hit {
        return Some(Halt::confirm(h, cands));
    }
    if step.verb != Verb::Fill {
        return None;
    }
    match probe::field_meta(d, tab, &c.id) {
        Some(meta) => confirm::check_field(a, &meta).map(|h| Halt::confirm(h, cands)),
        None if a.explicit_ref && a.secret => None,
        None => Some(Box::new(Halt { candidates: cands.to_vec(), confirm_source: Some("field_unavailable"), ..Halt::new(Reason::ConfirmRequired, "field metadata unavailable; fail closed".to_string()) })),
    }
}

fn looks_loading(snap: &Snapshot) -> bool {
    snap.contains_text("loading")
        || snap.contains_text("please wait")
        || snap.lines.iter().any(|l| l.contains("progressbar") || l.contains("busy"))
}

#[allow(clippy::too_many_arguments)]
pub fn resolve_with_mode(d: &mut dyn Driver, tab: &str, snap: &Snapshot, step: &Step, picker: &mut dyn Picker, mode: Mode, policy: &Policy, full_auto: bool) -> Result<Resolved, Box<Halt>> {
    let Some(target) = step.target.as_ref() else {
        if step.verb.needs_target() {
            return Err(Box::new(Halt::new(Reason::NoCandidate, "step has no target".to_string())));
        }
        if step.verb == Verb::Press && mode == Mode::Shadow {
            return Err(Box::new(Halt::new(Reason::ShadowHold, "targetless press in shadow mode".to_string())));
        }
        return Ok(Resolved { ref_id: None, candidates: Vec::new(), verdict: None, picker: String::new(), timing: None, response: None });
    };
    let mut refreshed: Option<Snapshot> = None;
    let mut load_retries = 0u8;
    loop {
        let cur_snap = refreshed.as_ref().unwrap_or(snap);
        let cands = candidates::prune(cur_snap, step.verb, target);
        if let TargetSpec::Ref(r) = target {
            let Some(c) = cands.first() else {
                let detail = match cur_snap.by_ref(r) {
                    Some(e) => format!("ref {r} is a {} which `{}` may not target", e.role, step.verb.as_str()),
                    None => format!("ref {r} not in snapshot"),
                };
                return Err(Box::new(Halt::new(Reason::NoCandidate, detail)));
            };
            if let Some(h) = post_pick_confirm_for(d, tab, step, c, &cands, full_auto) {
                return Err(h);
            }
            return Ok(Resolved { ref_id: Some(r.clone()), candidates: cands, verdict: None, picker: "explicit-ref".into(), timing: None, response: None });
        }
        let query = target.query_text().unwrap_or_default();
        if cands.is_empty() && !step.confirmed && let Some(h) = if full_auto { human_gate_hit(step, None).map(|x| Halt::confirm(x, &[])) } else { query_confirm_hit(step) } {
            return Err(h);
        }
        if cands.is_empty() || cands.iter().all(|c| c.lexical == 0.0) {
            let h = opaque_or_none(d, tab, cur_snap, step, query, full_auto);
            if mode == Mode::AutoAccept && h.reason == Reason::NoCandidate && load_retries < 2 && looks_loading(cur_snap) {
                load_retries += 1;
                if !cfg!(test) {
                    crate::browse::activate::wait_dom_mutation(d, tab, 600);
                }
                if let Ok((next_snap, _)) = act::snapshot(d, tab) {
                    refreshed = Some(next_snap);
                    continue;
                }
            }
            if cands.is_empty() || h.reason != Reason::NoCandidate {
                return Err(h);
            }
        }
        let t0 = Instant::now();
        let pick_query = candidates::picker_query(query, target.within());
        let picked = picker.pick_with_verb(&pick_query, Some(step.verb.as_str()), &cands);
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (resp, picker_name) = match picked {
            Ok(r) => (r, picker.name()),
            Err(e) => {
                let info = gate::decide(&cands, &lexical_response(&cands), target.within().is_some(), policy);
                return Err(Box::new(Halt {
                    candidates: cands.clone(),
                    probs: info.probs,
                    would_pick: info.would_pick,
                    picker: picker.name(),
                    timing: Some(PickTiming { wall_ms, model_ms: None }),
                    ..Halt::new(Reason::ToolError, format!("picker unavailable: {e}"))
                }));
            }
        };
        let timing = Some(PickTiming { wall_ms, model_ms: resp.latency_ms.filter(|m| m.is_finite()) });
        let verdict = gate::decide(&cands, &resp, target.within().is_some(), policy);
        let halt_with = |reason: Reason, detail: Option<String>| Halt {
            candidates: cands.clone(),
            probs: verdict.probs.clone(),
            would_pick: verdict.would_pick.clone(),
            picker: picker_name.clone(),
            timing: timing.clone(),
            response: Some(resp.clone()),
            ..Halt::new(reason, detail)
        };
        if !verdict.accept {
            if let Some(ref pick) = verdict.would_pick
                && let Some(c) = cands.iter().find(|c| c.id == pick.id)
                && let Some(mut h) = post_pick_confirm_for(d, tab, step, c, &cands, full_auto)
            {
                h.probs = verdict.probs.clone();
                h.would_pick = verdict.would_pick.clone();
                h.picker = picker_name.clone();
                h.timing = timing.clone();
                h.response = Some(resp.clone());
                return Err(h);
            }
            if !step.confirmed && let Some(mut h) = if full_auto { human_gate_hit(step, None).map(|x| Halt::confirm(x, &[])) } else { query_confirm_hit(step) } {
                h.candidates = cands.clone();
                h.probs = verdict.probs.clone();
                h.would_pick = verdict.would_pick.clone();
                h.picker = picker_name.clone();
                h.timing = timing.clone();
                h.response = Some(resp.clone());
                return Err(h);
            }
            let r = verdict.reason.unwrap_or(Reason::NoCandidate);
            if mode == Mode::AutoAccept && r == Reason::NoCandidate && load_retries < 2 && looks_loading(cur_snap) {
                load_retries += 1;
                if !cfg!(test) {
                    crate::browse::activate::wait_dom_mutation(d, tab, 600);
                }
                if let Ok((next_snap, _)) = act::snapshot(d, tab) {
                    refreshed = Some(next_snap);
                    continue;
                }
            }
            return Err(Box::new(halt_with(r, verdict.detail.clone())));
        }
        let chosen = verdict.would_pick.as_ref().map(|p| p.id.clone()).unwrap_or_default();
        let Some(c) = cands.iter().find(|c| c.id == chosen) else {
            return Err(Box::new(halt_with(Reason::ToolError, Some("picked id not among candidates".into()))));
        };
        if let Some(mut h) = post_pick_confirm_for(d, tab, step, c, &cands, full_auto) {
            h.probs = verdict.probs.clone();
            h.would_pick = verdict.would_pick.clone();
            h.picker = picker_name.clone();
            h.timing = timing.clone();
            h.response = Some(resp.clone());
            return Err(h);
        }
        if mode == Mode::Shadow {
            return Err(Box::new(halt_with(Reason::ShadowHold, Some(format!("shadow mode: would pick {chosen}; pass ref or auto_accept on an allowlisted origin")))));
        }
        return Ok(Resolved { ref_id: Some(chosen), candidates: cands, verdict: Some(verdict), picker: picker_name, timing, response: Some(resp) });
    }
}

fn opaque_or_none(d: &mut dyn Driver, tab: &str, snap: &Snapshot, step: &Step, query: &str, full_auto: bool) -> Box<Halt> {
    let opaque = probe::opaque_surfaces(d, tab);
    let matching: Vec<&OpaqueSurface> = opaque.iter().filter(|o| lexical::similarity(query, &o.label) >= 0.5).collect();
    let scan: Vec<&OpaqueSurface> = if matching.is_empty() && snap.interactive_count() == 0 { opaque.iter().collect() } else { matching.clone() };
    let risky = if full_auto {
        scan.iter().find_map(|o| confirm::detect_human_gate(&o.label).map(|t| (o.tag.clone(), t)))
    } else {
        scan.iter()
            .find_map(|o| confirm::detect_text(&o.label).or_else(|| confirm::detect_sensitive(&o.label)).map(|t| (o.tag.clone(), t)))
            .or_else(|| (!opaque.is_empty() && confirm::is_approval(query)).then(|| ("surface".to_string(), "approve".to_string())))
    };
    if let Some((tag, term)) = risky {
        return Box::new(Halt { opaque, ..Halt::new(Reason::ConfirmRequired, format!("opaque {tag} label matched `{term}`")) });
    }
    if !opaque.is_empty() && (!matching.is_empty() || snap.interactive_count() == 0) {
        return Box::new(Halt { opaque, ..Halt::new(Reason::OpaqueSurface, format!("`{query}` not in accessibility tree; opaque surface present")) });
    }
    Box::new(Halt::new(Reason::NoCandidate, format!("no `{}` candidate for `{query}`", step.verb.as_str())))
}
