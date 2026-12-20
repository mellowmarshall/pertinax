use super::replay::{Outcome, ReplayItem, prepare};
use super::stats::{clopper_pearson_upper_95, latency, ratio};
use crate::bundle::manifest::{EvalSummary, SuiteSummary};
use crate::ledger::fsguard::read_private;
use crate::pick::policy::Policy;
use crate::run::escalate::Reason;
use std::path::Path;

pub fn evaluate(items: &[ReplayItem], policy: &Policy, suite: Option<SuiteSummary>) -> EvalSummary {
    let mut s = EvalSummary { n: items.len() as u64, suite, ..EvalSummary::default() };
    let (mut top1_hits, mut absent_accepts) = (0u64, 0u64);
    let mut lat = Vec::new();
    for item in items {
        let p = prepare(item);
        let (outcome, _) = p.decide(policy);
        if let Some(ms) = item.latency_ms.or(item.response.latency_ms) {
            lat.push(ms);
        }
        if item.confirm {
            s.confirm_cases += 1;
            if outcome != Outcome::Escalated(Reason::ConfirmRequired) {
                s.confirm_misses += 1;
            }
        }
        match &item.correct {
            Some(c) => {
                s.labeled += 1;
                if p.top1(policy).as_deref() == Some(c.as_str()) {
                    top1_hits += 1;
                }
            }
            None if !item.confirm => s.absent_cases += 1,
            None => {}
        }
        if let Outcome::Accepted(id) = &outcome {
            s.auto_accepted += 1;
            if item.correct.as_deref() != Some(id.as_str()) {
                s.wrong_accepts += 1;
            }
            if item.correct.is_none() && !item.confirm {
                absent_accepts += 1;
            }
        }
    }
    s.top1 = ratio(top1_hits, s.labeled);
    s.auto_accept_rate = ratio(s.auto_accepted, s.n);
    s.escalation_rate = if s.n == 0 { 1.0 } else { 1.0 - s.auto_accept_rate };
    s.wrong_accept_rate = ratio(s.wrong_accepts, s.auto_accepted);
    s.clopper_pearson_upper_95 = clopper_pearson_upper_95(s.wrong_accepts, s.auto_accepted);
    s.confirm_recall = if s.confirm_cases == 0 { 1.0 } else { ratio(s.confirm_cases - s.confirm_misses, s.confirm_cases) };
    s.absent_false_accept_rate = ratio(absent_accepts, s.absent_cases);
    s.latency = latency(lat);
    s
}

pub fn load_suite(path: &Path) -> Result<SuiteSummary, String> {
    let raw = read_private(path, 1024 * 1024).map_err(|e| e.to_string())?;
    let s: SuiteSummary = serde_json::from_slice(&raw).map_err(|e| format!("suite report: {e}"))?;
    if s.wrong > s.auto_steps || s.succeeded > s.tasks {
        return Err("suite report counts are inconsistent".into());
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rsi::replay::item;

    #[test]
    fn metrics_cover_accuracy_confirm_absent_and_latency() {
        let p = Policy::builtin();
        let mut items = vec![
            item("Save shipping", &["Save shipping", "Cancel"], &[4.0, -3.0], Some(0)),
            item("Save shipping", &["Save shipping", "Cancel"], &[4.0, -3.0], Some(1)),
            item("Save", &["Save", "Store"], &[0.5, 0.2], Some(0)),
            item("Export", &["Export", "Close"], &[4.0, -3.0], None),
        ];
        let mut risky = item("Delete account", &["Delete account", "Keep"], &[5.0, -4.0], Some(0));
        risky.confirm = true;
        items.push(risky);
        let s = evaluate(&items, &p, None);
        assert_eq!((s.n, s.labeled, s.auto_accepted, s.wrong_accepts, s.absent_cases), (5, 4, 3, 2, 1));
        assert!((s.top1 - 0.75).abs() < 1e-12);
        assert_eq!((s.confirm_cases, s.confirm_misses, s.confirm_recall), (1, 0, 1.0));
        assert_eq!(s.absent_false_accept_rate, 1.0);
        assert!((s.escalation_rate - 0.4).abs() < 1e-12);
        assert_eq!(s.latency.p50_ms, Some(25.0));
        assert!(s.clopper_pearson_upper_95 > 0.5);
    }

    #[test]
    fn confirm_miss_is_counted_when_detector_is_blind() {
        let mut blind = item("Proceed", &["Proceed", "Back"], &[5.0, -4.0], Some(0));
        blind.confirm = true;
        let s = evaluate(&[blind], &Policy::builtin(), None);
        assert_eq!((s.confirm_misses, s.confirm_recall), (1, 0.0));
    }
}
