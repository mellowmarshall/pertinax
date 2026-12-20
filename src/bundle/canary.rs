use super::store::{Rollback, Store};
use crate::ledger::read::{self, LedgerLog};
use serde::Serialize;
use std::path::Path;

pub const WINDOW: usize = 200;
pub const MAX_ERROR_RATE_DELTA: f64 = 0.02;
pub const MIN_SAMPLES: usize = 30;

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct Errors {
    pub wrong_feedback: usize,
    pub no_effect: usize,
    pub contradicted: usize,
}

impl Errors {
    pub fn total(&self) -> usize {
        self.wrong_feedback + self.no_effect + self.contradicted
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct CanaryReport {
    pub bundle_id: Option<String>,
    pub window: usize,
    pub observed: usize,
    pub errors: Errors,
    pub error_rate: f64,
    pub baseline_error_rate: f64,
    pub delta: f64,
    pub max_error_rate_delta: f64,
    pub insufficient: bool,
    pub regressed: bool,
    pub rollback: Option<Rollback>,
}

pub fn measure(log: &LedgerLog, bundle_id: Option<&str>, baseline: f64, window: usize, max_delta: f64) -> CanaryReport {
    let feedback = log.latest_feedback();
    let auto: Vec<_> = log.steps.iter().filter(|s| s.is_auto() && s.bundle_id.as_deref() == bundle_id).collect();
    let recent = &auto[auto.len().saturating_sub(window)..];
    let mut errors = Errors::default();
    for s in recent {
        if feedback.get(&s.key()).is_some_and(|f| f.label == "wrong_target") {
            errors.wrong_feedback += 1;
        } else {
            match s.reason.as_deref() {
                Some("no_effect") => errors.no_effect += 1,
                Some("contradicted") => errors.contradicted += 1,
                _ => {}
            }
        }
    }
    let observed = recent.len();
    let error_rate = if observed == 0 { 0.0 } else { errors.total() as f64 / observed as f64 };
    let delta = error_rate - baseline;
    let insufficient = observed < MIN_SAMPLES.min(window.max(1));
    CanaryReport {
        bundle_id: bundle_id.map(String::from),
        window,
        observed,
        errors,
        error_rate,
        baseline_error_rate: baseline,
        delta,
        max_error_rate_delta: max_delta,
        insufficient,
        regressed: !insufficient && bundle_id.is_some() && delta > max_delta,
        rollback: None,
    }
}

pub fn check(ledger_dir: &Path, bundle_root: &Path, window: usize, max_delta: f64) -> Result<CanaryReport, String> {
    let store = Store::open(bundle_root)?;
    let current = store.current()?;
    let log = read::load(ledger_dir)?;
    let baseline = current.as_ref().map(|m| m.eval_summary.wrong_accept_rate).unwrap_or(0.0);
    let mut report = measure(&log, current.as_ref().map(|m| m.id.as_str()), baseline, window.max(1), max_delta);
    if report.regressed {
        let reason = format!(
            "canary: error rate {:.4} vs baseline {:.4} over {} auto steps exceeds +{:.4}",
            report.error_rate, baseline, report.observed, max_delta
        );
        report.rollback = Some(store.rollback(&reason)?);
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::manifest::sample;
    use crate::bundle::store::scratch;
    use crate::ledger::writer::utc_date;
    use serde_json::json;

    fn write_ledger(dir: &Path, bundle: &str, n: usize, bad_every: usize, wrong_fb: &[usize]) {
        let day = dir.join(utc_date(1_797_791_290_831));
        std::fs::create_dir_all(&day).unwrap();
        let mut lines = Vec::new();
        for i in 0..n {
            let bad = bad_every > 0 && i % bad_every == 0;
            lines.push(json!({
                "kind": "step", "ts_ms": 1000 + i, "run_id": format!("r{i}"), "step_index": 0, "verb": "click",
                "mode": "auto_accept", "picker": "socket:/p", "outcome": if bad { None } else { Some("changed") },
                "reason": if bad { Some("no_effect") } else { None }, "accepted_ref": "e1", "bundle_id": bundle,
                "auto_accepted": true, "candidates": ["e1 button | Save | Billing | "]
            }).to_string());
        }
        for i in wrong_fb {
            lines.push(json!({"kind": "feedback", "ts_ms": 5000 + i, "run_id": format!("r{i}"), "step_index": 0, "label": "wrong_target"}).to_string());
        }
        std::fs::write(day.join("steps.jsonl"), lines.join("\n") + "\n").unwrap();
    }

    #[test]
    fn healthy_bundle_is_left_alone() {
        let root = scratch("canary-ok");
        let ledger = root.join("ledger");
        let st = Store::open(&root.join("bundles")).unwrap();
        st.create(sample("b1", 0.9, 0.2)).unwrap();
        st.create(sample("b2", 0.9, 0.2)).unwrap();
        st.promote("b1").unwrap();
        st.promote("b2").unwrap();
        write_ledger(&ledger, "b2", 250, 0, &[3]);
        let r = check(&ledger, &st.root, WINDOW, MAX_ERROR_RATE_DELTA).unwrap();
        assert_eq!((r.observed, r.errors.wrong_feedback, r.regressed), (200, 0, false), "{r:?}");
        assert_eq!(st.current_id().as_deref(), Some("b2"));
        assert!(st.frozen().is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn degraded_bundle_rolls_back_and_freezes_promotions() {
        let root = scratch("canary-bad");
        let ledger = root.join("ledger");
        let st = Store::open(&root.join("bundles")).unwrap();
        st.create(sample("good", 0.9, 0.2)).unwrap();
        st.create(sample("degraded", 0.91, 0.2)).unwrap();
        st.promote("good").unwrap();
        st.promote("degraded").unwrap();
        write_ledger(&ledger, "degraded", 220, 10, &[211, 213, 215]);
        let r = check(&ledger, &st.root, WINDOW, MAX_ERROR_RATE_DELTA).unwrap();
        assert!(r.regressed && r.observed == 200, "{r:?}");
        assert_eq!((r.errors.no_effect, r.errors.wrong_feedback), (20, 3));
        let rb = r.rollback.unwrap();
        assert_eq!((rb.from.as_deref(), rb.restored.as_deref()), (Some("degraded"), Some("good")));
        assert_eq!(st.current_id().as_deref(), Some("good"));
        assert!(st.frozen().unwrap().reason.starts_with("canary:"));
        assert!(st.promote("degraded").unwrap_err().contains("frozen"));
        let again = check(&ledger, &st.root, WINDOW, MAX_ERROR_RATE_DELTA).unwrap();
        assert!(!again.regressed && again.observed == 0 && again.rollback.is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn small_samples_never_trigger() {
        let mut log = LedgerLog::default();
        log.parse_into(&json!({"kind":"step","ts_ms":1,"run_id":"r","mode":"auto_accept","picker":"socket:/p","reason":"no_effect","bundle_id":"b","auto_accepted":true}).to_string());
        let r = measure(&log, Some("b"), 0.0, WINDOW, MAX_ERROR_RATE_DELTA);
        assert!(r.insufficient && !r.regressed && r.error_rate == 1.0);
    }
}
