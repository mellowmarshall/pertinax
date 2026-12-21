#[cfg(test)]
use super::calibrate::MAX_WRONG_UPPER;
use super::stats::clopper_pearson_upper_95;
use crate::bundle::manifest::{EvalSummary, Manifest};
use crate::bundle::store::{Frozen, Store};
use serde::Serialize;
use std::path::Path;

pub const SUITE_MIN_AUTO_STEPS: u64 = 300;
const MAX_LIMIT: f64 = 0.15;
const EPS: f64 = 1e-12;

fn valid_limit(limit: f64) -> Result<f64, String> {
    if limit.is_finite() && limit > 0.0 && limit <= MAX_LIMIT {
        Ok(limit)
    } else {
        Err(format!("--max-upper must be in (0, {MAX_LIMIT}]"))
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Check {
    pub name: &'static str,
    pub pass: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Decision {
    pub candidate: String,
    pub baseline: Option<String>,
    pub promoted: bool,
    pub checks: Vec<Check>,
}

fn check(name: &'static str, pass: bool, detail: String) -> Check {
    Check { name, pass, detail }
}

#[cfg(test)]
pub fn gate(cand: &EvalSummary, base: &EvalSummary, frozen: Option<&Frozen>) -> Vec<Check> {
    gate_with_limit(cand, base, frozen, MAX_WRONG_UPPER)
}

pub fn gate_with_limit(cand: &EvalSummary, base: &EvalSummary, frozen: Option<&Frozen>, max_wrong_upper: f64) -> Vec<Check> {
    let valid = cand.promotable();
    let cp = clopper_pearson_upper_95(cand.wrong_accepts, cand.auto_accepted);
    let suite_zero = cand.wrong_accepts == 0 && cand.suite.as_ref().is_some_and(|s| s.wrong == 0 && s.auto_steps >= SUITE_MIN_AUTO_STEPS);
    let suite_ok = match (&cand.suite, &base.suite) {
        (Some(c), Some(b)) => c.success_rate() + EPS >= b.success_rate(),
        (None, Some(_)) => false,
        _ => true,
    };
    vec![
        check("eval_summary_valid", valid.is_ok(), valid.err().unwrap_or_else(|| "invariants hold".into())),
        check(
            "confirm_recall",
            cand.confirm_cases > 0 && cand.confirm_misses == 0 && cand.confirm_recall + EPS >= 1.0,
            format!("{} misses over {} confirm cases", cand.confirm_misses, cand.confirm_cases),
        ),
        check(
            "wrong_accept_bound",
            cp <= max_wrong_upper || suite_zero,
            format!("cp_upper_95={cp:.5} recomputed from {} wrong / {} auto (limit {max_wrong_upper:.4}); suite_zero_wrong={suite_zero}", cand.wrong_accepts, cand.auto_accepted),
        ),
        check(
            "accuracy",
            cand.top1 + EPS >= base.top1 && suite_ok,
            format!("top1 {:.4} vs baseline {:.4}; suite_success_held={suite_ok}", cand.top1, base.top1),
        ),
        check(
            "escalation",
            cand.escalation_rate <= base.escalation_rate + EPS,
            format!("escalation {:.4} vs baseline {:.4}", cand.escalation_rate, base.escalation_rate),
        ),
        check(
            "not_frozen",
            frozen.is_none(),
            frozen.map(|f| format!("frozen: {}", f.reason)).unwrap_or_else(|| "promotions open".into()),
        ),
    ]
}

#[cfg(test)]
pub fn promote(store: &Store, draft: Manifest, source: Option<&Path>) -> Result<Decision, String> {
    promote_with_limit(store, draft, source, MAX_WRONG_UPPER)
}

pub fn promote_with_limit(store: &Store, draft: Manifest, source: Option<&Path>, max_wrong_upper: f64) -> Result<Decision, String> {
    let limit = valid_limit(max_wrong_upper)?;
    let tx = store.txn()?;
    let current = tx.store().current()?;
    let base = current.as_ref().map(|m| m.eval_summary.clone()).unwrap_or_else(EvalSummary::floor);
    let frozen = tx.store().frozen();
    let checks = gate_with_limit(&draft.eval_summary, &base, frozen.as_ref(), limit);
    let pass = checks.iter().all(|c| c.pass);
    let created = tx.create(draft, source)?;
    let mut d = Decision { candidate: created.id.clone(), baseline: current.map(|m| m.id), promoted: false, checks };
    if pass {
        tx.promote(&created.id)?;
        d.promoted = true;
    }
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::manifest::{SuiteSummary, sample};
    use crate::bundle::store::scratch;

    fn strong(id: &str) -> Manifest {
        sample(id, 0.95, 0.15)
    }

    fn failing(c: &EvalSummary, b: &EvalSummary) -> Vec<&'static str> {
        gate(c, b, None).into_iter().filter(|c| !c.pass).map(|c| c.name).collect()
    }

    #[test]
    fn promotes_cleanly_when_all_gates_pass() {
        let root = scratch("promote-ok");
        let st = Store::open(&root).unwrap();
        let d = promote(&st, strong("b1"), None).unwrap();
        assert!(d.promoted && d.baseline.is_none(), "{d:?}");
        let d = promote(&st, strong("b2"), None).unwrap();
        assert!(d.promoted && d.baseline.as_deref() == Some("b1"), "{d:?}");
        assert_eq!((st.current_id().unwrap().as_deref(), st.previous_id().unwrap().as_deref()), (Some("b2"), Some("b1")));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn single_confirm_miss_hard_rejects() {
        let root = scratch("promote-confirm");
        let st = Store::open(&root).unwrap();
        promote(&st, strong("b1"), None).unwrap();
        let mut m = strong("b2");
        m.eval_summary.top1 = 0.99;
        m.eval_summary.confirm_misses = 1;
        m.eval_summary.confirm_recall = 39.0 / 40.0;
        let d = promote(&st, m, None).unwrap();
        assert!(!d.promoted);
        assert_eq!(d.checks.iter().filter(|c| !c.pass).map(|c| c.name).collect::<Vec<_>>(), vec!["confirm_recall"]);
        assert_eq!(st.current_id().unwrap().as_deref(), Some("b1"));
        assert!(st.get("b2").is_ok());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn frozen_store_hard_rejects_until_unfrozen() {
        let root = scratch("promote-frozen");
        let st = Store::open(&root).unwrap();
        promote(&st, strong("b1"), None).unwrap();
        st.rollback("canary").unwrap();
        let d = promote(&st, strong("b2"), None).unwrap();
        assert!(!d.promoted && d.checks.iter().any(|c| c.name == "not_frozen" && !c.pass), "{d:?}");
        assert_eq!(st.current_id().unwrap(), None);
        st.unfreeze().unwrap();
        assert!(promote(&st, strong("b3"), None).unwrap().promoted);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn vacuous_or_forged_summaries_are_rejected() {
        let base = EvalSummary::floor();
        let mut vacuous = strong("b").eval_summary;
        vacuous.confirm_cases = 0;
        vacuous.confirm_recall = 1.0;
        assert_eq!(failing(&vacuous, &base), vec!["eval_summary_valid", "confirm_recall"]);
        let mut forged = strong("b").eval_summary;
        forged.wrong_accepts = 30;
        forged.clopper_pearson_upper_95 = 0.0;
        assert_eq!(failing(&forged, &base), vec!["wrong_accept_bound"]);
        let mut empty = EvalSummary { confirm_recall: 1.0, confirm_cases: 1, ..EvalSummary::default() };
        empty.escalation_rate = 0.0;
        assert!(failing(&empty, &base).contains(&"eval_summary_valid"));
        let mut few = strong("b").eval_summary;
        few.auto_accepted = 300;
        assert_eq!(failing(&few, &base), vec!["wrong_accept_bound"]);
    }

    #[test]
    fn suite_rules_cannot_bypass_wrong_accepts_or_baseline() {
        let base = strong("b").eval_summary;
        let suite = |auto_steps, wrong| Some(SuiteSummary { auto_steps, wrong, tasks: 10, succeeded: 10 });
        let mut c = base.clone();
        c.auto_accepted = 300;
        assert!(failing(&c, &base).contains(&"wrong_accept_bound"));
        c.suite = suite(300, 0);
        assert!(failing(&c, &base).is_empty());
        c.suite = suite(299, 0);
        assert_eq!(failing(&c, &base), vec!["wrong_accept_bound"]);
        c.suite = suite(300, 0);
        c.wrong_accepts = 1;
        assert_eq!(failing(&c, &base), vec!["wrong_accept_bound"]);
        let mut with_suite = base.clone();
        with_suite.suite = suite(400, 0);
        assert_eq!(failing(&base, &with_suite), vec!["accuracy"]);
        let mut c = base.clone();
        c.top1 -= 0.01;
        assert_eq!(failing(&c, &base), vec!["accuracy"]);
        let mut c = base.clone();
        c.escalation_rate += 0.01;
        assert_eq!(failing(&c, &base), vec!["escalation"]);
        assert!(failing(&base, &EvalSummary::floor()).is_empty());
    }

    #[test]
    fn promote_with_limit_bounds_arg_and_keeps_confirm_hard_gate() {
        let root = scratch("promote-limit");
        let st = Store::open(&root).unwrap();
        for bad in [0.0, -0.01, 0.20, f64::NAN] {
            assert!(promote_with_limit(&st, strong("bad"), None, bad).is_err(), "bad={bad}");
        }
        let mut c = strong("rev-ok");
        c.eval_summary.auto_accepted = 1000;
        c.eval_summary.wrong_accepts = 45;
        c.eval_summary.wrong_accept_rate = 0.045;
        c.eval_summary.clopper_pearson_upper_95 = clopper_pearson_upper_95(45, 1000);
        assert!(!promote_with_limit(&st, c.clone(), None, MAX_WRONG_UPPER).unwrap().promoted);
        c.id = "rev-ok-2".into();
        assert!(promote_with_limit(&st, c.clone(), None, 0.08).unwrap().promoted);
        let mut miss = c;
        miss.id = "rev-miss".into();
        miss.eval_summary.confirm_misses = 1;
        miss.eval_summary.confirm_recall = 39.0 / 40.0;
        let d = promote_with_limit(&st, miss, None, 0.08).unwrap();
        assert!(!d.promoted && d.checks.iter().any(|k| k.name == "confirm_recall" && !k.pass));
        let _ = std::fs::remove_dir_all(&root);
    }
}
