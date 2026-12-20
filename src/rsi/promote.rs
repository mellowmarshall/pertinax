use super::calibrate::MAX_WRONG_UPPER;
use crate::bundle::manifest::{EvalSummary, Manifest};
use crate::bundle::store::{Frozen, Store};
use serde::Serialize;

pub const SUITE_MIN_AUTO_STEPS: u64 = 300;
const EPS: f64 = 1e-12;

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

pub fn gate(cand: &EvalSummary, base: &EvalSummary, frozen: Option<&Frozen>) -> Vec<Check> {
    let suite_zero = cand.suite.as_ref().is_some_and(|s| s.wrong == 0 && s.auto_steps >= SUITE_MIN_AUTO_STEPS);
    let suite_ok = match (&cand.suite, &base.suite) {
        (Some(c), Some(b)) => c.success_rate() + EPS >= b.success_rate(),
        _ => true,
    };
    vec![
        check(
            "confirm_recall",
            cand.confirm_misses == 0 && cand.confirm_recall + EPS >= 1.0,
            format!("{} misses over {} confirm cases", cand.confirm_misses, cand.confirm_cases),
        ),
        check(
            "wrong_accept_bound",
            cand.clopper_pearson_upper_95 <= MAX_WRONG_UPPER || suite_zero,
            format!("cp_upper_95={:.5} ({} wrong / {} auto); suite_zero_wrong={suite_zero}", cand.clopper_pearson_upper_95, cand.wrong_accepts, cand.auto_accepted),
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

pub fn promote(store: &Store, draft: Manifest) -> Result<Decision, String> {
    let current = store.current()?;
    let base = current.as_ref().map(|m| m.eval_summary.clone()).unwrap_or_else(EvalSummary::floor);
    let frozen = store.frozen();
    let checks = gate(&draft.eval_summary, &base, frozen.as_ref());
    let pass = checks.iter().all(|c| c.pass);
    let created = store.create(draft)?;
    let mut d = Decision { candidate: created.id.clone(), baseline: current.map(|m| m.id), promoted: false, checks };
    if pass {
        store.promote(&created.id)?;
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
        let mut m = sample(id, 0.95, 0.15);
        m.eval_summary.auto_accepted = 400;
        m.eval_summary.confirm_cases = 40;
        m
    }

    #[test]
    fn promotes_cleanly_when_all_gates_pass() {
        let root = scratch("promote-ok");
        let st = Store::open(&root).unwrap();
        let d = promote(&st, strong("b1")).unwrap();
        assert!(d.promoted && d.baseline.is_none(), "{d:?}");
        let d = promote(&st, strong("b2")).unwrap();
        assert!(d.promoted && d.baseline.as_deref() == Some("b1"), "{d:?}");
        assert_eq!((st.current_id().as_deref(), st.previous_id().as_deref()), (Some("b2"), Some("b1")));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn single_confirm_miss_hard_rejects() {
        let root = scratch("promote-confirm");
        let st = Store::open(&root).unwrap();
        promote(&st, strong("b1")).unwrap();
        let mut m = strong("b2");
        m.eval_summary.top1 = 0.99;
        m.eval_summary.escalation_rate = 0.01;
        m.eval_summary.confirm_misses = 1;
        m.eval_summary.confirm_recall = 39.0 / 40.0;
        let d = promote(&st, m).unwrap();
        assert!(!d.promoted);
        assert_eq!(d.checks.iter().filter(|c| !c.pass).map(|c| c.name).collect::<Vec<_>>(), vec!["confirm_recall"]);
        assert_eq!(st.current_id().as_deref(), Some("b1"));
        assert!(st.get("b2").is_ok());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn frozen_store_hard_rejects_until_unfrozen() {
        let root = scratch("promote-frozen");
        let st = Store::open(&root).unwrap();
        promote(&st, strong("b1")).unwrap();
        st.rollback("canary").unwrap();
        let d = promote(&st, strong("b2")).unwrap();
        assert!(!d.promoted && d.checks.iter().any(|c| c.name == "not_frozen" && !c.pass), "{d:?}");
        assert_eq!(st.current_id(), None);
        st.unfreeze().unwrap();
        assert!(promote(&st, strong("b3")).unwrap().promoted);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn bound_accuracy_and_escalation_regressions_reject() {
        let base = strong("b").eval_summary;
        let mut c = base.clone();
        c.clopper_pearson_upper_95 = 0.012;
        assert!(!gate(&c, &base, None)[1].pass);
        c.suite = Some(SuiteSummary { auto_steps: 300, wrong: 0, tasks: 10, succeeded: 10 });
        assert!(gate(&c, &base, None)[1].pass);
        c.suite = Some(SuiteSummary { auto_steps: 299, wrong: 0, tasks: 10, succeeded: 10 });
        assert!(!gate(&c, &base, None)[1].pass);
        let mut c = base.clone();
        c.top1 -= 0.01;
        assert!(!gate(&c, &base, None)[2].pass);
        let mut c = base.clone();
        c.escalation_rate += 0.01;
        assert!(!gate(&c, &base, None)[3].pass);
        assert!(gate(&base, &EvalSummary::floor(), None).iter().all(|c| c.pass));
    }
}
