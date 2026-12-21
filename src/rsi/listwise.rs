use super::replay::{ReplayItem, prepare};
use crate::pick::gate::{Family, ListwiseCal, listwise_probs, raw_values};
use serde::Serialize;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ListwiseFit {
    pub listwise: ListwiseCal,
    pub n_present: usize,
    pub n_absent: usize,
    pub nll: f64,
}

fn nll_for(items: &[(Vec<crate::dom::candidates::Candidate>, Vec<f64>, Option<usize>)], cal: ListwiseCal) -> f64 {
    let (mut p_sum, mut p_n) = (0.0, 0usize);
    let (mut a_sum, mut a_n) = (0.0, 0usize);
    for (cands, logits, gold) in items {
        let (probs, p_abs) = listwise_probs(cands, logits, cal);
        match gold {
            Some(idx) => {
                p_sum -= probs[*idx].max(1e-12).ln();
                p_n += 1;
            }
            None => {
                a_sum -= p_abs.max(1e-12).ln();
                a_n += 1;
            }
        }
    }
    match (p_n, a_n) {
        (0, 0) => 0.0,
        (pn, 0) => p_sum / pn as f64,
        (0, an) => a_sum / an as f64,
        (pn, an) => 0.5 * (p_sum / pn as f64) + 0.5 * (a_sum / an as f64),
    }
}

pub fn fit_listwise(items: &[ReplayItem]) -> Result<ListwiseFit, String> {
    let mut rows = Vec::new();
    let mut n_present = 0usize;
    let mut n_absent = 0usize;
    for item in items {
        if item.confirm || Family::of(&item.response.model) != Family::Gte {
            continue;
        }
        let prep = prepare(item);
        let logits = raw_values(&item.response);
        if logits.len() != prep.cands.len() || logits.is_empty() || logits.iter().any(|x| !x.is_finite()) {
            continue;
        }
        let gold = match item.correct.as_deref() {
            Some(id) => {
                let Some(idx) = prep.cands.iter().position(|c| c.id == id) else { continue };
                n_present += 1;
                Some(idx)
            }
            None => {
                n_absent += 1;
                None
            }
        };
        rows.push((prep.cands, logits.to_vec(), gold));
    }
    if rows.is_empty() {
        return Err("no GTE items available for listwise fit".into());
    }
    let mut best = ListwiseCal { temperature: 1.0, lexical_weight: 0.0, logit_floor: 0.0 };
    let mut best_nll = f64::INFINITY;
    for ti in 0..=10 {
        let t = 0.5 + ti as f64 * 0.25;
        for li in 0..=3 {
            let lw = li as f64 * 0.25;
            for fi in 0..=8 {
                let fl = -1.0 + fi as f64 * 0.75;
                let cal = ListwiseCal { temperature: t, lexical_weight: lw, logit_floor: fl };
                let l = nll_for(&rows, cal);
                if l < best_nll {
                    best_nll = l;
                    best = cal;
                }
            }
        }
    }
    for (step_t, step_lw, step_fl) in [(0.1, 0.1, 0.3), (0.04, 0.05, 0.1)] {
        for _ in 0..4 {
            let mut improved = false;
            for (dt, dl, df) in [
                (-step_t, 0.0, 0.0), (step_t, 0.0, 0.0),
                (0.0, -step_lw, 0.0), (0.0, step_lw, 0.0),
                (0.0, 0.0, -step_fl), (0.0, 0.0, step_fl),
            ] {
                let cal = ListwiseCal {
                    temperature: (best.temperature + dt).clamp(0.4, 3.0),
                    lexical_weight: (best.lexical_weight + dl).clamp(0.0, 0.75),
                    logit_floor: (best.logit_floor + df).clamp(-2.0, 5.0),
                };
                let l = nll_for(&rows, cal);
                if l + 1e-7 < best_nll {
                    best_nll = l;
                    best = cal;
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }
    }
    Ok(ListwiseFit { listwise: best, n_present, n_absent, nll: best_nll })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rsi::replay::item;

    #[test]
    fn fits_present_and_absent_queries() {
        let mut items = Vec::new();
        for _ in 0..30 {
            items.push(item("Save", &["Save", "Cancel"], &[5.0, -2.0], Some(0)));
        }
        for _ in 0..10 {
            items.push(item("Missing", &["Cancel", "Back"], &[0.2, -1.0], None));
        }
        let fit = fit_listwise(&items).unwrap();
        assert!(fit.listwise.valid());
        assert_eq!((fit.n_present, fit.n_absent), (30, 10));
        assert!(fit.listwise.logit_floor > 0.2, "{fit:?}");
    }

    #[test]
    fn balanced_nll_resists_ten_to_one_imbalance() {
        let mut items = Vec::new();
        for _ in 0..100 {
            items.push(item("Save", &["Save", "Cancel"], &[5.0, -2.0], Some(0)));
        }
        for _ in 0..10 {
            items.push(item("Missing", &["Cancel", "Back"], &[0.5, -1.0], None));
        }
        let fit = fit_listwise(&items).unwrap();
        assert!(fit.listwise.valid());
        assert_eq!((fit.n_present, fit.n_absent), (100, 10));
        assert!(fit.listwise.logit_floor > 1.0, "{fit:?}");
        assert!(fit.listwise.lexical_weight <= 0.75, "{fit:?}");
    }
}
