use super::listwise::{ListwiseFit, fit_listwise};
use super::replay::{Outcome, Prepared, ReplayItem, prepare};
use super::stats::clopper_pearson_upper_95;
use crate::pick::gate::{self, Family, ListwiseCal, Platt, Thresholds, raw_values};
use crate::pick::policy::Policy;
use serde::Serialize;

pub const MAX_WRONG_UPPER: f64 = 0.01;
const L2: f64 = 1e-3;
const MAX_ITER: usize = 100;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Fit {
    pub platt: Platt,
    pub n_pos: usize,
    pub n_neg: usize,
    pub iterations: usize,
    pub converged: bool,
    pub nll: f64,
}

fn softplus(x: f64) -> f64 {
    if x > 0.0 { x + (-x).exp().ln_1p() } else { x.exp().ln_1p() }
}

fn objective(pairs: &[(f64, f64)], a: f64, b: f64) -> f64 {
    let data: f64 = pairs.iter().map(|(s, t)| {
        let f = a * s + b;
        t * softplus(f) + (1.0 - t) * softplus(-f)
    }).sum();
    data + 0.5 * L2 * (a * a + b * b)
}

pub fn fit_platt(pairs: &[(f64, bool)]) -> Result<Fit, String> {
    let n_pos = pairs.iter().filter(|(_, y)| *y).count();
    let n_neg = pairs.len() - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return Err(format!("need both classes to fit Platt (pos={n_pos} neg={n_neg})"));
    }
    if pairs.iter().any(|(s, _)| !s.is_finite()) {
        return Err("non-finite logit in calibration pairs".into());
    }
    let hi = (n_pos as f64 + 1.0) / (n_pos as f64 + 2.0);
    let lo = 1.0 / (n_neg as f64 + 2.0);
    let t: Vec<(f64, f64)> = pairs.iter().map(|(s, y)| (*s, if *y { hi } else { lo })).collect();
    let (mut a, mut b) = (0.0, ((n_neg as f64 + 1.0) / (n_pos as f64 + 1.0)).ln());
    let mut f = objective(&t, a, b);
    let mut iterations = 0;
    let mut converged = false;
    while iterations < MAX_ITER {
        iterations += 1;
        let (mut ga, mut gb, mut haa, mut hab, mut hbb) = (L2 * a, L2 * b, L2, 0.0, L2);
        for (s, ti) in &t {
            let p = 1.0 / (1.0 + (a * s + b).exp());
            let d = p * (1.0 - p);
            ga += (ti - p) * s;
            gb += ti - p;
            haa += d * s * s;
            hab += d * s;
            hbb += d;
        }
        if ga.abs() < 1e-9 * t.len() as f64 && gb.abs() < 1e-9 * t.len() as f64 {
            converged = true;
            break;
        }
        let det = haa * hbb - hab * hab;
        if det.abs() < 1e-300 {
            break;
        }
        let da = -(hbb * ga - hab * gb) / det;
        let db = -(-hab * ga + haa * gb) / det;
        if !(da.is_finite() && db.is_finite()) {
            break;
        }
        let gd = ga * da + gb * db;
        let mut step = 1.0;
        let mut moved = false;
        while step >= 1e-10 {
            let (na, nb) = (a + step * da, b + step * db);
            let nf = objective(&t, na, nb);
            if nf <= f + 1e-4 * step * gd {
                (a, b, f) = (na, nb, nf);
                moved = true;
                break;
            }
            step *= 0.5;
        }
        if !moved {
            break;
        }
    }
    let platt = Platt { a, b };
    if !platt.valid() || !f.is_finite() {
        return Err(format!("Platt fit diverged (a={a}, b={b})"));
    }
    if !converged {
        return Err(format!("Platt fit did not converge in {iterations} iterations"));
    }
    Ok(Fit { platt, n_pos, n_neg, iterations, converged, nll: f })
}

pub fn pairs(items: &[ReplayItem]) -> Vec<(f64, bool)> {
    items
        .iter()
        .filter(|i| Family::of(&i.response.model) == Family::Gte)
        .flat_map(|i| {
            let correct = i.correct.as_deref();
            raw_values(&i.response).iter().zip(&i.candidates).map(move |(l, c)| (*l, Some(c.id.as_str()) == correct)).collect::<Vec<_>>()
        })
        .collect()
}

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct Tally {
    pub n: u64,
    pub accepted: u64,
    pub wrong: u64,
}

impl Tally {
    pub fn upper(&self) -> f64 {
        clopper_pearson_upper_95(self.wrong, self.accepted)
    }

    pub fn escalation_rate(&self) -> f64 {
        if self.n == 0 { 1.0 } else { 1.0 - self.accepted as f64 / self.n as f64 }
    }
}

pub fn tally(prepared: &[Prepared<'_>], policy: &Policy) -> Tally {
    let mut t = Tally { n: prepared.len() as u64, ..Tally::default() };
    for p in prepared {
        if let (Outcome::Accepted(id), _) = p.decide(policy) {
            t.accepted += 1;
            if p.item.correct.as_deref() != Some(id.as_str()) {
                t.wrong += 1;
            }
        }
    }
    t
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Search {
    pub thresholds: Thresholds,
    pub feasible: bool,
    pub tally: Tally,
    pub wrong_upper_95: f64,
    pub escalation_rate: f64,
    pub grid_points: usize,
}

#[cfg(test)]
pub fn search_thresholds(items: &[ReplayItem], platt: Platt, base: Thresholds, max_upper: f64) -> Search {
    search_thresholds_with_policy(items, platt, None, base, max_upper)
}

struct Scored {
    p_top: f64,
    margin: f64,
    abst: Option<f64>,
    correct: bool,
    site: usize,
}

fn site_boot_upper_95(per_site: &[(u64, u64)]) -> f64 {
    let k = per_site.len();
    if k == 0 {
        return 1.0;
    }
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut rates = [0.0f64; 400];
    for r in &mut rates {
        let (mut ba, mut bw) = (0u64, 0u64);
        for _ in 0..k {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let idx = ((state >> 33) as usize) % k;
            ba += per_site[idx].0;
            bw += per_site[idx].1;
        }
        *r = if ba == 0 { 1.0 } else { bw as f64 / ba as f64 };
    }
    rates.sort_by(f64::total_cmp);
    rates[380]
}

fn eff_upper(t: &Tally, per_site: &[(u64, u64)]) -> f64 {
    let row = t.upper();
    if per_site.len() < 10 { row } else { row.max(site_boot_upper_95(per_site)) }
}

pub fn search_thresholds_with_policy(items: &[ReplayItem], platt: Platt, listwise: Option<ListwiseCal>, base: Thresholds, max_upper: f64) -> Search {
    let prepared: Vec<Prepared<'_>> = items.iter().map(prepare).collect();
    let n = prepared.len() as u64;
    let mut site_ids: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for p in &prepared {
        let key = p.item.origin.as_deref().unwrap_or("");
        let next = site_ids.len();
        site_ids.entry(key).or_insert(next);
    }
    let n_sites = site_ids.len();
    let zero_policy = Policy { platt, listwise, thresholds: Thresholds { tau_abs: 0.0, tau_margin: 0.0, tau_none: 0.0 }, ..Policy::builtin() };
    let scored: Vec<Scored> = prepared
        .iter()
        .filter_map(|p| {
            if p.confirm_pre || p.cands.is_empty() {
                return None;
            }
            let v = gate::decide(&p.cands, &p.item.response, p.item.within.is_some(), &zero_policy);
            if !v.accept {
                return None;
            }
            let pick = v.would_pick?;
            let top_idx = p.cands.iter().position(|c| c.id == pick.id)?;
            if p.confirm_on[top_idx] {
                return None;
            }
            let site = site_ids[p.item.origin.as_deref().unwrap_or("")];
            Some(Scored { p_top: pick.p, margin: pick.margin, abst: v.abstention, correct: p.item.correct.as_deref() == Some(pick.id.as_str()), site })
        })
        .collect();

    let mut tau_abs_grid = vec![0.998, 0.995, 0.993];
    for ai in (50..=99).rev() {
        tau_abs_grid.push(ai as f64 / 100.0);
    }
    let mut tau_margin_grid = vec![0.98, 0.97];
    for mi in (0..=19).rev() {
        tau_margin_grid.push(mi as f64 * 0.05);
    }

    let min_acc = (n / 2).clamp(1, 50);
    let mut per_site = vec![(0u64, 0u64); n_sites];
    let mut best: Option<(Thresholds, Tally, f64)> = None;
    let mut best_emp: Option<(Thresholds, Tally, f64)> = None;
    let mut best_safe: Option<(Thresholds, Tally, f64)> = None;
    let mut grid_points = 0;

    for &tau_abs in &tau_abs_grid {
        let tau_none = base.tau_none.min(tau_abs - 0.01);
        for &tau_margin in &tau_margin_grid {
            if tau_margin > tau_abs {
                continue;
            }
            grid_points += 1;
            per_site.fill((0, 0));
            let mut t = Tally { n, ..Tally::default() };
            for s in &scored {
                if s.p_top >= tau_none && s.p_top >= tau_abs && s.abst.is_none_or(|a| 1.0 - a >= tau_abs) && s.margin >= tau_margin {
                    t.accepted += 1;
                    per_site[s.site].0 += 1;
                    if !s.correct {
                        t.wrong += 1;
                        per_site[s.site].1 += 1;
                    }
                }
            }
            let th = Thresholds { tau_abs, tau_margin, tau_none };
            let row_up = t.upper();
            if row_up <= max_upper {
                let up = eff_upper(&t, &per_site);
                if up <= max_upper {
                    let better = match &best {
                        None => true,
                        Some((_, b, _)) => t.accepted > b.accepted || (t.accepted == b.accepted && t.wrong < b.wrong),
                    };
                    if better {
                        best = Some((th, t, up));
                    }
                    continue;
                }
            }
            if best.is_none() && t.accepted >= min_acc {
                let up = eff_upper(&t, &per_site);
                let lower_cp = |cur: &Option<(Thresholds, Tally, f64)>| match cur {
                    None => true,
                    Some((_, b, bu)) => up + 1e-12 < *bu || ((up - *bu).abs() <= 1e-12 && t.accepted > b.accepted),
                };
                if (t.wrong as f64 / t.accepted as f64) <= max_upper && lower_cp(&best_emp) {
                    best_emp = Some((th, t.clone(), up));
                }
                if lower_cp(&best_safe) {
                    best_safe = Some((th, t, up));
                }
            }
        }
    }
    let feasible = best.is_some();
    let (thresholds, tally, wrong_upper_95) = best.or(best_emp).or(best_safe).unwrap_or_else(|| {
        let bt = tally(&prepared, &Policy { platt, listwise, thresholds: base, ..Policy::builtin() });
        (base, bt.clone(), bt.upper())
    });
    Search { thresholds, feasible, wrong_upper_95, escalation_rate: tally.escalation_rate(), tally, grid_points }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Calibration {
    pub fit: Option<Fit>,
    pub listwise_fit: Option<ListwiseFit>,
    pub platt: Platt,
    pub listwise: Option<ListwiseCal>,
    pub search: Search,
}

#[cfg(test)]
pub fn calibrate(items: &[ReplayItem], max_upper: f64) -> Result<Calibration, String> {
    calibrate_split(items, items, max_upper)
}

pub fn calibrate_split(fit_items: &[ReplayItem], select_items: &[ReplayItem], max_upper: f64) -> Result<Calibration, String> {
    let labeled: Vec<ReplayItem> = fit_items.iter().filter(|i| i.correct.is_some() || !i.confirm).cloned().collect();
    if labeled.is_empty() {
        return Err("no labeled replay items".into());
    }
    let select_labeled: Vec<ReplayItem> = select_items.iter().filter(|i| i.correct.is_some() || !i.confirm).cloned().collect();
    if select_labeled.is_empty() {
        return Err("no labeled select items".into());
    }
    let needs_platt = labeled.iter().any(|i| Family::of(&i.response.model) == Family::Gte);
    let fit = needs_platt.then(|| fit_platt(&pairs(&labeled))).transpose()?;
    let listwise_fit = if needs_platt { fit_listwise(&labeled).ok() } else { None };
    let platt = fit.as_ref().map(|f| f.platt).unwrap_or(Platt::IDENTITY_SIGMOID);
    let listwise = listwise_fit.as_ref().map(|f| f.listwise);
    let search = search_thresholds_with_policy(&select_labeled, platt, listwise, Thresholds::DEFAULT, max_upper);
    Ok(Calibration { fit, listwise_fit, platt, listwise, search })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rsi::replay::item;

    struct Lcg(u64);
    impl Lcg {
        fn unit(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
        fn normal(&mut self) -> f64 {
            (-2.0 * self.unit().ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()
        }
    }

    #[test]
    fn platt_recovers_true_parameters_on_realistic_logits() {
        let (a_true, b_true) = (-1.7, 0.9);
        let mut rng = Lcg(7);
        let pairs: Vec<(f64, bool)> = (0..20_000)
            .map(|_| {
                let s = rng.normal() * 3.0 + 0.5;
                let p = 1.0 / (1.0 + (a_true * s + b_true).exp());
                (s, rng.unit() < p)
            })
            .collect();
        let fit = fit_platt(&pairs).unwrap();
        assert!(fit.converged && fit.iterations < 30, "{fit:?}");
        assert!((fit.platt.a - a_true).abs() < 0.08 && (fit.platt.b - b_true).abs() < 0.08, "{fit:?}");
        assert!(fit_platt(&[(1.0, true)]).is_err());
        assert!(fit_platt(&[(f64::NAN, true), (0.0, false)]).is_err());
    }

    #[test]
    fn separable_data_stays_finite_under_regularization() {
        let pairs: Vec<(f64, bool)> = (0..200).map(|i| (if i % 2 == 0 { 3.0 } else { -3.0 }, i % 2 == 0)).collect();
        let fit = fit_platt(&pairs).unwrap();
        assert!(fit.platt.valid() && fit.platt.a < 0.0, "{fit:?}");
    }

    #[test]
    fn threshold_search_respects_clopper_pearson_bound() {
        let mut rng = Lcg(11);
        let mut items = Vec::new();
        for i in 0..900 {
            let hard = i % 10 == 0;
            let (l0, l1) = if hard { (1.0 + rng.normal() * 0.6, 0.8 + rng.normal() * 0.6) } else { (5.0 + rng.normal(), -3.0 + rng.normal()) };
            let correct = if hard && rng.unit() < 0.5 { 1 } else { 0 };
            items.push(item("Save", &["Save", "Store"], &[l0, l1], Some(correct)));
        }
        let cal = calibrate(&items, MAX_WRONG_UPPER).unwrap();
        assert!(cal.search.feasible, "{:?}", cal.search);
        assert!(cal.search.wrong_upper_95 <= MAX_WRONG_UPPER);
        assert!(cal.search.tally.accepted >= 700, "{:?}", cal.search.tally);
        let loose = Policy { platt: cal.platt, thresholds: Thresholds { tau_abs: 0.5, tau_margin: 0.0, tau_none: 0.2 }, ..Policy::builtin() };
        let prepared: Vec<_> = items.iter().map(prepare).collect();
        assert!(tally(&prepared, &loose).upper() > MAX_WRONG_UPPER);
        let few: Vec<_> = items[..50].to_vec();
        assert!(!search_thresholds(&few, cal.platt, Thresholds::DEFAULT, MAX_WRONG_UPPER).feasible);
    }

    #[test]
    fn laya_only_sets_skip_platt_and_still_search_thresholds() {
        let items: Vec<_> = (0..400)
            .map(|_| {
                let mut i = item("Save", &["Save", "Store"], &[], Some(0));
                i.response.model = "laya-browser".into();
                i.response.scores = vec![0.97, 0.02];
                i
            })
            .collect();
        let cal = calibrate(&items, MAX_WRONG_UPPER).unwrap();
        assert!(cal.fit.is_none() && cal.search.feasible && cal.search.tally.accepted == 400, "{cal:?}");
        assert!(calibrate(&[], MAX_WRONG_UPPER).is_err());
    }

    #[test]
    fn small_select_tightens_instead_of_falling_back_to_default() {
        let mut items = Vec::new();
        for _ in 0..90 {
            items.push(item("Save", &["Save", "Cancel"], &[5.0, -3.0], Some(0)));
        }
        for _ in 0..30 {
            items.push(item("Save", &["Save", "Cancel"], &[1.8, -0.2], Some(1)));
        }
        let platt = Platt::IDENTITY_SIGMOID;
        let s = search_thresholds(&items, platt, Thresholds::DEFAULT, MAX_WRONG_UPPER);
        assert!(!s.feasible, "{s:?}");
        let prepared: Vec<_> = items.iter().map(prepare).collect();
        let exact = tally(&prepared, &Policy { platt, listwise: None, thresholds: s.thresholds, ..Policy::builtin() });
        assert_eq!(s.tally, exact);
        assert_eq!(s.tally.wrong, 0, "{s:?}");
        assert!(s.thresholds.tau_abs > Thresholds::DEFAULT.tau_abs || s.thresholds.tau_margin > Thresholds::DEFAULT.tau_margin, "{s:?}");
    }

    #[test]
    fn site_cluster_bound_widens_on_single_bad_site() {
        let mut per_site = vec![(30u64, 0u64); 19];
        per_site.push((30, 3));
        assert!(site_boot_upper_95(&per_site) > 0.005);
        let mut items = Vec::new();
        for s in 0..20 {
            for i in 0..30 {
                let mut it = item("Save", &["Save", "Cancel"], &[5.0, -3.0], Some(if s == 19 && i < 3 { 1 } else { 0 }));
                it.origin = Some(format!("site-{s}"));
                items.push(it);
            }
        }
        let s = search_thresholds(&items, Platt::IDENTITY_SIGMOID, Thresholds::DEFAULT, MAX_WRONG_UPPER);
        assert!(!s.feasible && s.wrong_upper_95 > MAX_WRONG_UPPER, "{s:?}");
    }
}
