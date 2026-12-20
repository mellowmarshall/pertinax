use crate::bundle::manifest::Latency;

const ALPHA_HALF: f64 = 0.025;

fn ln_pmf_terms(k: u64, n: u64, p: f64) -> f64 {
    let (lp, lq) = (p.ln(), (-p).ln_1p());
    let mut ln_c = 0.0;
    let mut acc = f64::NEG_INFINITY;
    for i in 0..=k {
        if i > 0 {
            ln_c += ((n - i + 1) as f64).ln() - (i as f64).ln();
        }
        let t = ln_c + i as f64 * lp + (n - i) as f64 * lq;
        acc = if acc == f64::NEG_INFINITY { t } else { acc.max(t) + (-(acc - t).abs()).exp().ln_1p() };
    }
    acc
}

pub fn binom_cdf(k: u64, n: u64, p: f64) -> f64 {
    if k >= n || p <= 0.0 {
        return 1.0;
    }
    if p >= 1.0 {
        return 0.0;
    }
    ln_pmf_terms(k, n, p).exp().min(1.0)
}

pub fn clopper_pearson_upper_95(k: u64, n: u64) -> f64 {
    if n == 0 || k >= n {
        return 1.0;
    }
    if k == 0 {
        return -(ALPHA_HALF.ln() / n as f64).exp_m1();
    }
    let (mut lo, mut hi) = (k as f64 / n as f64, 1.0);
    while hi - lo > 1e-15 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if binom_cdf(k, n, mid) > ALPHA_HALF {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

pub fn latency(mut xs: Vec<f64>) -> Latency {
    xs.retain(|x| x.is_finite() && *x >= 0.0);
    if xs.is_empty() {
        return Latency::default();
    }
    xs.sort_by(f64::total_cmp);
    let q = |f: f64| xs[((xs.len() as f64 * f).ceil() as usize).clamp(1, xs.len()) - 1];
    Latency { n: xs.len() as u64, p50_ms: Some(q(0.50)), p95_ms: Some(q(0.95)), max_ms: xs.last().copied() }
}

pub fn ratio(num: u64, den: u64) -> f64 {
    if den == 0 { 0.0 } else { num as f64 / den as f64 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clopper_pearson_zero_failures_is_exact() {
        let u300 = clopper_pearson_upper_95(0, 300);
        let u369 = clopper_pearson_upper_95(0, 369);
        assert!((u300 - (1.0 - 0.025f64.powf(1.0 / 300.0))).abs() < 1e-12 && (u300 * 1e4).round() / 1e4 == 0.0122, "{u300}");
        assert!(u369 <= 0.00995 && u369 > 0.0099, "{u369}");
        assert!(clopper_pearson_upper_95(0, 367) > 0.01 && clopper_pearson_upper_95(0, 368) <= 0.01);
        assert_eq!(clopper_pearson_upper_95(0, 0), 1.0);
    }

    #[test]
    fn clopper_pearson_matches_reference_values() {
        let cases = [(1, 10, 0.445_016_117), (5, 100, 0.112_834_911), (3, 500, 0.017_433_674), (2, 600, 0.011_988_834), (50, 50, 1.0)];
        for (k, n, want) in cases {
            let got = clopper_pearson_upper_95(k, n);
            assert!((got - want).abs() < 1e-6, "k={k} n={n} got={got} want={want}");
        }
        let u = clopper_pearson_upper_95(2, 600);
        assert!((binom_cdf(2, 600, u) - ALPHA_HALF).abs() < 1e-9);
    }

    #[test]
    fn latency_quantiles() {
        let l = latency((1..=100).map(f64::from).chain([f64::NAN]).collect());
        assert_eq!((l.n, l.p50_ms, l.p95_ms, l.max_ms), (100, Some(50.0), Some(95.0), Some(100.0)));
        assert_eq!(latency(vec![]).n, 0);
    }
}
