use crate::browse::act::{self, Driver};
use crate::browse::snapshot::Snapshot;
use crate::dom::{candidates, diff};
use crate::grammar::step::{TargetSpec, Verb};
use serde::Serialize;
use serde_json::json;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Stat {
    pub n: usize,
    pub p50_us: u64,
    pub p95_us: u64,
    pub max_us: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchReport {
    pub url: String,
    pub elements: usize,
    pub snapshot_bytes: usize,
    pub browse_snapshot: Stat,
    pub parse: Stat,
    pub prune: Stat,
    pub diff: Stat,
    pub browse_diff: Stat,
}

pub fn stat(mut xs: Vec<u64>) -> Stat {
    xs.sort_unstable();
    let pick = |q: f64| -> u64 {
        if xs.is_empty() {
            return 0;
        }
        let i = ((xs.len() as f64 - 1.0) * q).round() as usize;
        xs[i.min(xs.len() - 1)]
    };
    Stat { n: xs.len(), p50_us: pick(0.50), p95_us: pick(0.95), max_us: xs.last().copied().unwrap_or(0) }
}

fn us(t: Instant) -> u64 {
    t.elapsed().as_micros() as u64
}

pub fn run(d: &mut dyn Driver, url: &str, iterations: usize, query: &str) -> Result<BenchReport, String> {
    let (tab, final_url) = act::tabs::open_tab(d, url, &[])?;
    let result = measure(d, &tab, &final_url, iterations.max(1), query);
    act::tabs::close_tab(d, &tab);
    result
}

fn measure(d: &mut dyn Driver, tab: &str, url: &str, n: usize, query: &str) -> Result<BenchReport, String> {
    let target = TargetSpec::Query { text: query.to_string(), role: None, within: None };
    let (mut snap_t, mut parse_t, mut prune_t, mut diff_t, mut bdiff_t) = (vec![], vec![], vec![], vec![], vec![]);
    let mut prev: Option<Snapshot> = None;
    let mut last_text = String::new();
    for _ in 0..n {
        let t = Instant::now();
        let out = d.call("snapshot", json!({"tab": tab, "within": "body", "maxItems": 200}), 10_000).map_err(|e| e.to_string())?;
        snap_t.push(us(t));
        if out.is_error {
            return Err(out.text);
        }
        let t = Instant::now();
        let snap = Snapshot::parse(&out.text);
        parse_t.push(us(t));
        let t = Instant::now();
        let c = candidates::prune(&snap, Verb::Click, &target);
        prune_t.push(us(t));
        std::hint::black_box(c);
        if let Some(p) = &prev {
            let t = Instant::now();
            std::hint::black_box(diff::diff(p, &snap, Some(url), Some(url)));
            diff_t.push(us(t));
        }
        let t = Instant::now();
        let _ = d.call("snapshot", json!({"tab": tab, "within": "body", "maxItems": 200, "diff": true}), 10_000);
        bdiff_t.push(us(t));
        last_text = out.text;
        prev = Some(snap);
    }
    let elements = prev.as_ref().map(|s| s.interactive_count()).unwrap_or(0);
    Ok(BenchReport {
        url: crate::ledger::redact::strip_url(url),
        elements,
        snapshot_bytes: last_text.len(),
        browse_snapshot: stat(snap_t),
        parse: stat(parse_t),
        prune: stat(prune_t),
        diff: stat(diff_t),
        browse_diff: stat(bdiff_t),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles() {
        let s = stat((1..=100).collect());
        assert_eq!((s.p50_us, s.p95_us, s.max_us), (51, 95, 100));
        assert_eq!(stat(vec![]).p50_us, 0);
    }
}
