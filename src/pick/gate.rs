use crate::dom::candidates::{Candidate, duplicates};
use crate::run::escalate::Reason;
use serde::Serialize;

pub const TAU_ABS: f64 = 0.80;
pub const TAU_MARGIN: f64 = 0.35;
pub const TAU_NONE: f64 = 0.20;

#[derive(Debug, Clone, Copy, Serialize, PartialEq)]
pub struct Platt {
    pub a: f64,
    pub b: f64,
}

impl Platt {
    pub fn for_model(model: &str) -> Platt {
        if let Some(p) = std::env::var("DOMSTEP_PLATT").ok().and_then(|v| Platt::parse(&v)) {
            return p;
        }
        if model.starts_with("lexical") { Platt { a: -8.0, b: 4.0 } } else { Platt { a: -1.0, b: 0.0 } }
    }

    pub fn parse(v: &str) -> Option<Platt> {
        let (a, b) = v.split_once(',')?;
        Some(Platt { a: a.trim().parse().ok()?, b: b.trim().parse().ok()? })
    }

    pub fn calibrate(&self, s: f64) -> f64 {
        1.0 / (1.0 + (self.a * s + self.b).exp())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Shadow,
    AutoAccept,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Pick {
    pub id: String,
    pub p: f64,
    pub margin: f64,
    pub duplicates: usize,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Verdict {
    pub accept: bool,
    pub reason: Option<Reason>,
    pub detail: Option<String>,
    pub would_pick: Option<Pick>,
    pub probs: Vec<f64>,
    pub model: String,
}

pub fn decide(cands: &[Candidate], raw: &[f64], abstention: Option<f64>, model: &str, has_within: bool) -> Verdict {
    let platt = Platt::for_model(model);
    let probs: Vec<f64> = raw.iter().map(|s| platt.calibrate(*s)).collect();
    let mut v = Verdict { accept: false, reason: None, detail: None, would_pick: None, probs: probs.clone(), model: model.to_string() };
    if cands.is_empty() || probs.len() != cands.len() {
        v.reason = Some(Reason::NoCandidate);
        return v;
    }
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.sort_by(|a, b| probs[*b].total_cmp(&probs[*a]).then(cands[*a].order.cmp(&cands[*b].order)));
    let top = idx[0];
    let p_top = probs[top];
    let p_second = idx.get(1).map(|i| probs[*i]).unwrap_or(0.0);
    let dups = duplicates(cands, &cands[top]);
    v.would_pick = Some(Pick { id: cands[top].id.clone(), p: p_top, margin: p_top - p_second, duplicates: dups });
    if p_top < TAU_NONE || abstention.is_some_and(|a| a >= p_top) {
        v.reason = Some(Reason::NoCandidate);
        v.detail = Some(format!("p_top={p_top:.3} abstention={abstention:?}"));
    } else if dups > 1 && !has_within {
        v.reason = Some(Reason::LowMargin);
        v.detail = Some(format!("{dups} candidates share role+name; add `within`"));
    } else if p_top < TAU_ABS {
        v.reason = Some(Reason::LowScore);
        v.detail = Some(format!("p_top={p_top:.3} < {TAU_ABS}"));
    } else if p_top - p_second < TAU_MARGIN {
        v.reason = Some(Reason::LowMargin);
        v.detail = Some(format!("margin={:.3} < {TAU_MARGIN}", p_top - p_second));
    } else {
        v.accept = true;
    }
    v
}

pub fn mode_for(auto_accept: bool, origin: Option<&str>, allow: &[String]) -> Mode {
    match origin {
        Some(o) if auto_accept && origin_allowed(o, allow) => Mode::AutoAccept,
        _ => Mode::Shadow,
    }
}

pub fn origin_allowed(origin: &str, allow: &[String]) -> bool {
    let host = origin.split("://").nth(1).unwrap_or(origin).split(['/', ':']).next().unwrap_or("");
    allow.iter().any(|a| {
        let a = a.trim_end_matches('/');
        if a.contains("://") {
            origin.trim_end_matches('/') == a
        } else if let Some(sfx) = a.strip_prefix("*.") {
            host.ends_with(&format!(".{sfx}"))
        } else {
            host == a
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(id: &str, name: &str, ancestor: &str, order: usize) -> Candidate {
        Candidate { id: id.into(), role: "button".into(), name: name.into(), ancestor: ancestor.into(), state: String::new(), value: None, lexical: 0.0, order }
    }

    #[test]
    fn platt_lexical_maps_exact_to_high() {
        let p = Platt { a: -8.0, b: 4.0 };
        assert!(p.calibrate(1.0) > 0.98);
        assert!((p.calibrate(0.5) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn duplicate_without_within_escalates() {
        let cs = [c("e2", "Save", "Shipping", 1), c("e5", "Save", "Billing", 4)];
        let v = decide(&cs, &[1.0, 1.0], None, "lexical-v1", false);
        assert_eq!(v.reason, Some(Reason::LowMargin));
        assert_eq!(v.would_pick.unwrap().id, "e2");
    }

    #[test]
    fn within_resolves_duplicate() {
        let cs = [c("e5", "Save", "Billing", 4), c("e2", "Save", "Shipping", 1)];
        let v = decide(&cs, &[1.0, 0.3], None, "lexical-v1", true);
        assert!(v.accept, "{v:?}");
    }

    #[test]
    fn thresholds_low_score_low_margin_none() {
        let cs = [c("e1", "A", "", 0), c("e2", "B", "", 1)];
        assert_eq!(decide(&cs, &[0.6, 0.0], None, "lexical-v1", false).reason, Some(Reason::LowScore));
        assert_eq!(decide(&cs, &[1.0, 0.75], None, "lexical-v1", false).reason, Some(Reason::LowMargin));
        assert_eq!(decide(&cs, &[0.2, 0.1], None, "lexical-v1", false).reason, Some(Reason::NoCandidate));
        assert_eq!(decide(&cs, &[3.0, -3.0], Some(0.99), "m", false).reason, Some(Reason::NoCandidate));
        assert!(decide(&cs, &[3.0, -3.0], Some(0.01), "m", false).accept);
        assert_eq!(decide(&[], &[], None, "m", false).reason, Some(Reason::NoCandidate));
    }

    #[test]
    fn shadow_is_default_and_auto_accept_needs_allowlisted_origin() {
        let allow = vec!["http://127.0.0.1:18731".to_string(), "*.example.com".to_string()];
        assert_eq!(mode_for(false, Some("http://127.0.0.1:18731"), &allow), Mode::Shadow);
        assert_eq!(mode_for(true, Some("http://127.0.0.1:18731"), &allow), Mode::AutoAccept);
        assert_eq!(mode_for(true, Some("https://evil.test"), &allow), Mode::Shadow);
        assert_eq!(mode_for(true, Some("https://app.example.com"), &allow), Mode::AutoAccept);
        assert_eq!(mode_for(true, None, &allow), Mode::Shadow);
    }
}
