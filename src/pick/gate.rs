use super::policy::Policy;
use super::wire::PickResponse;
use crate::dom::candidates::{Candidate, duplicates};
use crate::ledger::redact::parse_origin;
use crate::run::escalate::Reason;
use serde::{Deserialize, Serialize};

pub const ABSTAIN_REFUSE: f64 = 0.5;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Thresholds {
    pub tau_abs: f64,
    pub tau_margin: f64,
    pub tau_none: f64,
}

impl Thresholds {
    pub const DEFAULT: Thresholds = Thresholds { tau_abs: 0.80, tau_margin: 0.35, tau_none: 0.20 };

    pub fn valid(&self) -> bool {
        let unit = |x: f64| x.is_finite() && (0.0..=1.0).contains(&x);
        unit(self.tau_abs) && unit(self.tau_margin) && unit(self.tau_none) && self.tau_none < self.tau_abs
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Platt {
    pub a: f64,
    pub b: f64,
}

impl Platt {
    pub const LEXICAL: Platt = Platt { a: -8.0, b: 4.0 };
    pub const IDENTITY_SIGMOID: Platt = Platt { a: -1.0, b: 0.0 };

    pub fn parse(v: &str) -> Option<Platt> {
        let (a, b) = v.split_once(',')?;
        let p = Platt { a: a.trim().parse().ok()?, b: b.trim().parse().ok()? };
        (p.a.is_finite() && p.b.is_finite()).then_some(p)
    }

    pub fn valid(&self) -> bool {
        self.a.is_finite() && self.b.is_finite()
    }

    pub fn calibrate(&self, s: f64) -> f64 {
        1.0 / (1.0 + (self.a * s + self.b).exp())
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct ListwiseCal {
    pub temperature: f64,
    pub lexical_weight: f64,
    pub logit_floor: f64,
}

impl ListwiseCal {
    pub fn valid(&self) -> bool {
        self.temperature.is_finite() && self.temperature > 0.0 && self.temperature <= 20.0
            && self.lexical_weight.is_finite() && (0.0..=20.0).contains(&self.lexical_weight)
            && self.logit_floor.is_finite()
    }
}

pub fn listwise_probs(cands: &[Candidate], logits: &[f64], cal: ListwiseCal) -> (Vec<f64>, f64) {
    let mut scores: Vec<f64> = logits.iter().zip(cands).map(|(l, c)| l / cal.temperature + cal.lexical_weight * c.lexical).collect();
    let s_null = cal.logit_floor / cal.temperature;
    let max_s = scores.iter().copied().fold(s_null, f64::max);
    let mut sum = (s_null - max_s).exp();
    for s in &mut scores {
        *s = (*s - max_s).exp();
        sum += *s;
    }
    for s in &mut scores {
        *s /= sum;
    }
    (scores, (s_null - max_s).exp() / sum)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Family {
    Lexical,
    Gte,
    Laya,
}

impl Family {
    pub fn of(model: &str) -> Family {
        let m = model.to_ascii_lowercase();
        if m.starts_with("lexical") {
            Family::Lexical
        } else if m.contains("laya") {
            Family::Laya
        } else {
            Family::Gte
        }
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
    pub family: Family,
    pub abstention: Option<f64>,
}

fn finite_all(xs: &[f64]) -> bool {
    xs.iter().all(|x| x.is_finite())
}

pub fn probabilities(resp: &PickResponse, n: usize, platt: Platt) -> Result<Vec<f64>, String> {
    let family = Family::of(&resp.model);
    let src = raw_values(resp);
    if src.len() != n {
        return Err(format!("{family:?} picker returned {} values for {n} candidates", src.len()));
    }
    if !finite_all(src) {
        return Err("picker returned non-finite values".into());
    }
    Ok(match family {
        Family::Gte => src.iter().map(|l| platt.calibrate(*l)).collect(),
        Family::Lexical => src.iter().map(|s| Platt::LEXICAL.calibrate(*s)).collect(),
        Family::Laya => {
            if src.iter().any(|p| !(0.0..=1.0).contains(p)) {
                return Err("laya scores outside [0,1]".into());
            }
            src.to_vec()
        }
    })
}

pub fn raw_values(resp: &PickResponse) -> &[f64] {
    match Family::of(&resp.model) {
        Family::Gte => &resp.logits,
        Family::Lexical | Family::Laya => &resp.scores,
    }
}

pub fn decide(cands: &[Candidate], resp: &PickResponse, has_within: bool, policy: &Policy) -> Verdict {
    let family = Family::of(&resp.model);
    let mut v = Verdict { accept: false, reason: None, detail: None, would_pick: None, probs: Vec::new(), model: resp.model.clone(), family, abstention: resp.abstention };
    if cands.is_empty() {
        v.reason = Some(Reason::NoCandidate);
        return v;
    }
    let lw_absent = if family == Family::Gte && let Some(cal) = policy.listwise {
        let src = raw_values(resp);
        if src.len() != cands.len() || !finite_all(src) {
            v.reason = Some(Reason::ToolError);
            v.detail = Some("picker returned invalid logits for listwise gate".into());
            return v;
        }
        let (p, p_abs) = listwise_probs(cands, src, cal);
        v.probs = p;
        v.abstention = Some(p_abs);
        Some(p_abs)
    } else {
        match probabilities(resp, cands.len(), policy.platt) {
            Ok(p) => v.probs = p,
            Err(e) => {
                v.reason = Some(Reason::ToolError);
                v.detail = Some(e);
                return v;
            }
        }
        if resp.abstention.is_some_and(|a| !a.is_finite() || !(0.0..=1.0).contains(&a)) {
            v.reason = Some(Reason::ToolError);
            v.detail = Some("picker abstention outside [0,1]".into());
            return v;
        }
        None
    };
    let Thresholds { tau_abs, tau_margin, tau_none } = policy.thresholds;
    let probs = &v.probs;
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.sort_by(|a, b| probs[*b].total_cmp(&probs[*a]).then(cands[*a].order.cmp(&cands[*b].order)));
    let top = idx[0];
    let p_top = probs[top];
    let p_second = idx.get(1).map(|i| probs[*i]).unwrap_or(0.0);
    let dups = duplicates(cands, &cands[top]);
    v.would_pick = Some(Pick { id: cands[top].id.clone(), p: p_top, margin: p_top - p_second, duplicates: dups });
    let abst = lw_absent.or(resp.abstention);
    let tied_present = cands.len() > 1
        && abst.is_some_and(|a| a < ABSTAIN_REFUSE && 1.0 - a >= tau_none)
        && (dups > 1 || p_top - p_second < tau_margin);
    let (reason, detail) = if abst.is_some_and(|a| a >= ABSTAIN_REFUSE) || (p_top < tau_none && !tied_present) {
        (Some(Reason::NoCandidate), format!("No matching element on page (top {:.0}%)", p_top * 100.0))
    } else if dups > 1 && !has_within {
        (Some(Reason::LowMargin), format!("{dups} matching elements — asking assistant to choose"))
    } else if p_top < tau_abs || abst.is_some_and(|a| 1.0 - a < tau_abs) {
        if tied_present && p_top - p_second < tau_margin {
            (Some(Reason::LowMargin), format!("Multiple close matches ({:.0}% vs {:.0}%) — asking assistant", p_top * 100.0, p_second * 100.0))
        } else {
            (Some(Reason::LowScore), format!("Uncertain match ({:.0}% confidence) — asking assistant", p_top * 100.0))
        }
    } else if p_top - p_second < tau_margin {
        (Some(Reason::LowMargin), format!("Multiple close matches ({:.0}% vs {:.0}%) — asking assistant", p_top * 100.0, p_second * 100.0))
    } else if family == Family::Lexical {
        (Some(Reason::ShadowHold), "lexical fallback never auto-accepts".to_string())
    } else {
        (None, String::new())
    };
    v.accept = reason.is_none();
    v.reason = reason;
    v.detail = (!detail.is_empty()).then_some(detail);
    v
}

pub fn mode_for(auto_accept: bool, url: Option<&str>, allow: &[String]) -> Mode {
    match url {
        Some(u) if auto_accept && origin_allowed(u, allow) => Mode::AutoAccept,
        _ => Mode::Shadow,
    }
}

pub fn origin_allowed(url: &str, allow: &[String]) -> bool {
    let Some(o) = parse_origin(url).filter(|o| o.is_web()) else {
        return false;
    };
    allow.iter().any(|entry| {
        let entry = entry.trim().to_ascii_lowercase();
        if entry == "*" {
            true
        } else if entry == "https://*" {
            o.scheme == "https"
        } else if entry.contains("://") {
            parse_origin(&entry).is_some_and(|e| e.is_web() && e == o)
        } else if let Some(sfx) = entry.strip_prefix("*.") {
            o.scheme == "https" && !sfx.is_empty() && o.host.ends_with(&format!(".{sfx}"))
        } else {
            o.scheme == "https" && !entry.is_empty() && o.host == entry
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(id: &str, name: &str, ancestor: &str, order: usize) -> Candidate {
        Candidate { id: id.into(), role: "button".into(), name: name.into(), ancestor: ancestor.into(), state: String::new(), value: None, lexical: 0.0, order }
    }

    fn decide(cands: &[Candidate], resp: &PickResponse, has_within: bool) -> Verdict {
        super::decide(cands, resp, has_within, &Policy::builtin())
    }

    fn resp(model: &str, scores: Vec<f64>, logits: Vec<f64>, abstention: Option<f64>) -> PickResponse {
        PickResponse { scores, logits, abstention, model: model.into(), latency_ms: None }
    }

    #[test]
    fn gte_uses_logits_once_not_double_sigmoid() {
        let cs = [c("e5", "Save", "Billing", 0), c("e2", "Save", "Shipping", 1)];
        let r = resp("gte-reranker-modernbert-base", vec![0.952, 0.119], vec![2.99, -2.0], Some(0.048));
        let v = decide(&cs, &r, true);
        assert!((v.probs[0] - 0.952).abs() < 0.01, "{:?}", v.probs);
        assert!(v.accept, "{v:?}");
        let double = 1.0 / (1.0 + (-0.952f64).exp());
        assert!(double < Thresholds::DEFAULT.tau_abs, "double sigmoid would have capped at {double}");
    }

    #[test]
    fn gte_fails_closed_on_bad_logits() {
        let cs = [c("e1", "A", "", 0), c("e2", "B", "", 1)];
        assert_eq!(decide(&cs, &resp("gte-x", vec![0.9, 0.1], vec![3.0], None), false).reason, Some(Reason::ToolError));
        assert_eq!(decide(&cs, &resp("gte-x", vec![0.9, 0.1], vec![f64::NAN, 1.0], None), false).reason, Some(Reason::ToolError));
        assert_eq!(decide(&cs, &resp("gte-x", vec![], vec![3.0, -3.0], Some(f64::INFINITY)), false).reason, Some(Reason::ToolError));
    }

    #[test]
    fn laya_uses_scores_directly_and_abstention_in_prob_space() {
        let cs = [c("e1", "A", "", 0), c("e2", "B", "", 1)];
        let ok = decide(&cs, &resp("laya-browser", vec![0.93, 0.07], vec![5.0, 2.4], Some(0.07)), false);
        assert!(ok.accept && (ok.probs[0] - 0.93).abs() < 1e-12, "{ok:?}");
        assert_eq!(decide(&cs, &resp("laya-browser", vec![0.93, 0.07], vec![0.0, 0.0], Some(0.6)), false).reason, Some(Reason::NoCandidate));
        assert_eq!(decide(&cs, &resp("laya-browser", vec![0.93, 0.07], vec![0.0, 0.0], Some(0.25)), false).reason, Some(Reason::LowScore));
        let one = [c("e1", "A", "", 0)];
        assert_eq!(decide(&one, &resp("laya-browser", vec![0.7], vec![0.8], Some(0.3)), false).reason, Some(Reason::LowScore));
        assert_eq!(decide(&cs, &resp("laya-browser", vec![1.5, 0.0], vec![0.0, 0.0], None), false).reason, Some(Reason::ToolError));
    }

    #[test]
    fn lexical_never_auto_accepts() {
        let cs = [c("e5", "Save", "Billing", 0), c("e2", "Save", "Shipping", 1)];
        let v = decide(&cs, &resp("lexical-v1", vec![1.0, 0.3], vec![], None), true);
        assert!(!v.accept);
        assert_eq!(v.reason, Some(Reason::ShadowHold));
        assert_eq!(v.would_pick.unwrap().id, "e5");
    }

    #[test]
    fn duplicate_and_threshold_reasons() {
        let dup = [c("e2", "Save", "Shipping", 1), c("e5", "Save", "Billing", 4)];
        assert_eq!(decide(&dup, &resp("gte", vec![], vec![4.0, 4.0], None), false).reason, Some(Reason::LowMargin));
        let cs = [c("e1", "A", "", 0), c("e2", "B", "", 1)];
        assert_eq!(decide(&cs, &resp("gte", vec![], vec![1.0, -3.0], None), false).reason, Some(Reason::LowScore));
        assert_eq!(decide(&cs, &resp("gte", vec![], vec![3.0, 1.5], None), false).reason, Some(Reason::LowMargin));
        assert_eq!(decide(&cs, &resp("gte", vec![], vec![-2.0, -3.0], None), false).reason, Some(Reason::NoCandidate));
        assert_eq!(decide(&[], &resp("gte", vec![], vec![], None), false).reason, Some(Reason::NoCandidate));
        assert!(Platt::parse("nan,1").is_none());
    }

    #[test]
    fn six_way_tie_with_low_abstention_is_low_margin_not_no_candidate() {
        let cs: Vec<Candidate> = (0..6)
            .map(|i| c(&format!("e{}", 117 + i), "Normal Delivery Time", "Priority Mail", i))
            .collect();
        let r = resp("laya-browser", vec![1.0 / 6.0; 6], vec![0.0; 6], Some(0.004));
        for has_within in [true, false] {
            let v = decide(&cs, &r, has_within);
            assert!(!v.accept, "has_within={has_within}: {v:?}");
            assert_eq!(v.reason, Some(Reason::LowMargin), "has_within={has_within}: {v:?}");
            let detail = v.detail.as_deref().unwrap_or_default();
            assert!(!detail.contains("Some("), "raw Debug text leaked: {detail}");
        }
    }

    #[test]
    fn allowlist_is_structured_and_web_only() {
        let allow = vec!["http://127.0.0.1:18731".to_string(), "*.example.com".to_string(), "bank.test".to_string()];
        assert_eq!(mode_for(false, Some("http://127.0.0.1:18731/x"), &allow), Mode::Shadow);
        assert_eq!(mode_for(true, Some("http://127.0.0.1:18731/x?q"), &allow), Mode::AutoAccept);
        assert_eq!(mode_for(true, Some("https://evil.test"), &allow), Mode::Shadow);
        assert_eq!(mode_for(true, Some("https://app.example.com"), &allow), Mode::AutoAccept);
        assert_eq!(mode_for(true, Some("http://app.example.com"), &allow), Mode::Shadow);
        assert_eq!(mode_for(true, Some("javascript://bank.test/%0a"), &allow), Mode::Shadow);
        assert_eq!(mode_for(true, Some("https://evil.test\\@bank.test"), &allow), Mode::Shadow);
        assert_eq!(mode_for(true, Some("https://BANK.test/"), &allow), Mode::AutoAccept);
        assert_eq!(mode_for(true, Some("https://xexample.com"), &allow), Mode::Shadow);
        assert_eq!(mode_for(true, None, &allow), Mode::Shadow);
    }

    #[test]
    fn listwise_handles_singleton_absent_and_lexical_tiebreak() {
        let cal = ListwiseCal { temperature: 1.0, lexical_weight: 2.0, logit_floor: 2.0 };
        let pol = Policy { listwise: Some(cal), thresholds: Thresholds { tau_abs: 0.75, tau_margin: 0.30, tau_none: 0.20 }, ..Policy::builtin() };
        let single_hi = [c("e1", "Save", "", 0)];
        let ok = super::decide(&single_hi, &resp("gte", vec![], vec![5.0], Some(0.99)), false, &pol);
        assert!(ok.accept && ok.probs[0] > 0.9, "{ok:?}");
        let absent = super::decide(&single_hi, &resp("gte", vec![], vec![0.0], Some(0.0)), false, &pol);
        assert!(!absent.accept && absent.reason == Some(Reason::NoCandidate), "{absent:?}");
        let mut save_item = c("e2", "Save Item", "", 1);
        save_item.lexical = 1.0;
        let mut saved = c("e1", "Saved", "", 0);
        saved.lexical = 0.2;
        let v = super::decide(&[saved, save_item], &resp("gte", vec![], vec![4.5, 4.0], None), false, &pol);
        assert_eq!(v.would_pick.as_ref().map(|p| p.id.as_str()), Some("e2"), "{v:?}");
    }

    #[test]
    fn wildcard_allowlist_stays_web_only() {
        let any = vec!["*".to_string()];
        assert_eq!(mode_for(true, Some("https://colab.research.google.com/"), &any), Mode::AutoAccept);
        assert_eq!(mode_for(true, Some("http://127.0.0.1:8080/"), &any), Mode::AutoAccept);
        assert_eq!(mode_for(true, Some("file:///etc/passwd"), &any), Mode::Shadow);
        assert_eq!(mode_for(true, Some("chrome://settings"), &any), Mode::Shadow);
        assert_eq!(mode_for(true, Some("about:blank"), &any), Mode::Shadow);
        let tls = vec!["https://*".to_string()];
        assert_eq!(mode_for(true, Some("https://mail.google.com/"), &tls), Mode::AutoAccept);
        assert_eq!(mode_for(true, Some("http://example.com/"), &tls), Mode::Shadow);
        assert_eq!(mode_for(true, Some("file:///tmp/a"), &tls), Mode::Shadow);
    }
}
