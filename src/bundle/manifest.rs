use crate::pick::gate::{ListwiseCal, Platt, Thresholds};
use serde::{Deserialize, Serialize};
use std::path::{Component, Path};

pub const SERIALIZER_VERSION: u32 = 1;
pub const PICKER_MODES: &[&str] = &["auto", "gte", "laya"];
const RESERVED: &[&str] = &["current", "previous", "promotions_frozen"];

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Latency {
    pub n: u64,
    pub p50_ms: Option<f64>,
    pub p95_ms: Option<f64>,
    pub max_ms: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct SuiteSummary {
    pub auto_steps: u64,
    pub wrong: u64,
    pub tasks: u64,
    pub succeeded: u64,
}

impl SuiteSummary {
    pub fn success_rate(&self) -> f64 {
        if self.tasks == 0 { 0.0 } else { self.succeeded as f64 / self.tasks as f64 }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.tasks == 0 || self.succeeded > self.tasks || self.wrong > self.auto_steps {
            return Err(format!("suite counts inconsistent: {self:?}"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct EvalSummary {
    pub n: u64,
    pub labeled: u64,
    pub top1: f64,
    pub auto_accepted: u64,
    pub auto_accept_rate: f64,
    pub escalation_rate: f64,
    pub wrong_accepts: u64,
    pub wrong_accept_rate: f64,
    pub clopper_pearson_upper_95: f64,
    pub confirm_cases: u64,
    pub confirm_misses: u64,
    pub confirm_recall: f64,
    pub absent_cases: u64,
    pub absent_false_accept_rate: f64,
    #[serde(default)]
    pub latency: Latency,
    #[serde(default)]
    pub suite: Option<SuiteSummary>,
}

impl EvalSummary {
    pub fn floor() -> EvalSummary {
        EvalSummary { escalation_rate: 1.0, clopper_pearson_upper_95: 1.0, ..EvalSummary::default() }
    }

    pub fn consistent(&self) -> Result<(), String> {
        let rates = [
            ("top1", self.top1),
            ("auto_accept_rate", self.auto_accept_rate),
            ("escalation_rate", self.escalation_rate),
            ("wrong_accept_rate", self.wrong_accept_rate),
            ("clopper_pearson_upper_95", self.clopper_pearson_upper_95),
            ("confirm_recall", self.confirm_recall),
            ("absent_false_accept_rate", self.absent_false_accept_rate),
        ];
        if let Some((k, v)) = rates.iter().find(|(_, v)| !(v.is_finite() && (0.0..=1.0).contains(v))) {
            return Err(format!("eval_summary.{k}={v} is not a finite rate in [0,1]"));
        }
        let counts = [
            ("labeled <= n", self.labeled <= self.n),
            ("auto_accepted <= n", self.auto_accepted <= self.n),
            ("absent_cases <= n", self.absent_cases <= self.n),
            ("wrong_accepts <= auto_accepted", self.wrong_accepts <= self.auto_accepted),
            ("confirm_misses <= confirm_cases", self.confirm_misses <= self.confirm_cases),
        ];
        if let Some((k, _)) = counts.iter().find(|(_, ok)| !ok) {
            return Err(format!("eval_summary violates {k}"));
        }
        self.suite.as_ref().map_or(Ok(()), SuiteSummary::validate)
    }

    pub fn promotable(&self) -> Result<(), String> {
        self.consistent()?;
        if self.n == 0 || self.labeled == 0 {
            return Err("eval_summary has no labeled items".into());
        }
        if self.confirm_cases == 0 {
            return Err("eval_summary has no confirm cases; confirm recall is unmeasured".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Manifest {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub created_ts_ms: u64,
    pub picker_model: String,
    pub picker_mode: String,
    pub weights_sha256: String,
    pub serializer_version: u32,
    pub platt: Platt,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub listwise: Option<ListwiseCal>,
    pub thresholds: Thresholds,
    pub eval_summary: EvalSummary,
    #[serde(default)]
    pub adapter_file: Option<String>,
}

pub fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && !id.starts_with('.')
        && !RESERVED.contains(&id)
        && id.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

pub fn safe_relative(p: &str) -> bool {
    !p.is_empty()
        && p.len() <= 255
        && p.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/'))
        && Path::new(p).components().all(|c| matches!(c, Component::Normal(n) if !n.to_string_lossy().starts_with('.')))
}

impl Manifest {
    pub fn validate(&self) -> Result<(), String> {
        if !valid_id(&self.id) {
            return Err(format!("invalid bundle id `{}`", self.id));
        }
        if self.serializer_version != SERIALIZER_VERSION {
            return Err(format!("serializer_version {} != supported {SERIALIZER_VERSION}", self.serializer_version));
        }
        if !PICKER_MODES.contains(&self.picker_mode.as_str()) {
            return Err(format!("picker_mode must be one of {PICKER_MODES:?}"));
        }
        if self.picker_model.trim().is_empty() || self.picker_model.len() > 128 {
            return Err("picker_model required (<=128 chars)".into());
        }
        if self.weights_sha256.len() != 64 || !self.weights_sha256.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()) {
            return Err("weights_sha256 must be 64 lowercase hex chars".into());
        }
        if self.adapter_file.as_deref().is_some_and(|f| !safe_relative(f) || f == "manifest.json") {
            return Err("adapter_file must be a safe relative path inside the bundle".into());
        }
        if !self.platt.valid() {
            return Err("platt a,b must be finite".into());
        }
        if self.listwise.is_some_and(|l| !l.valid()) {
            return Err("listwise calibration parameters invalid".into());
        }
        if !self.thresholds.valid() {
            return Err("thresholds must be in [0,1] with tau_none < tau_abs".into());
        }
        self.eval_summary.consistent()
    }

    pub fn fingerprint(&self) -> String {
        let body = serde_json::to_string(&(&self.picker_model, &self.picker_mode, &self.weights_sha256, self.platt, self.listwise, self.thresholds)).unwrap_or_default();
        let h = body.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
        format!("{:08x}", h as u32)
    }
}

#[cfg(test)]
pub fn sample(id: &str, top1: f64, escalation: f64) -> Manifest {
    let n = 1000u64;
    let auto = (n as f64 * (1.0 - escalation)).round() as u64;
    Manifest {
        id: id.into(),
        created_ts_ms: 0,
        picker_model: "gte-reranker-modernbert-base".into(),
        picker_mode: "gte".into(),
        weights_sha256: "a".repeat(64),
        serializer_version: SERIALIZER_VERSION,
        platt: Platt { a: -1.0, b: 0.0 },
        listwise: None,
        thresholds: Thresholds::DEFAULT,
        eval_summary: EvalSummary {
            n,
            labeled: n - 40,
            top1,
            auto_accepted: auto,
            auto_accept_rate: auto as f64 / n as f64,
            escalation_rate: escalation,
            clopper_pearson_upper_95: crate::rsi::stats::clopper_pearson_upper_95(0, auto),
            confirm_cases: 40,
            confirm_recall: 1.0,
            ..EvalSummary::default()
        },
        adapter_file: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_paths_and_fields_are_validated() {
        assert!(valid_id("b1-x_2.3") && !valid_id("current") && !valid_id("../x") && !valid_id(".hidden") && !valid_id("a/b"));
        assert!(safe_relative("lora_adapter.safetensors") && safe_relative("weights/a.bin"));
        assert!(!safe_relative("../x") && !safe_relative("/etc/passwd") && !safe_relative("a/../b") && !safe_relative(".x") && !safe_relative("a//b ") && !safe_relative(""));
        assert!(sample("b1", 0.9, 0.1).validate().is_ok());
        let bad: [fn(&mut Manifest); 6] = [
            |m| m.thresholds.tau_none = 0.9,
            |m| m.picker_mode = "evil".into(),
            |m| m.platt.a = f64::NAN,
            |m| m.serializer_version = 2,
            |m| m.adapter_file = Some("../../etc/shadow".into()),
            |m| m.eval_summary.wrong_accepts = m.eval_summary.auto_accepted + 1,
        ];
        for f in bad {
            let mut m = sample("b1", 0.9, 0.1);
            f(&mut m);
            assert!(m.validate().is_err(), "{m:?}");
        }
    }

    #[test]
    fn omitted_or_vacuous_eval_fields_are_rejected() {
        let mut v = serde_json::to_value(sample("b1", 0.9, 0.1)).unwrap();
        v["eval_summary"].as_object_mut().unwrap().remove("confirm_cases");
        assert!(serde_json::from_value::<Manifest>(v).is_err());
        let mut v = serde_json::to_value(sample("b1", 0.9, 0.1)).unwrap();
        v.as_object_mut().unwrap().remove("serializer_version");
        assert!(serde_json::from_value::<Manifest>(v).is_err());
        let mut e = sample("b1", 0.9, 0.1).eval_summary;
        assert!(e.promotable().is_ok());
        e.confirm_cases = 0;
        assert!(e.promotable().unwrap_err().contains("confirm"));
        let mut e = sample("b1", 0.9, 0.1).eval_summary;
        e.top1 = 1.5;
        assert!(e.consistent().is_err());
        e.top1 = 0.9;
        e.suite = Some(SuiteSummary { auto_steps: 300, wrong: 0, tasks: 0, succeeded: 0 });
        assert!(e.consistent().is_err());
        assert!(EvalSummary::default().promotable().is_err());
    }
}
