use crate::pick::gate::{Platt, Thresholds};
use serde::{Deserialize, Serialize};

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
#[serde(default)]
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
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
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
    pub latency: Latency,
    pub suite: Option<SuiteSummary>,
}

impl EvalSummary {
    pub fn floor() -> EvalSummary {
        EvalSummary { escalation_rate: 1.0, clopper_pearson_upper_95: 1.0, ..EvalSummary::default() }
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
    #[serde(default = "serializer_version")]
    pub serializer_version: u32,
    pub platt: Platt,
    pub thresholds: Thresholds,
    #[serde(default)]
    pub eval_summary: EvalSummary,
}

fn serializer_version() -> u32 {
    SERIALIZER_VERSION
}

pub fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && !id.starts_with('.')
        && !RESERVED.contains(&id)
        && id.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

impl Manifest {
    pub fn validate(&self) -> Result<(), String> {
        if !valid_id(&self.id) {
            return Err(format!("invalid bundle id `{}`", self.id));
        }
        if !PICKER_MODES.contains(&self.picker_mode.as_str()) {
            return Err(format!("picker_mode must be one of {PICKER_MODES:?}"));
        }
        if self.picker_model.trim().is_empty() || self.picker_model.len() > 128 {
            return Err("picker_model required (<=128 chars)".into());
        }
        if self.weights_sha256.len() != 64 || !self.weights_sha256.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err("weights_sha256 must be 64 hex chars".into());
        }
        if !self.platt.valid() {
            return Err("platt a,b must be finite".into());
        }
        if !self.thresholds.valid() {
            return Err("thresholds must be in [0,1] with tau_none < tau_abs".into());
        }
        Ok(())
    }

    pub fn fingerprint(&self) -> String {
        let body = serde_json::to_string(&(&self.picker_model, &self.picker_mode, &self.weights_sha256, self.platt, self.thresholds)).unwrap_or_default();
        let h = body.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
        format!("{:08x}", h as u32)
    }
}

#[cfg(test)]
pub fn sample(id: &str, top1: f64, escalation: f64) -> Manifest {
    Manifest {
        id: id.into(),
        created_ts_ms: 0,
        picker_model: "gte-reranker-modernbert-base".into(),
        picker_mode: "gte".into(),
        weights_sha256: "a".repeat(64),
        serializer_version: SERIALIZER_VERSION,
        platt: Platt { a: -1.0, b: 0.0 },
        thresholds: Thresholds::DEFAULT,
        eval_summary: EvalSummary { n: 400, top1, escalation_rate: escalation, confirm_recall: 1.0, clopper_pearson_upper_95: 0.009, ..EvalSummary::default() },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_and_fields_are_validated() {
        assert!(valid_id("b1-x_2.3") && !valid_id("current") && !valid_id("../x") && !valid_id(".hidden") && !valid_id("a/b"));
        let mut m = sample("b1", 0.9, 0.1);
        assert!(m.validate().is_ok());
        m.thresholds.tau_none = 0.9;
        assert!(m.validate().is_err());
        let mut m = sample("b1", 0.9, 0.1);
        m.picker_mode = "evil".into();
        assert!(m.validate().is_err());
        let mut m = sample("b1", 0.9, 0.1);
        m.platt.a = f64::NAN;
        assert!(m.validate().is_err());
    }
}
