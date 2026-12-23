use super::fsguard::read_private;
use super::redact::origin;
use crate::pick::wire::PickResponse;
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

const MAX_FILE: u64 = 256 * 1024 * 1024;

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct ValueRead {
    pub class: String,
    pub len: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct LedgerStep {
    pub ts_ms: u64,
    pub run_id: String,
    pub step_index: usize,
    pub verb: String,
    pub target_kind: String,
    pub url: Option<String>,
    pub mode: String,
    pub picker: String,
    pub outcome: Option<String>,
    pub reason: Option<String>,
    pub accepted_ref: Option<String>,
    pub would_pick: Option<String>,
    pub top_p: Option<f64>,
    pub margin: Option<f64>,
    pub pick_ms: Option<f64>,
    pub value: Option<ValueRead>,
    pub candidates: Value,
    pub latency_ms: u64,
    pub bundle_id: Option<String>,
    pub auto_accepted: Option<bool>,
    pub query: Option<String>,
    pub within: Option<String>,
    pub pick: Option<PickResponse>,
    pub key: Option<String>,
    pub confirm_source: Option<String>,
    pub surface: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoggedCandidate {
    pub id: String,
    pub role: String,
    pub name: String,
    pub ancestor: String,
    pub state: String,
}

impl LoggedCandidate {
    pub fn parse(line: &str) -> Option<LoggedCandidate> {
        let (id, rest) = line.split_once(' ')?;
        let (role, rest) = rest.split_once(" | ")?;
        let mut parts = rest.splitn(3, " | ");
        let name = parts.next()?.to_string();
        let ancestor = parts.next()?.to_string();
        let state = parts.next()?.to_string();
        if state.contains(" | ") || id.is_empty() || role.is_empty() {
            return None;
        }
        Some(LoggedCandidate { id: id.into(), role: role.into(), name, ancestor, state })
    }
}

impl LedgerStep {
    pub fn key(&self) -> (String, usize) {
        (self.run_id.clone(), self.step_index)
    }

    pub fn origin(&self) -> String {
        self.url.as_deref().and_then(origin).unwrap_or_else(|| "unknown".into())
    }

    pub fn model_picked(&self) -> bool {
        !self.picker.is_empty() && self.picker != "explicit-ref" && !self.picker.starts_with("lexical")
    }

    pub fn is_auto(&self) -> bool {
        self.auto_accepted.unwrap_or_else(|| {
            self.mode == "auto_accept" && self.model_picked() && (self.outcome.is_some() || matches!(self.reason.as_deref(), Some("no_effect" | "contradicted")))
        })
    }

    pub fn secret_value(&self) -> bool {
        self.value.as_ref().is_some_and(|v| v.class == "secret")
    }

    pub fn candidates(&self) -> Option<Vec<LoggedCandidate>> {
        let lines = self.candidates.as_array()?;
        lines.iter().map(|l| l.as_str().and_then(LoggedCandidate::parse)).collect()
    }

    pub fn picked(&self) -> Option<&str> {
        self.accepted_ref.as_deref().or(self.would_pick.as_deref())
    }

    pub fn picked_role(&self) -> String {
        let id = self.picked();
        self.candidates()
            .and_then(|cs| cs.into_iter().find(|c| Some(c.id.as_str()) == id).map(|c| c.role))
            .unwrap_or_else(|| "unknown".into())
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct LedgerFeedback {
    pub ts_ms: u64,
    pub run_id: String,
    pub step_index: usize,
    pub label: String,
    pub correct_ref: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct LedgerTakeover {
    pub ts_ms: u64,
    pub run_id: String,
    pub step_index: usize,
    pub planned_verb: String,
    pub planned_query: Option<String>,
    pub planned_within: Option<String>,
    pub human_verb: String,
    pub actions_count: usize,
    pub url: Option<String>,
    pub after_url: Option<String>,
    pub target_ref: Option<String>,
    pub target_role: String,
    pub target_name: Option<String>,
    pub target_ancestor: Option<String>,
    pub candidates: Value,
    pub bundle_id: Option<String>,
}

impl LedgerTakeover {
    pub fn origin(&self) -> String {
        self.url.as_deref().and_then(origin).unwrap_or_else(|| "unknown".into())
    }

    pub fn candidates(&self) -> Option<Vec<LoggedCandidate>> {
        let lines = self.candidates.as_array()?;
        lines.iter().map(|l| l.as_str().and_then(LoggedCandidate::parse)).collect()
    }
}

#[derive(Debug, Default)]
pub struct LedgerLog {
    pub steps: Vec<LedgerStep>,
    pub feedback: Vec<LedgerFeedback>,
    pub takeovers: Vec<LedgerTakeover>,
    pub files: usize,
    pub malformed: usize,
}

impl LedgerLog {
    pub fn parse_into(&mut self, text: &str) {
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let Ok(v) = serde_json::from_str::<Value>(line) else {
                self.malformed += 1;
                continue;
            };
            let ok = match v.get("kind").and_then(Value::as_str) {
                Some("step") => serde_json::from_value(v).map(|s| self.steps.push(s)).is_ok(),
                Some("feedback") => serde_json::from_value(v).map(|f| self.feedback.push(f)).is_ok(),
                Some("human_takeover") => serde_json::from_value(v).map(|t| self.takeovers.push(t)).is_ok(),
                _ => false,
            };
            if !ok {
                self.malformed += 1;
            }
        }
    }

    pub fn finish(&mut self) {
        self.steps.sort_by(|a, b| a.ts_ms.cmp(&b.ts_ms).then(a.run_id.cmp(&b.run_id)).then(a.step_index.cmp(&b.step_index)));
        self.feedback.sort_by_key(|f| f.ts_ms);
        self.takeovers.sort_by(|a, b| a.ts_ms.cmp(&b.ts_ms).then(a.run_id.cmp(&b.run_id)).then(a.step_index.cmp(&b.step_index)));
    }

    pub fn latest_feedback(&self) -> HashMap<(String, usize), &LedgerFeedback> {
        self.feedback.iter().map(|f| ((f.run_id.clone(), f.step_index), f)).collect()
    }
}

pub fn load(root: &Path) -> Result<LedgerLog, String> {
    let mut log = LedgerLog::default();
    let mut days: Vec<_> = std::fs::read_dir(root)
        .map_err(|e| format!("ledger {}: {e}", root.display()))?
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| e.path())
        .collect();
    days.sort();
    for day in days {
        let f = day.join("steps.jsonl");
        if std::fs::symlink_metadata(&f).is_err() {
            continue;
        }
        let raw = read_private(&f, MAX_FILE).map_err(|e| e.to_string())?;
        log.parse_into(&String::from_utf8_lossy(&raw));
        log.files += 1;
    }
    log.finish();
    Ok(log)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_candidates_steps_and_feedback() {
        let c = LoggedCandidate::parse("e5 button | Save | Billing | ").unwrap();
        assert_eq!((c.id.as_str(), c.role.as_str(), c.name.as_str(), c.ancestor.as_str(), c.state.as_str()), ("e5", "button", "Save", "Billing", ""));
        assert!(LoggedCandidate::parse("garbage").is_none());
        let mut log = LedgerLog::default();
        log.parse_into(concat!(
            r#"{"kind":"step","ts_ms":2,"run_id":"r","step_index":0,"verb":"click","mode":"auto_accept","picker":"socket:/x","outcome":"changed","accepted_ref":"e5","candidates":["e5 button | Save | Billing | "]}"#,
            "\n{bad\n",
            r#"{"kind":"feedback","ts_ms":3,"run_id":"r","step_index":0,"label":"wrong_target","correct_ref":"e2"}"#,
            "\n",
            r#"{"kind":"human_takeover","ts_ms":4,"run_id":"r","step_index":1,"planned_verb":"click","planned_query":"Next","human_verb":"click","actions_count":1,"url":"https://app.test/a","target_ref":"e9","target_role":"button","target_name":"Next step","candidates":["e9 button | Next step |  | ","e8 button | Cancel |  | "]}"#,
            "\n"
        ));
        log.finish();
        assert_eq!((log.steps.len(), log.feedback.len(), log.takeovers.len(), log.malformed), (1, 1, 1, 1));
        assert_eq!(log.takeovers[0].origin(), "https://app.test");
        assert_eq!(log.takeovers[0].candidates().unwrap().len(), 2);
        let s = &log.steps[0];
        assert!(s.is_auto() && s.model_picked());
        assert_eq!(s.picked_role(), "button");
        assert_eq!(s.origin(), "unknown");
    }
}
