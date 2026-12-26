use serde::Deserialize;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Surface {
    #[default]
    Auto,
    Web,
    Desktop,
    Visual,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verb {
    Click,
    Fill,
    Select,
    Press,
    Scroll,
    Wait,
    AssertUrl,
    AssertDom,
    LaunchApp,
    FocusApp,
    OpenUrl,
}

impl Verb {
    pub fn as_str(self) -> &'static str {
        match self {
            Verb::Click => "click",
            Verb::Fill => "fill",
            Verb::Select => "select",
            Verb::Press => "press",
            Verb::Scroll => "scroll",
            Verb::Wait => "wait",
            Verb::AssertUrl => "assert_url",
            Verb::AssertDom => "assert_dom",
            Verb::LaunchApp => "launch_app",
            Verb::FocusApp => "focus_app",
            Verb::OpenUrl => "open_url",
        }
    }

    pub fn needs_value(self) -> bool {
        matches!(self, Verb::Fill | Verb::Select | Verb::Press | Verb::LaunchApp | Verb::FocusApp | Verb::OpenUrl)
    }

    pub fn needs_target(self) -> bool {
        matches!(self, Verb::Click | Verb::Fill | Verb::Select)
    }

    pub fn is_assertion(self) -> bool {
        matches!(self, Verb::Wait | Verb::AssertUrl | Verb::AssertDom)
    }

    pub fn is_surface_switch(self) -> bool {
        matches!(self, Verb::LaunchApp | Verb::FocusApp | Verb::OpenUrl)
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize, serde::Serialize)]
#[serde(untagged)]
pub enum TargetSpec {
    Ref(String),
    Query {
        text: String,
        #[serde(default)]
        role: Option<String>,
        #[serde(default)]
        within: Option<String>,
    },
}

impl TargetSpec {
    pub fn query_text(&self) -> Option<&str> {
        match self {
            TargetSpec::Query { text, .. } => Some(text),
            TargetSpec::Ref(_) => None,
        }
    }

    pub fn within(&self) -> Option<&str> {
        match self {
            TargetSpec::Query { within, .. } => within.as_deref(),
            TargetSpec::Ref(_) => None,
        }
    }

}

#[derive(Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum ValueSpec {
    Literal(String),
    Secret { secret: String },
}

impl fmt::Debug for ValueSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ValueSpec::Literal(v) => write!(f, "Literal(<{} chars>)", v.chars().count()),
            ValueSpec::Secret { secret } => write!(f, "Secret({secret})"),
        }
    }
}

impl ValueSpec {
    pub fn class(&self) -> &'static str {
        match self {
            ValueSpec::Literal(_) => "literal",
            ValueSpec::Secret { .. } => "secret",
        }
    }

    pub fn resolve(&self) -> Option<String> {
        match self {
            ValueSpec::Literal(v) => Some(v.clone()),
            ValueSpec::Secret { secret } => {
                let key = format!("PERTINAX_SECRET_{}", secret.to_ascii_uppercase());
                std::env::var(key).ok().filter(|v| !v.is_empty())
            }
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize, serde::Serialize)]
pub struct Expect {
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub gone: Option<String>,
}

impl Expect {
    pub fn is_empty(&self) -> bool {
        self.url.is_none() && self.text.is_none() && self.gone.is_none()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Step {
    pub verb: Verb,
    #[serde(default)]
    pub surface: Surface,
    #[serde(default)]
    pub app: Option<String>,
    #[serde(default)]
    pub target: Option<TargetSpec>,
    #[serde(default)]
    pub value: Option<ValueSpec>,
    #[serde(default)]
    pub expect: Option<Expect>,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    #[serde(default)]
    pub confirmed: bool,
}

impl Step {
    pub fn timeout(&self) -> u64 {
        self.timeout_ms.unwrap_or(10_000).clamp(100, 120_000)
    }

    pub fn expect(&self) -> Expect {
        self.expect.clone().unwrap_or_default()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Plan {
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub tab: Option<String>,
    #[serde(default)]
    pub app: Option<String>,
    #[serde(default)]
    pub surface: Surface,
    #[serde(default)]
    pub auto_accept: bool,
    #[serde(default)]
    pub allow_origins: Vec<String>,
    #[serde(default)]
    pub max_retries: u8,
    #[serde(default)]
    pub overlay: bool,
    #[serde(default)]
    pub foreground: bool,
    #[serde(default)]
    pub brain_summary: Option<String>,
    #[serde(default)]
    pub goal: Option<String>,
    #[serde(default, alias = "upcoming")]
    pub tasks: Vec<String>,
    #[serde(default)]
    pub task: Option<String>,
    #[serde(default)]
    pub done_tasks: Vec<String>,
    #[serde(default)]
    pub failed_tasks: Vec<String>,
    #[serde(default)]
    pub overlay_hold_ms: Option<u64>,
    #[serde(default)]
    pub include_text: bool,
    #[serde(default, alias = "step")]
    pub steps: Vec<Step>,
}

impl Plan {
    pub fn retries(&self) -> u8 {
        self.max_retries.min(3)
    }

    pub fn overlay_hold(&self) -> u64 {
        self.overlay_hold_ms.unwrap_or(250).min(10_000)
    }

    pub fn parse(src: &str, is_toml: bool) -> Result<Plan, String> {
        if is_toml {
            toml::from_str(src).map_err(|e| e.to_string())
        } else {
            serde_json::from_str(src).map_err(|e| e.to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_toml_plan_with_ref_query_and_secret() {
        let src = r#"
url = "http://127.0.0.1:1/x"
[[step]]
verb = "fill"
target = { text = "Card holder", within = "Billing" }
value = { secret = "holder" }
[[step]]
verb = "click"
target = "e5"
expect = { text = "Billing saved" }
"#;
        let plan = Plan::parse(src, true).unwrap();
        assert_eq!(plan.steps.len(), 2);
        assert_eq!(plan.steps[0].target.as_ref().unwrap().within(), Some("Billing"));
        assert!(matches!(plan.steps[0].value, Some(ValueSpec::Secret { .. })));
        assert_eq!(plan.steps[1].target, Some(TargetSpec::Ref("e5".into())));
        assert_eq!(plan.steps[1].expect().text.as_deref(), Some("Billing saved"));
    }

    #[test]
    fn literal_debug_never_prints_value() {
        let v = ValueSpec::Literal("hunter2".into());
        assert!(!format!("{v:?}").contains("hunter2"));
    }

    #[test]
    fn parses_json_plan() {
        let src = r#"{"steps":[{"verb":"assert_url","value":"/index"}]}"#;
        let plan = Plan::parse(src, false).unwrap();
        assert_eq!(plan.steps[0].verb, Verb::AssertUrl);
        assert!(!plan.steps[0].confirmed);
    }

    #[test]
    fn confirmed_defaults_false_and_parses_true_in_json_and_toml() {
        let jp = Plan::parse(r#"{"steps":[{"verb":"click","target":{"text":"Log in"}},{"verb":"click","target":{"text":"Log in"},"confirmed":true}]}"#, false).unwrap();
        assert!(!jp.steps[0].confirmed);
        assert!(jp.steps[1].confirmed);
        let tp = Plan::parse("[[step]]\nverb = \"click\"\ntarget = { text = \"Log in\" }\nconfirmed = true\n", true).unwrap();
        assert!(tp.steps[0].confirmed);
    }
}
