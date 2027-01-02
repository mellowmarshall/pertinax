use super::fallback;
use super::session::VoiceSession;
use super::stt_proc::{SttChild, run_line_loop};
use crate::args::Args;
use crate::mcp::server::policy_from_env;
use crate::mcp::signal::install_term_handlers;
use serde::Serialize;
use std::io::BufReader;
use std::process::ExitCode;

#[derive(Debug, Clone, Serialize)]
pub struct TurnOutcome {
    pub utterance: String,
    pub handled: bool,
    pub route: &'static str,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tab: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub app: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exit: Option<bool>,
}

impl TurnOutcome {
    pub(super) fn new(
        utterance: &str,
        handled: bool,
        route: &'static str,
        message: String,
        tab: Option<String>,
        app: Option<String>,
    ) -> TurnOutcome {
        TurnOutcome { utterance: utterance.into(), handled, route, message, tab, app, exit: None }
    }
}

pub struct VoiceConfig {
    pub use_panel: bool,
    pub foreground: bool,
    pub close_owned: bool,
    pub allow_origins: Vec<String>,
    pub fallback_url: Option<String>,
    pub fallback_model: String,
    pub fallback_cmd: Option<String>,
    pub stt_bin: Option<String>,
    pub stt_lib: Option<String>,
    pub stt_model: Option<String>,
    pub threads: Option<String>,
    pub silence_ms: Option<String>,
}

pub(super) fn emit_outcome(out: &TurnOutcome) {
    if let Ok(line) = serde_json::to_string(out) {
        println!("{line}");
    }
}

pub fn run(a: &Args) -> Result<ExitCode, String> {
    let allow = {
        let mut v = a.all("allow");
        if v.is_empty() {
            v = policy_from_env().unwrap_or_else(|| vec!["*".into()]);
        }
        v
    };
    let cfg = VoiceConfig {
        use_panel: !a.has("no-panel"),
        foreground: !a.has("background"),
        close_owned: a.has("close-owned"),
        allow_origins: allow,
        fallback_url: fallback::resolve_url(a.get("fallback-url")),
        fallback_model: fallback::resolve_model(),
        fallback_cmd: fallback::resolve_cmd(a.get("fallback-cmd")),
        stt_bin: a.get("stt-bin").map(String::from),
        stt_lib: a.get("stt-lib").map(String::from),
        stt_model: a.get("stt-model").map(String::from),
        threads: a.get("threads").map(String::from),
        silence_ms: a.get("silence-ms").map(String::from),
    };
    let mut session = VoiceSession::new(cfg);

    if let Some(utterance) = a.get("once") {
        let out = session.handle_utterance(utterance);
        emit_outcome(&out);
        let code = if out.handled { ExitCode::SUCCESS } else { ExitCode::from(3) };
        session.shutdown();
        return Ok(code);
    }

    install_term_handlers();
    session.notify_open();
    session.init_panel();
    if a.has("stdin") {
        run_line_loop(&mut session, BufReader::new(std::io::stdin()));
        session.shutdown();
        return Ok(ExitCode::SUCCESS);
    }

    let mut stt = SttChild::spawn(&session.cfg)?;
    let stdout = stt.take_stdout().ok_or("STT stdout unavailable")?;
    run_line_loop(&mut session, BufReader::new(stdout));
    stt.shutdown();
    session.shutdown();
    Ok(ExitCode::SUCCESS)
}
