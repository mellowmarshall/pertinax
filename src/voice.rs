pub mod actions;
mod app_actions;
pub mod cli;
pub mod context;
mod disambig;
mod dom_confirm;
pub mod fallback;
mod fallback_ctx;
mod fallback_http;
pub mod focus_dom;
pub mod hints;
pub mod keys;
pub mod parse;
pub mod picker_flow;
pub mod qwen4;
pub mod session;
mod stt_proc;

use crate::args::Args;
use std::process::ExitCode;

pub fn cli(a: &Args) -> Result<ExitCode, String> {
    cli::run(a)
}
