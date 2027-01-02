use super::engine::{GenError, NativeQwen4Engine, Qwen4Opts};
use super::http::{ChatBackend, ServerState, dispatch, read_http_req, write_json_resp};
use super::tokenizer::Qwen4Tokenizer;
use crate::args::Args;
use std::io::ErrorKind;
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const MAX_CONCURRENT_CLIENTS: usize = 16;
const KEEP_ALIVE_CLIENT_LIMIT: usize = 8;
const IO_TIMEOUT: Duration = Duration::from_secs(10);
const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(3);
const WARMUP_MAX_TOKENS: usize = 10;
const WARMUP_USER_MSG: &str =
    r#"{"utterance":"click send","surface":"web","reason":"no_candidate","candidates":[{"id":"e1","role":"button","name":"Send"}]}"#;

static STOP_FLAG: AtomicBool = AtomicBool::new(false);
static ACTIVE_CLIENTS: AtomicUsize = AtomicUsize::new(0);

struct ClientGuard;

impl Drop for ClientGuard {
    fn drop(&mut self) {
        ACTIVE_CLIENTS.fetch_sub(1, Ordering::AcqRel);
    }
}

extern "C" fn on_signal(_: libc::c_int) {
    STOP_FLAG.store(true, Ordering::SeqCst);
}

fn handle_client(mut stream: TcpStream, state: Arc<ServerState<NativeQwen4Engine>>) {
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
    let mut leftover = Vec::new();
    while !STOP_FLAG.load(Ordering::Relaxed) {
        let req = match read_http_req(&mut stream, &mut leftover) {
            Ok(Some(r)) => r,
            Ok(None) => break,
            Err(_) => {
                let _ = write_json_resp(&mut stream, 400, "Bad Request", br#"{"error":"bad_request"}"#, false);
                break;
            }
        };
        let (status, reason, body) = dispatch(&state, &req, &STOP_FLAG);
        let allow_keep_alive = req.keep_alive && ACTIVE_CLIENTS.load(Ordering::Acquire) <= KEEP_ALIVE_CLIENT_LIMIT && !state.is_fatal();
        if write_json_resp(&mut stream, status, reason, &body, allow_keep_alive).is_err() || !allow_keep_alive {
            break;
        }
    }
}

enum PollState {
    Ready,
    Timeout,
    Fatal(String),
}

fn poll_listener(fd: i32, timeout_ms: i32) -> PollState {
    let mut pfd = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
    let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
    if rc == 0 {
        return PollState::Timeout;
    }
    if rc < 0 {
        let err = std::io::Error::last_os_error();
        if err.kind() == ErrorKind::Interrupted {
            return PollState::Timeout;
        }
        return PollState::Fatal(format!("poll failed: {err}"));
    }
    if (pfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0 {
        return PollState::Fatal(format!("listener poll error flags: 0x{:x}", pfd.revents));
    }
    if (pfd.revents & libc::POLLIN) != 0 { PollState::Ready } else { PollState::Timeout }
}

fn opt_flag<'a>(a: &'a Args, name: &str) -> Result<Option<&'a str>, String> {
    if a.has(name) {
        a.get(name).map(Some).ok_or_else(|| format!("--{name} requires a value"))
    } else {
        Ok(None)
    }
}

fn parse_ctx_arg(a: &Args) -> Result<usize, String> {
    let Some(raw) = opt_flag(a, "ctx")? else { return Ok(1536) };
    let v: usize = raw.parse().map_err(|_| format!("invalid --ctx `{raw}`"))?;
    if v == 0 || v > 2048 {
        return Err(format!("--ctx must be between 1 and 2048 (got {v})"));
    }
    Ok(v)
}

fn parse_port_arg(a: &Args) -> Result<u16, String> {
    let Some(raw) = opt_flag(a, "port")? else { return Ok(18082) };
    let v: u16 = raw.parse().map_err(|_| format!("invalid --port `{raw}`"))?;
    if v == 0 {
        return Err("--port must be between 1 and 65535".into());
    }
    Ok(v)
}

#[derive(Debug, PartialEq)]
pub(super) enum WarmupOutcome {
    Warmed { prefix_tokens: usize, gen_tokens: usize, mtp_drafted: usize, mtp_accepted: usize, elapsed_ms: f64 },
    SkippedTooSmall,
    ShuttingDown,
}

pub(super) fn warm_voice_prefix<B: ChatBackend>(
    backend: &mut B,
    tok: &Qwen4Tokenizer,
    max_ctx: usize,
    stop_flag: &AtomicBool,
) -> Result<WarmupOutcome, String> {
    if stop_flag.load(Ordering::Acquire) {
        return Ok(WarmupOutcome::ShuttingDown);
    }
    let Some(max_prompt) = max_ctx.checked_sub(WARMUP_MAX_TOKENS).filter(|&n| n > 0) else {
        return Ok(WarmupOutcome::SkippedTooSmall);
    };
    let msgs = vec![
        ("system".to_string(), crate::voice::fallback::SYSTEM_PROMPT.to_string()),
        ("user".to_string(), WARMUP_USER_MSG.to_string()),
    ];
    let (prompt_tokens, sys_prefix_len) = match tok.encode_chat_no_think_bounded(&msgs, max_prompt) {
        Ok(v) => v,
        Err(_) => return Ok(WarmupOutcome::SkippedTooSmall),
    };
    let t0 = Instant::now();
    match backend.generate_greedy(&prompt_tokens, WARMUP_MAX_TOKENS, sys_prefix_len, Some(stop_flag)) {
        Ok(res) => Ok(WarmupOutcome::Warmed {
            prefix_tokens: sys_prefix_len.unwrap_or(0),
            gen_tokens: res.token_ids.len(),
            mtp_drafted: res.mtp_drafted,
            mtp_accepted: res.mtp_accepted,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }),
        Err(GenError::ShuttingDown) => Ok(WarmupOutcome::ShuttingDown),
        Err(GenError::Client(e) | GenError::Hip(e)) => Err(format!("voice prefix warmup failed: {e}")),
    }
}

fn parse_max_tokens_arg(a: &Args) -> Result<usize, String> {
    let Some(raw) = opt_flag(a, "max-tokens")? else { return Ok(64) };
    let v: usize = raw.parse().map_err(|_| format!("invalid --max-tokens `{raw}`"))?;
    if v == 0 {
        return Err("--max-tokens must be positive".into());
    }
    Ok(v)
}

pub fn cli(a: &Args) -> Result<ExitCode, String> {
    if std::env::var_os("GPU_MAX_HW_QUEUES").is_none() {
        unsafe {
            libc::setenv(c"GPU_MAX_HW_QUEUES".as_ptr(), c"1".as_ptr(), 0);
        }
    }
    if std::env::var_os("HSA_ENABLE_SDMA").is_none() {
        unsafe {
            libc::setenv(c"HSA_ENABLE_SDMA".as_ptr(), c"0".as_ptr(), 0);
        }
    }
    let model_path = opt_flag(a, "model")?
        .map(PathBuf::from)
        .or_else(|| std::env::var("PERTINAX_VOICE_LLM_MODEL").ok().map(PathBuf::from))
        .ok_or("pass --model <path-to-gguf> or set PERTINAX_VOICE_LLM_MODEL")?;
    let hip_lib = opt_flag(a, "hip-lib")?.map(PathBuf::from);
    let once_prompt = opt_flag(a, "once")?;
    let max_ctx = parse_ctx_arg(a)?;
    let port = parse_port_arg(a)?;
    let max_new = parse_max_tokens_arg(a)?;
    let opts = Qwen4Opts {
        model_path,
        hip_lib,
        max_ctx,
        enable_graphs: !a.has("no-graphs"),
        enable_mtp: !a.has("no-mtp"),
        enforce_kfd_cap: !a.has("ignore-kfd-cap"),
    };

    let t0 = Instant::now();
    let mut engine = NativeQwen4Engine::load(&opts)?;
    let info = engine.info();
    eprintln!(
        "Native Qwen4 HIP ready in {:.1} ms (weights={:.1} MB, state={:.1} MB, ws={:.1} MB, graphs={})",
        t0.elapsed().as_secs_f64() * 1000.0,
        info.vram_weights_bytes as f64 / 1e6,
        info.vram_state_bytes as f64 / 1e6,
        info.vram_workspace_bytes as f64 / 1e6,
        info.graphs_enabled
    );

    if let Some(prompt) = once_prompt {
        let msgs = vec![("user".to_string(), prompt.to_string())];
        let max_prompt = engine.max_ctx().checked_sub(max_new).filter(|&n| n > 0).ok_or("max-tokens exceeds context window")?;
        let (toks, _) = engine.tok.encode_chat_no_think_bounded(&msgs, max_prompt)?;
        let res = engine.generate_greedy(&toks, max_new, None, None).map_err(|e| e.to_string())?;
        println!(
            "{}",
            serde_json::json!({
                "prompt_tokens": res.prompt_tokens,
                "gen_tokens": res.token_ids.len(),
                "finish_reason": res.finish_reason,
                "prompt_ms": res.prompt_ms,
                "decode_ms": res.decode_ms,
                "decode_tps": res.decode_tps,
                "mtp_drafted": res.mtp_drafted,
                "mtp_accepted": res.mtp_accepted,
                "token_ids": res.token_ids,
                "text": res.text,
            })
        );
        return Ok(ExitCode::SUCCESS);
    }

    STOP_FLAG.store(false, Ordering::SeqCst);
    unsafe {
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
    }
    let tok = Arc::clone(&engine.tok);
    let eng_ctx = engine.max_ctx();
    if !a.has("no-warmup") {
        match warm_voice_prefix(&mut engine, &tok, eng_ctx, &STOP_FLAG)? {
            WarmupOutcome::Warmed { prefix_tokens, gen_tokens, mtp_drafted, mtp_accepted, elapsed_ms } => {
                eprintln!(
                    "Native Qwen4 voice warmup done in {elapsed_ms:.1} ms (prefix={prefix_tokens} tok, gen={gen_tokens} tok, mtp={mtp_accepted}/{mtp_drafted})"
                );
            }
            WarmupOutcome::SkippedTooSmall => {
                eprintln!("Skipping voice prefix warmup: --ctx {eng_ctx} too small");
            }
            WarmupOutcome::ShuttingDown => return Ok(ExitCode::SUCCESS),
        }
    }

    if STOP_FLAG.load(Ordering::Acquire) {
        return Ok(ExitCode::SUCCESS);
    }

    let listener = TcpListener::bind(("127.0.0.1", port)).map_err(|e| format!("bind 127.0.0.1:{port}: {e}"))?;
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let state = Arc::new(ServerState::new(engine, tok, eng_ctx));
    println!("listening on http://127.0.0.1:{port}");

    let listen_fd = listener.as_raw_fd();
    let mut loop_err: Option<String> = None;
    while !STOP_FLAG.load(Ordering::Relaxed) {
        if state.is_fatal() {
            state.mark_fatal(&STOP_FLAG);
            break;
        }
        match poll_listener(listen_fd, 100) {
            PollState::Timeout => continue,
            PollState::Fatal(e) => {
                loop_err = Some(e);
                break;
            }
            PollState::Ready => {}
        }
        match listener.accept() {
            Ok((mut stream, _)) => {
                let _ = stream.set_nonblocking(false);
                if ACTIVE_CLIENTS.fetch_add(1, Ordering::AcqRel) >= MAX_CONCURRENT_CLIENTS {
                    ACTIVE_CLIENTS.fetch_sub(1, Ordering::AcqRel);
                    let _ = write_json_resp(&mut stream, 503, "Service Unavailable", br#"{"error":"busy"}"#, false);
                    continue;
                }
                let st = Arc::clone(&state);
                let spawned = std::thread::Builder::new().name("qwen4-client".into()).spawn(move || {
                    let _guard = ClientGuard;
                    handle_client(stream, st);
                });
                if spawned.is_err() {
                    ACTIVE_CLIENTS.fetch_sub(1, Ordering::AcqRel);
                }
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted | ErrorKind::ConnectionAborted | ErrorKind::ConnectionReset) => continue,
            Err(e) if matches!(e.raw_os_error(), Some(libc::EMFILE | libc::ENFILE | libc::ENOBUFS | libc::ENOMEM)) => {
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => {
                loop_err = Some(format!("accept failed: {e}"));
                break;
            }
        }
    }

    STOP_FLAG.store(true, Ordering::SeqCst);
    let drain_deadline = Instant::now() + SHUTDOWN_DRAIN_TIMEOUT;
    while ACTIVE_CLIENTS.load(Ordering::Acquire) > 0 && Instant::now() < drain_deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    if let Some(e) = loop_err {
        return Err(e);
    }
    if state.is_fatal() {
        return Ok(ExitCode::FAILURE);
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests;
