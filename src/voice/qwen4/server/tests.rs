use super::*;
use crate::voice::qwen4::engine::{GenError, GenerationResult};
use crate::voice::qwen4::http::{ChatBackend, ChatMsg, ChatReq, HttpReq, check_origin_and_host, is_loopback_host, is_loopback_origin, validate_chat_req};
use crate::voice::qwen4::tokenizer::Qwen4Tokenizer;
use std::collections::HashMap;
use std::io::{Cursor, Read};

struct TimeoutReader;

impl Read for TimeoutReader {
    fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
        Err(std::io::Error::new(ErrorKind::WouldBlock, "idle timeout"))
    }
}

fn test_tokenizer() -> Arc<Qwen4Tokenizer> {
    let mut id_to_token = Vec::new();
    let mut token_to_id = HashMap::new();
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::new();
    let mut byte_to_id = [0u32; 256];
    let mut bs = Vec::new();
    for b in 33u8..=126 {
        bs.push(b);
    }
    for b in 161u8..=172 {
        bs.push(b);
    }
    for b in 174u8..=255 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap();
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }
    for (i, ch) in byte_to_char.iter().enumerate() {
        let s = ch.to_string();
        id_to_token.push(s.clone());
        token_to_id.insert(s, i as i32);
        byte_to_id[i] = i as u32;
    }
    let mut add_sp = |name: &str| -> i32 {
        let id = id_to_token.len() as i32;
        id_to_token.push(name.into());
        token_to_id.insert(name.into(), id);
        id
    };
    let endoftext_id = add_sp("<|endoftext|>");
    let im_start_id = add_sp("<|im_start|>");
    let im_end_id = add_sp("<|im_end|>");
    let think_open_id = add_sp("<think>");
    let think_close_id = add_sp("</think>");

    let uniq = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("pertinax-srv-tok-{uniq}"));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tok.gguf");
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.extend_from_slice(&2u64.to_le_bytes());
    let write_str_arr = |out: &mut Vec<u8>, k: &str, items: &[String]| {
        out.extend_from_slice(&(k.len() as u64).to_le_bytes());
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for s in items {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
    };
    write_str_arr(&mut buf, "tokenizer.ggml.tokens", &id_to_token);
    write_str_arr(&mut buf, "tokenizer.ggml.merges", &[]);
    std::fs::write(&path, &buf).unwrap();
    let gguf = super::super::gguf::MappedGguf::open(&path).unwrap();
    let tok = Qwen4Tokenizer::from_gguf(&gguf).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!((tok.endoftext_id, tok.im_start_id, tok.im_end_id, tok.think_open_id, tok.think_close_id), (endoftext_id, im_start_id, im_end_id, think_open_id, think_close_id));
    Arc::new(tok)
}

enum MockMode {
    OkStop,
    OkLength,
    ShuttingDown,
    HipErr { reset_ok: bool, gate: Option<(std::sync::mpsc::SyncSender<()>, std::sync::mpsc::Receiver<()>)> },
    Panic,
}

struct MockBackend {
    mode: MockMode,
    calls: Arc<AtomicUsize>,
    resets: usize,
}

impl ChatBackend for MockBackend {
    fn generate_greedy(
        &mut self,
        prompt_tokens: &[i32],
        _max_new: usize,
        _pin_sys_len: Option<usize>,
        _stop_flag: Option<&AtomicBool>,
    ) -> Result<GenerationResult, GenError> {
        self.calls.fetch_add(1, Ordering::AcqRel);
        match self.mode {
            MockMode::OkStop => Ok(GenerationResult {
                text: "ok".into(),
                token_ids: vec![1, 2],
                finish_reason: "stop",
                prompt_tokens: prompt_tokens.len(),
                cached_tokens: 0,
                prompt_ms: 1.0,
                decode_ms: 2.0,
                decode_tps: 500.0,
                mtp_drafted: 0,
                mtp_accepted: 0,
            }),
            MockMode::OkLength => Ok(GenerationResult {
                text: "cut".into(),
                token_ids: vec![1],
                finish_reason: "length",
                prompt_tokens: prompt_tokens.len(),
                cached_tokens: 0,
                prompt_ms: 1.0,
                decode_ms: 2.0,
                decode_tps: 500.0,
                mtp_drafted: 0,
                mtp_accepted: 0,
            }),
            MockMode::ShuttingDown => Err(GenError::ShuttingDown),
            MockMode::HipErr { ref gate, .. } => {
                if let Some((entered_tx, release_rx)) = gate {
                    let _ = entered_tx.send(());
                    let _ = release_rx.recv_timeout(Duration::from_secs(2));
                }
                Err(GenError::Hip("gpu fault".into()))
            }
            MockMode::Panic => panic!("simulated panic"),
        }
    }

    fn reset_after_error(&mut self) -> Result<(), String> {
        self.resets += 1;
        match self.mode {
            MockMode::HipErr { reset_ok: false, .. } => Err("reset failed".into()),
            _ => Ok(()),
        }
    }
}

#[test]
fn http_parser_validates_headers_host_origin_and_idle_close() {
    let raw = b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:18082\r\nOrigin: http://localhost:3000\r\nContent-Length: 2\r\n\r\n{}";
    let mut cur = Cursor::new(&raw[..]);
    let mut left = Vec::new();
    let req = read_http_req(&mut cur, &mut left).unwrap().unwrap();
    assert_eq!((req.method.as_str(), req.path.as_str(), req.keep_alive), ("POST", "/v1/chat/completions", true));
    assert_eq!(req.body, b"{}");
    assert!(check_origin_and_host(&req).is_ok());

    let raw10 = b"GET /health HTTP/1.0\r\n\r\n";
    let req10 = read_http_req(&mut Cursor::new(&raw10[..]), &mut Vec::new()).unwrap().unwrap();
    assert!(!req10.keep_alive);

    for bad in [
        &b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: +2\r\n\r\n{}"[..],
        &b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\n{}"[..],
        &b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"[..],
        &b"GET /health HTTP/1.1\r\nHost: localhost\r\nHost: 127.0.0.1\r\n\r\n"[..],
    ] {
        assert!(read_http_req(&mut Cursor::new(bad), &mut Vec::new()).is_err());
    }
    assert!(read_http_req(&mut TimeoutReader, &mut Vec::new()).unwrap().is_none());

    assert!(is_loopback_host("127.0.0.1:18082") && is_loopback_host("LOCALHOST") && is_loopback_host("[::1]:8080"));
    assert!(!is_loopback_host("evil.example") && !is_loopback_host("127.0.0.1:99999"));
    assert!(is_loopback_origin("http://127.0.0.1:5173") && is_loopback_origin("https://localhost"));
    assert!(!is_loopback_origin("https://evil.example") && !is_loopback_origin("http://127.0.0.1@evil.example") && !is_loopback_origin("日本語"));
}

#[test]
fn chat_validation_and_cli_args_reject_invalid_values() {
    for role in ["system", "developer", "user", "assistant", "tool"] {
        let req = ChatReq { model: None, messages: vec![ChatMsg { role: role.into(), content: "hi".into() }], max_tokens: 16 };
        assert!(validate_chat_req(&req));
    }
    for bad_role in ["", "admin", "function"] {
        let req = ChatReq { model: None, messages: vec![ChatMsg { role: bad_role.into(), content: "hi".into() }], max_tokens: 16 };
        assert!(!validate_chat_req(&req));
    }
    let too_big = ChatReq { model: None, messages: vec![ChatMsg { role: "user".into(), content: "あ".repeat(32_769) }], max_tokens: 16 };
    assert!(!validate_chat_req(&too_big));

    let bad_ctx = Args::parse(&["--ctx".into(), "4096".into()]);
    assert!(parse_ctx_arg(&bad_ctx).is_err());
    let nan_ctx = Args::parse(&["--ctx".into(), "abc".into()]);
    assert!(parse_ctx_arg(&nan_ctx).is_err());
    let missing_ctx = Args::parse(&["--ctx".into()]);
    assert!(parse_ctx_arg(&missing_ctx).is_err());
    let bad_port = Args::parse(&["--port".into(), "0".into()]);
    assert!(parse_port_arg(&bad_port).is_err());
    let missing_port = Args::parse(&["--port".into()]);
    assert!(parse_port_arg(&missing_port).is_err());
    let bad_mt = Args::parse(&["--max-tokens".into(), "0".into()]);
    assert!(parse_max_tokens_arg(&bad_mt).is_err());
    let missing_mt = Args::parse(&["--max-tokens".into()]);
    assert!(parse_max_tokens_arg(&missing_mt).is_err());
}

#[test]
fn dispatch_handles_finish_reason_origin_context_and_fatal_hip_recovery() {
    let tok = test_tokenizer();
    let stop = AtomicBool::new(false);
    let st = ServerState::new(MockBackend { mode: MockMode::OkLength, calls: Arc::new(AtomicUsize::new(0)), resets: 0 }, Arc::clone(&tok), 128);

    let evil = HttpReq {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        body: br#"{"messages":[{"role":"user","content":"hi"}]}"#.to_vec(),
        keep_alive: false,
        host: Some("127.0.0.1:18082".into()),
        origin: Some("https://evil.example".into()),
    };
    assert_eq!(dispatch(&st, &evil, &stop).0, 403);

    let utf8_origin = HttpReq { origin: Some("日本語".into()), ..evil };
    assert_eq!(dispatch(&st, &utf8_origin, &stop).0, 403);

    let over = HttpReq {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        body: serde_json::to_vec(&serde_json::json!({"messages":[{"role":"user","content":"x".repeat(200)}],"max_tokens":16})).unwrap(),
        keep_alive: false,
        host: None,
        origin: None,
    };
    assert_eq!(dispatch(&st, &over, &stop).0, 400);

    let ok_req = HttpReq {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        body: br#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":4}"#.to_vec(),
        keep_alive: false,
        host: None,
        origin: None,
    };
    let (code, _, body) = dispatch(&st, &ok_req, &stop);
    assert_eq!(code, 200);
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "length");

    let st_stop = ServerState::new(MockBackend { mode: MockMode::OkStop, calls: Arc::new(AtomicUsize::new(0)), resets: 0 }, Arc::clone(&tok), 128);
    let (code_s, _, body_s) = dispatch(&st_stop, &ok_req, &stop);
    assert_eq!(code_s, 200);
    let vs: serde_json::Value = serde_json::from_slice(&body_s).unwrap();
    assert_eq!(vs["choices"][0]["finish_reason"], "stop");

    let st_sd = ServerState::new(MockBackend { mode: MockMode::ShuttingDown, calls: Arc::new(AtomicUsize::new(0)), resets: 0 }, Arc::clone(&tok), 128);
    assert_eq!(dispatch(&st_sd, &ok_req, &stop).0, 503);

    let health = HttpReq { method: "GET".into(), path: "/health".into(), body: vec![], keep_alive: false, host: None, origin: None };
    let st_err = ServerState::new(
        MockBackend { mode: MockMode::HipErr { reset_ok: true, gate: None }, calls: Arc::new(AtomicUsize::new(0)), resets: 0 },
        Arc::clone(&tok),
        256,
    );
    assert_eq!(dispatch(&st_err, &ok_req, &stop).0, 503);
    assert_eq!(dispatch(&st_err, &health, &stop).0, 200);
    assert!(!stop.load(Ordering::Acquire));
    assert_eq!(dispatch(&st_err, &ok_req, &stop).0, 503);
    assert!(stop.load(Ordering::Acquire));
    assert_eq!(dispatch(&st_err, &health, &stop).0, 503);

    let stop_rf = Arc::new(AtomicBool::new(false));
    let q_calls = Arc::new(AtomicUsize::new(0));
    let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel::<()>(1);
    let (release_tx, release_rx) = std::sync::mpsc::sync_channel::<()>(1);
    let st_rf = Arc::new(ServerState::new(
        MockBackend { mode: MockMode::HipErr { reset_ok: false, gate: Some((entered_tx, release_rx)) }, calls: Arc::clone(&q_calls), resets: 0 },
        Arc::clone(&tok),
        256,
    ));
    let st_rf_bg = Arc::clone(&st_rf);
    let stop_rf_bg = Arc::clone(&stop_rf);
    let req_bg = HttpReq {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        body: ok_req.body.clone(),
        keep_alive: false,
        host: None,
        origin: None,
    };
    let h1 = std::thread::spawn(move || dispatch(&st_rf_bg, &req_bg, &stop_rf_bg).0);
    entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    let st_rf_q = Arc::clone(&st_rf);
    let stop_rf_q = Arc::clone(&stop_rf);
    let req_q = HttpReq {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        body: ok_req.body.clone(),
        keep_alive: false,
        host: None,
        origin: None,
    };
    let h2 = std::thread::spawn(move || dispatch(&st_rf_q, &req_q, &stop_rf_q));
    let wait_deadline = std::time::Instant::now() + Duration::from_secs(2);
    while st_rf.lock_waiters() < 1 {
        assert!(
            std::time::Instant::now() < wait_deadline,
            "second request never reached engine lock before release"
        );
        std::thread::yield_now();
    }
    release_tx.send(()).unwrap();
    let (c1, (c2, _, body2)) = (h1.join().unwrap(), h2.join().unwrap());
    assert_eq!((c1, c2), (503, 503));
    assert!(
        String::from_utf8_lossy(&body2).contains("engine_fatal"),
        "queued request body: {}",
        String::from_utf8_lossy(&body2)
    );
    assert_eq!(q_calls.load(Ordering::Acquire), 1);
    assert!(stop_rf.load(Ordering::Acquire));
    assert_eq!(dispatch(&st_rf, &health, &stop_rf).0, 503);

    let stop2 = AtomicBool::new(false);
    let st_panic = ServerState::new(MockBackend { mode: MockMode::Panic, calls: Arc::new(AtomicUsize::new(0)), resets: 0 }, Arc::clone(&tok), 256);
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = dispatch(&st_panic, &ok_req, &stop2);
    }));
    assert_eq!(dispatch(&st_panic, &health, &stop2).0, 503);
}

#[derive(Default)]
struct CaptureBackend {
    saved_prefix: Vec<i32>,
    last_max_new: usize,
}

impl ChatBackend for CaptureBackend {
    fn generate_greedy(
        &mut self,
        prompt_tokens: &[i32],
        max_new: usize,
        pin_sys_len: Option<usize>,
        stop_flag: Option<&AtomicBool>,
    ) -> Result<GenerationResult, GenError> {
        if stop_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
            return Err(GenError::ShuttingDown);
        }
        let cached = if !self.saved_prefix.is_empty()
            && prompt_tokens.len() > self.saved_prefix.len()
            && prompt_tokens[..self.saved_prefix.len()] == self.saved_prefix[..]
        {
            self.saved_prefix.len()
        } else {
            if let Some(plen) = pin_sys_len
                && plen > 16
                && plen < prompt_tokens.len()
            {
                self.saved_prefix = prompt_tokens[..plen].to_vec();
            }
            0
        };
        self.last_max_new = max_new;
        Ok(GenerationResult {
            text: r#"{"steps":[],"reply":"ok"}"#.into(),
            token_ids: vec![1; max_new.min(10)],
            finish_reason: "length",
            prompt_tokens: prompt_tokens.len(),
            cached_tokens: cached,
            prompt_ms: 1.0,
            decode_ms: 2.0,
            decode_tps: 500.0,
            mtp_drafted: 6,
            mtp_accepted: 4,
        })
    }

    fn reset_after_error(&mut self) -> Result<(), String> {
        self.saved_prefix.clear();
        Ok(())
    }
}

#[test]
fn warm_voice_prefix_matches_fallback_http_prefix_and_handles_edge_cases() {
    const { assert!(WARMUP_MAX_TOKENS >= 9) };
    let tok = test_tokenizer();
    let stop = AtomicBool::new(false);
    let mut cap = CaptureBackend::default();

    let out = warm_voice_prefix(&mut cap, &tok, 1536, &stop).unwrap();
    let expected_prefix = match out {
        WarmupOutcome::Warmed { prefix_tokens, gen_tokens, mtp_drafted, mtp_accepted, .. } => {
            assert!(prefix_tokens > 16);
            assert_eq!(gen_tokens, WARMUP_MAX_TOKENS);
            assert_eq!((mtp_drafted, mtp_accepted), (6, 4));
            prefix_tokens
        }
        other => panic!("expected Warmed, got {other:?}"),
    };
    assert_eq!(cap.last_max_new, WARMUP_MAX_TOKENS);
    assert_eq!(cap.saved_prefix.len(), expected_prefix);

    let fb_req = crate::voice::fallback::FallbackRequest {
        utterance: "open pricing".into(),
        surface: "web".into(),
        url: Some("https://example.com".into()),
        tab: Some("1".into()),
        app: None,
        reason: "no_candidate".into(),
        candidates: vec![serde_json::json!({"id": "e9", "role": "link", "name": "Pricing"})],
        page_text: None,
    };
    let fb_body = crate::voice::fallback_http::chat_request_body("Qwen4", &fb_req);
    let st = ServerState::new(cap, Arc::clone(&tok), 1536);
    let http_req = HttpReq {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        body: fb_body,
        keep_alive: false,
        host: Some("127.0.0.1:18082".into()),
        origin: None,
    };
    let (code, _, resp_body) = dispatch(&st, &http_req, &stop);
    assert_eq!(code, 200);
    let v: serde_json::Value = serde_json::from_slice(&resp_body).unwrap();
    assert_eq!(v["timings"]["cache_n"].as_u64(), Some(expected_prefix as u64));

    let mut small_cap = CaptureBackend::default();
    assert_eq!(warm_voice_prefix(&mut small_cap, &tok, 128, &stop).unwrap(), WarmupOutcome::SkippedTooSmall);
    assert!(small_cap.saved_prefix.is_empty());

    let stop_now = AtomicBool::new(true);
    assert_eq!(warm_voice_prefix(&mut small_cap, &tok, 1536, &stop_now).unwrap(), WarmupOutcome::ShuttingDown);

    let mut err_backend = MockBackend { mode: MockMode::HipErr { reset_ok: true, gate: None }, calls: Arc::new(AtomicUsize::new(0)), resets: 0 };
    assert!(warm_voice_prefix(&mut err_backend, &tok, 1536, &stop).unwrap_err().contains("voice prefix warmup failed"));
}
