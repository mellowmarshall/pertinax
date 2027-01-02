use super::circuit::{HttpOptions, read_launcher_status_at};
use super::*;
use std::io::Read;
use std::net::TcpListener;
use std::os::unix::fs::symlink;

fn sample_req() -> FallbackRequest {
    FallbackRequest {
        utterance: "click save".into(),
        surface: "web".into(),
        url: None,
        tab: None,
        app: None,
        reason: "no_candidate".into(),
        candidates: Vec::new(),
        page_text: None,
    }
}

#[test]
fn launcher_failed_status_aborts_without_retry_wait_and_rejects_symlink_and_fifo() {
    let dir = std::env::temp_dir().join(format!("pertinax-llm-st-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let status = dir.join("voice-llm.status");
    std::fs::write(&status, "failed:GPU busy\n").unwrap();
    let link = dir.join("link.status");
    symlink(&status, &link).unwrap();
    assert!(read_launcher_status_at(&link).is_none());

    let fifo = dir.join("pipe.status");
    let c_fifo = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
    let rc = unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) };
    assert_eq!(rc, 0);
    let t_fifo = Instant::now();
    assert!(read_launcher_status_at(&fifo).is_none());
    assert!(t_fifo.elapsed() < Duration::from_millis(200));

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let opts = HttpOptions {
        request_timeout: Duration::from_secs(5),
        warmup_budget: Duration::from_secs(10),
        steady_budget: Duration::from_secs(1),
        cooldown: Duration::from_secs(15),
        status_path: Some(&status),
    };
    let t0 = Instant::now();
    let err = invoke_http_with_options(
        &format!("http://127.0.0.1:{port}/v1/chat/completions"),
        "local",
        &sample_req(),
        &opts,
    )
    .unwrap_err();
    assert!(err.contains("GPU busy"), "{err}");
    assert!(t0.elapsed() < Duration::from_millis(500));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn circuit_opens_after_connection_refused_and_halfopen_reopens_on_500() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let opts1 = HttpOptions {
        request_timeout: Duration::from_secs(2),
        warmup_budget: Duration::from_millis(120),
        steady_budget: Duration::from_millis(80),
        cooldown: Duration::from_secs(10),
        status_path: None,
    };
    let e1 = invoke_http_with_options(&url, "local", &sample_req(), &opts1).unwrap_err();
    assert!(e1.contains("connect local fallback"), "{e1}");
    let opts_long = HttpOptions {
        request_timeout: Duration::from_secs(2),
        warmup_budget: Duration::from_secs(10),
        steady_budget: Duration::from_millis(100),
        cooldown: Duration::from_secs(10),
        status_path: None,
    };
    let t0 = Instant::now();
    let e2 = invoke_http_with_options(&url, "local", &sample_req(), &opts_long).unwrap_err();
    assert!(e2.contains("Local LLM unavailable"), "{e2}");
    assert!(t0.elapsed() < Duration::from_millis(100));

    super::circuit::set_circuit(
        format!("127.0.0.1:{port}"),
        super::circuit::CircuitState::Open { until: Instant::now() },
    );
    let srv_listener = TcpListener::bind(("127.0.0.1", port)).unwrap();
    let srv = std::thread::spawn(move || {
        let (mut conn, _) = srv_listener.accept().unwrap();
        let _ = conn.set_read_timeout(Some(Duration::from_secs(2)));
        let mut buf = [0u8; 4096];
        let _ = conn.read(&mut buf);
        let resp = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4\r\nConnection: close\r\n\r\nboom";
        let _ = conn.write_all(resp.as_bytes());
    });
    let e3 = invoke_http_with_options(&url, "local", &sample_req(), &opts_long).unwrap_err();
    let _ = srv.join();
    assert!(e3.contains("500"), "{e3}");
    let e4 = invoke_http_with_options(&url, "local", &sample_req(), &opts_long).unwrap_err();
    assert!(e4.contains("Local LLM unavailable"), "{e4}");
}

#[test]
fn healthy_circuit_uses_full_request_timeout_above_steady_retry_budget() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let srv = std::thread::spawn(move || {
        let body = r#"{"choices":[{"message":{"content":"{\"steps\":[{\"verb\":\"press\",\"value\":\"Enter\"}],\"reply\":\"OK\"}"}}]}"#;
        let resp = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
        for slow in [false, true] {
            let (mut conn, _) = listener.accept().unwrap();
            let _ = conn.set_read_timeout(Some(Duration::from_secs(2)));
            let mut buf = [0u8; 4096];
            let _ = conn.read(&mut buf);
            if slow {
                std::thread::sleep(Duration::from_millis(180));
            }
            let _ = conn.write_all(resp.as_bytes());
        }
    });
    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let opts = HttpOptions {
        request_timeout: Duration::from_secs(2),
        warmup_budget: Duration::from_secs(2),
        steady_budget: Duration::from_millis(50),
        cooldown: Duration::from_secs(10),
        status_path: None,
    };
    let r1 = invoke_http_with_options(&url, "local", &sample_req(), &opts).unwrap();
    assert_eq!(r1.steps.len(), 1);
    let r2 = invoke_http_with_options(&url, "local", &sample_req(), &opts).unwrap();
    assert_eq!(r2.steps.len(), 1);
    let _ = srv.join();
}

#[test]
fn warmup_budget_covers_cold_native_model_load_above_request_timeout() {
    let opts = default_http_options(None);
    assert!(opts.warmup_budget >= Duration::from_secs(45));
    assert_eq!(opts.request_timeout, Duration::from_secs(25));
    assert_eq!(opts.steady_budget, Duration::from_secs(2));
}
