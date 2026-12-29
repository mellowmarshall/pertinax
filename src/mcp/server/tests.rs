use super::*;

fn server(policy: Option<Vec<String>>) -> (Server, std::path::PathBuf) {
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let root = std::env::temp_dir().join(format!("pertinax-mcp-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    (Server::new(Ledger::open(&root).unwrap(), policy), root)
}

#[test]
fn initialize_list_unknown_and_missing_method() {
    let (mut s, root) = server(None);
    let init = s.handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}"#).unwrap();
    assert_eq!(init["result"]["serverInfo"]["name"], "pertinax");
    assert!(s.handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).is_none());
    let list = s.handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#).unwrap();
    assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 6);
    assert_eq!(s.handle_line(r#"{"jsonrpc":"2.0","id":3,"method":"nope"}"#).unwrap()["error"]["code"], -32601);
    assert_eq!(s.handle_line(r#"{"jsonrpc":"2.0","id":4}"#).unwrap()["error"]["code"], -32600);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn oversize_lines_rejected_without_killing_the_loop() {
    let (mut s, root) = server(None);
    let input = format!("{}\n{}\n", "x".repeat(MAX_LINE + 10), r#"{"jsonrpc":"2.0","id":9,"method":"ping"}"#);
    let mut out = Vec::new();
    s.serve(input.as_bytes(), &mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(text.contains("request line too large") && text.contains(r#""id":9"#), "{text}");
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn policy_intersects_and_defaults_to_shadow() {
    let args = json!({"url": "http://127.0.0.1:1/", "auto_accept": true, "allow_origins": ["http://127.0.0.1:1", "https://evil.test"], "steps": []});
    let (s, root) = server(None);
    let p = s.plan(&args).unwrap();
    assert!(!p.auto_accept);
    let (s2, root2) = server(Some(vec!["HTTP://127.0.0.1:1/".into()]));
    let p = s2.plan(&args).unwrap();
    assert!(p.auto_accept);
    assert_eq!(p.allow_origins, vec!["http://127.0.0.1:1"]);
    let many = json!({"url": "http://x/", "steps": vec![json!({"verb": "wait"}); MAX_STEPS + 1]});
    assert!(s2.plan(&many).is_err());
    let _ = std::fs::remove_dir_all(root);
    let _ = std::fs::remove_dir_all(root2);
}

#[test]
fn feedback_validates_and_records() {
    let (mut s, root) = server(None);
    let call = |label: &str, run: &str| format!(r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"web_feedback","arguments":{{"run_id":"{run}","step_index":0,"label":"{label}","correct_ref":"e5"}}}}}}"#);
    assert_eq!(s.handle_line(&call("meh", "r")).unwrap()["result"]["isError"], true);
    assert_eq!(s.handle_line(&call("correct", " ")).unwrap()["result"]["isError"], true);
    assert_eq!(s.handle_line(&call("correct", "r1")).unwrap()["result"]["structuredContent"]["recorded"], true);
    assert!(std::fs::read_to_string(&s.ledger.path).unwrap().contains(r#""kind":"feedback""#));
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn wildcard_policy_and_default_auto_accept() {
    let (s, root) = server(Some(vec!["*".into()]));
    let p = s.plan_with_default(&json!({"url": "https://mail.google.com/", "steps": []}), true).unwrap();
    assert!(p.auto_accept && p.allow_origins == vec!["*"]);
    let p2 = s.plan_with_default(&json!({"url": "https://mail.google.com/", "auto_accept": false, "steps": []}), true).unwrap();
    assert!(!p2.auto_accept);
    let (s3, root3) = server(Some(vec!["https://*".into()]));
    let p3 = s3.plan_with_default(&json!({"url": "https://example.com/", "auto_accept": true, "allow_origins": ["https://a.test", "http://b.test"], "steps": []}), false).unwrap();
    assert!(p3.auto_accept && p3.allow_origins == vec!["https://a.test"]);
    let (s4, root4) = server(None);
    let p4 = s4.plan_with_default(&json!({"url": "https://example.com/", "steps": []}), true).unwrap();
    assert!(!p4.auto_accept);
    let _ = std::fs::remove_dir_all(root);
    let _ = std::fs::remove_dir_all(root3);
    let _ = std::fs::remove_dir_all(root4);
}

#[test]
fn web_overlay_accepts_planning_goal_and_optional_tab() {
    let (mut s, root) = server(None);
    let ok = s.handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"web_overlay","arguments":{"state":"planning","goal":"Check page","upcoming":["Open"]}}}"#).unwrap();
    assert!(ok["result"]["content"][0]["text"].as_str().unwrap().contains("native panel is unavailable"), "{ok}");
    let bad = s.handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"web_overlay","arguments":{"state":"bogus"}}}"#).unwrap();
    assert!(bad["result"]["content"][0]["text"].as_str().unwrap().contains("invalid state"), "{bad}");
    let fail = s.handle_line(r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"web_overlay","arguments":{"state":"failed","failed_tasks":["Complete checkout"]}}}"#).unwrap();
    assert!(!fail["result"]["content"][0]["text"].as_str().unwrap().contains("invalid state"), "{fail}");
    let p = s.plan(&json!({"url": "https://a.test/", "failed_tasks": ["Complete checkout"], "steps": []})).unwrap();
    assert_eq!(p.failed_tasks, vec!["Complete checkout"]);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn explicit_foreground_false_and_overlay_false_override_env() {
    let (s, root) = server(Some(vec!["*".into()]));
    unsafe {
        std::env::set_var("PERTINAX_FOREGROUND", "1");
        std::env::set_var("PERTINAX_OVERLAY", "1");
    }
    let p_bg = s.plan_with_default(&json!({"url": "https://a.test/", "foreground": false, "steps": []}), true).unwrap();
    let p_no_ov = s.plan_with_default(&json!({"url": "https://a.test/", "foreground": true, "overlay": false, "steps": []}), true).unwrap();
    let p_def = s.plan_with_default(&json!({"url": "https://a.test/", "steps": []}), true).unwrap();
    unsafe {
        std::env::remove_var("PERTINAX_FOREGROUND");
        std::env::remove_var("PERTINAX_OVERLAY");
    }
    assert!(!p_bg.foreground && !p_bg.overlay);
    assert!(p_no_ov.foreground && !p_no_ov.overlay);
    assert!(p_def.foreground && p_def.overlay);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn stop_locks_out_followup_calls_and_dismiss_prevents_respawn() {
    let (mut s, root) = server(Some(vec!["*".into()]));
    {
        let _g = crate::browse::overlay::latch::TestLatchGuard::stopped();
        let r_ov = s.handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"web_overlay","arguments":{"state":"thinking","tab":"t1"}}}"#).unwrap();
        assert_eq!(r_ov["result"]["isError"], true);
        assert!(r_ov["result"]["content"][0]["text"].as_str().unwrap().contains("Stopped by user"));
    }
    let r_run = s.handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"computer_run","arguments":{"tab":"t1","steps":[{"verb":"wait","value":"10"}]}}}"#).unwrap();
    assert_eq!(r_run["result"]["isError"], true);
    let r_obs = s.handle_line(r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"computer_observe","arguments":{"tab":"t1"}}}"#).unwrap();
    assert_eq!(r_obs["result"]["isError"], true);
    let r_clear = s.handle_line(r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"web_overlay","arguments":{"state":"clear"}}}"#).unwrap();
    assert_eq!(r_clear["result"]["structuredContent"]["ok"], true);
    let r_close = s.handle_line(r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"computer_run","arguments":{"tab":"t1","steps":[],"close_tab":true}}}"#).unwrap();
    assert_eq!(r_close["result"]["structuredContent"]["stopped"], true);

    let (mut s2, root2) = server(Some(vec!["*".into()]));
    let _gd = crate::browse::overlay::latch::TestLatchGuard::dismissed();
    let r_dis = s2.handle_line(r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"web_overlay","arguments":{"state":"thinking","text":"still going"}}}"#).unwrap();
    assert_eq!(r_dis["result"]["structuredContent"]["dismissed"], true);
    let _ = std::fs::remove_dir_all(root);
    let _ = std::fs::remove_dir_all(root2);
}

#[test]
fn can_reexec_blocks_on_active_stop_state() {
    let (mut s, root) = server(Some(vec!["*".into()]));
    assert!(s.can_reexec());
    s.owned_tabs.insert("t1".into());
    assert!(!s.can_reexec());
    s.owned_tabs.clear();
    s.stopped_tabs.insert("t1".into());
    assert!(!s.can_reexec());
    s.stopped_tabs.clear();
    s.stopped_until = Some(Instant::now() + std::time::Duration::from_secs(10));
    assert!(!s.can_reexec());
    s.stopped_until = Some(Instant::now() - std::time::Duration::from_secs(1));
    assert!(s.can_reexec());
    {
        let _g = crate::browse::overlay::latch::TestLatchGuard::stopped();
        assert!(!s.can_reexec());
    }
    {
        let _g = crate::browse::overlay::latch::TestLatchGuard::dismissed();
        assert!(!s.can_reexec());
    }
    let _ = std::fs::remove_dir_all(root);
}
