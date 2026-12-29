use super::*;
use crate::browse::overlay::{TrailState, TrailStep};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixListener;

#[test]
fn panel_ipc_round_trips_state_status_poll_trail_and_close() {
    let dir = std::env::temp_dir().join(format!("pertinax-panel-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("panel.sock");
    let listener = UnixListener::bind(&sock).unwrap();

    let srv = std::thread::spawn(move || {
        let mut seen = Vec::new();
        for _ in 0..6 {
            let (mut s, _) = listener.accept().unwrap();
            let mut line = String::new();
            BufReader::new(&s).read_line(&mut line).unwrap();
            let req: Value = serde_json::from_str(&line).unwrap();
            let cmd = req["cmd"].as_str().unwrap().to_string();
            let resp = match cmd.as_str() {
                "poll" => json!({"ok": true, "paused": true, "auto_paused": false, "stopped": false, "steer": "try issues"}),
                "prior_trail" => json!({"ok": true, "labels": ["Click \"Docs\""]}),
                _ => json!({"ok": true}),
            };
            seen.push(cmd);
            let mut out = serde_json::to_string(&resp).unwrap();
            out.push('\n');
            s.write_all(out.as_bytes()).unwrap();
        }
        seen
    });

    let state = OverlayState {
        steps: vec![TrailStep { label: "Fill Search".into(), state: TrailState::Pending }],
        active_index: 0,
        status: "planning".into(),
        llm_text: Some("checking".into()),
        steer_error: None,
        target_rect: None,
        target_ref: None,
        target_prob: None,
        run_id: None,
        task: None,
        viewport_h: None,
    };
    send_state_to(&sock, &state).unwrap();
    send_status_to(&sock, "thinking", Some("low margin"), Some("Click Docs")).unwrap();
    let p = poll_from(&sock).unwrap();
    assert!(p.paused && !p.stopped && p.steer.as_deref() == Some("try issues"));
    set_prior_trail_to(&sock, &["Click \"Docs\"".into()]);
    assert_eq!(read_prior_trail_from(&sock), vec!["Click \"Docs\"".to_string()]);
    close_on(&sock).unwrap();

    assert_eq!(srv.join().unwrap(), vec!["state", "status", "poll", "set_prior_trail", "prior_trail", "close"]);
    let _ = std::fs::remove_dir_all(&dir);
}
