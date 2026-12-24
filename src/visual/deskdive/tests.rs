use super::*;
use std::cell::Cell;
use std::rc::Rc;

const MOCK: &str = r#"while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  [ -z "$id" ] && continue
  case "$line" in
    *'"initialize"'*) r='{"protocolVersion":"2025-06-18","serverInfo":{"name":"mock"}}' ;;
    *'"tools/list"'*) r='{"tools":[{"name":"desktop_observe"},{"name":"desktop_goal"}]}' ;;
    *desktop_observe*) [ -n "$OBS_ERR" ] && { printf '{"jsonrpc":"2.0","id":%s,"error":%s}\n' "$id" "$OBS_ERR"; continue; }; r='{"content":[{"type":"text","text":"observed"}]}' ;;
    *desktop_goal*) [ -n "$CRASH_ON_GOAL" ] && exit 7; [ -n "$GOAL_ERR" ] && { printf '{"jsonrpc":"2.0","id":%s,"error":%s}\n' "$id" "$GOAL_ERR"; continue; }; r="$MOCK_GOAL" ;;
    *) r='{}' ;;
  esac
  printf '{"jsonrpc":"2.0","id":%s,"result":%s}\n' "$id" "$r"
done"#;

fn mock(goal: &str, crash_on_goal: bool) -> Result<RpcChild, ClientError> {
    let mut c = Command::new("sh");
    c.args(["-c", MOCK]).env("MOCK_GOAL", goal);
    if crash_on_goal {
        c.env("CRASH_ON_GOAL", "1");
    }
    RpcChild::spawn(c, MAX_LINE)
}

fn visual(goal: &'static str, spawns: Rc<Cell<usize>>) -> DeskDiveVisual {
    DeskDiveVisual::with_spawner(Box::new(move || {
        spawns.set(spawns.get() + 1);
        mock(goal, false)
    }))
}

fn req<'a>(reason: Reason, query: &'a str) -> VisualRequest<'a> {
    VisualRequest { reason, verb: Verb::Click, query: Some(query), within: None, expect: Some("Stroke added"), surfaces: &[], budget_ms: 2_000 }
}

fn erroring(var: &'static str, err: &'static str, spawns: Rc<Cell<usize>>) -> DeskDiveVisual {
    DeskDiveVisual::with_spawner(Box::new(move || {
        spawns.set(spawns.get() + 1);
        let mut c = Command::new("sh");
        c.args(["-c", MOCK]).env(var, err).env("MOCK_GOAL", "{}");
        RpcChild::spawn(c, MAX_LINE)
    }))
}

#[test]
fn rpc_busy_and_reviewing_map_without_retry() {
    for (var, err, status, confirm) in [
        ("GOAL_ERR", r#"{"code":-32002,"message":"Desktop busy"}"#, VisualStatus::Busy, false),
        ("GOAL_ERR", r#"{"code":-32001,"message":"reviewing"}"#, VisualStatus::Escalated, true),
        ("OBS_ERR", r#"{"code":-32002,"message":"Desktop busy"}"#, VisualStatus::Busy, false),
        ("OBS_ERR", r#"{"code":-32603,"message":"capture failed"}"#, VisualStatus::Unavailable, false),
    ] {
        let n = Rc::new(Cell::new(0));
        let out = erroring(var, err, n.clone()).attempt(&req(Reason::OpaqueSurface, "Drawing board"));
        assert_eq!((out.status, out.confirm_required, n.get()), (status, confirm, 1), "{var} {err}");
    }
}

#[test]
fn gate_details_are_preserved() {
    let r = json!({"structuredContent": {"status": "confirm_required", "gated_step": 0, "resume_after_confirm": 1, "steps": [{"timed_out": false}, {"timed_out": true}]}});
    let o = classify(&r, Instant::now());
    assert_eq!((o.confirm_required, o.gated_step, o.resume_after_confirm, o.timed_out_steps.as_slice()), (true, Some(0), Some(1), &[1u64][..]));
}

#[test]
fn guard_checks_within_expect_and_every_surface() {
    let n = Rc::new(Cell::new(0));
    let mut v = visual(r#"{"structuredContent":{"status":"completed"}}"#, n.clone());
    let surfaces = ["Drawing board".to_string(), "Erase all".to_string()];
    let base = req(Reason::OpaqueSurface, "Drawing board");
    for r in [
        VisualRequest { surfaces: &surfaces, ..req(Reason::OpaqueSurface, "Drawing board") },
        VisualRequest { within: Some("Delete account"), ..req(Reason::OpaqueSurface, "Drawing board") },
        VisualRequest { expect: Some("Payment sent"), ..req(Reason::OpaqueSurface, "Drawing board") },
        VisualRequest { within: Some("Remove member"), ..req(Reason::OpaqueSurface, "OK") },
        req(Reason::OpaqueSurface, "Approve"),
    ] {
        let out = v.attempt(&r);
        assert_eq!((out.status, out.confirm_required), (VisualStatus::Escalated, true));
    }
    assert_eq!(n.get(), 0);
    assert_eq!(v.attempt(&base).status, VisualStatus::Confirmed);
}

#[test]
fn live_display_and_symlinked_sockets_are_refused() {
    use std::os::unix::net::UnixListener;
    let dir = std::env::temp_dir().join(format!("pertinax-sway-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _a = UnixListener::bind(dir.join("sway.sock")).unwrap();
    let _b = UnixListener::bind(dir.join("cua.sock")).unwrap();
    let _c = UnixListener::bind(dir.join("wayland-0")).unwrap();
    std::os::unix::fs::symlink(dir.join("sway.sock"), dir.join("link.sock")).unwrap();
    let d = dir.to_string_lossy().into_owned();
    let env = |sway: &'static str, desktop: &'static str| {
        let d = d.clone();
        move |k: &str| match k {
            "PERTINAX_VISUAL_SWAY" => Some("1".to_string()),
            "SWAYSOCK" => Some(format!("{d}/{sway}")),
            "DESKDIVE_CUA_SOCKET" => Some(format!("{d}/cua.sock")),
            "PERTINAX_VISUAL_WAYLAND" | "WAYLAND_DISPLAY" => Some("wayland-0".to_string()),
            "XDG_CURRENT_DESKTOP" => Some(desktop.to_string()),
            "XDG_RUNTIME_DIR" => Some(d.clone()),
            _ => None,
        }
    };
    assert!(sway_env(env("sway.sock", "ubuntu:GNOME")).unwrap_err().contains("live desktop"));
    assert!(sway_env(env("link.sock", "sway")).unwrap_err().contains("not a live socket"));
    assert!(sway_env(env("sway.sock", "sway")).unwrap().is_some());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn happy_path_confirms_through_observe_and_goal() {
    let n = Rc::new(Cell::new(0));
    let mut v = visual(r#"{"structuredContent":{"status":"completed","steps_done":1}}"#, n.clone());
    assert_eq!(v.tools().unwrap(), vec!["desktop_observe", "desktop_goal"]);
    let out = v.attempt(&req(Reason::OpaqueSurface, "Drawing board"));
    assert_eq!((out.status, out.confirm_required), (VisualStatus::Confirmed, false));
    let again = v.attempt(&req(Reason::OpaqueSurface, "Drawing board"));
    assert_eq!(again.status, VisualStatus::Confirmed);
    assert_eq!(n.get(), 1, "child is reused while alive");
}

#[test]
fn deskdive_confirm_gate_passes_through_to_brain() {
    let n = Rc::new(Cell::new(0));
    let mut v = visual(r#"{"content":[{"type":"text","text":"{\"status\":\"confirm_required\",\"gated_step\":0}"}]}"#, n);
    let out = v.attempt(&req(Reason::OpaqueSurface, "Drawing board"));
    assert_eq!((out.status, out.confirm_required), (VisualStatus::Escalated, true));
}

#[test]
fn busy_gpu_lock_passes_through() {
    let n = Rc::new(Cell::new(0));
    let mut v = visual(r#"{"content":[{"type":"text","text":"GPU busy: another session holds the model lock"}],"isError":true}"#, n);
    assert_eq!(v.attempt(&req(Reason::OpaqueSurface, "Drawing board")).status, VisualStatus::Busy);
}

#[test]
fn confirm_steps_never_reach_deskdive() {
    let n = Rc::new(Cell::new(0));
    let mut v = visual(r#"{"structuredContent":{"status":"completed"}}"#, n.clone());
    for r in [req(Reason::ConfirmRequired, "Drawing board"), req(Reason::OpaqueSurface, "Erase all"), req(Reason::OpaqueSurface, "Card number")] {
        let out = v.attempt(&r);
        assert_eq!((out.status, out.confirm_required), (VisualStatus::Escalated, true));
    }
    let not_visual = v.attempt(&req(Reason::NoEffect, "Drawing board"));
    assert_eq!((not_visual.status, not_visual.confirm_required), (VisualStatus::Escalated, false));
    assert_eq!(n.get(), 0, "no child spawned for guarded steps");
}

#[test]
fn child_crash_before_goal_respawns_and_crash_during_goal_is_unavailable() {
    let n = Rc::new(Cell::new(0));
    let k = n.clone();
    let mut v = DeskDiveVisual::with_spawner(Box::new(move || {
        k.set(k.get() + 1);
        if k.get() == 1 {
            let mut c = Command::new("sh");
            c.args(["-c", "exit 3"]);
            return RpcChild::spawn(c, MAX_LINE);
        }
        mock(r#"{"structuredContent":{"status":"completed"}}"#, k.get() == 3)
    }));
    assert_eq!(v.attempt(&req(Reason::OpaqueSurface, "Drawing board")).status, VisualStatus::Confirmed);
    assert_eq!(n.get(), 2);
    v.child = None;
    assert_eq!(v.attempt(&req(Reason::OpaqueSurface, "Drawing board")).status, VisualStatus::Unavailable);
    assert_eq!(n.get(), 3, "no retry once the goal was sent");
    assert_eq!(v.attempt(&req(Reason::OpaqueSurface, "Drawing board")).status, VisualStatus::Confirmed);
}

#[test]
fn sway_gate_refuses_without_explicit_isolated_session() {
    assert_eq!(sway_env(|_| None), Ok(None));
    let only_flag = |k: &str| (k == "PERTINAX_VISUAL_SWAY").then(|| "1".to_string());
    assert!(sway_env(only_flag).unwrap_err().contains("SWAYSOCK"));
    let bogus = |k: &str| match k {
        "PERTINAX_VISUAL_SWAY" => Some("1".to_string()),
        "SWAYSOCK" | "DESKDIVE_CUA_SOCKET" => Some("/nonexistent/sock".to_string()),
        _ => None,
    };
    assert!(sway_env(bogus).unwrap_err().contains("not a live socket"));
    assert_eq!(sway_env(|k| (k == "PERTINAX_VISUAL_SWAY").then(|| "true".to_string())), Ok(None));
}

#[test]
fn child_env_drops_live_input_paths() {
    let env = SwayEnv { swaysock: "/r/sway.sock".into(), cua_socket: "/r/cua.sock".into(), wayland: "wayland-9".into(), home: Some("/s/h".into()) };
    unsafe { std::env::set_var("PERTINAX_SECRET_DDTEST", "x") };
    let c = command(&env, Path::new("deskdive"));
    unsafe { std::env::remove_var("PERTINAX_SECRET_DDTEST") };
    let envs: Vec<(String, Option<String>)> = c.get_envs().map(|(k, v)| (k.to_string_lossy().into(), v.map(|v| v.to_string_lossy().into()))).collect();
    for k in STRIPPED.iter().chain(&["PERTINAX_SECRET_DDTEST"]) {
        assert!(envs.contains(&(k.to_string(), None)), "{k} removed");
    }
    assert!(envs.contains(&("WAYLAND_DISPLAY".into(), Some("wayland-9".into()))));
    let args: Vec<_> = c.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
    assert_eq!(args, ["mcp", "--session", "wayland", "--headless"]);
}

#[test]
fn unknown_or_unverified_goal_escalates() {
    let t0 = Instant::now();
    let r = json!({"structuredContent": {"status": "applied_unverified"}});
    assert_eq!(classify(&r, t0).status, VisualStatus::Escalated);
    assert_eq!(classify(&json!({"content": []}), t0).status, VisualStatus::Escalated);
    let ok = classify(&json!({"structuredContent": {"status": "confirmed"}}), t0);
    assert_eq!((ok.status, ok.confirm_required), (VisualStatus::Confirmed, false));
}
