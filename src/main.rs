mod args;
mod bench;
mod bench_suite;
mod browse;
mod bundle;
mod desktop;
mod dom;
mod framing;
mod grammar;
mod handoff;
mod ledger;
mod mcp;
mod pick;
mod rsi;
mod run;
mod safety;
mod stdio_rpc;
mod visual;
mod voice;

use args::{Args, print_json};
use browse::act;
use browse::client::BrowseClient;
use grammar::step::{Plan, TargetSpec, Verb};
use handoff::packet::NoHint;
use ledger::writer::{Ledger, default_root};
use pick::policy::Policy;
use pick::wire::connect_picker;
use run::engine::Engine;
use std::process::ExitCode;

const USAGE: &str = "usage:
  pertinax mcp
  pertinax snapshot <url> [--query TEXT] [--verb VERB] [--within TEXT]
  pertinax run <plan.toml|plan.json> [--auto-accept] [--allow ORIGIN]... [--keep-tab] [--retries N] [--overlay] [--foreground] [--brain-summary TEXT] [--overlay-hold MS]
  pertinax overlay [tab] [--state planning|thinking|active|listening|paused|done|confirm|stopped|visual|clear] [--text TEXT] [--step LABEL]
  pertinax overlay --open <url> [--foreground] [--state planning] [--text TEXT] [--step LABEL]
  pertinax voice [--stdin | --once TEXT] [--no-panel] [--background] [--close-owned] [--allow ORIGIN]... [--fallback-url URL] [--fallback-cmd CMD] [--stt-bin PATH] [--stt-lib PATH] [--stt-model PATH] [--threads N] [--silence-ms MS]
  pertinax picker-serve [--sock PATH] [--bundle DIR] [--model-dir DIR] [--hip-lib PATH] [--no-graphs] [--no-warmup] [--ignore-kfd-cap]
  pertinax llm-serve [--model PATH] [--hip-lib PATH] [--port N] [--ctx N] [--no-graphs] [--no-mtp] [--no-warmup] [--ignore-kfd-cap] [--once PROMPT] [--max-tokens N]
  pertinax bench <url> [--iterations N] [--query TEXT]
  pertinax bench-suite --dir DIR [--shadow] [--auto-accept] [--lexical]
  pertinax visual-check
  pertinax rsi ... | pertinax bundle ...   (see `pertinax rsi` / `pertinax bundle`)";

fn open_ledger() -> Result<Ledger, ExitCode> {
    let Some(root) = default_root() else {
        eprintln!("pertinax: set PERTINAX_LEDGER_DIR, XDG_STATE_HOME or HOME for the ledger");
        return Err(ExitCode::from(2));
    };
    Ledger::open(&root).map_err(|e| {
        eprintln!("pertinax: {e}");
        ExitCode::from(2)
    })
}

fn verb_from(s: &str) -> Option<Verb> {
    serde_json::from_value(serde_json::Value::String(s.to_string())).ok()
}

fn cmd_mcp() -> ExitCode {
    let replay = mcp::take_replay_line();
    let ledger = match open_ledger() {
        Ok(l) => l,
        Err(c) => return c,
    };
    let stdin = std::io::stdin();
    let mut reader = std::io::BufReader::new(stdin.lock());
    match mcp::server::Server::new(ledger, mcp::server::policy_from_env()).serve_stdio(&mut reader, std::io::stdout(), replay) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("pertinax mcp: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_snapshot(a: &Args) -> Result<(), String> {
    let url = a.positional.first().ok_or(USAGE)?;
    let mut client = BrowseClient::spawn().map_err(|e| e.to_string())?;
    let (tab, _) = act::tabs::open_tab(&mut client, url, &[])?;
    let res = act::snapshot(&mut client, &tab);
    act::tabs::close_tab(&mut client, &tab);
    let (snap, _) = res?;
    let verb = a.get("verb").and_then(verb_from).unwrap_or(Verb::Click);
    let cands = a.get("query").map(|q| {
        let t = TargetSpec::Query { text: q.to_string(), role: None, within: a.get("within").map(String::from) };
        dom::candidates::prune(&snap, verb, &t).iter().map(|c| format!("{} {:.3} {}", c.id, c.lexical, c.serialized())).collect::<Vec<_>>()
    });
    print_json(&serde_json::json!({
        "elements": snap.elements.iter().map(|e| serde_json::json!({"ref": e.ref_id, "role": e.role, "name": e.name, "ancestor": e.ancestor, "state": e.state, "value": e.value})).collect::<Vec<_>>(),
        "candidates": cands,
    }));
    Ok(())
}

fn cmd_run(a: &Args) -> Result<ExitCode, String> {
    let path = a.positional.first().ok_or(USAGE)?;
    let src = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut plan = Plan::parse(&src, path.ends_with(".toml"))?;
    plan.auto_accept |= a.has("auto-accept") || std::env::var("PERTINAX_DEFAULT_AUTO_ACCEPT").ok().as_deref() == Some("1");
    plan.allow_origins.extend(a.all("allow"));
    if plan.allow_origins.is_empty() && let Some(env_allow) = mcp::server::policy_from_env() {
        plan.allow_origins = env_allow;
    }
    if let Some(n) = a.get("retries") {
        plan.max_retries = n.parse::<u8>().map_err(|_| "invalid --retries".to_string())?.min(3);
    }
    plan.overlay |= a.has("overlay") || std::env::var("PERTINAX_OVERLAY").ok().as_deref() == Some("1");
    plan.foreground |= a.has("foreground") || std::env::var("PERTINAX_FOREGROUND").ok().as_deref() == Some("1");
    if let Some(bs) = a.get("brain-summary") {
        plan.brain_summary = Some(bs.to_string());
    }
    if let Some(ms) = a.get("overlay-hold") {
        plan.overlay_hold_ms = Some(ms.parse::<u64>().map_err(|_| "invalid --overlay-hold".to_string())?.min(10_000));
    }
    let mut ledger = match open_ledger() {
        Ok(l) => l,
        Err(code) => return Ok(code),
    };
    let needs_web = run::engine::surface::plan_needs_web(&plan);
    let mut client = if needs_web { Some(BrowseClient::spawn().map_err(|e| e.to_string())?) } else { None };
    let mut null_driver = run::engine::surface::NullDriver;
    let policy = Policy::active();
    let mut picker = connect_picker(&policy.picker_mode);
    let mut visual = visual::tier_from_env();
    let desktop = desktop::gnome::GnomeDesktop::from_env();
    let report = {
        let driver: &mut dyn act::Driver = match client.as_mut() {
            Some(c) => c,
            None => &mut null_driver,
        };
        let mut engine = Engine::new(driver, picker.as_mut(), &NoHint, Some(&mut ledger), policy);
        let prefs = browse::overlay::prefs::load();
        engine.full_auto = prefs.full_auto;
        engine.natural_input = prefs.input_mode == browse::overlay::prefs::InputMode::Natural;
        engine.visual = visual.as_mut().map(|v| v as &mut dyn visual::VisualTier);
        engine.desktop = desktop;
        engine.run(&plan)
    };
    if !a.has("keep-tab") && plan.tab.is_none() && let Some(t) = &report.tab && let Some(c) = client.as_mut() {
        act::tabs::close_tab(c, t);
    }
    print_json(&report);
    Ok(match (&report.error, report.halted_at) {
        (Some(_), _) => ExitCode::FAILURE,
        (None, Some(_)) => ExitCode::from(3),
        (None, None) => ExitCode::SUCCESS,
    })
}

fn cmd_overlay(a: &Args) -> Result<(), String> {
    let state = a.get("state").unwrap_or("thinking");
    if !mcp::schema::OVERLAY_STATES.contains(&state) {
        return Err(format!("invalid --state `{state}`; use {}", mcp::schema::OVERLAY_STATES.join(", ")));
    }
    if a.get("open").is_none() && browse::overlay::panel::enabled() {
        let ok = if state == "clear" {
            browse::overlay::panel::close()
        } else {
            browse::overlay::panel::send_status(state, a.get("text"), a.get("step"))
        };
        if ok || a.positional.is_empty() {
            print_json(&serde_json::json!({"ok": ok, "panel": true, "state": state}));
            return if ok { Ok(()) } else { Err("persistent panel unavailable".into()) };
        }
    }
    let mut client = BrowseClient::spawn().map_err(|e| e.to_string())?;
    let (tab, opened_url) = if let Some(url) = a.get("open") {
        let fg = a.has("foreground");
        if browse::overlay::panel::enabled() {
            let _ = browse::overlay::panel::send_status(state, a.get("text"), a.get("step"));
        }
        let desktop = fg.then(desktop::gnome::GnomeDesktop::from_env).flatten();
        let before: std::collections::HashSet<u64> = desktop
            .as_ref()
            .and_then(|d| d.list_windows().ok())
            .map(|ws| ws.into_iter().filter(|w| w.app_name.to_ascii_lowercase().contains("chrome") || w.wm_class.to_ascii_lowercase().contains("chrome")).map(|w| w.window_id).collect())
            .unwrap_or_default();
        let (t, u) = act::tabs::open_tab_opts(&mut client, url, &[], fg)?;
        if let Some(d) = desktop {
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(2_000);
            while std::time::Instant::now() < deadline {
                if let Ok(ws) = d.list_windows()
                    && let Some(w) = ws.into_iter().find(|w| !before.contains(&w.window_id) && (w.app_name.to_ascii_lowercase().contains("chrome") || w.wm_class.to_ascii_lowercase().contains("chrome")))
                {
                    d.maximize_window(w.window_id);
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(40));
            }
        }
        (t, Some(u))
    } else {
        (a.positional.first().ok_or(USAGE)?.to_string(), None)
    };
    browse::overlay::set_status(&mut client, &tab, state, a.get("text"), a.get("step"))?;
    print_json(&serde_json::json!({"ok": true, "tab": tab, "url": opened_url, "state": state}));
    Ok(())
}

fn cmd_bench(a: &Args) -> Result<(), String> {
    let url = a.positional.first().ok_or(USAGE)?;
    let n = a.get("iterations").and_then(|v| v.parse().ok()).unwrap_or(20);
    let mut client = BrowseClient::spawn().map_err(|e| e.to_string())?;
    let report = bench::run(&mut client, url, n, a.get("query").unwrap_or("Save"))?;
    print_json(&report);
    Ok(())
}

fn cmd_visual_check() -> Result<ExitCode, String> {
    let Some(mut v) = visual::deskdive::DeskDiveVisual::from_env()? else {
        print_json(&serde_json::json!({"visual": "disabled", "reason": "PERTINAX_VISUAL_SWAY is not 1; opaque surfaces emit route=visual packets only"}));
        return Ok(ExitCode::from(3));
    };
    let t0 = std::time::Instant::now();
    let tools = v.tools().map_err(|e| format!("deskdive handshake: {e}"))?;
    let ok = ["desktop_observe", "desktop_goal"].iter().all(|t| tools.iter().any(|x| x == t));
    print_json(&serde_json::json!({"visual": "sway", "handshake_ms": t0.elapsed().as_millis() as u64, "tools": tools, "ok": ok}));
    Ok(if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = raw.first() else {
        eprintln!("{USAGE}");
        return ExitCode::from(64);
    };
    let a = Args::parse(&raw[1..]);
    let res = match cmd.as_str() {
        "mcp" => return cmd_mcp(),
        "snapshot" => cmd_snapshot(&a).map(|_| ExitCode::SUCCESS),
        "run" => cmd_run(&a),
        "overlay" => cmd_overlay(&a).map(|_| ExitCode::SUCCESS),
        "voice" => voice::cli(&a),
        "picker-serve" => pick::native::server::cli(&a),
        "llm-serve" => voice::qwen4::server::cli(&a),
        "bench" => cmd_bench(&a).map(|_| ExitCode::SUCCESS),
        "bench-suite" => bench_suite::cli(&a),
        "visual-check" => cmd_visual_check(),
        "rsi" => rsi::cli::run(&a),
        "bundle" => bundle::cli::run(&a),
        _ => Err(USAGE.to_string()),
    };
    res.unwrap_or_else(|e| {
        eprintln!("pertinax: {e}");
        ExitCode::FAILURE
    })
}
