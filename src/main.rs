mod bench;
mod browse;
mod dom;
mod framing;
mod grammar;
mod handoff;
mod ledger;
mod mcp;
mod pick;
mod run;
mod safety;

use browse::act;
use browse::client::BrowseClient;
use grammar::step::{Plan, TargetSpec, Verb};
use handoff::packet::NoHint;
use ledger::writer::{Ledger, default_root};
use pick::wire::connect_picker;
use run::engine::Engine;
use std::process::ExitCode;

const USAGE: &str = "usage:
  domstep mcp
  domstep snapshot <url> [--query TEXT] [--verb VERB] [--within TEXT]
  domstep run <plan.toml|plan.json> [--auto-accept] [--allow ORIGIN]... [--keep-tab]
  domstep bench <url> [--iterations N] [--query TEXT]";

struct Args {
    positional: Vec<String>,
    flags: Vec<(String, Option<String>)>,
}

impl Args {
    fn parse(raw: &[String]) -> Args {
        let mut a = Args { positional: Vec::new(), flags: Vec::new() };
        let mut it = raw.iter().peekable();
        while let Some(x) = it.next() {
            if let Some(name) = x.strip_prefix("--") {
                let takes = matches!(name, "query" | "verb" | "within" | "allow" | "iterations");
                let val = if takes { it.next().cloned() } else { None };
                a.flags.push((name.to_string(), val));
            } else {
                a.positional.push(x.clone());
            }
        }
        a
    }

    fn get(&self, k: &str) -> Option<&str> {
        self.flags.iter().find(|(n, _)| n == k).and_then(|(_, v)| v.as_deref())
    }

    fn has(&self, k: &str) -> bool {
        self.flags.iter().any(|(n, _)| n == k)
    }

    fn all(&self, k: &str) -> Vec<String> {
        self.flags.iter().filter(|(n, _)| n == k).filter_map(|(_, v)| v.clone()).collect()
    }
}

fn open_ledger() -> Result<Ledger, ExitCode> {
    let Some(root) = default_root() else {
        eprintln!("domstep: set DOMSTEP_LEDGER_DIR, XDG_STATE_HOME or HOME for the ledger");
        return Err(ExitCode::from(2));
    };
    Ledger::open(&root).map_err(|e| {
        eprintln!("domstep: {e}");
        ExitCode::from(2)
    })
}

fn print_json(v: &impl serde::Serialize) {
    println!("{}", serde_json::to_string_pretty(v).unwrap_or_default());
}

fn verb_from(s: &str) -> Option<Verb> {
    serde_json::from_value(serde_json::Value::String(s.to_string())).ok()
}

fn cmd_mcp() -> ExitCode {
    let ledger = match open_ledger() {
        Ok(l) => l,
        Err(c) => return c,
    };
    let stdin = std::io::stdin();
    match mcp::server::Server::new(ledger, mcp::server::policy_from_env()).serve(stdin.lock(), std::io::stdout()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("domstep mcp: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_snapshot(a: &Args) -> Result<(), String> {
    let url = a.positional.first().ok_or(USAGE)?;
    let mut client = BrowseClient::spawn().map_err(|e| e.to_string())?;
    let (tab, _) = act::open_tab(&mut client, url, &[])?;
    let res = act::snapshot(&mut client, &tab);
    act::close_tab(&mut client, &tab);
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
    plan.auto_accept |= a.has("auto-accept");
    plan.allow_origins.extend(a.all("allow"));
    let mut ledger = match open_ledger() {
        Ok(l) => l,
        Err(code) => return Ok(code),
    };
    let mut client = BrowseClient::spawn().map_err(|e| e.to_string())?;
    let mut picker = connect_picker();
    let report = Engine::new(&mut client, picker.as_mut(), &NoHint, Some(&mut ledger)).run(&plan);
    if !a.has("keep-tab") && plan.tab.is_none() && let Some(t) = &report.tab {
        act::close_tab(&mut client, t);
    }
    print_json(&report);
    Ok(match (&report.error, report.halted_at) {
        (Some(_), _) => ExitCode::FAILURE,
        (None, Some(_)) => ExitCode::from(3),
        (None, None) => ExitCode::SUCCESS,
    })
}

fn cmd_bench(a: &Args) -> Result<(), String> {
    let url = a.positional.first().ok_or(USAGE)?;
    let n = a.get("iterations").and_then(|v| v.parse().ok()).unwrap_or(20);
    let mut client = BrowseClient::spawn().map_err(|e| e.to_string())?;
    let report = bench::run(&mut client, url, n, a.get("query").unwrap_or("Save"))?;
    print_json(&report);
    Ok(())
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
        "bench" => cmd_bench(&a).map(|_| ExitCode::SUCCESS),
        _ => Err(USAGE.to_string()),
    };
    res.unwrap_or_else(|e| {
        eprintln!("domstep: {e}");
        ExitCode::FAILURE
    })
}
