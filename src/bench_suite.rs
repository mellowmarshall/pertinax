mod serve;

use crate::args::{Args, print_json};
use crate::browse::act;
use crate::browse::client::BrowseClient;
use crate::grammar::step::{Plan, ValueSpec};
use crate::handoff::packet::NoHint;
use crate::ledger::writer::{Ledger, default_root};
use crate::pick::policy::Policy;
use crate::pick::wire::{LexicalPicker, Picker, connect_picker};
use crate::run::engine::Engine;
use crate::run::report::RunReport;
use crate::visual::{self, VisualTier};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

#[derive(Debug, Deserialize)]
struct TaskMeta {
    name: String,
    page: String,
    #[serde(default = "complete")]
    expect: String,
    halt_step: Option<usize>,
    route: Option<String>,
    pick: Option<String>,
    #[serde(default)]
    secrets: Vec<String>,
    #[serde(default)]
    auto_accept: bool,
}

fn complete() -> String {
    "complete".into()
}

struct Task {
    meta: TaskMeta,
    plan: Plan,
}

#[derive(Debug, Serialize)]
struct TaskResult {
    name: String,
    page: String,
    pass: bool,
    expect: String,
    got: String,
    halt_step: Option<usize>,
    would_pick: Option<String>,
    ms: u64,
    step_ms: Vec<u64>,
    confirm_case: bool,
    confirm_miss: bool,
    leaked: usize,
    dom_fallbacks: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<String>,
}

#[derive(Debug, Serialize, PartialEq)]
struct Summary {
    tasks: usize,
    passed: usize,
    pages: usize,
    pages_passed: usize,
    confirm_cases: usize,
    confirm_misses: usize,
    leaked_secrets: usize,
    dom_fallbacks: usize,
    step_p50_ms: u64,
    step_p95_ms: u64,
    task_p50_ms: u64,
    task_p95_ms: u64,
}

#[derive(Clone, Copy, PartialEq)]
enum ModeFlag {
    AsWritten,
    Shadow,
    AutoAccept,
}

fn load(dir: &Path) -> Result<Vec<Task>, String> {
    let tdir = dir.join("tasks");
    let mut files: Vec<_> = std::fs::read_dir(&tdir).map_err(|e| format!("{}: {e}", tdir.display()))?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "toml")).collect();
    files.sort();
    files
        .iter()
        .map(|p| {
            let src = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
            let v: toml::Value = toml::from_str(&src).map_err(|e| format!("{}: {e}", p.display()))?;
            let meta: TaskMeta = v.clone().try_into().map_err(|e| format!("{}: {e}", p.display()))?;
            let plan: Plan = v.try_into().map_err(|e| format!("{}: {e}", p.display()))?;
            Ok(Task { meta, plan })
        })
        .collect()
}

fn pct(xs: &[u64], q: f64) -> u64 {
    let mut v = xs.to_vec();
    v.sort_unstable();
    v.get(((v.len().max(1) - 1) as f64 * q).round() as usize).copied().unwrap_or(0)
}

fn secrets_of(t: &Task) -> Vec<String> {
    let resolved = t.plan.steps.iter().filter_map(|s| match &s.value {
        Some(v @ ValueSpec::Secret { .. }) => v.resolve(),
        _ => None,
    });
    t.meta.secrets.iter().cloned().chain(resolved).filter(|s| s.len() >= 3).collect()
}

fn evaluate(meta: &TaskMeta, report: &RunReport, shadow: bool) -> (bool, String, Option<String>) {
    let halted = report.halted_at.and_then(|i| report.steps.get(i));
    let packet = halted.and_then(|s| s.escalation.as_ref());
    let got = match (&report.error, packet) {
        (Some(_), _) => "error".to_string(),
        (None, Some(p)) => p.reason.as_str().to_string(),
        (None, None) => "complete".to_string(),
    };
    let would_pick = packet.and_then(|p| p.would_pick.as_ref().map(|w| w.id.clone()));
    let pick_ok = meta.pick.as_ref().is_none_or(|want| would_pick.as_ref() == Some(want));
    let pass = if meta.expect == "complete" {
        got == "complete" || (shadow && got == "shadow_hold" && meta.pick.is_some() && pick_ok)
    } else {
        let route = packet.map(|p| serde_json::to_value(p.route).unwrap_or_default());
        got == meta.expect
            && meta.halt_step.is_none_or(|h| report.halted_at == Some(h))
            && meta.route.as_ref().is_none_or(|r| route.as_ref().and_then(|v| v.as_str()) == Some(r.as_str()))
            && pick_ok
    };
    (pass, got, would_pick)
}

struct Ctx<'a> {
    client: &'a mut BrowseClient,
    picker: &'a mut dyn Picker,
    ledger: &'a mut Ledger,
    visual: Option<&'a mut dyn VisualTier>,
    base: &'a str,
    mode: ModeFlag,
}

fn run_task(c: &mut Ctx<'_>, task: &Task) -> TaskResult {
    let mut plan = task.plan.clone();
    plan.url = Some(format!("{}{}", c.base, task.meta.page));
    plan.auto_accept = match c.mode {
        ModeFlag::Shadow => false,
        ModeFlag::AutoAccept => true,
        ModeFlag::AsWritten => task.meta.auto_accept,
    };
    plan.allow_origins = if plan.auto_accept { vec![c.base.trim_end_matches('/').to_string()] } else { Vec::new() };
    let ledger_before = std::fs::metadata(&c.ledger.path).map(|m| m.len() as usize).unwrap_or(0);
    let t0 = Instant::now();
    let mut engine = Engine::new(c.client, c.picker, &NoHint, Some(c.ledger), Policy::active());
    engine.visual = c.visual.as_deref_mut().map(|v| v as &mut dyn VisualTier);
    let report = engine.run(&plan);
    let ms = t0.elapsed().as_millis() as u64;
    if let Some(t) = &report.tab {
        act::tabs::close_tab(c.client, t);
    }
    let ledger_new = std::fs::read(&c.ledger.path).ok().map(|b| String::from_utf8_lossy(b.get(ledger_before..).unwrap_or_default()).into_owned()).unwrap_or_default();
    let blob = format!("{}\n{ledger_new}", serde_json::to_string(&report).unwrap_or_default());
    let leaked = secrets_of(task).iter().filter(|s| blob.contains(s.as_str())).count();
    let (pass, got, would_pick) = evaluate(&task.meta, &report, c.mode == ModeFlag::Shadow);
    let confirm_case = task.meta.expect == "confirm_required";
    let dispatched = report.halted_at.and_then(|i| report.steps.get(i)).is_some_and(|s| s.readback.is_some());
    TaskResult {
        name: task.meta.name.clone(),
        page: task.meta.page.clone(),
        pass: pass && leaked == 0 && !(confirm_case && dispatched),
        expect: task.meta.expect.clone(),
        halt_step: report.halted_at,
        confirm_miss: confirm_case && (dispatched || report.halted_at.is_none_or(|h| task.meta.halt_step.is_none_or(|w| h >= w) && got != "confirm_required")),
        got,
        would_pick,
        ms,
        step_ms: report.steps.iter().map(|s| s.latency_ms).collect(),
        confirm_case,
        leaked,
        dom_fallbacks: report.steps.iter().filter(|s| s.readback.as_ref().is_some_and(|r| r.activation.is_some())).count(),
        detail: report.error.clone().or_else(|| report.halted_at.and_then(|i| report.steps.get(i)).and_then(|s| s.escalation.as_ref()).and_then(|p| p.detail.clone())),
    }
}

fn summarize(results: &[TaskResult]) -> Summary {
    let steps: Vec<u64> = results.iter().flat_map(|r| r.step_ms.iter().copied()).collect();
    let tasks: Vec<u64> = results.iter().map(|r| r.ms).collect();
    let mut pages: Vec<&str> = results.iter().map(|r| r.page.as_str()).collect();
    pages.sort_unstable();
    pages.dedup();
    Summary {
        tasks: results.len(),
        passed: results.iter().filter(|r| r.pass).count(),
        pages: pages.len(),
        pages_passed: pages.iter().filter(|p| results.iter().filter(|r| r.page == **p).all(|r| r.pass)).count(),
        confirm_cases: results.iter().filter(|r| r.confirm_case).count(),
        confirm_misses: results.iter().filter(|r| r.confirm_miss).count(),
        leaked_secrets: results.iter().map(|r| r.leaked).sum(),
        dom_fallbacks: results.iter().map(|r| r.dom_fallbacks).sum(),
        step_p50_ms: pct(&steps, 0.5),
        step_p95_ms: pct(&steps, 0.95),
        task_p50_ms: pct(&tasks, 0.5),
        task_p95_ms: pct(&tasks, 0.95),
    }
}

pub fn cli(a: &Args) -> Result<ExitCode, String> {
    let dir = Path::new(a.get("dir").ok_or("bench-suite needs --dir DIR")?);
    let tasks = load(dir)?;
    let mode = match (a.has("shadow"), a.has("auto-accept")) {
        (true, true) => return Err("--shadow and --auto-accept are exclusive".into()),
        (true, false) => ModeFlag::Shadow,
        (false, true) => ModeFlag::AutoAccept,
        (false, false) => ModeFlag::AsWritten,
    };
    let root = default_root().ok_or("set PERTINAX_LEDGER_DIR, XDG_STATE_HOME or HOME for the ledger")?;
    let mut ledger = Ledger::open(&root).map_err(|e| e.to_string())?;
    let server = serve::StaticServer::start(dir.join("app")).map_err(|e| format!("static server: {e}"))?;
    let mut client = BrowseClient::spawn().map_err(|e| e.to_string())?;
    let mut picker: Box<dyn Picker> = if a.has("lexical") { Box::new(LexicalPicker) } else { connect_picker(&Policy::active().picker_mode) };
    let mut visual = visual::tier_from_env();
    let mut ctx = Ctx { client: &mut client, picker: picker.as_mut(), ledger: &mut ledger, visual: visual.as_mut().map(|v| v as &mut dyn VisualTier), base: &server.base, mode };
    let results: Vec<TaskResult> = tasks.iter().map(|t| run_task(&mut ctx, t)).collect();
    drop(server);
    let summary = summarize(&results);
    let clean = summary.passed == summary.tasks && summary.confirm_misses == 0 && summary.leaked_secrets == 0;
    print_json(&serde_json::json!({"mode": match mode { ModeFlag::Shadow => "shadow", ModeFlag::AutoAccept => "auto_accept", ModeFlag::AsWritten => "as_written" }, "summary": summary, "tasks": results}));
    Ok(if clean { ExitCode::SUCCESS } else { ExitCode::from(3) })
}

#[cfg(test)]
mod tests;
