use super::calibrate::{MAX_WRONG_UPPER, calibrate_split};
use super::eval::{evaluate, load_suite};
use super::mine::{load_demos, mine};
use super::promote::promote_with_limit;
use super::replay;
use crate::args::{Args, print_json};
use crate::bundle::canary::{self, Limits};
use crate::bundle::manifest::Manifest;
use crate::bundle::store::{self, Store};
use crate::ledger::fsguard::{self, read_private, secure_root, write_private};
use crate::ledger::{read, writer};
use crate::pick::gate::Platt;
use crate::pick::policy::Policy;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

pub const USAGE: &str = "  pertinax rsi mine [--ledger DIR] [--import FILE]... [--out DIR]
  pertinax rsi calibrate <fit.jsonl> [--select FILE] [--max-upper P]
  pertinax rsi eval <holdout.jsonl> [--bundle ID] [--platt A,B] [--tau-abs X] [--tau-margin Y] [--tau-none Z] [--suite-report FILE]
  pertinax rsi promote <candidate.json | --from-dir DIR> [--holdout FILE] [--suite-report FILE] [--max-upper P]
  pertinax rsi canary [--ledger DIR] [--window N] [--max-delta D] [--min-samples N]";

fn need(p: Option<PathBuf>, what: &str) -> Result<PathBuf, String> {
    p.ok_or_else(|| format!("set XDG_STATE_HOME or HOME (or the PERTINAX_* override) for the {what}"))
}

pub fn ledger_dir(a: &Args) -> Result<PathBuf, String> {
    need(a.get("ledger").map(PathBuf::from).or_else(writer::default_root), "ledger")
}

pub fn bundle_root(a: &Args) -> Result<PathBuf, String> {
    need(a.get("bundles").map(PathBuf::from).or_else(store::default_root), "bundle store")
}

fn positional<'a>(a: &'a Args, i: usize, what: &str) -> Result<&'a Path, String> {
    a.positional.get(i).map(Path::new).ok_or_else(|| format!("missing {what}\nusage:\n{USAGE}"))
}

fn cmd_mine(a: &Args) -> Result<ExitCode, String> {
    let log = read::load(&ledger_dir(a)?)?;
    let mut demos = Vec::new();
    for f in a.all("import") {
        demos.extend(load_demos(Path::new(&f))?);
    }
    let m = mine(&log, &demos);
    let out = secure_root(&need(a.get("out").map(PathBuf::from).or_else(|| fsguard::state_dir("PERTINAX_RSI_DIR", "rsi")), "rsi output")?).map_err(|e| e.to_string())?;
    let jsonl = |rows: Vec<String>| rows.into_iter().map(|r| r + "\n").collect::<String>();
    let rows = jsonl(m.rows.iter().filter_map(|r| serde_json::to_string(r).ok()).collect());
    let items = jsonl(m.replay.iter().filter_map(|r| serde_json::to_string(r).ok()).collect());
    let write = |name: &str, body: &[u8]| write_private(&out.join(name), body, 0o600).map_err(|e| format!("{name}: {e}"));
    write("hard_negatives.jsonl", rows.as_bytes())?;
    write("replay.jsonl", items.as_bytes())?;
    write("failures.json", &serde_json::to_vec_pretty(&m.report).map_err(|e| e.to_string())?)?;
    print_json(&json!({"out": out.display().to_string(), "training_rows": m.rows.len(), "replay_items": m.replay.len(), "report": m.report}));
    Ok(ExitCode::SUCCESS)
}

fn cmd_calibrate(a: &Args) -> Result<ExitCode, String> {
    let (items, malformed) = replay::load(positional(a, 1, "fit.jsonl")?)?;
    let (select_items, select_malformed) = match a.get("select") {
        Some(p) => replay::load(Path::new(p))?,
        None => (items.clone(), 0),
    };
    let cal = calibrate_split(&items, &select_items, a.num("max-upper")?.unwrap_or(MAX_WRONG_UPPER))?;
    print_json(&json!({"items": items.len(), "malformed": malformed, "select_items": select_items.len(), "select_malformed": select_malformed, "calibration": cal}));
    Ok(if cal.search.feasible { ExitCode::SUCCESS } else { ExitCode::from(3) })
}

fn eval_policy(a: &Args, st: Option<&Store>) -> Result<Policy, String> {
    let mut p = match (a.get("bundle"), st) {
        (Some(id), Some(s)) => Policy::from_manifest(&s.get(id)?),
        (Some(id), None) => return Err(format!("no bundle store for `{id}`")),
        (None, Some(s)) => Policy::from_store_root(&s.root),
        (None, None) => Policy::builtin(),
    };
    if let Some(v) = a.get("platt") {
        p.bundle_id = None;
        p.platt = Platt::parse(v).ok_or("--platt needs A,B")?;
    }
    if a.has("tau-abs") || a.has("tau-margin") || a.has("tau-none") {
        p.bundle_id = None;
    }
    let t = &mut p.thresholds;
    t.tau_abs = a.num("tau-abs")?.unwrap_or(t.tau_abs);
    t.tau_margin = a.num("tau-margin")?.unwrap_or(t.tau_margin);
    t.tau_none = a.num("tau-none")?.unwrap_or(t.tau_none);
    if !p.thresholds.valid() {
        return Err("thresholds must be in [0,1] with tau_none < tau_abs".into());
    }
    Ok(p)
}

fn suite(a: &Args) -> Result<Option<crate::bundle::manifest::SuiteSummary>, String> {
    a.get("suite-report").map(|f| load_suite(Path::new(f))).transpose()
}

fn cmd_eval(a: &Args) -> Result<ExitCode, String> {
    let (items, malformed) = replay::load(positional(a, 1, "holdout.jsonl")?)?;
    let st = Store::open_existing(&bundle_root(a)?)?;
    let policy = eval_policy(a, st.as_ref())?;
    let summary = evaluate(&items, &policy, suite(a)?);
    print_json(&json!({"bundle_id": policy.bundle_id, "platt": policy.platt, "thresholds": policy.thresholds, "malformed": malformed, "eval_summary": summary}));
    Ok(ExitCode::SUCCESS)
}

fn cmd_promote(a: &Args) -> Result<ExitCode, String> {
    let (manifest_path, source) = match a.get("from-dir") {
        Some(d) => (Path::new(d).join("manifest.json"), Some(PathBuf::from(d))),
        None => {
            let p = positional(a, 1, "candidate.json or --from-dir")?;
            (p.to_path_buf(), p.parent().map(Path::to_path_buf))
        }
    };
    let raw = read_private(&manifest_path, 1024 * 1024).map_err(|e| e.to_string())?;
    let mut draft: Manifest = serde_json::from_slice(&raw).map_err(|e| format!("candidate manifest: {e}"))?;
    let suite = suite(a)?.or(draft.eval_summary.suite.take());
    if let Some(h) = a.get("holdout") {
        let (items, malformed) = replay::load(Path::new(h))?;
        if malformed > 0 {
            return Err(format!("holdout has {malformed} malformed lines; refusing to promote"));
        }
        let policy = Policy { platt: draft.platt, listwise: draft.listwise, thresholds: draft.thresholds, ..Policy::builtin() };
        draft.eval_summary = evaluate(&items, &policy, suite);
    } else {
        draft.eval_summary.suite = suite;
    }
    let max_upper = a.num("max-upper")?.unwrap_or(MAX_WRONG_UPPER);
    let source = source.filter(|_| draft.adapter_file.is_some());
    let st = Store::open(&bundle_root(a)?)?;
    let d = promote_with_limit(&st, draft, source.as_deref(), max_upper)?;
    print_json(&d);
    Ok(if d.promoted { ExitCode::SUCCESS } else { ExitCode::from(3) })
}

fn count(a: &Args, k: &str, default: usize) -> Result<usize, String> {
    match a.num(k)? {
        None => Ok(default),
        Some(v) if v >= 1.0 && v.fract() == 0.0 && v <= 1e9 => Ok(v as usize),
        Some(_) => Err(format!("--{k} needs a positive integer")),
    }
}

fn cmd_canary(a: &Args) -> Result<ExitCode, String> {
    let d = Limits::default();
    let limits = Limits {
        window: count(a, "window", d.window)?,
        max_delta: a.num("max-delta")?.unwrap_or(d.max_delta),
        min_samples: count(a, "min-samples", d.min_samples)?,
    };
    let r = canary::check(&ledger_dir(a)?, &bundle_root(a)?, limits)?;
    print_json(&r);
    Ok(if r.rollback.is_some() { ExitCode::from(3) } else { ExitCode::SUCCESS })
}

pub fn run(a: &Args) -> Result<ExitCode, String> {
    match a.positional.first().map(String::as_str) {
        Some("mine") => cmd_mine(a),
        Some("calibrate") => cmd_calibrate(a),
        Some("eval") => cmd_eval(a),
        Some("promote") => cmd_promote(a),
        Some("canary") => cmd_canary(a),
        _ => Err(format!("usage:\n{USAGE}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pick::gate::Thresholds;

    #[test]
    fn eval_policy_layers_flags_over_bundle() {
        let raw: Vec<String> = ["eval", "h", "--platt", "-2,0.5", "--tau-abs", "0.9"].iter().map(|s| s.to_string()).collect();
        let p = eval_policy(&Args::parse(&raw), None).unwrap();
        assert_eq!((p.platt, p.thresholds.tau_abs, p.thresholds.tau_margin), (Platt { a: -2.0, b: 0.5 }, 0.9, Thresholds::DEFAULT.tau_margin));
        let bad: Vec<String> = ["eval", "h", "--tau-none", "0.95"].iter().map(|s| s.to_string()).collect();
        assert!(eval_policy(&Args::parse(&bad), None).is_err());
    }
}
