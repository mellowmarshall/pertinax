use super::store::Store;
use crate::args::{Args, print_json};
use crate::rsi::cli::bundle_root;
use serde_json::json;
use std::process::ExitCode;

pub const USAGE: &str = "  pertinax bundle list
  pertinax bundle adopt <trainer-bundle-dir>
  pertinax bundle show [ID]
  pertinax bundle rollback [--reason TEXT]
  pertinax bundle unfreeze";

pub fn run(a: &Args) -> Result<ExitCode, String> {
    let st = Store::open(&bundle_root(a)?)?;
    match a.positional.first().map(String::as_str) {
        Some("list") => {
            let (cur, prev) = (st.current_id()?, st.previous_id()?);
            let rows: Vec<_> = st
                .list()?
                .into_iter()
                .map(|m| {
                    json!({
                        "id": m.id, "created_ts_ms": m.created_ts_ms, "picker_model": m.picker_model, "picker_mode": m.picker_mode,
                        "current": cur.as_deref() == Some(m.id.as_str()), "previous": prev.as_deref() == Some(m.id.as_str()),
                        "top1": m.eval_summary.top1, "escalation_rate": m.eval_summary.escalation_rate,
                    })
                })
                .collect();
            print_json(&json!({"root": st.root.display().to_string(), "current": cur, "previous": prev, "frozen": st.frozen(), "bundles": rows}));
        }
        Some("adopt") => {
            let dir = a.positional.get(1).ok_or("adopt needs a bundle directory")?;
            let m = st.adopt(std::path::Path::new(dir))?;
            print_json(&json!({"adopted": m.id, "verified_sha256": m.weights_sha256, "adapter_file": m.adapter_file, "promotable": m.eval_summary.promotable().err().unwrap_or_else(|| "yes".into())}));
        }
        Some("show") => {
            let id = a.positional.get(1).cloned().or(st.current_id()?).ok_or("no current bundle; pass an id")?;
            print_json(&st.get(&id)?);
        }
        Some("rollback") => print_json(&st.rollback(a.get("reason").unwrap_or("manual rollback"))?),
        Some("unfreeze") => print_json(&json!({"unfrozen": st.unfreeze()?})),
        _ => return Err(format!("usage:\n{USAGE}")),
    }
    Ok(ExitCode::SUCCESS)
}
