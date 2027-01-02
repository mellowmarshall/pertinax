pub mod engine;
pub mod format;
pub mod hip_ffi;
pub mod lock;
pub mod pretok;
pub mod safetensors;
pub mod server;
pub mod tokenizer;
pub mod unix_http;
pub mod weights;

use crate::bundle::store::default_root as default_bundle_root;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const CONFIG_FILE: &str = "set_config.json";
pub const DEFAULT_WEIGHTS_FILE: &str = "weights/model.safetensors";
pub const MAX_DESKTOP_COMPUTE_QUEUES: usize = 5;

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct SetConfig {
    pub base_model: String,
    pub hidden_size: usize,
    pub pooling: String,
    pub max_length: usize,
    pub set_dim: usize,
    pub set_heads: usize,
    pub set_layers: usize,
    pub set_ffn: usize,
    pub set_dropout: f32,
    pub title_hoist: bool,
    pub format_version: String,
}

impl Default for SetConfig {
    fn default() -> SetConfig {
        SetConfig {
            base_model: "ettin-reranker-400m-v1".into(),
            hidden_size: 1024,
            pooling: "cls".into(),
            max_length: 256,
            set_dim: 512,
            set_heads: 8,
            set_layers: 2,
            set_ffn: 1024,
            set_dropout: 0.1,
            title_hoist: true,
            format_version: "v6-set".into(),
        }
    }
}

pub fn set_model_name(base_model: &str) -> String {
    match base_model {
        "ettin-reranker-400m-v1" => "ettin-400m-set".into(),
        "gte-reranker-modernbert-base" => "gte-149m-set".into(),
        other => format!("{other}-set"),
    }
}

pub fn resolve_bundle_dir(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        let real = p.canonicalize().map_err(|e| format!("bundle {}: {e}", p.display()))?;
        if !real.is_dir() {
            return Err(format!("bundle path is not a directory: {}", real.display()));
        }
        return Ok(real);
    }
    if let Ok(direct) = std::env::var("PERTINAX_LORA_BUNDLE")
        && !direct.trim().is_empty()
    {
        let p = PathBuf::from(direct.trim());
        let real = p.canonicalize().map_err(|e| format!("PERTINAX_LORA_BUNDLE {}: {e}", p.display()))?;
        if !real.is_dir() {
            return Err(format!("PERTINAX_LORA_BUNDLE is not a directory: {}", real.display()));
        }
        return Ok(real);
    }
    let root = default_bundle_root().ok_or("set --bundle, PERTINAX_LORA_BUNDLE, or PERTINAX_BUNDLE_DIR")?;
    let cur = root.join("current");
    let real = cur.canonicalize().map_err(|e| format!("active bundle {}: {e}", cur.display()))?;
    if !real.is_dir() {
        return Err(format!("active bundle is not a directory: {}", real.display()));
    }
    Ok(real)
}

pub fn resolve_model_dir(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        let real = p.canonicalize().map_err(|e| format!("model-dir {}: {e}", p.display()))?;
        if !real.is_dir() {
            return Err(format!("model-dir is not a directory: {}", real.display()));
        }
        return Ok(real);
    }
    if let Ok(dir) = std::env::var("PERTINAX_MODEL_DIR")
        && !dir.trim().is_empty()
    {
        let p = PathBuf::from(dir.trim());
        let real = p.canonicalize().map_err(|e| format!("PERTINAX_MODEL_DIR {}: {e}", p.display()))?;
        if !real.is_dir() {
            return Err(format!("PERTINAX_MODEL_DIR is not a directory: {}", real.display()));
        }
        return Ok(real);
    }
    Err("set --model-dir or PERTINAX_MODEL_DIR".into())
}

fn is_compute_queue(qdir: &Path) -> bool {
    match std::fs::read_to_string(qdir.join("type")) {
        Ok(s) => {
            let t = s.trim();
            t.is_empty() || t == "0"
        }
        Err(_) => true,
    }
}

pub fn inspect_kfd_compute_queues_at(proc_root: &Path, strict: bool) -> Result<(usize, BTreeMap<String, usize>), String> {
    if !proc_root.is_dir() {
        if strict {
            return Err(format!("cannot inspect KFD queues at {}", proc_root.display()));
        }
        return Ok((0, BTreeMap::new()));
    }
    let mut per_pid = BTreeMap::new();
    let mut total = 0usize;
    let entries = std::fs::read_dir(proc_root).map_err(|e| format!("read {}: {e}", proc_root.display()))?;
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(e) if strict => return Err(format!("read {}: {e}", proc_root.display())),
            Err(_) => continue,
        };
        let qdir = entry.path().join("queues");
        let queues = match std::fs::read_dir(&qdir) {
            Ok(rd) => rd,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) if strict => return Err(format!("read {}: {e}", qdir.display())),
            Err(_) => continue,
        };
        let mut count = 0usize;
        for q_res in queues {
            let q = match q_res {
                Ok(q) => q,
                Err(e) if strict => return Err(format!("read {}: {e}", qdir.display())),
                Err(_) => continue,
            };
            if is_compute_queue(&q.path()) {
                count += 1;
            }
        }
        if count > 0 {
            per_pid.insert(entry.file_name().to_string_lossy().into_owned(), count);
            total += count;
        }
    }
    Ok((total, per_pid))
}

pub fn inspect_kfd_compute_queues(strict: bool) -> Result<(usize, BTreeMap<String, usize>), String> {
    inspect_kfd_compute_queues_at(Path::new("/sys/class/kfd/kfd/proc"), strict)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kfd_compute_queue_scan_skips_sdma_and_fails_closed_when_type_missing() {
        let dir = std::env::temp_dir().join(format!("pertinax-kfd-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let q1 = dir.join("100").join("queues");
        std::fs::create_dir_all(q1.join("0")).unwrap();
        std::fs::write(q1.join("0").join("type"), "0\n").unwrap();
        std::fs::create_dir_all(q1.join("1")).unwrap();
        std::fs::write(q1.join("1").join("type"), "1\n").unwrap();
        let q2 = dir.join("200").join("queues");
        std::fs::create_dir_all(q2.join("0")).unwrap();
        std::fs::create_dir_all(q2.join("1")).unwrap();
        std::fs::write(q2.join("1").join("type"), "2\n").unwrap();
        let (total, map) = inspect_kfd_compute_queues_at(&dir, true).unwrap();
        assert_eq!(total, 2);
        assert_eq!(map.get("100"), Some(&1));
        assert_eq!(map.get("200"), Some(&1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn desktop_kfd_cap_allows_two_native_engines_plus_resident_worker_within_hw_limit() {
        let opts = engine::NativePickerOpts::default();
        assert_eq!(opts.max_compute_queues, 5);
        assert!(opts.max_compute_queues + 2 <= 8);
    }
}
