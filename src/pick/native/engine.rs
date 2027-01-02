use super::format::{PAIRS_PER_CHUNK, chunk_ends, expand_batch_pairs, format_pairs, relative_scores};
use super::hip_ffi::{EttinChunkDesc, HipEngine, HipLib, default_hip_lib_candidates};
use super::safetensors::MappedSafetensors;
use super::tokenizer::BpeTokenizer;
use super::weights::{EncoderConfig, MAX_CHUNK_TOKENS, MAX_ENGINE_PAIRS, build_hip_engine};
use super::{
    CONFIG_FILE, DEFAULT_WEIGHTS_FILE, MAX_DESKTOP_COMPUTE_QUEUES, SetConfig, inspect_kfd_compute_queues, resolve_bundle_dir,
    resolve_model_dir, set_model_name,
};
use crate::bundle::manifest::{Manifest, safe_relative};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub struct NativePickerOpts {
    pub bundle_dir: Option<PathBuf>,
    pub model_dir: Option<PathBuf>,
    pub hip_lib: Option<PathBuf>,
    pub enable_graphs: bool,
    pub max_compute_queues: usize,
    pub enforce_kfd_cap: bool,
}

impl Default for NativePickerOpts {
    fn default() -> NativePickerOpts {
        NativePickerOpts {
            bundle_dir: None,
            model_dir: None,
            hip_lib: None,
            enable_graphs: true,
            max_compute_queues: MAX_DESKTOP_COMPUTE_QUEUES,
            enforce_kfd_cap: true,
        }
    }
}

pub struct ScoreResult {
    pub scores: Vec<f64>,
    pub logits: Vec<f64>,
    pub abstention: f64,
    pub model: String,
    pub latency_ms: f64,
}

pub struct NativeSetEngine {
    pub bundle_id: String,
    pub model_name: String,
    pub manifest_raw: Vec<u8>,
    pub cfg: SetConfig,
    pub tok: BpeTokenizer,
    pub hip: HipEngine,
    pub last_error: Option<String>,
}

fn load_hip_lib(explicit: Option<&Path>) -> Result<(HipLib, PathBuf), String> {
    let candidates = default_hip_lib_candidates(explicit);
    let mut errors = Vec::new();
    for path in candidates {
        if !path.is_file() {
            errors.push(format!("{} (missing)", path.display()));
            continue;
        }
        match HipLib::load(&path) {
            Ok(lib) => return Ok((lib, path)),
            Err(e) => errors.push(e),
        }
    }
    Err(format!("cannot load libettin_hip.so: {}", errors.join("; ")))
}

impl NativeSetEngine {
    pub fn load(opts: &NativePickerOpts) -> Result<NativeSetEngine, String> {
        if opts.enforce_kfd_cap {
            let (queues, _) = inspect_kfd_compute_queues(true)?;
            if queues > opts.max_compute_queues {
                return Err(format!("refusing ROCm startup with {queues} active compute KFD queues (limit {})", opts.max_compute_queues));
            }
        }
        let bundle_dir = resolve_bundle_dir(opts.bundle_dir.as_deref())?;
        let model_root = resolve_model_dir(opts.model_dir.as_deref())?;

        let manifest_raw = std::fs::read(bundle_dir.join("manifest.json")).map_err(|e| format!("read manifest.json: {e}"))?;
        let manifest: Manifest = serde_json::from_slice(&manifest_raw).map_err(|e| format!("parse manifest.json: {e}"))?;
        manifest.validate()?;

        let cfg_raw = std::fs::read_to_string(bundle_dir.join(CONFIG_FILE)).map_err(|e| format!("read {CONFIG_FILE}: {e}"))?;
        let cfg: SetConfig = serde_json::from_str(&cfg_raw).map_err(|e| format!("parse {CONFIG_FILE}: {e}"))?;
        if cfg.pooling != "cls" && cfg.pooling != "mean" {
            return Err(format!("unsupported pooling `{}`", cfg.pooling));
        }
        if cfg.max_length == 0 || cfg.max_length > 2048 || cfg.set_heads == 0 || cfg.set_dim == 0 || !cfg.set_dim.is_multiple_of(cfg.set_heads) {
            return Err("invalid set_config dimensions".into());
        }
        let model_name = set_model_name(&cfg.base_model);
        if manifest.picker_model != model_name {
            return Err(format!("manifest picker_model `{}` != `{model_name}`", manifest.picker_model));
        }

        let rel = manifest.adapter_file.as_deref().unwrap_or(DEFAULT_WEIGHTS_FILE);
        if !safe_relative(rel) {
            return Err(format!("unsafe adapter_file `{rel}`"));
        }
        let weights_path = bundle_dir.join(rel).canonicalize().map_err(|e| format!("weights {rel}: {e}"))?;
        if !weights_path.starts_with(&bundle_dir) {
            return Err(format!("weights path escapes bundle: {rel}"));
        }

        let base_dir = model_root.join(&cfg.base_model).canonicalize().map_err(|e| format!("base model {}: {e}", cfg.base_model))?;
        if !base_dir.starts_with(&model_root) || !base_dir.is_dir() {
            return Err(format!("unsafe or missing base model `{}`", cfg.base_model));
        }
        let enc_cfg: EncoderConfig =
            serde_json::from_str(&std::fs::read_to_string(base_dir.join("config.json")).map_err(|e| format!("read config.json: {e}"))?)
                .map_err(|e| format!("parse config.json: {e}"))?;
        let tok = BpeTokenizer::from_file(&base_dir.join("tokenizer.json"))?;
        let st = MappedSafetensors::open_verified(&weights_path, Some(&manifest.weights_sha256))?;

        let (lib, _) = load_hip_lib(opts.hip_lib.as_deref())?;
        let hip = build_hip_engine(lib, &cfg, &enc_cfg, &st, opts.enable_graphs)?;

        Ok(NativeSetEngine { bundle_id: manifest.id, model_name, manifest_raw, cfg, tok, hip, last_error: None })
    }

    pub fn score(&mut self, query: &str, cands: &[String], verb: Option<&str>) -> Result<ScoreResult, String> {
        let t0 = Instant::now();
        if cands.is_empty() {
            return Ok(ScoreResult { scores: Vec::new(), logits: Vec::new(), abstention: 1.0, model: self.model_name.clone(), latency_ms: 0.0 });
        }
        let pairs = format_pairs(query, cands, &self.tok.specials, &self.cfg, None, verb);
        let all_logits = self.run_pairs(&pairs, &[cands.len()])?;
        let (scores, logits, abstention) = relative_scores(&all_logits)?;
        Ok(ScoreResult { scores, logits, abstention, model: self.model_name.clone(), latency_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0 })
    }

    pub fn score_batch(&mut self, items: &[(String, Vec<String>, Option<String>)]) -> Result<Vec<ScoreResult>, String> {
        let t0 = Instant::now();
        let mut results: Vec<ScoreResult> = items
            .iter()
            .map(|_| ScoreResult { scores: Vec::new(), logits: Vec::new(), abstention: 1.0, model: self.model_name.clone(), latency_ms: 0.0 })
            .collect();
        type BatchItem = (String, Vec<String>, Option<String>);
        let active: Vec<(usize, &BatchItem)> = items.iter().enumerate().filter(|(_, it)| !it.1.is_empty()).collect();
        if active.is_empty() {
            return Ok(results);
        }

        let mut start = 0usize;
        while start < active.len() {
            let mut end = start;
            let mut pair_count = 0usize;
            while end < active.len() {
                let next_len = active[end].1.1.len();
                if end > start && pair_count + next_len > MAX_ENGINE_PAIRS {
                    break;
                }
                pair_count += next_len;
                end += 1;
            }
            let slice: Vec<(String, Vec<String>, Option<String>)> = active[start..end].iter().map(|(_, it)| (*it).clone()).collect();
            let (pairs, sizes) = expand_batch_pairs(&slice, &self.tok.specials, &self.cfg);
            let flat = self.run_pairs(&pairs, &sizes)?;
            let mut off = 0usize;
            for (local_idx, &sz) in sizes.iter().enumerate() {
                let orig_idx = active[start + local_idx].0;
                let row = &flat[off..off + sz + 1];
                off += sz + 1;
                let (scores, logits, abstention) = relative_scores(row)?;
                results[orig_idx] = ScoreResult { scores, logits, abstention, model: self.model_name.clone(), latency_ms: 0.0 };
            }
            start = end;
        }
        let per_ms = if active.is_empty() { 0.0 } else { (t0.elapsed().as_secs_f64() * 1000.0) / active.len() as f64 };
        let rounded = (per_ms * 1000.0).round() / 1000.0;
        for (orig_idx, _) in active {
            results[orig_idx].latency_ms = rounded;
        }
        Ok(results)
    }

    fn run_pairs(&mut self, pairs: &[(String, String)], sizes: &[usize]) -> Result<Vec<f32>, String> {
        let n = pairs.len();
        if n > MAX_ENGINE_PAIRS {
            return Err(format!("pair count {n} exceeds max {MAX_ENGINE_PAIRS}"));
        }
        let encoded: Vec<Vec<u32>> = pairs.iter().map(|(a, b)| self.tok.encode_pair(a, b, self.cfg.max_length)).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| encoded[i].len());
        let lengths: Vec<usize> = order.iter().map(|&i| encoded[i].len()).collect();
        let padded_lengths: Vec<usize> = lengths.iter().map(|&w| (w.div_ceil(16) * 16).min(self.cfg.max_length).max(w)).collect();
        let ends = chunk_ends(&padded_lengths, PAIRS_PER_CHUNK, Some(MAX_CHUNK_TOKENS), true)?;

        let mut chunk_ids_bufs: Vec<Vec<i32>> = Vec::with_capacity(ends.len());
        let mut chunk_lens_bufs: Vec<Vec<i32>> = Vec::with_capacity(ends.len());
        let mut chunk_shapes: Vec<(i32, i32)> = Vec::with_capacity(ends.len());
        let pad = self.tok.pad_id as i32;
        let mut start = 0usize;
        for end in ends {
            let b = end - start;
            let s = padded_lengths[end - 1];
            let mut ids = vec![pad; b * s];
            let mut lens = Vec::with_capacity(b);
            for (row, &orig_idx) in order[start..end].iter().enumerate() {
                let seq = &encoded[orig_idx];
                lens.push(seq.len() as i32);
                let dst = &mut ids[row * s..row * s + seq.len()];
                for (d, &tok_id) in dst.iter_mut().zip(seq.iter()) {
                    *d = tok_id as i32;
                }
            }
            chunk_ids_bufs.push(ids);
            chunk_lens_bufs.push(lens);
            chunk_shapes.push((b as i32, s as i32));
            start = end;
        }
        let chunks: Vec<EttinChunkDesc> = chunk_ids_bufs
            .iter()
            .zip(chunk_lens_bufs.iter())
            .zip(chunk_shapes.iter())
            .map(|((ids, lens), &(b, s))| EttinChunkDesc { input_ids: ids.as_ptr(), seq_lens: lens.as_ptr(), batch_size: b, seq_len: s })
            .collect();

        let mut restore = vec![0i32; n];
        for (pos, &orig_idx) in order.iter().enumerate() {
            restore[orig_idx] = pos as i32;
        }
        let q_sizes: Vec<i32> = sizes.iter().map(|&s| s as i32).collect();
        let total_logits: usize = sizes.iter().map(|&s| s + 1).sum();
        let mut out_logits = vec![0.0f32; total_logits];
        if let Err(e) = self.hip.score(&chunks, &restore, &q_sizes, &mut out_logits) {
            self.last_error = Some(e.clone());
            return Err(e);
        }
        self.last_error = None;
        Ok(out_logits)
    }

    pub fn cached_graphs(&self) -> i32 {
        self.hip.info().map(|i| i.cached_graphs).unwrap_or(0)
    }

    pub fn warm(&mut self) -> Result<(), String> {
        for count in [8usize, 16, 32, 48] {
            let cands: Vec<String> = (0..count).map(|i| format!("button | Item {i} | Main |  | ")).collect();
            self.score("Click Save in dialog", &cands, Some("click"))?;
            self.score("Click Save in dialog", &cands, Some("click"))?;
        }
        Ok(())
    }

    pub fn healthz_json(&self) -> serde_json::Value {
        let info = self.hip.info().ok();
        let backend = match info.as_ref() {
            Some(i) if i.graphs_enabled => "native_hip_graphs",
            _ => "native_hip",
        };
        serde_json::json!({
            "ok": true,
            "model": self.model_name,
            "models": [self.model_name],
            "bundle_id": self.bundle_id,
            "bundle_mode": "set",
            "dtype": "fp16",
            "device": "hip:0",
            "backend": backend,
            "vram_weights_bytes": info.as_ref().map(|i| i.vram_weights_bytes).unwrap_or(0),
            "vram_workspace_bytes": info.as_ref().map(|i| i.vram_workspace_bytes).unwrap_or(0),
            "cached_graphs": info.as_ref().map(|i| i.cached_graphs).unwrap_or(0),
            "gpu_device": info.as_ref().map(|i| i.device_name.as_str()).unwrap_or(""),
            "gpu_arch": info.as_ref().map(|i| i.arch_name.as_str()).unwrap_or(""),
            "last_error": self.last_error,
        })
    }
}
