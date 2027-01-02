use super::ffi_types::{Qwen4Config, Qwen4HipInfo};
use super::gguf::MappedGguf;
use super::hip_ffi::{Qwen4Hip, Qwen4HipLib, default_qwen4_lib_candidates};
use super::ple::{PleParams, compute_ple_embd, prefetch_ple_rows};
use super::tokenizer::Qwen4Tokenizer;
use super::weights::{build_config_and_weights, extract_ple_params};
use crate::pick::native::{MAX_DESKTOP_COMPUTE_QUEUES, inspect_kfd_compute_queues};
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct Qwen4Opts {
    pub model_path: PathBuf,
    pub hip_lib: Option<PathBuf>,
    pub max_ctx: usize,
    pub enable_graphs: bool,
    pub enable_mtp: bool,
    pub enforce_kfd_cap: bool,
}

#[derive(Debug, Clone)]
pub enum GenError {
    Client(String),
    ShuttingDown,
    Hip(String),
}

impl fmt::Display for GenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GenError::Client(s) | GenError::Hip(s) => f.write_str(s),
            GenError::ShuttingDown => f.write_str("server shutting down"),
        }
    }
}

pub struct GenerationResult {
    pub text: String,
    pub token_ids: Vec<i32>,
    pub finish_reason: &'static str,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub decode_tps: f64,
    pub mtp_drafted: usize,
    pub mtp_accepted: usize,
}

pub struct NativeQwen4Engine {
    gguf: MappedGguf,
    pub tok: Arc<Qwen4Tokenizer>,
    ple: PleParams,
    cfg: Qwen4Config,
    hip: Qwen4Hip,
    saved_prefix_tokens: Vec<i32>,
    tok_buf: Vec<f32>,
    ple_buf: Vec<f32>,
}

fn load_hip_lib(explicit: Option<&std::path::Path>) -> Result<Qwen4HipLib, String> {
    let mut errs = Vec::new();
    for cand in default_qwen4_lib_candidates(explicit)? {
        if cand.is_file() {
            match Qwen4HipLib::load(&cand) {
                Ok(lib) => return Ok(lib),
                Err(e) => errs.push(e),
            }
        }
    }
    Err(format!("could not load libqwen4_hip.so (pass --hip-lib or set PERTINAX_QWEN4_HIP_LIB): {}", errs.join("; ")))
}

impl NativeQwen4Engine {
    pub fn load(opts: &Qwen4Opts) -> Result<NativeQwen4Engine, String> {
        if opts.enforce_kfd_cap {
            let (total, _) = inspect_kfd_compute_queues(true)?;
            if total > MAX_DESKTOP_COMPUTE_QUEUES {
                return Err(format!("refusing GPU load: {total} active type=0 KFD compute queues exceed cap {MAX_DESKTOP_COMPUTE_QUEUES}"));
            }
        }
        let gguf = MappedGguf::open(&opts.model_path)?;
        let tok = Arc::new(Qwen4Tokenizer::from_gguf(&gguf)?);
        let ple = extract_ple_params(&gguf, tok.endoftext_id)?;
        let (cfg, prepared) = build_config_and_weights(&gguf, tok.id_to_token.len(), &ple, opts.max_ctx, opts.enable_graphs, opts.enable_mtp)?;
        let wdesc = prepared.as_desc();
        let lib = load_hip_lib(opts.hip_lib.as_deref())?;
        let hip = Qwen4Hip::create(lib, &cfg, &wdesc)?;
        gguf.release_weight_shard_pages();
        let n_embd = cfg.n_embd as usize;
        Ok(NativeQwen4Engine {
            gguf,
            tok,
            ple,
            cfg,
            hip,
            saved_prefix_tokens: Vec::new(),
            tok_buf: vec![0.0f32; n_embd * 64],
            ple_buf: vec![0.0f32; n_embd * 64],
        })
    }

    pub fn info(&self) -> Qwen4HipInfo {
        self.hip.info()
    }

    pub fn max_ctx(&self) -> usize {
        self.cfg.max_ctx as usize
    }

    pub fn reset_after_error(&mut self) -> Result<(), String> {
        self.saved_prefix_tokens.clear();
        self.hip.reset()
    }

    fn fill_token_inputs(&mut self, history: &[i32], start: usize, count: usize) -> Result<(), String> {
        let n_embd = self.cfg.n_embd as usize;
        let need = count.checked_mul(n_embd).ok_or("input buffer size overflow")?;
        if self.tok_buf.len() < need {
            self.tok_buf.resize(need, 0.0);
            self.ple_buf.resize(need, 0.0);
        }
        if count > 1 {
            prefetch_ple_rows(&self.gguf, history, start, count, &self.ple);
        }
        for i in 0..count {
            let idx = start + i;
            let cur = history[idx];
            let p1 = if idx >= 1 { history[idx - 1] } else { -1 };
            let p2 = if idx >= 2 { history[idx - 2] } else { -1 };
            self.gguf.lookup_token_embd_bf16(cur, &mut self.tok_buf[i * n_embd..(i + 1) * n_embd])?;
            compute_ple_embd(&self.gguf, cur, p1, p2, &self.ple, &mut self.ple_buf[i * n_embd..(i + 1) * n_embd])?;
        }
        Ok(())
    }

    fn is_stop_tok(&self, tok: i32) -> bool {
        tok == self.tok.im_end_id || tok == self.tok.endoftext_id || tok == self.tok.eos_id
    }

    pub fn pin_prefix(&mut self, prefix_tokens: &[i32]) -> Result<(), String> {
        if prefix_tokens.is_empty() || prefix_tokens.len() >= self.cfg.max_ctx as usize {
            return Err("invalid prefix token length".into());
        }
        self.saved_prefix_tokens.clear();
        self.hip.reset()?;
        self.fill_token_inputs(prefix_tokens, 0, prefix_tokens.len())?;
        let n_embd = self.cfg.n_embd as usize;
        let _ = self.hip.prefill_batch(
            0,
            prefix_tokens.len() as i32,
            &self.tok_buf[..prefix_tokens.len() * n_embd],
            &self.ple_buf[..prefix_tokens.len() * n_embd],
            false,
        )?;
        self.hip.save_prefix(prefix_tokens.len() as i32)?;
        self.saved_prefix_tokens = prefix_tokens.to_vec();
        Ok(())
    }

    pub fn generate_greedy(
        &mut self,
        prompt_tokens: &[i32],
        max_new: usize,
        pin_sys_len: Option<usize>,
        stop_flag: Option<&AtomicBool>,
    ) -> Result<GenerationResult, GenError> {
        if prompt_tokens.is_empty() {
            return Err(GenError::Client("empty prompt".into()));
        }
        if max_new == 0 {
            return Err(GenError::Client("max_new must be positive".into()));
        }
        if stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Err(GenError::ShuttingDown);
        }
        let max_ctx = self.cfg.max_ctx as usize;
        let rem_budget = max_ctx
            .checked_sub(prompt_tokens.len())
            .ok_or_else(|| GenError::Client(format!("prompt ({}) exceeds max_ctx ({max_ctx})", prompt_tokens.len())))?;
        if max_new > rem_budget {
            return Err(GenError::Client(format!("prompt ({}) + max_new ({max_new}) exceeds max_ctx ({max_ctx})", prompt_tokens.len())));
        }

        let t_p0 = Instant::now();
        let mut prefill_start = 0usize;
        let mut cached_tokens = 0usize;
        if !self.saved_prefix_tokens.is_empty()
            && prompt_tokens.len() > self.saved_prefix_tokens.len()
            && prompt_tokens[..self.saved_prefix_tokens.len()] == self.saved_prefix_tokens[..]
        {
            let restored = self.hip.restore_prefix().map_err(GenError::Hip)? as usize;
            prefill_start = restored;
            cached_tokens = restored;
        } else if let Some(plen) = pin_sys_len
            && plen > 16
            && plen < prompt_tokens.len()
        {
            self.pin_prefix(&prompt_tokens[..plen]).map_err(GenError::Hip)?;
            if stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                return Err(GenError::ShuttingDown);
            }
            prefill_start = plen;
        } else {
            self.hip.reset().map_err(GenError::Hip)?;
        }

        let remain = prompt_tokens.len() - prefill_start;
        let n_embd = self.cfg.n_embd as usize;
        self.fill_token_inputs(prompt_tokens, prefill_start, remain).map_err(GenError::Hip)?;
        let mut next_tok = self
            .hip
            .prefill_batch(prefill_start as i32, remain as i32, &self.tok_buf[..remain * n_embd], &self.ple_buf[..remain * n_embd], true)
            .map_err(GenError::Hip)?;
        let prompt_ms = t_p0.elapsed().as_secs_f64() * 1000.0;

        let t_d0 = Instant::now();
        let mut history = prompt_tokens.to_vec();
        let mut generated = Vec::with_capacity(max_new);
        let mut mtp_drafted = 0usize;
        let mut mtp_accepted = 0usize;
        let mut draft_embd = vec![0.0f32; n_embd];
        let mut hit_eos = false;

        while generated.len() < max_new {
            if stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                return Err(GenError::ShuttingDown);
            }
            if self.is_stop_tok(next_tok) {
                hit_eos = true;
                break;
            }
            let pos0 = history.len();
            generated.push(next_tok);
            history.push(next_tok);
            if generated.len() >= max_new {
                break;
            }

            let rem_gen = max_new - generated.len();
            let rem_ctx = max_ctx.saturating_sub(history.len());
            if self.cfg.has_mtp != 0 && rem_gen >= 2 && rem_ctx >= 4 {
                let max_d = 3usize.min(rem_gen - 1).min(rem_ctx - 1);
                let mut drafts = [0i32; 3];
                let mut n_draft = 0usize;
                let mut feed_tok = next_tok;
                for (d, slot) in drafts.iter_mut().take(max_d).enumerate() {
                    self.gguf.lookup_token_embd_bf16(feed_tok, &mut draft_embd).map_err(GenError::Hip)?;
                    let dt = self.hip.mtp_draft((pos0 + d) as i32, d == 0, &draft_embd).map_err(GenError::Hip)?;
                    *slot = dt;
                    n_draft += 1;
                    feed_tok = dt;
                    if self.is_stop_tok(dt) {
                        break;
                    }
                }
                let mut spec_hist = history.clone();
                spec_hist.extend_from_slice(&drafts[..n_draft]);
                let m = 1 + n_draft;
                self.fill_token_inputs(&spec_hist, pos0, m).map_err(GenError::Hip)?;
                let mut verify_ids = [0i32; 4];
                self.hip
                    .mtp_verify(pos0 as i32, &self.tok_buf[..m * n_embd], &self.ple_buf[..m * n_embd], &mut verify_ids[..m])
                    .map_err(GenError::Hip)?;
                let mut k_acc = 0usize;
                let mut hit_stop = false;
                while k_acc < n_draft && drafts[k_acc] == verify_ids[k_acc] {
                    let dt = drafts[k_acc];
                    k_acc += 1;
                    if self.is_stop_tok(dt) {
                        hit_eos = true;
                        hit_stop = true;
                        break;
                    }
                    generated.push(dt);
                    history.push(dt);
                    if generated.len() >= max_new {
                        hit_stop = true;
                        break;
                    }
                }
                mtp_drafted += n_draft;
                mtp_accepted += k_acc;
                let n_committed = (1 + k_acc).min(m);
                self.hip.mtp_commit(pos0 as i32, n_committed as i32, m as i32).map_err(GenError::Hip)?;
                if hit_stop {
                    break;
                }
                next_tok = verify_ids[k_acc];
            } else {
                self.fill_token_inputs(&history, pos0, 1).map_err(GenError::Hip)?;
                next_tok = self.hip.step_decode(pos0 as i32, &self.tok_buf[..n_embd], &self.ple_buf[..n_embd], None, None).map_err(GenError::Hip)?;
            }
        }
        let decode_ms = t_d0.elapsed().as_secs_f64() * 1000.0;
        let steps = generated.len().saturating_sub(1);
        let decode_tps = if steps > 0 && decode_ms > 0.0 { (steps as f64) / (decode_ms / 1000.0) } else { 0.0 };
        let text = self.tok.decode_tokens(&generated);
        let finish_reason = if hit_eos { "stop" } else { "length" };
        Ok(GenerationResult {
            text,
            token_ids: generated,
            finish_reason,
            prompt_tokens: prompt_tokens.len(),
            cached_tokens,
            prompt_ms,
            decode_ms,
            decode_tps,
            mtp_drafted,
            mtp_accepted,
        })
    }
}
