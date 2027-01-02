use super::ffi_types::{Qwen4Config, Qwen4LayerWeights, Qwen4MtpWeights, Qwen4TensorDesc, Qwen4WeightsDesc};
use super::gguf::{GgufVal, MappedGguf};
use super::ple::{PleParams, validate_ple_ranges};
use std::ffi::c_void;

pub fn tensor_desc(gguf: &MappedGguf, name: &str) -> Result<Qwen4TensorDesc, String> {
    let (info, bytes) = gguf.tensor_bytes(name)?;
    if info.dims.is_empty() || info.dims.len() > 3 {
        return Err(format!("unsupported tensor rank {} for `{name}`", info.dims.len()));
    }
    let ne0 = i32::try_from(info.dims[0]).map_err(|_| format!("ne0 overflow for `{name}`"))?;
    let ne1 = i32::try_from(*info.dims.get(1).unwrap_or(&1)).map_err(|_| format!("ne1 overflow for `{name}`"))?;
    let ne2 = i32::try_from(*info.dims.get(2).unwrap_or(&1)).map_err(|_| format!("ne2 overflow for `{name}`"))?;
    Ok(Qwen4TensorDesc { data: bytes.as_ptr() as *const c_void, nbytes: bytes.len(), dtype: info.dtype, ne0, ne1, ne2 })
}

pub fn kv_u32(gguf: &MappedGguf, key: &str, default: u32) -> u32 {
    gguf.kv.get(key).and_then(GgufVal::as_u32).unwrap_or(default)
}

pub fn kv_f32(gguf: &MappedGguf, key: &str, default: f32) -> f32 {
    gguf.kv.get(key).and_then(GgufVal::as_f32).unwrap_or(default)
}

pub fn extract_ple_params(gguf: &MappedGguf, default_eos: i32) -> Result<PleParams, String> {
    let head_dim = kv_u32(gguf, "qwen4exp.embedding_length_per_layer_input", 128) as usize;
    let ngram = kv_u32(gguf, "qwen4exp.ple.ngram_size", 3) as usize;
    let heads_per_ngram = kv_u32(gguf, "qwen4exp.ple.heads_per_ngram", 8) as usize;
    let eos_token_id = kv_u32(gguf, "qwen4exp.ple.eos_token_id", default_eos as u32) as i32;
    let multipliers = match gguf.kv.get("qwen4exp.ple.layer_multipliers") {
        Some(GgufVal::ArrU64(v)) if v.len() >= 3 => [v[0], v[1], v[2]],
        _ => return Err("missing qwen4exp.ple.layer_multipliers".into()),
    };
    let head_offsets = match gguf.kv.get("qwen4exp.ple.head_offsets") {
        Some(GgufVal::ArrU64(v)) => v.clone(),
        _ => return Err("missing qwen4exp.ple.head_offsets".into()),
    };
    let head_vocab_sizes = match gguf.kv.get("qwen4exp.ple.head_vocab_sizes") {
        Some(GgufVal::ArrU64(v)) => v.clone(),
        _ => return Err("missing qwen4exp.ple.head_vocab_sizes".into()),
    };
    let n_heads = ngram.saturating_sub(1).saturating_mul(heads_per_ngram);
    if n_heads == 0 || n_heads > 32 || head_offsets.len() < n_heads || head_vocab_sizes.len() < n_heads || head_vocab_sizes.iter().take(n_heads).any(|&v| v == 0) {
        return Err("ple head metadata invalid or truncated".into());
    }
    Ok(PleParams { head_dim, n_heads, heads_per_ngram, eos_token_id, multipliers, head_offsets, head_vocab_sizes })
}

pub fn build_layer_weights(gguf: &MappedGguf, il: usize, is_recr: bool, has_ple: bool) -> Result<Qwen4LayerWeights, String> {
    let p = format!("blk.{il}");
    let mut w = Qwen4LayerWeights {
        is_recurrent: i32::from(is_recr),
        has_ple: i32::from(has_ple),
        hc_attn_norm: tensor_desc(gguf, &format!("{p}.hc_attn_norm.weight"))?,
        hc_attn_down_inject: tensor_desc(gguf, &format!("{p}.hc_attn_down_inject.weight"))?,
        hc_attn_up: tensor_desc(gguf, &format!("{p}.hc_attn_up.weight"))?,
        hc_ffn_norm: tensor_desc(gguf, &format!("{p}.hc_ffn_norm.weight"))?,
        hc_ffn_down_inject: tensor_desc(gguf, &format!("{p}.hc_ffn_down_inject.weight"))?,
        hc_ffn_up: tensor_desc(gguf, &format!("{p}.hc_ffn_up.weight"))?,
        ffn_gate_inp: tensor_desc(gguf, &format!("{p}.ffn_gate_inp.weight"))?,
        ffn_gate_exps: tensor_desc(gguf, &format!("{p}.ffn_gate_exps.weight"))?,
        ffn_up_exps: tensor_desc(gguf, &format!("{p}.ffn_up_exps.weight"))?,
        ffn_down_exps: tensor_desc(gguf, &format!("{p}.ffn_down_exps.weight"))?,
        ffn_gate_inp_shexp: tensor_desc(gguf, &format!("{p}.ffn_gate_inp_shexp.weight"))?,
        ffn_gate_shexp: tensor_desc(gguf, &format!("{p}.ffn_gate_shexp.weight"))?,
        ffn_up_shexp: tensor_desc(gguf, &format!("{p}.ffn_up_shexp.weight"))?,
        ffn_down_shexp: tensor_desc(gguf, &format!("{p}.ffn_down_shexp.weight"))?,
        ..Qwen4LayerWeights::default()
    };
    if is_recr {
        w.attn_qkv_gate = tensor_desc(gguf, &format!("{p}.attn_qkv_gate.weight"))?;
        w.ssm_beta_alpha = tensor_desc(gguf, &format!("{p}.ssm_beta_alpha.weight"))?;
        w.ssm_conv1d = tensor_desc(gguf, &format!("{p}.ssm_conv1d.weight"))?;
        w.ssm_dt = tensor_desc(gguf, &format!("{p}.ssm_dt.bias"))?;
        w.ssm_a = tensor_desc(gguf, &format!("{p}.ssm_a"))?;
        w.ssm_norm = tensor_desc(gguf, &format!("{p}.ssm_norm.weight"))?;
        w.ssm_out = tensor_desc(gguf, &format!("{p}.ssm_out.weight"))?;
    } else {
        w.attn_q = tensor_desc(gguf, &format!("{p}.attn_q.weight"))?;
        w.attn_k = tensor_desc(gguf, &format!("{p}.attn_k.weight"))?;
        w.attn_v = tensor_desc(gguf, &format!("{p}.attn_v.weight"))?;
        w.attn_q_norm = tensor_desc(gguf, &format!("{p}.attn_q_norm.weight"))?;
        w.attn_k_norm = tensor_desc(gguf, &format!("{p}.attn_k_norm.weight"))?;
        w.attn_output = tensor_desc(gguf, &format!("{p}.attn_output.weight"))?;
    }
    if has_ple {
        w.ple_key = tensor_desc(gguf, &format!("{p}.ple_key.weight"))?;
        w.ple_value = tensor_desc(gguf, &format!("{p}.ple_value.weight"))?;
        w.ple_norm_key = tensor_desc(gguf, &format!("{p}.ple_norm_key.weight"))?;
        w.ple_norm_query = tensor_desc(gguf, &format!("{p}.ple_norm_query.weight"))?;
        w.ple_norm_conv = tensor_desc(gguf, &format!("{p}.ple_norm_conv.weight"))?;
        w.ple_conv1d = tensor_desc(gguf, &format!("{p}.ple_conv1d.weight"))?;
    }
    Ok(w)
}

pub struct PreparedWeights {
    pub layers: Vec<Qwen4LayerWeights>,
    pub mtp: Option<Qwen4MtpWeights>,
    pub output_hc_norm: Qwen4TensorDesc,
    pub output_hc_down: Qwen4TensorDesc,
    pub output_hc_up: Qwen4TensorDesc,
    pub output: Qwen4TensorDesc,
}

impl PreparedWeights {
    pub fn as_desc(&self) -> Qwen4WeightsDesc {
        Qwen4WeightsDesc {
            layers: self.layers.as_ptr(),
            mtp: self.mtp.as_ref().map_or(std::ptr::null(), |m| m as *const Qwen4MtpWeights),
            output_hc_norm: self.output_hc_norm,
            output_hc_down: self.output_hc_down,
            output_hc_up: self.output_hc_up,
            output: self.output,
        }
    }
}

pub fn build_config_and_weights(
    gguf: &MappedGguf,
    vocab_len: usize,
    ple: &PleParams,
    max_ctx: usize,
    enable_graphs: bool,
    enable_mtp: bool,
) -> Result<(Qwen4Config, PreparedWeights), String> {
    let arch = gguf.kv.get("general.architecture").and_then(GgufVal::as_str);
    if arch != Some("qwen4exp") {
        return Err(format!("unsupported gguf architecture: {:?}", arch));
    }
    if max_ctx == 0 || max_ctx > 2048 {
        return Err(format!("max_ctx {max_ctx} out of supported range 1..=2048"));
    }
    let indexer_top_k = gguf
        .kv
        .get("qwen4exp.attention.indexer.top_k")
        .and_then(GgufVal::as_u32)
        .ok_or("missing qwen4exp.attention.indexer.top_k")? as usize;
    if indexer_top_k < max_ctx {
        return Err(format!("qwen4exp.attention.indexer.top_k ({indexer_top_k}) < max_ctx ({max_ctx}); dense attention is not equivalent"));
    }
    validate_ple_ranges(gguf, ple)?;
    let n_layer_all = kv_u32(gguf, "qwen4exp.block_count", 41) as usize;
    let nextn = kv_u32(gguf, "qwen4exp.nextn_predict_layers", 1) as usize;
    if n_layer_all == 0 || n_layer_all > 256 || nextn >= n_layer_all {
        return Err(format!("invalid layer counts block_count={n_layer_all} nextn={nextn}"));
    }
    let n_layer = n_layer_all - nextn;
    let has_mtp = enable_mtp && nextn >= 1;
    let ple_layer = match gguf.kv.get("qwen4exp.ple.layers") {
        Some(GgufVal::ArrI32(v)) if v.len() == 1 => v[0],
        Some(GgufVal::ArrU32(v)) if v.len() == 1 => i32::try_from(v[0]).map_err(|_| "ple_layer overflow")?,
        Some(_) => return Err("only a single PLE layer is supported in qwen4exp.ple.layers".into()),
        None => 1,
    };
    if ple_layer < 0 || (ple_layer as usize) >= n_layer {
        return Err(format!("invalid ple_layer {ple_layer} for {n_layer} trunk layers"));
    }
    let n_embd = kv_u32(gguf, "qwen4exp.embedding_length", 2048) as usize;
    if ple.n_heads * ple.head_dim != n_embd {
        return Err("ple embedding width does not match n_embd".into());
    }
    let recr_flags: Vec<bool> = match gguf.kv.get("qwen4exp.attention.recurrent_layers") {
        Some(GgufVal::ArrBool(v)) => v.clone(),
        _ => (0..n_layer_all).map(|i| i < n_layer && (i + 1) % 4 != 0).collect(),
    };
    let cfg = Qwen4Config {
        n_vocab: vocab_len as i32,
        n_embd: n_embd as i32,
        n_layer: n_layer as i32,
        has_mtp: i32::from(has_mtp),
        hc_mult: kv_u32(gguf, "qwen4exp.hyper_connection.count", 4) as i32,
        hc_low_rank: kv_u32(gguf, "qwen4exp.hyper_connection.low_rank", 256) as i32,
        n_head: kv_u32(gguf, "qwen4exp.attention.head_count", 16) as i32,
        n_head_kv: kv_u32(gguf, "qwen4exp.attention.head_count_kv", 2) as i32,
        head_dim: kv_u32(gguf, "qwen4exp.attention.key_length", 256) as i32,
        rope_dim: kv_u32(gguf, "qwen4exp.rope.dimension_count", 64) as i32,
        rope_freq_base: kv_f32(gguf, "qwen4exp.rope.freq_base", 10_000_000.0),
        norm_eps: kv_f32(gguf, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6),
        n_expert: kv_u32(gguf, "qwen4exp.expert_count", 256) as i32,
        n_expert_used: kv_u32(gguf, "qwen4exp.expert_used_count", 8) as i32,
        ffn_exp: kv_u32(gguf, "qwen4exp.expert_feed_forward_length", 512) as i32,
        ffn_shexp: kv_u32(gguf, "qwen4exp.expert_shared_feed_forward_length", 512) as i32,
        ssm_conv_kernel: kv_u32(gguf, "qwen4exp.ssm.conv_kernel", 4) as i32,
        ssm_state_size: kv_u32(gguf, "qwen4exp.ssm.state_size", 128) as i32,
        ssm_n_group: kv_u32(gguf, "qwen4exp.ssm.group_count", 16) as i32,
        ssm_dt_rank: kv_u32(gguf, "qwen4exp.ssm.time_step_rank", 32) as i32,
        ssm_d_inner: kv_u32(gguf, "qwen4exp.ssm.inner_size", 4096) as i32,
        full_attn_interval: kv_u32(gguf, "qwen4exp.full_attention_interval", 4) as i32,
        ple_layer,
        ple_conv_kernel: kv_u32(gguf, "qwen4exp.ple.conv_kernel", 4) as i32,
        ple_ngram_size: kv_u32(gguf, "qwen4exp.ple.ngram_size", 3) as i32,
        max_ctx: max_ctx as i32,
        max_batch: 16,
        enable_graphs: i32::from(enable_graphs),
    };
    let mut layers = Vec::with_capacity(n_layer);
    for l in 0..n_layer {
        let is_r = *recr_flags.get(l).unwrap_or(&false);
        let is_p = (l as i32) == ple_layer;
        layers.push(build_layer_weights(gguf, l, is_r, is_p)?);
    }
    let mtp = if has_mtp {
        let p = format!("blk.{n_layer}");
        Some(Qwen4MtpWeights {
            layer: build_layer_weights(gguf, n_layer, false, false)?,
            enorm: tensor_desc(gguf, &format!("{p}.nextn.enorm.weight"))?,
            hnorm: tensor_desc(gguf, &format!("{p}.nextn.hnorm.weight"))?,
            eh_proj: tensor_desc(gguf, &format!("{p}.nextn.eh_proj.weight"))?,
            hc_head_norm: tensor_desc(gguf, &format!("{p}.nextn.hc_head_norm.weight"))?,
            hc_head_down: tensor_desc(gguf, &format!("{p}.nextn.hc_head_down.weight"))?,
            hc_head_up: tensor_desc(gguf, &format!("{p}.nextn.hc_head_up.weight"))?,
        })
    } else {
        None
    };
    let weights = PreparedWeights {
        layers,
        mtp,
        output_hc_norm: tensor_desc(gguf, "output_hc_norm.weight")?,
        output_hc_down: tensor_desc(gguf, "output_hc_down.weight")?,
        output_hc_up: tensor_desc(gguf, "output_hc_up.weight")?,
        output: tensor_desc(gguf, "output.weight")?,
    };
    Ok((cfg, weights))
}
