use super::SetConfig;
use super::format::PAIRS_PER_CHUNK;
use super::hip_ffi::{EttinConfig, EttinLayerWeights, EttinSetLayerWeights, EttinWeights, HipEngine, HipLib};
use super::safetensors::{F32Tensor, MappedSafetensors};
use serde::Deserialize;
use std::collections::HashSet;

pub const MAX_ENGINE_PAIRS: usize = 1024;
pub const MAX_CHUNK_TOKENS: usize = 8192;

#[derive(Debug, Deserialize)]
pub struct EncoderConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_local_attn")]
    pub local_attention: usize,
    #[serde(default = "default_global_step")]
    pub global_attn_every_n_layers: usize,
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f32,
    #[serde(default)]
    pub rope_parameters: Option<RopeParams>,
    #[serde(default)]
    pub global_rope_theta: Option<f32>,
    #[serde(default)]
    pub local_rope_theta: Option<f32>,
}

#[derive(Debug, Deserialize)]
pub struct RopeParams {
    pub full_attention: Option<RopeSpec>,
    pub sliding_attention: Option<RopeSpec>,
}

#[derive(Debug, Deserialize)]
pub struct RopeSpec {
    pub rope_theta: f32,
}

fn default_local_attn() -> usize {
    128
}

fn default_global_step() -> usize {
    3
}

fn default_norm_eps() -> f32 {
    1e-5
}

struct OwnedLayerBufs<'a> {
    attn_norm: Option<F32Tensor<'a>>,
    wqkv: F32Tensor<'a>,
    wo: F32Tensor<'a>,
    mlp_norm: F32Tensor<'a>,
    wi: F32Tensor<'a>,
    wo_mlp: F32Tensor<'a>,
}

struct OwnedSetLayerBufs<'a> {
    norm1_w: F32Tensor<'a>,
    norm1_b: F32Tensor<'a>,
    in_proj_w: F32Tensor<'a>,
    in_proj_b: F32Tensor<'a>,
    out_proj_w: F32Tensor<'a>,
    out_proj_b: F32Tensor<'a>,
    norm2_w: F32Tensor<'a>,
    norm2_b: F32Tensor<'a>,
    lin1_w: F32Tensor<'a>,
    lin1_b: F32Tensor<'a>,
    lin2_w: F32Tensor<'a>,
    lin2_b: F32Tensor<'a>,
}

pub fn resolve_uniform_rope_theta(enc: &EncoderConfig) -> Result<f32, String> {
    let global = enc
        .rope_parameters
        .as_ref()
        .and_then(|r| r.full_attention.as_ref())
        .map(|s| s.rope_theta)
        .or(enc.global_rope_theta)
        .unwrap_or(160000.0);
    let local = enc
        .rope_parameters
        .as_ref()
        .and_then(|r| r.sliding_attention.as_ref())
        .map(|s| s.rope_theta)
        .or(enc.local_rope_theta)
        .unwrap_or(10000.0);
    if !global.is_finite() || global <= 0.0 {
        return Err(format!("invalid global rope_theta {global}"));
    }
    if !local.is_finite() || (local - global).abs() > 1e-3 {
        return Err(format!("unsupported distinct local rope_theta ({local}) != global rope_theta ({global})"));
    }
    Ok(global)
}

pub fn expected_tensor_names(cfg: &SetConfig, enc: &EncoderConfig) -> HashSet<String> {
    let mut names = HashSet::with_capacity(enc.num_hidden_layers * 6 + cfg.set_layers * 12 + 16);
    for n in [
        "encoder.embeddings.tok_embeddings.weight",
        "encoder.embeddings.norm.weight",
        "encoder.final_norm.weight",
        "dense.weight",
        "norm.weight",
        "norm.bias",
        "base_out.weight",
        "base_out.bias",
        "proj.weight",
        "proj.bias",
        "none_vec",
        "none_logit",
        "delta.weight",
        "delta.bias",
    ] {
        names.insert(n.into());
    }
    for l in 0..enc.num_hidden_layers {
        let p = format!("encoder.layers.{l}");
        if l > 0 {
            names.insert(format!("{p}.attn_norm.weight"));
        }
        for s in ["attn.Wqkv.weight", "attn.Wo.weight", "mlp_norm.weight", "mlp.Wi.weight", "mlp.Wo.weight"] {
            names.insert(format!("{p}.{s}"));
        }
    }
    for sl in 0..cfg.set_layers {
        let p = format!("set_head.layers.{sl}");
        for s in [
            "norm1.weight",
            "norm1.bias",
            "self_attn.in_proj_weight",
            "self_attn.in_proj_bias",
            "self_attn.out_proj.weight",
            "self_attn.out_proj.bias",
            "norm2.weight",
            "norm2.bias",
            "linear1.weight",
            "linear1.bias",
            "linear2.weight",
            "linear2.bias",
        ] {
            names.insert(format!("{p}.{s}"));
        }
    }
    names
}

pub fn validate_tensor_inventory<'a>(cfg: &SetConfig, enc: &EncoderConfig, present: impl IntoIterator<Item = &'a str>) -> Result<(), String> {
    let expected = expected_tensor_names(cfg, enc);
    let mut seen = HashSet::with_capacity(expected.len());
    let mut extra = Vec::new();
    for name in present {
        if !expected.contains(name) {
            extra.push(name.to_string());
        } else {
            seen.insert(name);
        }
    }
    if !extra.is_empty() {
        extra.sort();
        extra.truncate(4);
        return Err(format!("unexpected tensors in weights (config/bundle mismatch): {}", extra.join(", ")));
    }
    if seen.len() != expected.len() {
        let mut missing: Vec<String> = expected.iter().filter(|k| !seen.contains(k.as_str())).cloned().collect();
        missing.sort();
        missing.truncate(4);
        return Err(format!("missing required tensors in weights: {}", missing.join(", ")));
    }
    Ok(())
}

pub fn validate_encoder_config(cfg: &SetConfig, enc: &EncoderConfig) -> Result<f32, String> {
    if enc.vocab_size == 0 || enc.num_hidden_layers == 0 || enc.intermediate_size == 0 || enc.global_attn_every_n_layers == 0 {
        return Err("encoder config contains zero dimension or global_attn_every_n_layers".into());
    }
    if enc.hidden_size == 0 || enc.hidden_size > 2048 || enc.num_attention_heads == 0 || !enc.hidden_size.is_multiple_of(enc.num_attention_heads) || enc.hidden_size / enc.num_attention_heads != 64 {
        return Err("unsupported encoder hidden_size/num_attention_heads (expected head_dim=64, hidden<=2048)".into());
    }
    if cfg.set_dim == 0 || cfg.set_dim > 2048 || cfg.set_heads == 0 || !cfg.set_dim.is_multiple_of(cfg.set_heads) || cfg.set_dim / cfg.set_heads > 64 || cfg.set_ffn == 0 {
        return Err("unsupported set_head dimensions".into());
    }
    resolve_uniform_rope_theta(enc)
}

pub fn build_hip_engine(lib: HipLib, cfg: &SetConfig, enc: &EncoderConfig, st: &MappedSafetensors, enable_graphs: bool) -> Result<HipEngine, String> {
    let rope_theta = validate_encoder_config(cfg, enc)?;
    validate_tensor_inventory(cfg, enc, st.tensors.keys().map(String::as_str))?;
    let h = enc.hidden_size;
    let inter = enc.intermediate_size;
    let d = cfg.set_dim;
    let ffn = cfg.set_ffn;

    let tok_embeddings = st.tensor_f32("encoder.embeddings.tok_embeddings.weight", &[enc.vocab_size, h])?;
    let emb_norm = st.tensor_f32("encoder.embeddings.norm.weight", &[h])?;
    let final_norm = st.tensor_f32("encoder.final_norm.weight", &[h])?;

    let mut owned_layers = Vec::with_capacity(enc.num_hidden_layers);
    for l in 0..enc.num_hidden_layers {
        let p = format!("encoder.layers.{l}");
        let attn_norm = if l > 0 { Some(st.tensor_f32(&format!("{p}.attn_norm.weight"), &[h])?) } else { None };
        owned_layers.push(OwnedLayerBufs {
            attn_norm,
            wqkv: st.tensor_f32(&format!("{p}.attn.Wqkv.weight"), &[3 * h, h])?,
            wo: st.tensor_f32(&format!("{p}.attn.Wo.weight"), &[h, h])?,
            mlp_norm: st.tensor_f32(&format!("{p}.mlp_norm.weight"), &[h])?,
            wi: st.tensor_f32(&format!("{p}.mlp.Wi.weight"), &[2 * inter, h])?,
            wo_mlp: st.tensor_f32(&format!("{p}.mlp.Wo.weight"), &[h, inter])?,
        });
    }
    let layer_ptrs: Vec<EttinLayerWeights> = owned_layers
        .iter()
        .map(|l| EttinLayerWeights {
            attn_norm: l.attn_norm.as_ref().filter(|t| !t.is_empty()).map_or(std::ptr::null(), F32Tensor::as_ptr),
            wqkv: l.wqkv.as_ptr(),
            wo: l.wo.as_ptr(),
            mlp_norm: l.mlp_norm.as_ptr(),
            wi: l.wi.as_ptr(),
            wo_mlp: l.wo_mlp.as_ptr(),
        })
        .collect();

    let dense_w = st.tensor_f32("dense.weight", &[h, h])?;
    let norm_w = st.tensor_f32("norm.weight", &[h])?;
    let norm_b = st.tensor_f32("norm.bias", &[h])?;
    let base_out_w = st.tensor_f32("base_out.weight", &[1, h])?;
    let base_out_b = st.tensor_f32("base_out.bias", &[1])?;
    let proj_w = st.tensor_f32("proj.weight", &[d, h])?;
    let proj_b = st.tensor_f32("proj.bias", &[d])?;
    let none_vec = st.tensor_f32("none_vec", &[d])?;
    let none_logit = st.tensor_f32("none_logit", &[1])?;
    let delta_w = st.tensor_f32("delta.weight", &[1, d])?;
    let delta_b = st.tensor_f32("delta.bias", &[1])?;

    let mut owned_set_layers = Vec::with_capacity(cfg.set_layers);
    for sl in 0..cfg.set_layers {
        let p = format!("set_head.layers.{sl}");
        owned_set_layers.push(OwnedSetLayerBufs {
            norm1_w: st.tensor_f32(&format!("{p}.norm1.weight"), &[d])?,
            norm1_b: st.tensor_f32(&format!("{p}.norm1.bias"), &[d])?,
            in_proj_w: st.tensor_f32(&format!("{p}.self_attn.in_proj_weight"), &[3 * d, d])?,
            in_proj_b: st.tensor_f32(&format!("{p}.self_attn.in_proj_bias"), &[3 * d])?,
            out_proj_w: st.tensor_f32(&format!("{p}.self_attn.out_proj.weight"), &[d, d])?,
            out_proj_b: st.tensor_f32(&format!("{p}.self_attn.out_proj.bias"), &[d])?,
            norm2_w: st.tensor_f32(&format!("{p}.norm2.weight"), &[d])?,
            norm2_b: st.tensor_f32(&format!("{p}.norm2.bias"), &[d])?,
            lin1_w: st.tensor_f32(&format!("{p}.linear1.weight"), &[ffn, d])?,
            lin1_b: st.tensor_f32(&format!("{p}.linear1.bias"), &[ffn])?,
            lin2_w: st.tensor_f32(&format!("{p}.linear2.weight"), &[d, ffn])?,
            lin2_b: st.tensor_f32(&format!("{p}.linear2.bias"), &[d])?,
        });
    }
    let set_ptrs: Vec<EttinSetLayerWeights> = owned_set_layers
        .iter()
        .map(|s| EttinSetLayerWeights {
            norm1_w: s.norm1_w.as_ptr(),
            norm1_b: s.norm1_b.as_ptr(),
            in_proj_w: s.in_proj_w.as_ptr(),
            in_proj_b: s.in_proj_b.as_ptr(),
            out_proj_w: s.out_proj_w.as_ptr(),
            out_proj_b: s.out_proj_b.as_ptr(),
            norm2_w: s.norm2_w.as_ptr(),
            norm2_b: s.norm2_b.as_ptr(),
            lin1_w: s.lin1_w.as_ptr(),
            lin1_b: s.lin1_b.as_ptr(),
            lin2_w: s.lin2_w.as_ptr(),
            lin2_b: s.lin2_b.as_ptr(),
        })
        .collect();

    let c_cfg = EttinConfig {
        vocab_size: enc.vocab_size as i32,
        hidden_size: h as i32,
        intermediate_size: inter as i32,
        num_layers: enc.num_hidden_layers as i32,
        num_heads: enc.num_attention_heads as i32,
        local_half_window: (enc.local_attention / 2) as i32,
        global_every_n: enc.global_attn_every_n_layers as i32,
        max_seq_len: cfg.max_length as i32,
        max_chunk_pairs: PAIRS_PER_CHUNK as i32,
        max_chunk_tokens: MAX_CHUNK_TOKENS as i32,
        max_total_pairs: MAX_ENGINE_PAIRS as i32,
        use_cls_pooling: i32::from(cfg.pooling == "cls"),
        set_dim: d as i32,
        set_heads: cfg.set_heads as i32,
        set_layers: cfg.set_layers as i32,
        set_ffn: ffn as i32,
        enable_graphs: i32::from(enable_graphs),
        norm_eps: enc.norm_eps,
        rope_theta,
    };
    let c_weights = EttinWeights {
        tok_embeddings: tok_embeddings.as_ptr(),
        emb_norm: emb_norm.as_ptr(),
        final_norm: final_norm.as_ptr(),
        layers: layer_ptrs.as_ptr(),
        dense_w: dense_w.as_ptr(),
        norm_w: norm_w.as_ptr(),
        norm_b: norm_b.as_ptr(),
        base_out_w: base_out_w.as_ptr(),
        base_out_b: base_out_b.as_ptr(),
        proj_w: proj_w.as_ptr(),
        proj_b: proj_b.as_ptr(),
        none_vec: none_vec.as_ptr(),
        none_logit: none_logit.as_ptr(),
        set_layers: set_ptrs.as_ptr(),
        delta_w: delta_w.as_ptr(),
        delta_b: delta_b.as_ptr(),
    };
    HipEngine::create(lib, &c_cfg, &c_weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_enc() -> EncoderConfig {
        EncoderConfig {
            vocab_size: 50368,
            hidden_size: 1024,
            intermediate_size: 2624,
            num_hidden_layers: 28,
            num_attention_heads: 16,
            local_attention: 128,
            global_attn_every_n_layers: 3,
            norm_eps: 1e-5,
            rope_parameters: Some(RopeParams {
                full_attention: Some(RopeSpec { rope_theta: 160000.0 }),
                sliding_attention: Some(RopeSpec { rope_theta: 160000.0 }),
            }),
            global_rope_theta: None,
            local_rope_theta: None,
        }
    }

    #[test]
    fn rejects_distinct_local_rope_theta_and_invalid_dimensions() {
        let cfg = SetConfig::default();
        assert_eq!(validate_encoder_config(&cfg, &sample_enc()).unwrap(), 160000.0);
        let mut diff_rope = sample_enc();
        diff_rope.rope_parameters.as_mut().unwrap().sliding_attention = Some(RopeSpec { rope_theta: 10000.0 });
        assert!(validate_encoder_config(&cfg, &diff_rope).is_err());
        let mut missing_local_rope = sample_enc();
        missing_local_rope.rope_parameters.as_mut().unwrap().sliding_attention = None;
        assert!(validate_encoder_config(&cfg, &missing_local_rope).is_err());
        let mut zero_interval = sample_enc();
        zero_interval.global_attn_every_n_layers = 0;
        assert!(validate_encoder_config(&cfg, &zero_interval).is_err());
        let mut huge_hidden = sample_enc();
        huge_hidden.hidden_size = 4096;
        huge_hidden.num_attention_heads = 64;
        assert!(validate_encoder_config(&cfg, &huge_hidden).is_err());

        let expected = expected_tensor_names(&cfg, &sample_enc());
        assert_eq!(expected.len(), 205);
        assert!(validate_tensor_inventory(&cfg, &sample_enc(), expected.iter().map(String::as_str)).is_ok());
        let one_layer_cfg = SetConfig { set_layers: 1, ..cfg };
        assert!(validate_tensor_inventory(&one_layer_cfg, &sample_enc(), expected.iter().map(String::as_str)).is_err());
    }
}
