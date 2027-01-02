use std::ffi::{c_char, c_void};

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4TensorDesc {
    pub data: *const c_void,
    pub nbytes: usize,
    pub dtype: i32,
    pub ne0: i32,
    pub ne1: i32,
    pub ne2: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4Config {
    pub n_vocab: i32,
    pub n_embd: i32,
    pub n_layer: i32,
    pub has_mtp: i32,
    pub hc_mult: i32,
    pub hc_low_rank: i32,
    pub n_head: i32,
    pub n_head_kv: i32,
    pub head_dim: i32,
    pub rope_dim: i32,
    pub rope_freq_base: f32,
    pub norm_eps: f32,
    pub n_expert: i32,
    pub n_expert_used: i32,
    pub ffn_exp: i32,
    pub ffn_shexp: i32,
    pub ssm_conv_kernel: i32,
    pub ssm_state_size: i32,
    pub ssm_n_group: i32,
    pub ssm_dt_rank: i32,
    pub ssm_d_inner: i32,
    pub full_attn_interval: i32,
    pub ple_layer: i32,
    pub ple_conv_kernel: i32,
    pub ple_ngram_size: i32,
    pub max_ctx: i32,
    pub max_batch: i32,
    pub enable_graphs: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4LayerWeights {
    pub is_recurrent: i32,
    pub has_ple: i32,
    pub hc_attn_norm: Qwen4TensorDesc,
    pub hc_attn_down_inject: Qwen4TensorDesc,
    pub hc_attn_up: Qwen4TensorDesc,
    pub hc_ffn_norm: Qwen4TensorDesc,
    pub hc_ffn_down_inject: Qwen4TensorDesc,
    pub hc_ffn_up: Qwen4TensorDesc,
    pub attn_qkv_gate: Qwen4TensorDesc,
    pub ssm_beta_alpha: Qwen4TensorDesc,
    pub ssm_conv1d: Qwen4TensorDesc,
    pub ssm_dt: Qwen4TensorDesc,
    pub ssm_a: Qwen4TensorDesc,
    pub ssm_norm: Qwen4TensorDesc,
    pub ssm_out: Qwen4TensorDesc,
    pub attn_q: Qwen4TensorDesc,
    pub attn_k: Qwen4TensorDesc,
    pub attn_v: Qwen4TensorDesc,
    pub attn_q_norm: Qwen4TensorDesc,
    pub attn_k_norm: Qwen4TensorDesc,
    pub attn_output: Qwen4TensorDesc,
    pub ple_key: Qwen4TensorDesc,
    pub ple_value: Qwen4TensorDesc,
    pub ple_norm_key: Qwen4TensorDesc,
    pub ple_norm_query: Qwen4TensorDesc,
    pub ple_norm_conv: Qwen4TensorDesc,
    pub ple_conv1d: Qwen4TensorDesc,
    pub ffn_gate_inp: Qwen4TensorDesc,
    pub ffn_gate_exps: Qwen4TensorDesc,
    pub ffn_up_exps: Qwen4TensorDesc,
    pub ffn_down_exps: Qwen4TensorDesc,
    pub ffn_gate_inp_shexp: Qwen4TensorDesc,
    pub ffn_gate_shexp: Qwen4TensorDesc,
    pub ffn_up_shexp: Qwen4TensorDesc,
    pub ffn_down_shexp: Qwen4TensorDesc,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4MtpWeights {
    pub layer: Qwen4LayerWeights,
    pub enorm: Qwen4TensorDesc,
    pub hnorm: Qwen4TensorDesc,
    pub eh_proj: Qwen4TensorDesc,
    pub hc_head_norm: Qwen4TensorDesc,
    pub hc_head_down: Qwen4TensorDesc,
    pub hc_head_up: Qwen4TensorDesc,
}

#[repr(C)]
pub struct Qwen4WeightsDesc {
    pub layers: *const Qwen4LayerWeights,
    pub mtp: *const Qwen4MtpWeights,
    pub output_hc_norm: Qwen4TensorDesc,
    pub output_hc_down: Qwen4TensorDesc,
    pub output_hc_up: Qwen4TensorDesc,
    pub output: Qwen4TensorDesc,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen4HipInfo {
    pub vram_weights_bytes: u64,
    pub vram_state_bytes: u64,
    pub vram_workspace_bytes: u64,
    pub graphs_enabled: i32,
    pub decode_graph_ready: i32,
    pub prefix_len: i32,
    pub device_name: [c_char; 128],
    pub arch_name: [c_char; 64],
}

impl Default for Qwen4HipInfo {
    fn default() -> Self {
        Qwen4HipInfo {
            vram_weights_bytes: 0,
            vram_state_bytes: 0,
            vram_workspace_bytes: 0,
            graphs_enabled: 0,
            decode_graph_ready: 0,
            prefix_len: 0,
            device_name: [0; 128],
            arch_name: [0; 64],
        }
    }
}
