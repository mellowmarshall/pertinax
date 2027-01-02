#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum Qwen4DType {
    QWEN4_F32 = 0,
    QWEN4_F16 = 1,
    QWEN4_Q8_0 = 8,
    QWEN4_Q2_K = 10,
    QWEN4_Q3_K = 11,
    QWEN4_Q4_K = 12,
    QWEN4_Q5_K = 13,
    QWEN4_BF16 = 30,
    QWEN4_Q2_0 = 42,
};

typedef struct Qwen4TensorDesc {
    const void* data;
    size_t nbytes;
    int32_t dtype;
    int32_t ne0;
    int32_t ne1;
    int32_t ne2;
} Qwen4TensorDesc;

typedef struct Qwen4Config {
    int32_t n_vocab;
    int32_t n_embd;
    int32_t n_layer;
    int32_t has_mtp;
    int32_t hc_mult;
    int32_t hc_low_rank;
    int32_t n_head;
    int32_t n_head_kv;
    int32_t head_dim;
    int32_t rope_dim;
    float rope_freq_base;
    float norm_eps;
    int32_t n_expert;
    int32_t n_expert_used;
    int32_t ffn_exp;
    int32_t ffn_shexp;
    int32_t ssm_conv_kernel;
    int32_t ssm_state_size;
    int32_t ssm_n_group;
    int32_t ssm_dt_rank;
    int32_t ssm_d_inner;
    int32_t full_attn_interval;
    int32_t ple_layer;
    int32_t ple_conv_kernel;
    int32_t ple_ngram_size;
    int32_t max_ctx;
    int32_t max_batch;
    int32_t enable_graphs;
} Qwen4Config;

typedef struct Qwen4LayerWeights {
    int32_t is_recurrent;
    int32_t has_ple;

    Qwen4TensorDesc hc_attn_norm;
    Qwen4TensorDesc hc_attn_down_inject;
    Qwen4TensorDesc hc_attn_up;
    Qwen4TensorDesc hc_ffn_norm;
    Qwen4TensorDesc hc_ffn_down_inject;
    Qwen4TensorDesc hc_ffn_up;

    Qwen4TensorDesc attn_qkv_gate;
    Qwen4TensorDesc ssm_beta_alpha;
    Qwen4TensorDesc ssm_conv1d;
    Qwen4TensorDesc ssm_dt;
    Qwen4TensorDesc ssm_a;
    Qwen4TensorDesc ssm_norm;
    Qwen4TensorDesc ssm_out;

    Qwen4TensorDesc attn_q;
    Qwen4TensorDesc attn_k;
    Qwen4TensorDesc attn_v;
    Qwen4TensorDesc attn_q_norm;
    Qwen4TensorDesc attn_k_norm;
    Qwen4TensorDesc attn_output;

    Qwen4TensorDesc ple_key;
    Qwen4TensorDesc ple_value;
    Qwen4TensorDesc ple_norm_key;
    Qwen4TensorDesc ple_norm_query;
    Qwen4TensorDesc ple_norm_conv;
    Qwen4TensorDesc ple_conv1d;

    Qwen4TensorDesc ffn_gate_inp;
    Qwen4TensorDesc ffn_gate_exps;
    Qwen4TensorDesc ffn_up_exps;
    Qwen4TensorDesc ffn_down_exps;
    Qwen4TensorDesc ffn_gate_inp_shexp;
    Qwen4TensorDesc ffn_gate_shexp;
    Qwen4TensorDesc ffn_up_shexp;
    Qwen4TensorDesc ffn_down_shexp;
} Qwen4LayerWeights;

typedef struct Qwen4MtpWeights {
    Qwen4LayerWeights layer;
    Qwen4TensorDesc enorm;
    Qwen4TensorDesc hnorm;
    Qwen4TensorDesc eh_proj;
    Qwen4TensorDesc hc_head_norm;
    Qwen4TensorDesc hc_head_down;
    Qwen4TensorDesc hc_head_up;
} Qwen4MtpWeights;

typedef struct Qwen4WeightsDesc {
    const Qwen4LayerWeights* layers;
    const Qwen4MtpWeights* mtp;
    Qwen4TensorDesc output_hc_norm;
    Qwen4TensorDesc output_hc_down;
    Qwen4TensorDesc output_hc_up;
    Qwen4TensorDesc output;
} Qwen4WeightsDesc;

typedef struct Qwen4HipInfo {
    uint64_t vram_weights_bytes;
    uint64_t vram_state_bytes;
    uint64_t vram_workspace_bytes;
    int32_t graphs_enabled;
    int32_t decode_graph_ready;
    int32_t prefix_len;
    char device_name[128];
    char arch_name[64];
} Qwen4HipInfo;

typedef struct Qwen4HipEngine Qwen4HipEngine;

Qwen4HipEngine* qwen4_hip_create(
    const Qwen4Config* cfg,
    const Qwen4WeightsDesc* weights,
    char* err_buf,
    size_t err_cap
);

int32_t qwen4_hip_reset(
    Qwen4HipEngine* eng,
    char* err_buf,
    size_t err_cap
);

int32_t qwen4_hip_save_prefix(
    Qwen4HipEngine* eng,
    int32_t prefix_len,
    char* err_buf,
    size_t err_cap
);

int32_t qwen4_hip_restore_prefix(
    Qwen4HipEngine* eng,
    int32_t* out_prefix_len,
    char* err_buf,
    size_t err_cap
);

int32_t qwen4_hip_step_decode(
    Qwen4HipEngine* eng,
    int32_t pos,
    const float* tok_embd,
    const float* ple_embd,
    const uint32_t* vocab_mask,
    int32_t* out_argmax,
    float* out_logits,
    char* err_buf,
    size_t err_cap
);

int32_t qwen4_hip_prefill_batch(
    Qwen4HipEngine* eng,
    int32_t pos0,
    int32_t n_tokens,
    const float* tok_embds,
    const float* ple_embds,
    int32_t compute_last_logits,
    const uint32_t* vocab_mask,
    int32_t* out_argmax,
    float* out_logits,
    char* err_buf,
    size_t err_cap
);

int32_t qwen4_hip_mtp_draft(
    Qwen4HipEngine* eng,
    int32_t pos,
    int32_t from_trunk_pending,
    const float* tok_embd,
    int32_t* out_draft_id,
    char* err_buf,
    size_t err_cap
);

int32_t qwen4_hip_mtp_verify(
    Qwen4HipEngine* eng,
    int32_t pos0,
    int32_t n_tokens,
    const float* tok_embds,
    const float* ple_embds,
    int32_t* out_argmax_ids,
    char* err_buf,
    size_t err_cap
);

int32_t qwen4_hip_mtp_commit(
    Qwen4HipEngine* eng,
    int32_t pos0,
    int32_t n_committed,
    int32_t n_verified,
    char* err_buf,
    size_t err_cap
);

int32_t qwen4_hip_info(const Qwen4HipEngine* eng, Qwen4HipInfo* info);

void qwen4_hip_destroy(Qwen4HipEngine* eng);

#ifdef __cplusplus
}
#endif
