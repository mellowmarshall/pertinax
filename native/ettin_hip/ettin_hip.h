#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct EttinHipEngine EttinHipEngine;

typedef struct EttinConfig {
    int32_t vocab_size;
    int32_t hidden_size;
    int32_t intermediate_size;
    int32_t num_layers;
    int32_t num_heads;
    int32_t local_half_window;
    int32_t global_every_n;
    int32_t max_seq_len;
    int32_t max_chunk_pairs;
    int32_t max_chunk_tokens;
    int32_t max_total_pairs;
    int32_t use_cls_pooling;
    int32_t set_dim;
    int32_t set_heads;
    int32_t set_layers;
    int32_t set_ffn;
    int32_t enable_graphs;
    float norm_eps;
    float rope_theta;
} EttinConfig;

typedef struct EttinLayerWeights {
    const float* attn_norm;
    const float* wqkv;
    const float* wo;
    const float* mlp_norm;
    const float* wi;
    const float* wo_mlp;
} EttinLayerWeights;

typedef struct EttinSetLayerWeights {
    const float* norm1_w;
    const float* norm1_b;
    const float* in_proj_w;
    const float* in_proj_b;
    const float* out_proj_w;
    const float* out_proj_b;
    const float* norm2_w;
    const float* norm2_b;
    const float* lin1_w;
    const float* lin1_b;
    const float* lin2_w;
    const float* lin2_b;
} EttinSetLayerWeights;

typedef struct EttinWeights {
    const float* tok_embeddings;
    const float* emb_norm;
    const float* final_norm;
    const EttinLayerWeights* layers;
    const float* dense_w;
    const float* norm_w;
    const float* norm_b;
    const float* base_out_w;
    const float* base_out_b;
    const float* proj_w;
    const float* proj_b;
    const float* none_vec;
    const float* none_logit;
    const EttinSetLayerWeights* set_layers;
    const float* delta_w;
    const float* delta_b;
} EttinWeights;

typedef struct EttinChunkDesc {
    const int32_t* input_ids;
    const int32_t* seq_lens;
    int32_t batch_size;
    int32_t seq_len;
} EttinChunkDesc;

typedef struct EttinHipInfo {
    uint64_t vram_weights_bytes;
    uint64_t vram_workspace_bytes;
    int32_t graphs_enabled;
    int32_t cached_graphs;
    char device_name[128];
    char arch_name[64];
} EttinHipInfo;

EttinHipEngine* ettin_hip_create(const EttinConfig* cfg, const EttinWeights* weights, char* err_buf, size_t err_cap);
int32_t ettin_hip_score(
    EttinHipEngine* eng,
    const EttinChunkDesc* chunks,
    int32_t num_chunks,
    const int32_t* restore_idx,
    int32_t total_pairs,
    const int32_t* query_sizes,
    int32_t num_queries,
    float* out_logits,
    int32_t out_logits_cap,
    char* err_buf,
    size_t err_cap
);
int32_t ettin_hip_info(const EttinHipEngine* eng, EttinHipInfo* info);
void ettin_hip_destroy(EttinHipEngine* eng);

#ifdef __cplusplus
}
#endif
