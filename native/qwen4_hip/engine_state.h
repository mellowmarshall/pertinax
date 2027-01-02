#pragma once
#include "qwen4_hip.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

struct DevTensor {
    void* ptr = nullptr;
    int32_t dtype = 0;
    int32_t ne0 = 0;
    int32_t ne1 = 0;
    int32_t ne2 = 0;
    size_t row_bytes = 0;
    size_t expert_bytes = 0;
};

struct DevLayerWeights {
    int32_t is_recurrent = 0;
    int32_t has_ple = 0;
    int32_t recr_idx = -1;
    int32_t attn_idx = -1;

    DevTensor hc_attn_norm;
    DevTensor hc_attn_down_inject;
    DevTensor hc_attn_up;
    DevTensor hc_ffn_norm;
    DevTensor hc_ffn_down_inject;
    DevTensor hc_ffn_up;

    DevTensor attn_qkv_gate;
    DevTensor ssm_beta_alpha;
    DevTensor ssm_conv1d;
    DevTensor ssm_dt;
    DevTensor ssm_a;
    DevTensor ssm_norm;
    DevTensor ssm_out;

    DevTensor attn_q;
    DevTensor attn_k;
    DevTensor attn_v;
    DevTensor attn_q_norm;
    DevTensor attn_k_norm;
    DevTensor attn_output;

    DevTensor ple_key;
    DevTensor ple_value;
    DevTensor ple_norm_key;
    DevTensor ple_norm_query;
    DevTensor ple_norm_conv;
    DevTensor ple_conv1d;

    DevTensor ffn_gate_inp;
    DevTensor ffn_gate_exps;
    DevTensor ffn_up_exps;
    DevTensor ffn_down_exps;
    DevTensor ffn_gate_inp_shexp;
    DevTensor ffn_gate_shexp;
    DevTensor ffn_up_shexp;
    DevTensor ffn_down_shexp;
};

struct DevMtpWeights {
    DevLayerWeights layer;
    DevTensor enorm;
    DevTensor hnorm;
    DevTensor eh_proj;
    DevTensor hc_head_norm;
    DevTensor hc_head_down;
    DevTensor hc_head_up;
};

struct alignas(4) BlockQ8_16 {
    float d;
    float s;
    int8_t qs[16];
};
static_assert(sizeof(BlockQ8_16) == 24, "BlockQ8_16 size");

struct Qwen4HipEngine {
    static constexpr int MAX_BATCH_VER = 16;
    static constexpr int MAX_MTP_VERIFY = 4;
    static constexpr int MAX_EXP_USED = 8;
    static constexpr int LOGITS_BLOCKS = 256;

    Qwen4Config cfg{};
    hipStream_t stream = nullptr;
    std::vector<void*> owned_allocs;
    uint8_t* weight_slab = nullptr;
    size_t weight_slab_used = 0;
    size_t weight_slab_cap = 0;
    uint64_t vram_weights_bytes = 0;
    uint64_t vram_state_bytes = 0;
    uint64_t vram_workspace_bytes = 0;
    char device_name[128]{};
    char arch_name[64]{};

    std::vector<DevLayerWeights> layers;
    DevMtpWeights mtp{};
    int32_t n_recr_layers = 0;
    int32_t n_attn_layers = 0;

    DevTensor output_hc_norm;
    DevTensor output_hc_down;
    DevTensor output_hc_up;
    DevTensor output;

    float* d_ssm_state = nullptr;
    float* d_conv_state = nullptr;
    float* d_ple_conv_state = nullptr;
    __half* d_k_cache = nullptr;
    __half* d_v_cache = nullptr;
    __half* d_mtp_k_cache = nullptr;
    __half* d_mtp_v_cache = nullptr;
    float* d_mtp_pending_h = nullptr;

    float* d_snap_ssm = nullptr;
    float* d_snap_conv = nullptr;
    float* d_snap_ple_conv = nullptr;
    __half* d_snap_k = nullptr;
    __half* d_snap_v = nullptr;
    __half* d_snap_mtp_k = nullptr;
    __half* d_snap_mtp_v = nullptr;
    float* d_snap_mtp_pending_h = nullptr;
    int32_t prefix_len = 0;
    int32_t cur_pos = 0;

    float* d_mtp_hist_ssm = nullptr;
    float* d_mtp_hist_conv = nullptr;
    float* d_mtp_hist_ple = nullptr;
    size_t ssm_state_elems = 0;
    size_t conv_state_elems = 0;
    size_t ple_state_elems = 0;

    float* d_tok_in = nullptr;
    float* d_ple_in = nullptr;
    int32_t* d_pos_scalar = nullptr;
    uint32_t* d_vocab_mask = nullptr;
    int32_t* d_use_mask = nullptr;

    float* d_res_hc = nullptr;
    float* d_hc_xn = nullptr;
    BlockQ8_16* d_hc_xn_q8 = nullptr;
    float* d_hc_lo = nullptr;
    float* d_hc_inject = nullptr;
    float* d_cur = nullptr;
    BlockQ8_16* d_cur_q8 = nullptr;

    float* d_qkvz = nullptr;
    float* d_ba = nullptr;
    float* d_conv_out = nullptr;
    float* d_gdn_out = nullptr;
    BlockQ8_16* d_gdn_q8 = nullptr;

    float* d_attn_q = nullptr;
    float* d_attn_k = nullptr;
    float* d_attn_v = nullptr;
    float* d_attn_out = nullptr;
    BlockQ8_16* d_attn_q8 = nullptr;

    float* d_ple_k = nullptr;
    float* d_ple_v = nullptr;
    float* d_ple_gated = nullptr;
    float* d_ple_normed = nullptr;

    int32_t* d_topk_ids = nullptr;
    float* d_topk_w = nullptr;
    float* d_shexp_gate = nullptr;
    BlockQ8_16* d_moe_act_q8 = nullptr;
    BlockQ8_16* d_shexp_act_q8 = nullptr;

    float* d_mtp_eh = nullptr;
    BlockQ8_16* d_mtp_eh_q8 = nullptr;
    float* d_mtp_res_hc = nullptr;
    float* d_mtp_h_in = nullptr;

    float* d_logits = nullptr;
    float* d_blk_max_v = nullptr;
    int32_t* d_blk_max_i = nullptr;
    int32_t* d_argmax_out = nullptr;

    float* d_rope_cos = nullptr;
    float* d_rope_sin = nullptr;

    hipGraphExec_t decode_graph = nullptr;
    int32_t decode_warmed = 0;
    int32_t decode_graph_failed = 0;
    hipGraphExec_t verify_graph_m4 = nullptr;
    int32_t verify_m4_warmed = 0;
    int32_t verify_graph_failed = 0;
    hipGraphExec_t mtp_draft_graph = nullptr;
    int32_t mtp_draft_warmed = 0;
    int32_t draft_graph_failed = 0;
    int32_t last_verify_pos0 = -1;
    int32_t last_verify_n = 0;

    ~Qwen4HipEngine() {
        if (decode_graph) {
            (void)hipGraphExecDestroy(decode_graph);
        }
        if (verify_graph_m4) {
            (void)hipGraphExecDestroy(verify_graph_m4);
        }
        if (mtp_draft_graph) {
            (void)hipGraphExecDestroy(mtp_draft_graph);
        }
        if (stream) {
            (void)hipStreamDestroy(stream);
        }
        for (void* p : owned_allocs) {
            (void)hipFree(p);
        }
    }

    template <typename T>
    bool alloc_dev(T** out, size_t count, int bucket, std::string& err) {
        size_t bytes = count * sizeof(T);
        void* ptr = nullptr;
        hipError_t st = hipMalloc(&ptr, bytes > 0 ? bytes : 16);
        if (st != hipSuccess) {
            err = std::string("hipMalloc failed: ") + hipGetErrorString(st);
            return false;
        }
        owned_allocs.push_back(ptr);
        if (bucket == 0) {
            vram_weights_bytes += bytes;
        } else if (bucket == 1) {
            vram_state_bytes += bytes;
        } else {
            vram_workspace_bytes += bytes;
        }
        *out = static_cast<T*>(ptr);
        return true;
    }

    bool upload_tensor(DevTensor& dst, const Qwen4TensorDesc& src, std::string& err);
    bool alloc_buffers(std::string& err);
    bool init_rope_tables(std::string& err);
    bool enqueue_layer(
        const DevLayerWeights& lw,
        int m_tokens,
        bool dynamic_pos,
        int fixed_pos,
        __half* k_base,
        __half* v_base,
        bool is_mtp_layer,
        bool save_recr_hist,
        std::string& err
    );
    bool enqueue_init_res(int m_tokens, std::string& err);
    bool enqueue_head_and_lm(
        const float* res_src,
        const DevTensor& hc_norm,
        const DevTensor& hc_down,
        const DevTensor& hc_up,
        int m_tokens,
        bool write_logits,
        std::string& err
    );
    bool enqueue_mtp_eh(int m_tokens, const float* tok_in, const float* h_first, const float* h_rest, std::string& err);
    bool enqueue_decode_graph_body(bool write_logits, std::string& err);
    bool enqueue_mtp_catchup(int m_tokens, int fixed_pos, const float* tok_in, const float* h_first, const float* h_rest, std::string& err);
    bool enqueue_mtp_draft_body(std::string& err);
    bool enqueue_verify_body(int m_tokens, bool dynamic_pos, int fixed_pos, std::string& err);
    bool run_decode_step(int32_t pos, const float* tok_embd, const float* ple_embd, const uint32_t* vocab_mask, int32_t* out_argmax, float* out_logits, std::string& err);
    bool run_batch_step(int32_t pos0, int32_t n_tokens, const float* tok_embds, const float* ple_embds, bool compute_last_logits, const uint32_t* vocab_mask, int32_t* out_argmax, float* out_logits, std::string& err);
    bool run_mtp_draft(int32_t pos, bool from_trunk_pending, const float* tok_embd, int32_t* out_draft_id, std::string& err);
    bool run_mtp_verify(int32_t pos0, int32_t n_tokens, const float* tok_embds, const float* ple_embds, int32_t* out_argmax_ids, std::string& err);
    bool run_mtp_commit(int32_t pos0, int32_t n_committed, int32_t n_verified, std::string& err);
};

static inline void qwen4_write_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) {
        return;
    }
    size_t n = std::min(cap - 1, msg.size());
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

#define QWEN4_LAUNCH(err_out, label, kernel, grid, block, shmem, strm, ...) \
    do { \
        (void)hipGetLastError(); \
        hipLaunchKernelGGL(kernel, grid, block, shmem, strm, __VA_ARGS__); \
        hipError_t _q4_st = hipGetLastError(); \
        if (_q4_st != hipSuccess) { \
            (err_out) = std::string(label) + " launch failed: " + hipGetErrorString(_q4_st); \
            return false; \
        } \
    } while (0)
