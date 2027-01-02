#pragma once
#include "engine_state.h"

#include <limits>

namespace qwen4_validate {

static inline bool checked_mul(size_t a, size_t b, size_t& out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

static inline bool checked_add(size_t a, size_t b, size_t& out) {
    if (b > std::numeric_limits<size_t>::max() - a) {
        return false;
    }
    out = a + b;
    return true;
}

static inline bool checked_align256(size_t n, size_t& out) {
    if (n == 0) {
        out = 0;
        return true;
    }
    if (n > std::numeric_limits<size_t>::max() - 255ULL) {
        return false;
    }
    out = (n + 255ULL) & ~255ULL;
    return true;
}

static inline size_t dtype_row_bytes(int32_t dtype, int32_t ne0) {
    if (ne0 <= 0) {
        return 0;
    }
    switch (dtype) {
        case QWEN4_F32:  return (size_t)ne0 * 4;
        case QWEN4_BF16: return (size_t)ne0 * 2;
        case QWEN4_Q8_0: return (ne0 % 32 == 0) ? (size_t)(ne0 / 32) * 34 : 0;
        case QWEN4_Q2_0: return (ne0 % 64 == 0) ? (size_t)(ne0 / 64) * 18 : 0;
        case QWEN4_Q2_K: return (ne0 % 256 == 0) ? (size_t)(ne0 / 256) * 84 : 0;
        case QWEN4_Q3_K: return (ne0 % 256 == 0) ? (size_t)(ne0 / 256) * 110 : 0;
        case QWEN4_Q4_K: return (ne0 % 256 == 0) ? (size_t)(ne0 / 256) * 144 : 0;
        case QWEN4_Q5_K: return (ne0 % 256 == 0) ? (size_t)(ne0 / 256) * 176 : 0;
        default: return 0;
    }
}

enum DTypeAllow {
    ALLOW_F32 = 1,
    ALLOW_BF16 = 2,
    ALLOW_FLOAT = 3,
    ALLOW_QUANT = 4,
    ALLOW_ANY = 5,
};

static inline bool dtype_allowed(int32_t dt, DTypeAllow allow) {
    bool is_q = dt == QWEN4_Q8_0 || dt == QWEN4_Q2_0 || dt == QWEN4_Q2_K || dt == QWEN4_Q3_K || dt == QWEN4_Q4_K || dt == QWEN4_Q5_K;
    switch (allow) {
        case ALLOW_F32: return dt == QWEN4_F32;
        case ALLOW_BF16: return dt == QWEN4_BF16;
        case ALLOW_FLOAT: return dt == QWEN4_BF16 || dt == QWEN4_F32;
        case ALLOW_QUANT: return is_q;
        case ALLOW_ANY: return is_q || dt == QWEN4_BF16 || dt == QWEN4_F32;
    }
    return false;
}

static inline bool check_tensor(
    const Qwen4TensorDesc& t,
    DTypeAllow allow,
    int32_t ne0,
    int32_t ne1,
    int32_t ne2,
    const char* name,
    size_t& slab_bytes,
    std::string& err
) {
    if (!t.data || t.nbytes == 0) {
        err = std::string(name) + " is null or empty";
        return false;
    }
    if (!dtype_allowed(t.dtype, allow)) {
        err = std::string(name) + " has unsupported dtype " + std::to_string(t.dtype);
        return false;
    }
    if (t.ne0 != ne0 || t.ne1 != ne1 || t.ne2 != ne2) {
        err = std::string(name) + " shape mismatch";
        return false;
    }
    size_t rb = dtype_row_bytes(t.dtype, t.ne0);
    size_t rows = 0;
    size_t expected = 0;
    size_t aligned = 0;
    if (rb == 0 || !checked_mul((size_t)t.ne1, (size_t)t.ne2, rows) || !checked_mul(rb, rows, expected) || t.nbytes != expected) {
        err = std::string(name) + " byte size mismatch";
        return false;
    }
    if (!checked_align256(t.nbytes, aligned) || !checked_add(slab_bytes, aligned, slab_bytes)) {
        err = std::string(name) + " slab size overflow";
        return false;
    }
    return true;
}

static inline bool validate_config(const Qwen4Config& c, std::string& err) {
    if (c.n_embd <= 0 || (c.n_embd % 256) != 0 || c.n_embd > 4096 || c.hc_mult != 4 || c.hc_low_rank != 256 ||
        c.n_layer <= 0 || c.n_vocab <= 0 || c.head_dim != 256 || c.rope_dim != 64 ||
        c.n_head <= 0 || c.n_head > 64 || c.n_head_kv <= 0 || (c.n_head % c.n_head_kv) != 0 ||
        !(c.norm_eps > 0.0f) || !std::isfinite(c.norm_eps) || !(c.rope_freq_base > 0.0f) || !std::isfinite(c.rope_freq_base) ||
        c.ssm_state_size != 128 || c.ssm_conv_kernel != 4 || c.ssm_n_group <= 0 || c.ssm_dt_rank <= 0 ||
        c.ssm_n_group > 64 || c.ssm_dt_rank > 64 || (c.ssm_dt_rank % c.ssm_n_group) != 0 ||
        c.ssm_d_inner != c.ssm_dt_rank * c.ssm_state_size ||
        c.ple_conv_kernel != 4 || c.ple_ngram_size <= 0 || (c.ple_conv_kernel - 1) * c.ple_ngram_size > 9 ||
        c.n_expert != 256 || c.n_expert_used != Qwen4HipEngine::MAX_EXP_USED ||
        c.ffn_exp <= 0 || (c.ffn_exp % 16) != 0 || c.ffn_exp != c.ffn_shexp ||
        c.max_ctx <= 0 || c.max_ctx > 2048 || c.max_batch <= 0 || c.max_batch > Qwen4HipEngine::MAX_BATCH_VER) {
        err = "unsupported qwen4exp dimensions";
        return false;
    }
    if (c.has_mtp != 0 && c.max_batch < Qwen4HipEngine::MAX_MTP_VERIFY) {
        err = "max_batch must be at least 4 when MTP is enabled";
        return false;
    }
    return true;
}

static inline bool validate_layer_weights(
    const Qwen4Config& c,
    const Qwen4LayerWeights& sw,
    bool is_mtp,
    size_t& slab,
    std::string& err
) {
    const int32_t ne = c.n_embd;
    const int32_t hc_dim = c.hc_mult * ne;
    const int32_t hc_dn = c.hc_low_rank + c.hc_mult;
    if (is_mtp && (sw.is_recurrent != 0 || sw.has_ple != 0)) {
        err = "mtp layer must be non-recurrent without ple";
        return false;
    }
    bool ok = true;
    ok = ok && check_tensor(sw.hc_attn_norm, ALLOW_F32, hc_dim, 1, 1, "hc_attn_norm", slab, err);
    ok = ok && check_tensor(sw.hc_attn_down_inject, ALLOW_ANY, hc_dim, hc_dn, 1, "hc_attn_down_inject", slab, err);
    ok = ok && check_tensor(sw.hc_attn_up, ALLOW_ANY, c.hc_low_rank, hc_dim, 1, "hc_attn_up", slab, err);
    ok = ok && check_tensor(sw.hc_ffn_norm, ALLOW_F32, hc_dim, 1, 1, "hc_ffn_norm", slab, err);
    ok = ok && check_tensor(sw.hc_ffn_down_inject, ALLOW_ANY, hc_dim, hc_dn, 1, "hc_ffn_down_inject", slab, err);
    ok = ok && check_tensor(sw.hc_ffn_up, ALLOW_ANY, c.hc_low_rank, hc_dim, 1, "hc_ffn_up", slab, err);

    if (sw.is_recurrent) {
        const int32_t s_dim = c.ssm_state_size;
        const int32_t n_qkv = 2 * c.ssm_n_group * s_dim + c.ssm_dt_rank * s_dim;
        const int32_t qkvz = n_qkv + c.ssm_dt_rank * s_dim;
        ok = ok && check_tensor(sw.attn_qkv_gate, ALLOW_ANY, ne, qkvz, 1, "attn_qkv_gate", slab, err);
        ok = ok && check_tensor(sw.ssm_beta_alpha, ALLOW_ANY, ne, 2 * c.ssm_dt_rank, 1, "ssm_beta_alpha", slab, err);
        ok = ok && check_tensor(sw.ssm_conv1d, ALLOW_F32, c.ssm_conv_kernel, n_qkv, 1, "ssm_conv1d", slab, err);
        ok = ok && check_tensor(sw.ssm_dt, ALLOW_F32, c.ssm_dt_rank, 1, 1, "ssm_dt", slab, err);
        ok = ok && check_tensor(sw.ssm_a, ALLOW_F32, c.ssm_dt_rank, 1, 1, "ssm_a", slab, err);
        ok = ok && check_tensor(sw.ssm_norm, ALLOW_F32, s_dim, 1, 1, "ssm_norm", slab, err);
        ok = ok && check_tensor(sw.ssm_out, ALLOW_ANY, c.ssm_d_inner, ne, 1, "ssm_out", slab, err);
    } else {
        const int32_t q_dim = c.n_head * 2 * c.head_dim;
        const int32_t kv_dim = c.n_head_kv * c.head_dim;
        ok = ok && check_tensor(sw.attn_q, ALLOW_ANY, ne, q_dim, 1, "attn_q", slab, err);
        ok = ok && check_tensor(sw.attn_k, ALLOW_ANY, ne, kv_dim, 1, "attn_k", slab, err);
        ok = ok && check_tensor(sw.attn_v, ALLOW_ANY, ne, kv_dim, 1, "attn_v", slab, err);
        ok = ok && check_tensor(sw.attn_q_norm, ALLOW_F32, c.head_dim, 1, 1, "attn_q_norm", slab, err);
        ok = ok && check_tensor(sw.attn_k_norm, ALLOW_F32, c.head_dim, 1, 1, "attn_k_norm", slab, err);
        ok = ok && check_tensor(sw.attn_output, ALLOW_ANY, c.n_head * c.head_dim, ne, 1, "attn_output", slab, err);
    }

    if (sw.has_ple) {
        ok = ok && check_tensor(sw.ple_key, ALLOW_FLOAT, ne, hc_dim, 1, "ple_key", slab, err);
        ok = ok && check_tensor(sw.ple_value, ALLOW_FLOAT, ne, ne, 1, "ple_value", slab, err);
        ok = ok && check_tensor(sw.ple_norm_key, ALLOW_F32, hc_dim, 1, 1, "ple_norm_key", slab, err);
        ok = ok && check_tensor(sw.ple_norm_query, ALLOW_F32, hc_dim, 1, 1, "ple_norm_query", slab, err);
        ok = ok && check_tensor(sw.ple_norm_conv, ALLOW_F32, hc_dim, 1, 1, "ple_norm_conv", slab, err);
        ok = ok && check_tensor(sw.ple_conv1d, ALLOW_BF16, c.ple_conv_kernel, hc_dim, 1, "ple_conv1d", slab, err);
    }

    ok = ok && check_tensor(sw.ffn_gate_inp, ALLOW_ANY, ne, c.n_expert, 1, "ffn_gate_inp", slab, err);
    ok = ok && check_tensor(sw.ffn_gate_exps, ALLOW_ANY, ne, c.ffn_exp, c.n_expert, "ffn_gate_exps", slab, err);
    ok = ok && check_tensor(sw.ffn_up_exps, ALLOW_ANY, ne, c.ffn_exp, c.n_expert, "ffn_up_exps", slab, err);
    ok = ok && check_tensor(sw.ffn_down_exps, ALLOW_QUANT, c.ffn_exp, ne, c.n_expert, "ffn_down_exps", slab, err);
    ok = ok && check_tensor(sw.ffn_gate_inp_shexp, ALLOW_F32, ne, 1, 1, "ffn_gate_inp_shexp", slab, err);
    ok = ok && check_tensor(sw.ffn_gate_shexp, ALLOW_ANY, ne, c.ffn_shexp, 1, "ffn_gate_shexp", slab, err);
    ok = ok && check_tensor(sw.ffn_up_shexp, ALLOW_ANY, ne, c.ffn_shexp, 1, "ffn_up_shexp", slab, err);
    ok = ok && check_tensor(sw.ffn_down_shexp, ALLOW_QUANT, c.ffn_shexp, ne, 1, "ffn_down_shexp", slab, err);
    return ok;
}

static inline bool validate_all_weights(
    const Qwen4Config& c,
    const Qwen4WeightsDesc& w,
    size_t& out_slab_bytes,
    std::string& err
) {
    out_slab_bytes = 0;
    const int32_t ne = c.n_embd;
    const int32_t hc_dim = c.hc_mult * ne;
    int ple_count = 0;
    for (int l = 0; l < c.n_layer; ++l) {
        if (w.layers[l].has_ple != 0) {
            ++ple_count;
            if (ple_count > 1) {
                err = "multiple ple layers are unsupported";
                return false;
            }
        }
        if (!validate_layer_weights(c, w.layers[l], false, out_slab_bytes, err)) {
            return false;
        }
    }
    if (c.has_mtp != 0) {
        if (!w.mtp) {
            err = "has_mtp set but mtp weights are null";
            return false;
        }
        bool ok = validate_layer_weights(c, w.mtp->layer, true, out_slab_bytes, err);
        ok = ok && check_tensor(w.mtp->enorm, ALLOW_F32, ne, 1, 1, "mtp.enorm", out_slab_bytes, err);
        ok = ok && check_tensor(w.mtp->hnorm, ALLOW_F32, hc_dim, 1, 1, "mtp.hnorm", out_slab_bytes, err);
        ok = ok && check_tensor(w.mtp->eh_proj, ALLOW_ANY, 2 * ne, ne, 1, "mtp.eh_proj", out_slab_bytes, err);
        ok = ok && check_tensor(w.mtp->hc_head_norm, ALLOW_F32, hc_dim, 1, 1, "mtp.hc_head_norm", out_slab_bytes, err);
        ok = ok && check_tensor(w.mtp->hc_head_down, ALLOW_ANY, hc_dim, c.hc_low_rank, 1, "mtp.hc_head_down", out_slab_bytes, err);
        ok = ok && check_tensor(w.mtp->hc_head_up, ALLOW_ANY, c.hc_low_rank, hc_dim, 1, "mtp.hc_head_up", out_slab_bytes, err);
        if (!ok) {
            return false;
        }
    }
    bool ok = true;
    ok = ok && check_tensor(w.output_hc_norm, ALLOW_F32, hc_dim, 1, 1, "output_hc_norm", out_slab_bytes, err);
    ok = ok && check_tensor(w.output_hc_down, ALLOW_ANY, hc_dim, c.hc_low_rank, 1, "output_hc_down", out_slab_bytes, err);
    ok = ok && check_tensor(w.output_hc_up, ALLOW_ANY, c.hc_low_rank, hc_dim, 1, "output_hc_up", out_slab_bytes, err);
    ok = ok && check_tensor(w.output, ALLOW_ANY, ne, c.n_vocab, 1, "output", out_slab_bytes, err);
    return ok && out_slab_bytes > 0;
}

}
