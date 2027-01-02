#include "engine_state.h"

bool Qwen4HipEngine::alloc_buffers(std::string& err) {
    const Qwen4Config& c = cfg;
    const size_t n_embd = (size_t)c.n_embd;
    const size_t hc = (size_t)c.hc_mult;
    const size_t hc_dim = hc * n_embd;
    const size_t max_b = (size_t)c.max_batch;
    const size_t s_dim = (size_t)c.ssm_state_size;
    const size_t n_kh = (size_t)c.ssm_n_group;
    const size_t n_vh = (size_t)c.ssm_dt_rank;
    const size_t n_qkv = 2 * n_kh * s_dim + n_vh * s_dim;
    const size_t qkvz_dim = n_qkv + n_vh * s_dim;

    ssm_state_elems = (size_t)n_recr_layers * n_vh * s_dim * s_dim;
    conv_state_elems = (size_t)n_recr_layers * (size_t)(c.ssm_conv_kernel - 1) * n_qkv;
    ple_state_elems = (size_t)(c.ple_conv_kernel - 1) * (size_t)c.ple_ngram_size * hc_dim;
    const size_t kv_elems = (size_t)n_attn_layers * (size_t)c.max_ctx * (size_t)c.n_head_kv * (size_t)c.head_dim;
    const size_t mtp_kv_elems = (size_t)c.max_ctx * (size_t)c.n_head_kv * (size_t)c.head_dim;

    bool ok = true;
    ok = ok && alloc_dev(&d_ssm_state, ssm_state_elems, 1, err);
    ok = ok && alloc_dev(&d_conv_state, conv_state_elems, 1, err);
    ok = ok && alloc_dev(&d_ple_conv_state, ple_state_elems, 1, err);
    ok = ok && alloc_dev(&d_k_cache, kv_elems, 1, err);
    ok = ok && alloc_dev(&d_v_cache, kv_elems, 1, err);
    ok = ok && alloc_dev(&d_snap_ssm, ssm_state_elems, 1, err);
    ok = ok && alloc_dev(&d_snap_conv, conv_state_elems, 1, err);
    ok = ok && alloc_dev(&d_snap_ple_conv, ple_state_elems, 1, err);
    ok = ok && alloc_dev(&d_snap_k, kv_elems, 1, err);
    ok = ok && alloc_dev(&d_snap_v, kv_elems, 1, err);
    if (c.has_mtp != 0) {
        ok = ok && alloc_dev(&d_mtp_k_cache, mtp_kv_elems, 1, err);
        ok = ok && alloc_dev(&d_mtp_v_cache, mtp_kv_elems, 1, err);
        ok = ok && alloc_dev(&d_mtp_pending_h, hc_dim, 1, err);
        ok = ok && alloc_dev(&d_snap_mtp_k, mtp_kv_elems, 1, err);
        ok = ok && alloc_dev(&d_snap_mtp_v, mtp_kv_elems, 1, err);
        ok = ok && alloc_dev(&d_snap_mtp_pending_h, hc_dim, 1, err);
        ok = ok && alloc_dev(&d_mtp_hist_ssm, (size_t)(MAX_MTP_VERIFY - 1) * ssm_state_elems, 1, err);
        ok = ok && alloc_dev(&d_mtp_hist_conv, (size_t)(MAX_MTP_VERIFY - 1) * conv_state_elems, 1, err);
        ok = ok && alloc_dev(&d_mtp_hist_ple, (size_t)(MAX_MTP_VERIFY - 1) * ple_state_elems, 1, err);
    }

    ok = ok && alloc_dev(&d_tok_in, max_b * n_embd, 2, err);
    ok = ok && alloc_dev(&d_ple_in, max_b * n_embd, 2, err);
    ok = ok && alloc_dev(&d_pos_scalar, 1, 2, err);
    ok = ok && alloc_dev(&d_vocab_mask, ((size_t)c.n_vocab + 31) / 32, 2, err);
    ok = ok && alloc_dev(&d_use_mask, 1, 2, err);

    ok = ok && alloc_dev(&d_res_hc, max_b * hc_dim, 2, err);
    ok = ok && alloc_dev(&d_hc_xn, max_b * hc_dim, 2, err);
    ok = ok && alloc_dev(&d_hc_xn_q8, max_b * (hc_dim / 16), 2, err);
    ok = ok && alloc_dev(&d_hc_lo, max_b * (size_t)std::max(c.hc_low_rank, c.n_expert), 2, err);
    ok = ok && alloc_dev(&d_hc_inject, max_b * hc, 2, err);
    ok = ok && alloc_dev(&d_cur, max_b * n_embd, 2, err);
    ok = ok && alloc_dev(&d_cur_q8, max_b * (n_embd / 16), 2, err);

    ok = ok && alloc_dev(&d_qkvz, max_b * qkvz_dim, 2, err);
    ok = ok && alloc_dev(&d_ba, max_b * 2 * n_vh, 2, err);
    ok = ok && alloc_dev(&d_conv_out, max_b * n_qkv, 2, err);
    ok = ok && alloc_dev(&d_gdn_out, max_b * n_vh * s_dim, 2, err);
    ok = ok && alloc_dev(&d_gdn_q8, max_b * (n_vh * s_dim / 16), 2, err);

    ok = ok && alloc_dev(&d_attn_q, max_b * (size_t)c.n_head * 2 * (size_t)c.head_dim, 2, err);
    ok = ok && alloc_dev(&d_attn_k, max_b * (size_t)c.n_head_kv * (size_t)c.head_dim, 2, err);
    ok = ok && alloc_dev(&d_attn_v, max_b * (size_t)c.n_head_kv * (size_t)c.head_dim, 2, err);
    ok = ok && alloc_dev(&d_attn_out, max_b * (size_t)c.n_head * (size_t)c.head_dim, 2, err);
    ok = ok && alloc_dev(&d_attn_q8, max_b * ((size_t)c.n_head * (size_t)c.head_dim / 16), 2, err);

    ok = ok && alloc_dev(&d_ple_k, max_b * hc_dim, 2, err);
    ok = ok && alloc_dev(&d_ple_v, max_b * n_embd, 2, err);
    ok = ok && alloc_dev(&d_ple_gated, max_b * hc_dim, 2, err);
    ok = ok && alloc_dev(&d_ple_normed, max_b * hc_dim, 2, err);

    ok = ok && alloc_dev(&d_topk_ids, max_b * (size_t)c.n_expert_used, 2, err);
    ok = ok && alloc_dev(&d_topk_w, max_b * (size_t)c.n_expert_used, 2, err);
    ok = ok && alloc_dev(&d_shexp_gate, max_b, 2, err);
    ok = ok && alloc_dev(&d_moe_act_q8, max_b * (size_t)c.n_expert_used * ((size_t)c.ffn_exp / 16), 2, err);
    ok = ok && alloc_dev(&d_shexp_act_q8, max_b * ((size_t)c.ffn_shexp / 16), 2, err);

    if (c.has_mtp != 0) {
        ok = ok && alloc_dev(&d_mtp_eh, max_b * hc * 2 * n_embd, 2, err);
        ok = ok && alloc_dev(&d_mtp_eh_q8, max_b * hc * (2 * n_embd / 16), 2, err);
        ok = ok && alloc_dev(&d_mtp_res_hc, max_b * hc_dim, 2, err);
        ok = ok && alloc_dev(&d_mtp_h_in, hc_dim, 2, err);
    }

    ok = ok && alloc_dev(&d_logits, (size_t)c.n_vocab, 2, err);
    ok = ok && alloc_dev(&d_blk_max_v, (size_t)MAX_MTP_VERIFY * LOGITS_BLOCKS, 2, err);
    ok = ok && alloc_dev(&d_blk_max_i, (size_t)MAX_MTP_VERIFY * LOGITS_BLOCKS, 2, err);
    ok = ok && alloc_dev(&d_argmax_out, MAX_MTP_VERIFY, 2, err);

    int half_r = c.rope_dim / 2;
    ok = ok && alloc_dev(&d_rope_cos, (size_t)c.max_ctx * (size_t)half_r, 2, err);
    ok = ok && alloc_dev(&d_rope_sin, (size_t)c.max_ctx * (size_t)half_r, 2, err);
    return ok;
}

static hipError_t copy_prefix_state(Qwen4HipEngine* eng, int32_t len, bool to_snap) {
    const size_t kv_layer_elems = (size_t)eng->cfg.max_ctx * (size_t)eng->cfg.n_head_kv * (size_t)eng->cfg.head_dim;
    const size_t kv_copy_b = (size_t)len * (size_t)eng->cfg.n_head_kv * (size_t)eng->cfg.head_dim * sizeof(__half);
    auto d2d = [&](void* dst, const void* src, size_t b) {
        return hipMemcpyAsync(dst, src, b, hipMemcpyDeviceToDevice, eng->stream);
    };
    hipError_t st = to_snap
        ? d2d(eng->d_snap_ssm, eng->d_ssm_state, eng->ssm_state_elems * sizeof(float))
        : d2d(eng->d_ssm_state, eng->d_snap_ssm, eng->ssm_state_elems * sizeof(float));
    if (st == hipSuccess) {
        st = to_snap
            ? d2d(eng->d_snap_conv, eng->d_conv_state, eng->conv_state_elems * sizeof(float))
            : d2d(eng->d_conv_state, eng->d_snap_conv, eng->conv_state_elems * sizeof(float));
    }
    if (st == hipSuccess) {
        st = to_snap
            ? d2d(eng->d_snap_ple_conv, eng->d_ple_conv_state, eng->ple_state_elems * sizeof(float))
            : d2d(eng->d_ple_conv_state, eng->d_snap_ple_conv, eng->ple_state_elems * sizeof(float));
    }
    for (int a = 0; st == hipSuccess && a < eng->n_attn_layers; ++a) {
        size_t off = (size_t)a * kv_layer_elems;
        st = to_snap
            ? d2d(eng->d_snap_k + off, eng->d_k_cache + off, kv_copy_b)
            : d2d(eng->d_k_cache + off, eng->d_snap_k + off, kv_copy_b);
        if (st == hipSuccess) {
            st = to_snap
                ? d2d(eng->d_snap_v + off, eng->d_v_cache + off, kv_copy_b)
                : d2d(eng->d_v_cache + off, eng->d_snap_v + off, kv_copy_b);
        }
    }
    if (st == hipSuccess && eng->cfg.has_mtp != 0) {
        size_t hc_b = (size_t)eng->cfg.hc_mult * (size_t)eng->cfg.n_embd * sizeof(float);
        st = to_snap
            ? d2d(eng->d_snap_mtp_k, eng->d_mtp_k_cache, kv_copy_b)
            : d2d(eng->d_mtp_k_cache, eng->d_snap_mtp_k, kv_copy_b);
        if (st == hipSuccess) {
            st = to_snap
                ? d2d(eng->d_snap_mtp_v, eng->d_mtp_v_cache, kv_copy_b)
                : d2d(eng->d_mtp_v_cache, eng->d_snap_mtp_v, kv_copy_b);
        }
        if (st == hipSuccess) {
            st = to_snap
                ? d2d(eng->d_snap_mtp_pending_h, eng->d_mtp_pending_h, hc_b)
                : d2d(eng->d_mtp_pending_h, eng->d_snap_mtp_pending_h, hc_b);
        }
    }
    return (st == hipSuccess) ? hipStreamSynchronize(eng->stream) : st;
}

extern "C" {

int32_t qwen4_hip_reset(Qwen4HipEngine* eng, char* err_buf, size_t err_cap) {
    if (!eng) {
        qwen4_write_err(err_buf, err_cap, "null engine");
        return -1;
    }
    hipError_t st = hipMemsetAsync(eng->d_ssm_state, 0, eng->ssm_state_elems * sizeof(float), eng->stream);
    if (st == hipSuccess) {
        st = hipMemsetAsync(eng->d_conv_state, 0, eng->conv_state_elems * sizeof(float), eng->stream);
    }
    if (st == hipSuccess) {
        st = hipMemsetAsync(eng->d_ple_conv_state, 0, eng->ple_state_elems * sizeof(float), eng->stream);
    }
    if (st == hipSuccess && eng->cfg.has_mtp != 0) {
        size_t hc_b = (size_t)eng->cfg.hc_mult * (size_t)eng->cfg.n_embd * sizeof(float);
        st = hipMemsetAsync(eng->d_mtp_pending_h, 0, hc_b, eng->stream);
    }
    if (st == hipSuccess) {
        st = hipStreamSynchronize(eng->stream);
    }
    if (st != hipSuccess) {
        qwen4_write_err(err_buf, err_cap, std::string("reset failed: ") + hipGetErrorString(st));
        return -1;
    }
    eng->cur_pos = 0;
    eng->last_verify_pos0 = -1;
    eng->last_verify_n = 0;
    return 0;
}

int32_t qwen4_hip_save_prefix(Qwen4HipEngine* eng, int32_t prefix_len, char* err_buf, size_t err_cap) {
    if (!eng || prefix_len <= 0 || prefix_len > eng->cfg.max_ctx) {
        qwen4_write_err(err_buf, err_cap, "invalid prefix_len");
        return -1;
    }
    eng->prefix_len = 0;
    eng->last_verify_pos0 = -1;
    eng->last_verify_n = 0;
    hipError_t st = copy_prefix_state(eng, prefix_len, true);
    if (st != hipSuccess) {
        qwen4_write_err(err_buf, err_cap, std::string("save_prefix failed: ") + hipGetErrorString(st));
        return -1;
    }
    eng->prefix_len = prefix_len;
    return 0;
}

int32_t qwen4_hip_restore_prefix(Qwen4HipEngine* eng, int32_t* out_prefix_len, char* err_buf, size_t err_cap) {
    if (!eng || eng->prefix_len <= 0) {
        qwen4_write_err(err_buf, err_cap, "no saved prefix snapshot");
        return -1;
    }
    eng->last_verify_pos0 = -1;
    eng->last_verify_n = 0;
    hipError_t st = copy_prefix_state(eng, eng->prefix_len, false);
    if (st != hipSuccess) {
        qwen4_write_err(err_buf, err_cap, std::string("restore_prefix failed: ") + hipGetErrorString(st));
        return -1;
    }
    eng->cur_pos = eng->prefix_len;
    if (out_prefix_len) {
        *out_prefix_len = eng->prefix_len;
    }
    return 0;
}

}
