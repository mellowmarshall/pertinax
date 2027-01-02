#include "attn_gdn_kernels.hip"
#include "engine_state.h"
#include "gemv_launch.h"

using namespace qwen4_kernels;
using namespace qwen4_dispatch;

bool Qwen4HipEngine::init_rope_tables(std::string& err) {
    int half_r = cfg.rope_dim / 2;
    QWEN4_LAUNCH(
        err, "build_rope_tables",
        build_rope_tables_kernel, dim3(cfg.max_ctx), dim3(half_r), 0, stream,
        d_rope_cos, d_rope_sin, cfg.max_ctx, half_r, cfg.rope_freq_base
    );
    hipError_t st = hipStreamSynchronize(stream);
    if (st != hipSuccess) {
        err = std::string("qwen4 init sync failed: ") + hipGetErrorString(st);
        return false;
    }
    return true;
}

bool Qwen4HipEngine::enqueue_layer(
    const DevLayerWeights& lw,
    int m_tokens,
    bool dynamic_pos,
    int fixed_pos,
    __half* k_base,
    __half* v_base,
    bool is_mtp_layer,
    bool save_recr_hist,
    std::string& err
) {
    const int n_embd = cfg.n_embd;
    const int hc = cfg.hc_mult;
    const int hc_dim = hc * n_embd;
    const int hc_lr = cfg.hc_low_rank;
    const float inv_hc = 1.0f / (float)hc;
    float* res_buf = is_mtp_layer ? d_mtp_res_hc : d_res_hc;

    if (lw.has_ple) {
        if (!launch_gemv_2way(stream, lw.ple_key, d_ple_k, hc_dim, lw.ple_value, d_ple_v, n_embd, nullptr, d_ple_in, m_tokens, n_embd, "ple_kv", err)) {
            return false;
        }
        QWEN4_LAUNCH(
            err, "ple_gate_norm",
            ple_gate_norm_kernel, dim3(hc, m_tokens), dim3(256), 0, stream,
            d_ple_k, d_ple_v, res_buf,
            (const float*)lw.ple_norm_key.ptr, (const float*)lw.ple_norm_query.ptr, (const float*)lw.ple_norm_conv.ptr,
            d_ple_gated, d_ple_normed, n_embd, hc, cfg.norm_eps
        );
        float* ple_hist = (save_recr_hist && m_tokens > 1) ? d_mtp_hist_ple : nullptr;
        QWEN4_LAUNCH(
            err, "ple_conv_add",
            ple_dilated_conv_add_kernel, dim3((hc_dim + 255) / 256), dim3(256), 0, stream,
            d_ple_normed, d_ple_gated, (const uint16_t*)lw.ple_conv1d.ptr,
            d_ple_conv_state, ple_hist, ple_state_elems, res_buf, m_tokens, hc_dim, cfg.ple_conv_kernel, cfg.ple_ngram_size
        );
    }

    QWEN4_LAUNCH(
        err, "hc_attn_norm",
        hc_norm_q8_kernel, dim3(hc, m_tokens), dim3(512), 0, stream,
        res_buf, (const float*)lw.hc_attn_norm.ptr, d_hc_xn, d_hc_xn_q8, n_embd, hc, cfg.norm_eps
    );
    if (!launch_hc_down(stream, lw.hc_attn_down_inject, d_hc_xn_q8, d_hc_xn, d_hc_lo, d_hc_inject, m_tokens, hc_lr + hc, hc_lr, hc_dim, inv_hc, "hc_attn_down", err)) {
        return false;
    }
    if (!launch_hc_up(stream, lw.hc_attn_up, d_hc_lo, d_hc_xn, d_cur, d_cur_q8, m_tokens, n_embd, hc, hc_lr, "hc_attn_up", err)) {
        return false;
    }

    if (lw.is_recurrent) {
        const int s_dim = cfg.ssm_state_size;
        const int n_kh = cfg.ssm_n_group;
        const int n_vh = cfg.ssm_dt_rank;
        const int n_qkv = 2 * n_kh * s_dim + n_vh * s_dim;
        const int qkvz_dim = n_qkv + n_vh * s_dim;
        const int ba_dim = 2 * n_vh;
        const size_t ssm_off = (size_t)lw.recr_idx * n_vh * s_dim * s_dim;
        const size_t conv_off = (size_t)lw.recr_idx * (cfg.ssm_conv_kernel - 1) * n_qkv;
        float* conv_hist = (save_recr_hist && m_tokens > 1) ? d_mtp_hist_conv : nullptr;
        float* ssm_hist = (save_recr_hist && m_tokens > 1) ? d_mtp_hist_ssm : nullptr;

        if (!launch_gemv_2way(stream, lw.attn_qkv_gate, d_qkvz, qkvz_dim, lw.ssm_beta_alpha, d_ba, ba_dim, d_cur_q8, d_cur, m_tokens, n_embd, "gdn_qkvz_ba", err)) {
            return false;
        }
        QWEN4_LAUNCH(
            err, "gdn_conv",
            gdn_conv_silu_l2norm_kernel, dim3(2 * n_kh + n_vh), dim3(s_dim), 0, stream,
            d_qkvz, (const float*)lw.ssm_conv1d.ptr, d_conv_state, conv_hist, conv_state_elems, conv_off, d_conv_out,
            m_tokens, n_qkv, qkvz_dim, s_dim, n_kh, cfg.norm_eps
        );
        QWEN4_LAUNCH(
            err, "gdn_step",
            gdn_recurrent_step_kernel, dim3(n_vh, s_dim / 16), dim3(128), 0, stream,
            d_conv_out, d_ba, (const float*)lw.ssm_dt.ptr, (const float*)lw.ssm_a.ptr,
            d_ssm_state, ssm_hist, ssm_state_elems, ssm_off, d_gdn_out, m_tokens, n_qkv, n_kh, n_vh, s_dim
        );
        QWEN4_LAUNCH(
            err, "gdn_norm_gate",
            gdn_norm_gate_q8_kernel, dim3(n_vh, m_tokens), dim3(s_dim), 0, stream,
            d_gdn_out, d_qkvz, (const float*)lw.ssm_norm.ptr, d_gdn_q8,
            n_vh, s_dim, n_qkv, qkvz_dim, cfg.norm_eps
        );
        if (!launch_gemv_hc_post(stream, lw.ssm_out, d_gdn_q8, d_gdn_out, d_hc_inject, res_buf, m_tokens, n_embd, hc, cfg.ssm_d_inner, "gdn_out", err)) {
            return false;
        }
    } else {
        const int nh = cfg.n_head;
        const int nkv = cfg.n_head_kv;
        const int hd = cfg.head_dim;
        const int q_dim = nh * 2 * hd;
        const int kv_dim = nkv * hd;
        const size_t kv_layer_stride = (size_t)cfg.max_ctx * nkv * hd;
        __half* kc = is_mtp_layer ? k_base : (k_base + (size_t)lw.attn_idx * kv_layer_stride);
        __half* vc = is_mtp_layer ? v_base : (v_base + (size_t)lw.attn_idx * kv_layer_stride);
        const int32_t* pos_ptr = dynamic_pos ? d_pos_scalar : nullptr;

        if (!launch_gemv_3way(stream, lw.attn_q, d_attn_q, q_dim, lw.attn_k, d_attn_k, kv_dim, lw.attn_v, d_attn_v, kv_dim, d_cur_q8, d_cur, m_tokens, n_embd, "attn_qkv", err)) {
            return false;
        }
        QWEN4_LAUNCH(
            err, "attn_qk_rope",
            full_attn_qknorm_rope_kv_kernel, dim3(nh + nkv, m_tokens), dim3(hd), 0, stream,
            d_attn_q, d_attn_k, d_attn_v, (const float*)lw.attn_q_norm.ptr, (const float*)lw.attn_k_norm.ptr,
            d_rope_cos, d_rope_sin, kc, vc, pos_ptr, fixed_pos, nh, nkv, hd, cfg.rope_dim, cfg.norm_eps
        );
        QWEN4_LAUNCH(
            err, "attn_gqa",
            full_attn_gqa_gate_q8_kernel, dim3(nh, m_tokens), dim3(hd), 0, stream,
            d_attn_q, kc, vc, d_attn_out, d_attn_q8, pos_ptr, fixed_pos, nh, nkv, hd
        );
        if (!launch_gemv_hc_post(stream, lw.attn_output, d_attn_q8, d_attn_out, d_hc_inject, res_buf, m_tokens, n_embd, hc, nh * hd, "attn_out", err)) {
            return false;
        }
    }

    QWEN4_LAUNCH(
        err, "hc_ffn_norm",
        hc_norm_q8_kernel, dim3(hc, m_tokens), dim3(512), 0, stream,
        res_buf, (const float*)lw.hc_ffn_norm.ptr, d_hc_xn, d_hc_xn_q8, n_embd, hc, cfg.norm_eps
    );
    if (!launch_hc_down(stream, lw.hc_ffn_down_inject, d_hc_xn_q8, d_hc_xn, d_hc_lo, d_hc_inject, m_tokens, hc_lr + hc, hc_lr, hc_dim, inv_hc, "hc_ffn_down", err)) {
        return false;
    }
    if (!launch_hc_up(stream, lw.hc_ffn_up, d_hc_lo, d_hc_xn, d_cur, d_cur_q8, m_tokens, n_embd, hc, hc_lr, "hc_ffn_up", err)) {
        return false;
    }

    if (!launch_router_gemv(stream, lw.ffn_gate_inp, d_cur_q8, d_cur, d_hc_lo, m_tokens, cfg.n_expert, n_embd, err)) {
        return false;
    }
    QWEN4_LAUNCH(
        err, "moe_topk8",
        router_topk8_shexp_kernel, dim3(m_tokens), dim3(256), 0, stream,
        d_hc_lo, (const float*)lw.ffn_gate_inp_shexp.ptr, d_cur,
        d_topk_ids, d_topk_w, d_shexp_gate, cfg.n_expert, cfg.n_expert_used, n_embd
    );
    int gu_slots = (m_tokens == 1) ? (cfg.n_expert_used + 1) : cfg.n_expert_used;
    QWEN4_LAUNCH(
        err, "moe_gate_up",
        moe_shexp_gate_up_swiglu_q8_kernel, dim3(cfg.ffn_exp / 16, gu_slots, m_tokens), dim3(256), 0, stream,
        (const uint8_t*)lw.ffn_gate_exps.ptr, lw.ffn_gate_exps.dtype, lw.ffn_gate_exps.row_bytes, lw.ffn_gate_exps.expert_bytes,
        (const uint8_t*)lw.ffn_up_exps.ptr, lw.ffn_up_exps.dtype, lw.ffn_up_exps.row_bytes, lw.ffn_up_exps.expert_bytes,
        (const uint8_t*)lw.ffn_gate_shexp.ptr, lw.ffn_gate_shexp.dtype, lw.ffn_gate_shexp.row_bytes,
        (const uint8_t*)lw.ffn_up_shexp.ptr, lw.ffn_up_shexp.dtype, lw.ffn_up_shexp.row_bytes,
        d_topk_ids, d_cur_q8, d_cur, d_moe_act_q8, d_shexp_act_q8, cfg.n_expert_used, cfg.ffn_exp, n_embd
    );
    if (m_tokens > 1) {
        if (!launch_shexp_gate_up(stream, lw, d_cur_q8, d_cur, d_shexp_act_q8, m_tokens, cfg.ffn_exp, n_embd, err)) {
            return false;
        }
    }
    return launch_moe_down_hc(stream, lw, d_topk_ids, d_topk_w, d_shexp_gate, d_moe_act_q8, d_shexp_act_q8, d_hc_inject, res_buf, m_tokens, cfg.n_expert_used, n_embd, hc, cfg.ffn_exp, err);
}

bool Qwen4HipEngine::enqueue_init_res(int m_tokens, std::string& err) {
    int total = m_tokens * cfg.hc_mult * cfg.n_embd;
    QWEN4_LAUNCH(
        err, "init_res_hc",
        init_res_hc_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
        d_tok_in, d_res_hc, m_tokens, cfg.n_embd, cfg.hc_mult
    );
    return true;
}

bool Qwen4HipEngine::enqueue_head_and_lm(
    const float* res_src,
    const DevTensor& hc_norm,
    const DevTensor& hc_down,
    const DevTensor& hc_up,
    int m_tokens,
    bool write_logits,
    std::string& err
) {
    if (m_tokens <= 0 || m_tokens > MAX_MTP_VERIFY) {
        err = "enqueue_head_and_lm m_tokens out of range";
        return false;
    }
    const int n_embd = cfg.n_embd;
    const int hc = cfg.hc_mult;
    const int hc_dim = hc * n_embd;
    const int hc_lr = cfg.hc_low_rank;
    QWEN4_LAUNCH(
        err, "head_hc_norm",
        hc_norm_q8_kernel, dim3(hc, m_tokens), dim3(512), 0, stream,
        res_src, (const float*)hc_norm.ptr, d_hc_xn, d_hc_xn_q8, n_embd, hc, cfg.norm_eps
    );
    if (!launch_hc_down(stream, hc_down, d_hc_xn_q8, d_hc_xn, d_hc_lo, nullptr, m_tokens, hc_lr, hc_lr, hc_dim, 1.0f / (float)hc, "head_hc_down", err)) {
        return false;
    }
    if (!launch_hc_up(stream, hc_up, d_hc_lo, d_hc_xn, d_cur, d_cur_q8, m_tokens, n_embd, hc, hc_lr, "head_hc_up", err)) {
        return false;
    }
    if (m_tokens == 1) {
        QWEN4_LAUNCH(
            err, "lm_head_s1",
            lm_head_argmax_stage1_m_kernel<1>, dim3(LOGITS_BLOCKS), dim3(256), 0, stream,
            (const uint8_t*)output.ptr, output.dtype, output.row_bytes,
            d_cur_q8, d_cur, d_vocab_mask, d_use_mask, write_logits ? d_logits : nullptr,
            d_blk_max_v, d_blk_max_i, 1, cfg.n_vocab, n_embd, 0
        );
    } else {
        QWEN4_LAUNCH(
            err, "lm_head_s1_m4",
            lm_head_argmax_stage1_m_kernel<4>, dim3(LOGITS_BLOCKS), dim3(256), 0, stream,
            (const uint8_t*)output.ptr, output.dtype, output.row_bytes,
            d_cur_q8, d_cur, d_vocab_mask, d_use_mask, nullptr,
            d_blk_max_v, d_blk_max_i, m_tokens, cfg.n_vocab, n_embd, 0
        );
    }
    QWEN4_LAUNCH(
        err, "lm_head_s2",
        lm_head_argmax_stage2_kernel, dim3(m_tokens), dim3(256), 0, stream,
        d_blk_max_v, d_blk_max_i, d_argmax_out, LOGITS_BLOCKS
    );
    return true;
}

bool Qwen4HipEngine::enqueue_mtp_eh(int m_tokens, const float* tok_in, const float* h_first, const float* h_rest, std::string& err) {
    const int n_embd = cfg.n_embd;
    const int hc = cfg.hc_mult;
    QWEN4_LAUNCH(
        err, "mtp_eh_norm",
        mtp_eh_norm_concat_q8_kernel, dim3(m_tokens), dim3(256), 0, stream,
        tok_in, h_first, h_rest, (const float*)mtp.enorm.ptr, (const float*)mtp.hnorm.ptr,
        d_mtp_eh, d_mtp_eh_q8, n_embd, hc, cfg.norm_eps
    );
    int n_rows_in = m_tokens * hc;
    int done = 0;
    int k_in = 2 * n_embd;
    int xq_stride = k_in >> 4;
    while (done < n_rows_in) {
        int m = std::min(16, n_rows_in - done);
        if (!launch_gemv_any(stream, mtp.eh_proj, d_mtp_eh_q8 + (size_t)done * xq_stride, d_mtp_eh + (size_t)done * k_in, d_mtp_res_hc + (size_t)done * n_embd, m, n_embd, k_in, "mtp_eh_proj", err)) {
            return false;
        }
        done += m;
    }
    return true;
}

bool Qwen4HipEngine::enqueue_decode_graph_body(bool write_logits, std::string& err) {
    const int hc_dim = cfg.hc_mult * cfg.n_embd;
    if (!enqueue_init_res(1, err)) {
        return false;
    }
    for (int l = 0; l < cfg.n_layer; ++l) {
        if (!enqueue_layer(layers[l], 1, true, 0, d_k_cache, d_v_cache, false, false, err)) {
            return false;
        }
    }
    if (cfg.has_mtp) {
        hipError_t st = hipMemcpyAsync(d_mtp_pending_h, d_res_hc, (size_t)hc_dim * sizeof(float), hipMemcpyDeviceToDevice, stream);
        if (st != hipSuccess) {
            err = std::string("save pending_h failed: ") + hipGetErrorString(st);
            return false;
        }
    }
    return enqueue_head_and_lm(d_res_hc, output_hc_norm, output_hc_down, output_hc_up, 1, write_logits, err);
}

bool Qwen4HipEngine::run_decode_step(
    int32_t pos,
    const float* tok_embd,
    const float* ple_embd,
    const uint32_t* vocab_mask,
    int32_t* out_argmax,
    float* out_logits,
    std::string& err
) {
    if (pos < 0 || pos >= cfg.max_ctx || !tok_embd || !ple_embd) {
        err = "invalid decode step args";
        return false;
    }
    last_verify_pos0 = -1;
    last_verify_n = 0;
    int32_t mask_flag = vocab_mask ? 1 : 0;
    hipError_t st = hipMemcpyAsync(d_tok_in, tok_embd, (size_t)cfg.n_embd * sizeof(float), hipMemcpyHostToDevice, stream);
    if (st == hipSuccess) {
        st = hipMemcpyAsync(d_ple_in, ple_embd, (size_t)cfg.n_embd * sizeof(float), hipMemcpyHostToDevice, stream);
    }
    if (st == hipSuccess) {
        st = hipMemcpyAsync(d_pos_scalar, &pos, sizeof(int32_t), hipMemcpyHostToDevice, stream);
    }
    if (st == hipSuccess) {
        st = hipMemcpyAsync(d_use_mask, &mask_flag, sizeof(int32_t), hipMemcpyHostToDevice, stream);
    }
    if (st == hipSuccess && vocab_mask != nullptr) {
        size_t mask_words = ((size_t)cfg.n_vocab + 31) / 32;
        st = hipMemcpyAsync(d_vocab_mask, vocab_mask, mask_words * sizeof(uint32_t), hipMemcpyHostToDevice, stream);
    }
    if (st != hipSuccess) {
        err = std::string("decode H2D failed: ") + hipGetErrorString(st);
        return false;
    }

    bool launched = false;
    if (cfg.enable_graphs != 0 && decode_graph_failed == 0 && out_logits == nullptr) {
        if (decode_graph != nullptr) {
            st = hipGraphLaunch(decode_graph, stream);
            if (st == hipSuccess) {
                launched = true;
            } else {
                (void)hipGraphExecDestroy(decode_graph);
                decode_graph = nullptr;
                decode_graph_failed = 1;
                err = std::string("decode graph launch failed: ") + hipGetErrorString(st);
                return false;
            }
        } else if (decode_warmed != 0) {
            hipGraph_t g = nullptr;
            if (hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                std::string cap_err;
                bool ok = enqueue_decode_graph_body(false, cap_err);
                hipError_t end_st = hipStreamEndCapture(stream, &g);
                if (ok && end_st == hipSuccess && g != nullptr) {
                    if (hipGraphInstantiate(&decode_graph, g, nullptr, nullptr, 0) == hipSuccess) {
                        (void)hipGraphDestroy(g);
                        st = hipGraphLaunch(decode_graph, stream);
                        if (st == hipSuccess) {
                            launched = true;
                        } else {
                            (void)hipGraphExecDestroy(decode_graph);
                            decode_graph = nullptr;
                            decode_graph_failed = 1;
                            err = std::string("decode graph launch failed: ") + hipGetErrorString(st);
                            return false;
                        }
                    } else {
                        (void)hipGraphDestroy(g);
                        decode_graph_failed = 1;
                        (void)hipGetLastError();
                    }
                } else {
                    if (g != nullptr) {
                        (void)hipGraphDestroy(g);
                    }
                    decode_graph_failed = 1;
                    (void)hipGetLastError();
                }
            } else {
                decode_graph_failed = 1;
                (void)hipGetLastError();
            }
        } else {
            decode_warmed = 1;
        }
    }

    if (!launched && !enqueue_decode_graph_body(out_logits != nullptr, err)) {
        return false;
    }
    if (out_argmax != nullptr) {
        st = hipMemcpyAsync(out_argmax, d_argmax_out, sizeof(int32_t), hipMemcpyDeviceToHost, stream);
        if (st != hipSuccess) {
            err = std::string("argmax D2H failed: ") + hipGetErrorString(st);
            return false;
        }
    }
    if (out_logits != nullptr) {
        st = hipMemcpyAsync(out_logits, d_logits, (size_t)cfg.n_vocab * sizeof(float), hipMemcpyDeviceToHost, stream);
        if (st != hipSuccess) {
            err = std::string("logits D2H failed: ") + hipGetErrorString(st);
            return false;
        }
    }
    st = hipStreamSynchronize(stream);
    if (st != hipSuccess) {
        err = std::string("decode sync failed: ") + hipGetErrorString(st);
        return false;
    }
    cur_pos = pos + 1;
    return true;
}

bool Qwen4HipEngine::run_batch_step(
    int32_t pos0,
    int32_t n_tokens,
    const float* tok_embds,
    const float* ple_embds,
    bool compute_last_logits,
    const uint32_t* vocab_mask,
    int32_t* out_argmax,
    float* out_logits,
    std::string& err
) {
    if (pos0 < 0 || n_tokens <= 0 || n_tokens > cfg.max_ctx || pos0 > cfg.max_ctx - n_tokens || !tok_embds || !ple_embds) {
        err = "invalid prefill batch args";
        return false;
    }
    last_verify_pos0 = -1;
    last_verify_n = 0;
    const int n_embd = cfg.n_embd;
    const int hc_dim = cfg.hc_mult * n_embd;
    const int max_b = cfg.max_batch;

    int done = 0;
    while (done < n_tokens) {
        int m = std::min(max_b, n_tokens - done);
        int cur_p0 = pos0 + done;
        hipError_t st = hipMemcpyAsync(d_tok_in, tok_embds + (size_t)done * n_embd, (size_t)m * n_embd * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st == hipSuccess) {
            st = hipMemcpyAsync(d_ple_in, ple_embds + (size_t)done * n_embd, (size_t)m * n_embd * sizeof(float), hipMemcpyHostToDevice, stream);
        }
        if (st != hipSuccess) {
            err = std::string("batch H2D failed: ") + hipGetErrorString(st);
            return false;
        }
        if (!enqueue_init_res(m, err)) {
            return false;
        }
        for (int l = 0; l < cfg.n_layer; ++l) {
            if (!enqueue_layer(layers[l], m, false, cur_p0, d_k_cache, d_v_cache, false, false, err)) {
                return false;
            }
        }
        if (cfg.has_mtp) {
            if (!enqueue_mtp_catchup(m, cur_p0, d_tok_in, d_mtp_pending_h, d_res_hc, err)) {
                return false;
            }
            st = hipMemcpyAsync(d_mtp_pending_h, d_res_hc + (size_t)(m - 1) * hc_dim, (size_t)hc_dim * sizeof(float), hipMemcpyDeviceToDevice, stream);
            if (st != hipSuccess) {
                err = std::string("batch save pending_h failed: ") + hipGetErrorString(st);
                return false;
            }
        }
        done += m;
        if (done == n_tokens && compute_last_logits) {
            int32_t mask_flag = vocab_mask ? 1 : 0;
            st = hipMemcpyAsync(d_use_mask, &mask_flag, sizeof(int32_t), hipMemcpyHostToDevice, stream);
            if (st == hipSuccess && vocab_mask != nullptr) {
                size_t mask_words = ((size_t)cfg.n_vocab + 31) / 32;
                st = hipMemcpyAsync(d_vocab_mask, vocab_mask, mask_words * sizeof(uint32_t), hipMemcpyHostToDevice, stream);
            }
            if (st != hipSuccess) {
                err = std::string("batch mask H2D failed: ") + hipGetErrorString(st);
                return false;
            }
            if (!enqueue_head_and_lm(d_res_hc + (size_t)(m - 1) * hc_dim, output_hc_norm, output_hc_down, output_hc_up, 1, out_logits != nullptr, err)) {
                return false;
            }
            if (out_argmax != nullptr) {
                st = hipMemcpyAsync(out_argmax, d_argmax_out, sizeof(int32_t), hipMemcpyDeviceToHost, stream);
                if (st != hipSuccess) {
                    err = std::string("batch argmax D2H failed: ") + hipGetErrorString(st);
                    return false;
                }
            }
            if (out_logits != nullptr) {
                st = hipMemcpyAsync(out_logits, d_logits, (size_t)cfg.n_vocab * sizeof(float), hipMemcpyDeviceToHost, stream);
                if (st != hipSuccess) {
                    err = std::string("batch logits D2H failed: ") + hipGetErrorString(st);
                    return false;
                }
            }
        }
    }
    hipError_t st = hipStreamSynchronize(stream);
    if (st != hipSuccess) {
        err = std::string("batch sync failed: ") + hipGetErrorString(st);
        return false;
    }
    cur_pos = pos0 + n_tokens;
    return true;
}
