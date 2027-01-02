#include "engine_state.h"

bool Qwen4HipEngine::enqueue_mtp_catchup(
    int m_tokens,
    int fixed_pos,
    const float* tok_in,
    const float* h_first,
    const float* h_rest,
    std::string& err
) {
    if (!enqueue_mtp_eh(m_tokens, tok_in, h_first, h_rest, err)) {
        return false;
    }
    return enqueue_layer(mtp.layer, m_tokens, false, fixed_pos, d_mtp_k_cache, d_mtp_v_cache, true, false, err);
}

bool Qwen4HipEngine::enqueue_mtp_draft_body(std::string& err) {
    if (!enqueue_mtp_eh(1, d_tok_in, d_mtp_h_in, d_mtp_h_in, err)) {
        return false;
    }
    if (!enqueue_layer(mtp.layer, 1, true, 0, d_mtp_k_cache, d_mtp_v_cache, true, false, err)) {
        return false;
    }
    return enqueue_head_and_lm(d_mtp_res_hc, mtp.hc_head_norm, mtp.hc_head_down, mtp.hc_head_up, 1, false, err);
}

bool Qwen4HipEngine::run_mtp_draft(int32_t pos, bool from_trunk_pending, const float* tok_embd, int32_t* out_draft_id, std::string& err) {
    if (!cfg.has_mtp || pos < 0 || pos >= cfg.max_ctx || !tok_embd || !out_draft_id) {
        err = "invalid mtp_draft args";
        return false;
    }
    const size_t hc_bytes = (size_t)cfg.hc_mult * (size_t)cfg.n_embd * sizeof(float);
    int32_t zero_mask = 0;

    hipError_t st = hipMemcpyAsync(d_tok_in, tok_embd, (size_t)cfg.n_embd * sizeof(float), hipMemcpyHostToDevice, stream);
    if (st == hipSuccess) {
        st = hipMemcpyAsync(d_pos_scalar, &pos, sizeof(int32_t), hipMemcpyHostToDevice, stream);
    }
    if (st == hipSuccess) {
        st = hipMemcpyAsync(d_use_mask, &zero_mask, sizeof(int32_t), hipMemcpyHostToDevice, stream);
    }
    if (st == hipSuccess) {
        const float* h_src = from_trunk_pending ? d_mtp_pending_h : d_mtp_res_hc;
        st = hipMemcpyAsync(d_mtp_h_in, h_src, hc_bytes, hipMemcpyDeviceToDevice, stream);
    }
    if (st != hipSuccess) {
        err = std::string("mtp_draft H2D failed: ") + hipGetErrorString(st);
        return false;
    }

    bool launched = false;
    if (cfg.enable_graphs != 0 && draft_graph_failed == 0) {
        if (mtp_draft_graph != nullptr) {
            st = hipGraphLaunch(mtp_draft_graph, stream);
            if (st == hipSuccess) {
                launched = true;
            } else {
                (void)hipGraphExecDestroy(mtp_draft_graph);
                mtp_draft_graph = nullptr;
                draft_graph_failed = 1;
                err = std::string("mtp_draft graph launch failed: ") + hipGetErrorString(st);
                return false;
            }
        } else if (mtp_draft_warmed != 0) {
            hipGraph_t g = nullptr;
            if (hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                std::string cap_err;
                bool ok = enqueue_mtp_draft_body(cap_err);
                hipError_t end_st = hipStreamEndCapture(stream, &g);
                if (ok && end_st == hipSuccess && g != nullptr) {
                    if (hipGraphInstantiate(&mtp_draft_graph, g, nullptr, nullptr, 0) == hipSuccess) {
                        (void)hipGraphDestroy(g);
                        st = hipGraphLaunch(mtp_draft_graph, stream);
                        if (st == hipSuccess) {
                            launched = true;
                        } else {
                            (void)hipGraphExecDestroy(mtp_draft_graph);
                            mtp_draft_graph = nullptr;
                            draft_graph_failed = 1;
                            err = std::string("mtp_draft graph launch failed: ") + hipGetErrorString(st);
                            return false;
                        }
                    } else {
                        (void)hipGraphDestroy(g);
                        draft_graph_failed = 1;
                        (void)hipGetLastError();
                    }
                } else {
                    if (g != nullptr) {
                        (void)hipGraphDestroy(g);
                    }
                    draft_graph_failed = 1;
                    (void)hipGetLastError();
                }
            } else {
                draft_graph_failed = 1;
                (void)hipGetLastError();
            }
        } else {
            mtp_draft_warmed = 1;
        }
    }

    if (!launched && !enqueue_mtp_draft_body(err)) {
        return false;
    }
    st = hipMemcpyAsync(out_draft_id, d_argmax_out, sizeof(int32_t), hipMemcpyDeviceToHost, stream);
    if (st == hipSuccess) {
        st = hipStreamSynchronize(stream);
    }
    if (st != hipSuccess) {
        err = std::string("mtp_draft sync failed: ") + hipGetErrorString(st);
        return false;
    }
    return true;
}

bool Qwen4HipEngine::enqueue_verify_body(int m_tokens, bool dynamic_pos, int fixed_pos, std::string& err) {
    if (!enqueue_init_res(m_tokens, err)) {
        return false;
    }
    for (int l = 0; l < cfg.n_layer; ++l) {
        if (!enqueue_layer(layers[l], m_tokens, dynamic_pos, fixed_pos, d_k_cache, d_v_cache, false, true, err)) {
            return false;
        }
    }
    return enqueue_head_and_lm(d_res_hc, output_hc_norm, output_hc_down, output_hc_up, m_tokens, false, err);
}

bool Qwen4HipEngine::run_mtp_verify(
    int32_t pos0,
    int32_t n_tokens,
    const float* tok_embds,
    const float* ple_embds,
    int32_t* out_argmax_ids,
    std::string& err
) {
    if (!cfg.has_mtp || pos0 < 0 || n_tokens <= 0 || n_tokens > MAX_MTP_VERIFY ||
        n_tokens > cfg.max_batch || n_tokens > cfg.max_ctx || pos0 > cfg.max_ctx - n_tokens ||
        !tok_embds || !ple_embds || !out_argmax_ids) {
        err = "invalid mtp_verify args";
        return false;
    }
    last_verify_pos0 = -1;
    last_verify_n = 0;
    int32_t zero_mask = 0;
    hipError_t st = hipMemcpyAsync(d_tok_in, tok_embds, (size_t)n_tokens * cfg.n_embd * sizeof(float), hipMemcpyHostToDevice, stream);
    if (st == hipSuccess) {
        st = hipMemcpyAsync(d_ple_in, ple_embds, (size_t)n_tokens * cfg.n_embd * sizeof(float), hipMemcpyHostToDevice, stream);
    }
    if (st == hipSuccess) {
        st = hipMemcpyAsync(d_pos_scalar, &pos0, sizeof(int32_t), hipMemcpyHostToDevice, stream);
    }
    if (st == hipSuccess) {
        st = hipMemcpyAsync(d_use_mask, &zero_mask, sizeof(int32_t), hipMemcpyHostToDevice, stream);
    }
    if (st != hipSuccess) {
        err = std::string("mtp_verify H2D failed: ") + hipGetErrorString(st);
        return false;
    }

    bool launched = false;
    if (cfg.enable_graphs != 0 && verify_graph_failed == 0 && n_tokens == 4) {
        if (verify_graph_m4 != nullptr) {
            st = hipGraphLaunch(verify_graph_m4, stream);
            if (st == hipSuccess) {
                launched = true;
            } else {
                (void)hipGraphExecDestroy(verify_graph_m4);
                verify_graph_m4 = nullptr;
                verify_graph_failed = 1;
                err = std::string("mtp_verify graph launch failed: ") + hipGetErrorString(st);
                return false;
            }
        } else if (verify_m4_warmed != 0) {
            hipGraph_t g = nullptr;
            if (hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                std::string cap_err;
                bool ok = enqueue_verify_body(4, true, 0, cap_err);
                hipError_t end_st = hipStreamEndCapture(stream, &g);
                if (ok && end_st == hipSuccess && g != nullptr) {
                    if (hipGraphInstantiate(&verify_graph_m4, g, nullptr, nullptr, 0) == hipSuccess) {
                        (void)hipGraphDestroy(g);
                        st = hipGraphLaunch(verify_graph_m4, stream);
                        if (st == hipSuccess) {
                            launched = true;
                        } else {
                            (void)hipGraphExecDestroy(verify_graph_m4);
                            verify_graph_m4 = nullptr;
                            verify_graph_failed = 1;
                            err = std::string("mtp_verify graph launch failed: ") + hipGetErrorString(st);
                            return false;
                        }
                    } else {
                        (void)hipGraphDestroy(g);
                        verify_graph_failed = 1;
                        (void)hipGetLastError();
                    }
                } else {
                    if (g != nullptr) {
                        (void)hipGraphDestroy(g);
                    }
                    verify_graph_failed = 1;
                    (void)hipGetLastError();
                }
            } else {
                verify_graph_failed = 1;
                (void)hipGetLastError();
            }
        } else {
            verify_m4_warmed = 1;
        }
    }

    if (!launched && !enqueue_verify_body(n_tokens, false, pos0, err)) {
        return false;
    }

    st = hipMemcpyAsync(out_argmax_ids, d_argmax_out, (size_t)n_tokens * sizeof(int32_t), hipMemcpyDeviceToHost, stream);
    if (st == hipSuccess) {
        st = hipStreamSynchronize(stream);
    }
    if (st != hipSuccess) {
        err = std::string("mtp_verify sync failed: ") + hipGetErrorString(st);
        return false;
    }
    last_verify_pos0 = pos0;
    last_verify_n = n_tokens;
    return true;
}

bool Qwen4HipEngine::run_mtp_commit(int32_t pos0, int32_t n_committed, int32_t n_verified, std::string& err) {
    if (!cfg.has_mtp || last_verify_n <= 0 || pos0 != last_verify_pos0 || n_verified != last_verify_n ||
        n_committed <= 0 || n_committed > n_verified || n_verified > MAX_MTP_VERIFY || pos0 > cfg.max_ctx - n_committed) {
        err = "invalid mtp_commit args or missing matching verify";
        return false;
    }
    last_verify_pos0 = -1;
    last_verify_n = 0;
    hipError_t st = hipSuccess;
    if (n_committed < n_verified) {
        size_t slot = (size_t)(n_committed - 1);
        st = hipMemcpyAsync(d_ssm_state, d_mtp_hist_ssm + slot * ssm_state_elems, ssm_state_elems * sizeof(float), hipMemcpyDeviceToDevice, stream);
        if (st == hipSuccess) {
            st = hipMemcpyAsync(d_conv_state, d_mtp_hist_conv + slot * conv_state_elems, conv_state_elems * sizeof(float), hipMemcpyDeviceToDevice, stream);
        }
        if (st == hipSuccess) {
            st = hipMemcpyAsync(d_ple_conv_state, d_mtp_hist_ple + slot * ple_state_elems, ple_state_elems * sizeof(float), hipMemcpyDeviceToDevice, stream);
        }
        if (st != hipSuccess) {
            err = std::string("mtp_commit rollback failed: ") + hipGetErrorString(st);
            return false;
        }
    }
    const size_t hc_dim = (size_t)cfg.hc_mult * (size_t)cfg.n_embd;
    st = hipMemcpyAsync(d_mtp_pending_h, d_res_hc + (size_t)(n_committed - 1) * hc_dim, hc_dim * sizeof(float), hipMemcpyDeviceToDevice, stream);
    if (st != hipSuccess) {
        err = std::string("mtp_commit pending_h failed: ") + hipGetErrorString(st);
        return false;
    }
    if (n_committed > 1) {
        int m_catch = n_committed - 1;
        if (!enqueue_mtp_catchup(m_catch, pos0 + 1, d_tok_in + cfg.n_embd, d_res_hc, d_res_hc + hc_dim, err)) {
            return false;
        }
    }
    st = hipStreamSynchronize(stream);
    if (st != hipSuccess) {
        err = std::string("mtp_commit sync failed: ") + hipGetErrorString(st);
        return false;
    }
    cur_pos = pos0 + n_committed;
    return true;
}
