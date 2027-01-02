#include "engine_state.h"

#include <cstdio>

static size_t dtype_row_bytes(int32_t dtype, int32_t ne0) {
    if (ne0 <= 0) {
        return 0;
    }
    switch (dtype) {
        case QWEN4_F32:  return (size_t)ne0 * 4;
        case QWEN4_F16:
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

static bool require_dtype(const Qwen4TensorDesc& t, int32_t dtype, const char* name, std::string& err) {
    if (t.dtype != dtype) {
        err = std::string(name) + " has unsupported dtype " + std::to_string(t.dtype);
        return false;
    }
    return true;
}

static bool require_shape(const Qwen4TensorDesc& t, int32_t ne0, int32_t ne1, const char* name, std::string& err) {
    int32_t n1 = std::max(1, t.ne1);
    if (t.ne0 != ne0 || n1 != ne1) {
        err = std::string(name) + " shape mismatch";
        return false;
    }
    return true;
}

bool Qwen4HipEngine::upload_tensor(DevTensor& dst, const Qwen4TensorDesc& src, std::string& err) {
    if (!src.data || src.nbytes == 0 || src.ne0 <= 0) {
        err = "null or empty tensor descriptor";
        return false;
    }
    size_t rb = dtype_row_bytes(src.dtype, src.ne0);
    if (rb == 0) {
        err = "unsupported tensor dtype: " + std::to_string(src.dtype);
        return false;
    }
    int32_t n1 = std::max(1, src.ne1);
    int32_t n2 = std::max(1, src.ne2);
    size_t expected = rb * (size_t)n1 * (size_t)n2;
    if (src.nbytes != expected) {
        err = "tensor byte size mismatch: got " + std::to_string(src.nbytes) + " expected " + std::to_string(expected);
        return false;
    }
    uint8_t* dev = nullptr;
    size_t aligned = (src.nbytes + 255ULL) & ~255ULL;
    if (weight_slab && weight_slab_used + aligned <= weight_slab_cap) {
        dev = weight_slab + weight_slab_used;
        weight_slab_used += aligned;
        vram_weights_bytes += aligned;
    } else if (!alloc_dev(&dev, src.nbytes, 0, err)) {
        return false;
    }
    hipError_t st = hipMemcpy(dev, src.data, src.nbytes, hipMemcpyHostToDevice);
    if (st != hipSuccess) {
        err = std::string("hipMemcpy weight failed: ") + hipGetErrorString(st);
        return false;
    }
    dst.ptr = dev;
    dst.dtype = src.dtype;
    dst.ne0 = src.ne0;
    dst.ne1 = n1;
    dst.ne2 = n2;
    dst.row_bytes = rb;
    dst.expert_bytes = rb * (size_t)n1;
    return true;
}

static bool upload_layer(Qwen4HipEngine* eng, DevLayerWeights& dw, const Qwen4LayerWeights& sw, int32_t& recr_cnt, int32_t& attn_cnt, bool is_mtp, std::string& err) {
    dw.is_recurrent = sw.is_recurrent;
    dw.has_ple = sw.has_ple;
    if (sw.is_recurrent) {
        dw.recr_idx = recr_cnt++;
    } else if (!is_mtp) {
        dw.attn_idx = attn_cnt++;
    }
    const Qwen4Config& c = eng->cfg;
    const int32_t hc_dim = c.hc_mult * c.n_embd;
    bool ok = true;
    ok = ok && require_dtype(sw.hc_attn_norm, QWEN4_F32, "hc_attn_norm", err) && require_shape(sw.hc_attn_norm, hc_dim, 1, "hc_attn_norm", err);
    ok = ok && require_shape(sw.hc_attn_down_inject, hc_dim, c.hc_low_rank + c.hc_mult, "hc_attn_down_inject", err);
    ok = ok && require_shape(sw.hc_attn_up, c.hc_low_rank, hc_dim, "hc_attn_up", err);
    ok = ok && require_dtype(sw.hc_ffn_norm, QWEN4_F32, "hc_ffn_norm", err) && require_shape(sw.hc_ffn_norm, hc_dim, 1, "hc_ffn_norm", err);
    ok = ok && require_shape(sw.hc_ffn_down_inject, hc_dim, c.hc_low_rank + c.hc_mult, "hc_ffn_down_inject", err);
    ok = ok && require_shape(sw.hc_ffn_up, c.hc_low_rank, hc_dim, "hc_ffn_up", err);
    ok = ok && require_dtype(sw.ffn_gate_inp_shexp, QWEN4_F32, "ffn_gate_inp_shexp", err) && require_shape(sw.ffn_gate_inp_shexp, c.n_embd, 1, "ffn_gate_inp_shexp", err);
    ok = ok && require_shape(sw.ffn_gate_inp, c.n_embd, c.n_expert, "ffn_gate_inp", err);
    ok = ok && eng->upload_tensor(dw.hc_attn_norm, sw.hc_attn_norm, err);
    ok = ok && eng->upload_tensor(dw.hc_attn_down_inject, sw.hc_attn_down_inject, err);
    ok = ok && eng->upload_tensor(dw.hc_attn_up, sw.hc_attn_up, err);
    ok = ok && eng->upload_tensor(dw.hc_ffn_norm, sw.hc_ffn_norm, err);
    ok = ok && eng->upload_tensor(dw.hc_ffn_down_inject, sw.hc_ffn_down_inject, err);
    ok = ok && eng->upload_tensor(dw.hc_ffn_up, sw.hc_ffn_up, err);

    if (sw.is_recurrent) {
        ok = ok && require_dtype(sw.ssm_conv1d, QWEN4_F32, "ssm_conv1d", err);
        ok = ok && require_dtype(sw.ssm_dt, QWEN4_F32, "ssm_dt", err);
        ok = ok && require_dtype(sw.ssm_a, QWEN4_F32, "ssm_a", err);
        ok = ok && require_dtype(sw.ssm_norm, QWEN4_F32, "ssm_norm", err);
        ok = ok && eng->upload_tensor(dw.attn_qkv_gate, sw.attn_qkv_gate, err);
        ok = ok && eng->upload_tensor(dw.ssm_beta_alpha, sw.ssm_beta_alpha, err);
        ok = ok && eng->upload_tensor(dw.ssm_conv1d, sw.ssm_conv1d, err);
        ok = ok && eng->upload_tensor(dw.ssm_dt, sw.ssm_dt, err);
        ok = ok && eng->upload_tensor(dw.ssm_a, sw.ssm_a, err);
        ok = ok && eng->upload_tensor(dw.ssm_norm, sw.ssm_norm, err);
        ok = ok && eng->upload_tensor(dw.ssm_out, sw.ssm_out, err);
    } else {
        ok = ok && require_dtype(sw.attn_q_norm, QWEN4_F32, "attn_q_norm", err) && require_shape(sw.attn_q_norm, c.head_dim, 1, "attn_q_norm", err);
        ok = ok && require_dtype(sw.attn_k_norm, QWEN4_F32, "attn_k_norm", err) && require_shape(sw.attn_k_norm, c.head_dim, 1, "attn_k_norm", err);
        ok = ok && eng->upload_tensor(dw.attn_q, sw.attn_q, err);
        ok = ok && eng->upload_tensor(dw.attn_k, sw.attn_k, err);
        ok = ok && eng->upload_tensor(dw.attn_v, sw.attn_v, err);
        ok = ok && eng->upload_tensor(dw.attn_q_norm, sw.attn_q_norm, err);
        ok = ok && eng->upload_tensor(dw.attn_k_norm, sw.attn_k_norm, err);
        ok = ok && eng->upload_tensor(dw.attn_output, sw.attn_output, err);
    }

    if (sw.has_ple) {
        ok = ok && require_dtype(sw.ple_norm_key, QWEN4_F32, "ple_norm_key", err);
        ok = ok && require_dtype(sw.ple_norm_query, QWEN4_F32, "ple_norm_query", err);
        ok = ok && require_dtype(sw.ple_norm_conv, QWEN4_F32, "ple_norm_conv", err);
        ok = ok && require_dtype(sw.ple_conv1d, QWEN4_BF16, "ple_conv1d", err);
        ok = ok && eng->upload_tensor(dw.ple_key, sw.ple_key, err);
        ok = ok && eng->upload_tensor(dw.ple_value, sw.ple_value, err);
        ok = ok && eng->upload_tensor(dw.ple_norm_key, sw.ple_norm_key, err);
        ok = ok && eng->upload_tensor(dw.ple_norm_query, sw.ple_norm_query, err);
        ok = ok && eng->upload_tensor(dw.ple_norm_conv, sw.ple_norm_conv, err);
        ok = ok && eng->upload_tensor(dw.ple_conv1d, sw.ple_conv1d, err);
    }

    ok = ok && eng->upload_tensor(dw.ffn_gate_inp, sw.ffn_gate_inp, err);
    ok = ok && eng->upload_tensor(dw.ffn_gate_exps, sw.ffn_gate_exps, err);
    ok = ok && eng->upload_tensor(dw.ffn_up_exps, sw.ffn_up_exps, err);
    ok = ok && eng->upload_tensor(dw.ffn_down_exps, sw.ffn_down_exps, err);
    ok = ok && eng->upload_tensor(dw.ffn_gate_inp_shexp, sw.ffn_gate_inp_shexp, err);
    ok = ok && eng->upload_tensor(dw.ffn_gate_shexp, sw.ffn_gate_shexp, err);
    ok = ok && eng->upload_tensor(dw.ffn_up_shexp, sw.ffn_up_shexp, err);
    ok = ok && eng->upload_tensor(dw.ffn_down_shexp, sw.ffn_down_shexp, err);
    return ok;
}

static size_t align256(size_t n) {
    return n ? ((n + 255ULL) & ~255ULL) : 0ULL;
}

static size_t sum_layer_bytes(const Qwen4LayerWeights& sw) {
    size_t tot = align256(sw.hc_attn_norm.nbytes) + align256(sw.hc_attn_down_inject.nbytes) + align256(sw.hc_attn_up.nbytes)
               + align256(sw.hc_ffn_norm.nbytes) + align256(sw.hc_ffn_down_inject.nbytes) + align256(sw.hc_ffn_up.nbytes)
               + align256(sw.ffn_gate_inp.nbytes) + align256(sw.ffn_gate_exps.nbytes) + align256(sw.ffn_up_exps.nbytes) + align256(sw.ffn_down_exps.nbytes)
               + align256(sw.ffn_gate_inp_shexp.nbytes) + align256(sw.ffn_gate_shexp.nbytes) + align256(sw.ffn_up_shexp.nbytes) + align256(sw.ffn_down_shexp.nbytes);
    if (sw.is_recurrent) {
        tot += align256(sw.attn_qkv_gate.nbytes) + align256(sw.ssm_beta_alpha.nbytes) + align256(sw.ssm_conv1d.nbytes)
             + align256(sw.ssm_dt.nbytes) + align256(sw.ssm_a.nbytes) + align256(sw.ssm_norm.nbytes) + align256(sw.ssm_out.nbytes);
    } else {
        tot += align256(sw.attn_q.nbytes) + align256(sw.attn_k.nbytes) + align256(sw.attn_v.nbytes)
             + align256(sw.attn_q_norm.nbytes) + align256(sw.attn_k_norm.nbytes) + align256(sw.attn_output.nbytes);
    }
    if (sw.has_ple) {
        tot += align256(sw.ple_key.nbytes) + align256(sw.ple_value.nbytes) + align256(sw.ple_norm_key.nbytes)
             + align256(sw.ple_norm_query.nbytes) + align256(sw.ple_norm_conv.nbytes) + align256(sw.ple_conv1d.nbytes);
    }
    return tot;
}

extern "C" {

Qwen4HipEngine* qwen4_hip_create(
    const Qwen4Config* cfg,
    const Qwen4WeightsDesc* weights,
    char* err_buf,
    size_t err_cap
) {
    std::string err;
    if (!cfg || !weights || !weights->layers) {
        qwen4_write_err(err_buf, err_cap, "null config or weights");
        return nullptr;
    }
    if (cfg->n_embd <= 0 || (cfg->n_embd % 256) != 0 || cfg->hc_mult != 4 || cfg->hc_low_rank != 256 ||
        cfg->n_layer <= 0 || cfg->n_vocab <= 0 || cfg->head_dim != 256 || cfg->rope_dim != 64 ||
        cfg->n_head <= 0 || cfg->n_head_kv <= 0 || (cfg->n_head % cfg->n_head_kv) != 0 ||
        cfg->ssm_state_size != 128 || cfg->ssm_conv_kernel != 4 || cfg->ssm_n_group <= 0 || cfg->ssm_dt_rank <= 0 ||
        cfg->ssm_d_inner != cfg->ssm_dt_rank * cfg->ssm_state_size ||
        cfg->ple_conv_kernel != 4 || cfg->ple_ngram_size <= 0 || (cfg->ple_conv_kernel - 1) * cfg->ple_ngram_size > 9 ||
        cfg->n_expert != 256 || cfg->n_expert_used <= 0 || cfg->n_expert_used > Qwen4HipEngine::MAX_EXP_USED ||
        cfg->ffn_exp <= 0 || (cfg->ffn_exp % 16) != 0 || cfg->ffn_exp != cfg->ffn_shexp ||
        cfg->max_ctx <= 0 || cfg->max_ctx > 2048 || cfg->max_batch <= 0 || cfg->max_batch > Qwen4HipEngine::MAX_BATCH_VER) {
        qwen4_write_err(err_buf, err_cap, "unsupported qwen4exp dimensions");
        return nullptr;
    }

    auto* eng = new Qwen4HipEngine();
    eng->cfg = *cfg;

    hipDeviceProp_t prop{};
    if (hipSetDevice(0) != hipSuccess || hipGetDeviceProperties(&prop, 0) != hipSuccess) {
        qwen4_write_err(err_buf, err_cap, "no ROCm HIP device 0 available");
        delete eng;
        return nullptr;
    }
    std::snprintf(eng->device_name, sizeof(eng->device_name), "%s", prop.name);
    std::snprintf(eng->arch_name, sizeof(eng->arch_name), "%s", prop.gcnArchName);

    if (hipStreamCreateWithFlags(&eng->stream, hipStreamNonBlocking) != hipSuccess) {
        qwen4_write_err(err_buf, err_cap, "hipStreamCreateWithFlags failed");
        delete eng;
        return nullptr;
    }

    size_t slab_bytes = 0;
    for (int l = 0; l < cfg->n_layer; ++l) {
        slab_bytes += sum_layer_bytes(weights->layers[l]);
    }
    if (cfg->has_mtp != 0 && weights->mtp) {
        slab_bytes += sum_layer_bytes(weights->mtp->layer)
                    + align256(weights->mtp->enorm.nbytes) + align256(weights->mtp->hnorm.nbytes) + align256(weights->mtp->eh_proj.nbytes)
                    + align256(weights->mtp->hc_head_norm.nbytes) + align256(weights->mtp->hc_head_down.nbytes) + align256(weights->mtp->hc_head_up.nbytes);
    }
    slab_bytes += align256(weights->output_hc_norm.nbytes) + align256(weights->output_hc_down.nbytes)
                + align256(weights->output_hc_up.nbytes) + align256(weights->output.nbytes);

    bool ok = slab_bytes > 0;
    void* slab_ptr = nullptr;
    if (ok && hipMalloc(&slab_ptr, slab_bytes) == hipSuccess) {
        eng->owned_allocs.push_back(slab_ptr);
        eng->weight_slab = static_cast<uint8_t*>(slab_ptr);
        eng->weight_slab_cap = slab_bytes;
    } else {
        err = "hipMalloc weight slab failed";
        ok = false;
    }
    eng->layers.resize((size_t)cfg->n_layer);
    for (int l = 0; ok && l < cfg->n_layer; ++l) {
        ok = upload_layer(eng, eng->layers[l], weights->layers[l], eng->n_recr_layers, eng->n_attn_layers, false, err);
    }
    if (ok && cfg->has_mtp != 0) {
        if (!weights->mtp || weights->mtp->layer.is_recurrent != 0) {
            err = "has_mtp set but mtp weights are null or recurrent";
            ok = false;
        } else {
            int32_t dummy_r = 0, dummy_a = 0;
            ok = upload_layer(eng, eng->mtp.layer, weights->mtp->layer, dummy_r, dummy_a, true, err);
            ok = ok && require_dtype(weights->mtp->enorm, QWEN4_F32, "mtp.enorm", err);
            ok = ok && require_dtype(weights->mtp->hnorm, QWEN4_F32, "mtp.hnorm", err);
            ok = ok && require_dtype(weights->mtp->hc_head_norm, QWEN4_F32, "mtp.hc_head_norm", err);
            ok = ok && eng->upload_tensor(eng->mtp.enorm, weights->mtp->enorm, err);
            ok = ok && eng->upload_tensor(eng->mtp.hnorm, weights->mtp->hnorm, err);
            ok = ok && eng->upload_tensor(eng->mtp.eh_proj, weights->mtp->eh_proj, err);
            ok = ok && eng->upload_tensor(eng->mtp.hc_head_norm, weights->mtp->hc_head_norm, err);
            ok = ok && eng->upload_tensor(eng->mtp.hc_head_down, weights->mtp->hc_head_down, err);
            ok = ok && eng->upload_tensor(eng->mtp.hc_head_up, weights->mtp->hc_head_up, err);
        }
    }
    ok = ok && require_dtype(weights->output_hc_norm, QWEN4_F32, "output_hc_norm", err);
    ok = ok && require_shape(weights->output, cfg->n_embd, cfg->n_vocab, "output", err);
    ok = ok && eng->upload_tensor(eng->output_hc_norm, weights->output_hc_norm, err);
    ok = ok && eng->upload_tensor(eng->output_hc_down, weights->output_hc_down, err);
    ok = ok && eng->upload_tensor(eng->output_hc_up, weights->output_hc_up, err);
    ok = ok && eng->upload_tensor(eng->output, weights->output, err);
    ok = ok && eng->alloc_buffers(err);
    ok = ok && eng->init_rope_tables(err);

    if (!ok) {
        qwen4_write_err(err_buf, err_cap, err);
        delete eng;
        return nullptr;
    }
    if (qwen4_hip_reset(eng, err_buf, err_cap) != 0) {
        delete eng;
        return nullptr;
    }
    return eng;
}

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
) {
    if (!eng) {
        qwen4_write_err(err_buf, err_cap, "null engine");
        return -1;
    }
    std::string err;
    if (!eng->run_decode_step(pos, tok_embd, ple_embd, vocab_mask, out_argmax, out_logits, err)) {
        qwen4_write_err(err_buf, err_cap, err);
        return -1;
    }
    return 0;
}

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
) {
    if (!eng) {
        qwen4_write_err(err_buf, err_cap, "null engine");
        return -1;
    }
    std::string err;
    if (!eng->run_batch_step(pos0, n_tokens, tok_embds, ple_embds, compute_last_logits != 0, vocab_mask, out_argmax, out_logits, err)) {
        qwen4_write_err(err_buf, err_cap, err);
        return -1;
    }
    return 0;
}

int32_t qwen4_hip_mtp_draft(
    Qwen4HipEngine* eng,
    int32_t pos,
    int32_t from_trunk_pending,
    const float* tok_embd,
    int32_t* out_draft_id,
    char* err_buf,
    size_t err_cap
) {
    if (!eng) {
        qwen4_write_err(err_buf, err_cap, "null engine");
        return -1;
    }
    std::string err;
    if (!eng->run_mtp_draft(pos, from_trunk_pending != 0, tok_embd, out_draft_id, err)) {
        qwen4_write_err(err_buf, err_cap, err);
        return -1;
    }
    return 0;
}

int32_t qwen4_hip_mtp_verify(
    Qwen4HipEngine* eng,
    int32_t pos0,
    int32_t n_tokens,
    const float* tok_embds,
    const float* ple_embds,
    int32_t* out_argmax_ids,
    char* err_buf,
    size_t err_cap
) {
    if (!eng) {
        qwen4_write_err(err_buf, err_cap, "null engine");
        return -1;
    }
    std::string err;
    if (!eng->run_mtp_verify(pos0, n_tokens, tok_embds, ple_embds, out_argmax_ids, err)) {
        qwen4_write_err(err_buf, err_cap, err);
        return -1;
    }
    return 0;
}

int32_t qwen4_hip_mtp_commit(
    Qwen4HipEngine* eng,
    int32_t pos0,
    int32_t n_committed,
    int32_t n_verified,
    char* err_buf,
    size_t err_cap
) {
    if (!eng) {
        qwen4_write_err(err_buf, err_cap, "null engine");
        return -1;
    }
    std::string err;
    if (!eng->run_mtp_commit(pos0, n_committed, n_verified, err)) {
        qwen4_write_err(err_buf, err_cap, err);
        return -1;
    }
    return 0;
}

int32_t qwen4_hip_info(const Qwen4HipEngine* eng, Qwen4HipInfo* info) {
    if (!eng || !info) {
        return -1;
    }
    info->vram_weights_bytes = eng->vram_weights_bytes;
    info->vram_state_bytes = eng->vram_state_bytes;
    info->vram_workspace_bytes = eng->vram_workspace_bytes;
    info->graphs_enabled = eng->cfg.enable_graphs;
    info->decode_graph_ready = eng->decode_graph != nullptr ? 1 : 0;
    info->prefix_len = eng->prefix_len;
    std::snprintf(info->device_name, sizeof(info->device_name), "%s", eng->device_name);
    std::snprintf(info->arch_name, sizeof(info->arch_name), "%s", eng->arch_name);
    return 0;
}

void qwen4_hip_destroy(Qwen4HipEngine* eng) {
    delete eng;
}

}
