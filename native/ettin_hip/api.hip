#include "encoder_kernels.hip"
#include "engine_state.h"

#include <cstdio>

using namespace ettin_kernels;

extern "C" {

EttinHipEngine* ettin_hip_create(const EttinConfig* cfg, const EttinWeights* w, char* err_buf, size_t err_cap) {
    std::string err;
    if (!cfg || !w || !w->layers || !w->set_layers) {
        write_err(err_buf, err_cap, "null config or weights");
        return nullptr;
    }
    if (cfg->vocab_size <= 0 || cfg->num_layers <= 0 || cfg->intermediate_size <= 0 ||
        cfg->global_every_n <= 0 || cfg->max_seq_len <= 0 || cfg->max_chunk_pairs <= 0 ||
        cfg->max_total_pairs <= 0 || cfg->set_layers < 0 || cfg->set_ffn <= 0) {
        write_err(err_buf, err_cap, "invalid non-positive engine dimensions");
        return nullptr;
    }
    if (cfg->hidden_size <= 0 || cfg->hidden_size > EttinHipEngine::MAX_HIDDEN_SIZE ||
        cfg->num_heads <= 0 || (cfg->hidden_size % cfg->num_heads) != 0 ||
        (cfg->hidden_size / cfg->num_heads) != 64) {
        write_err(err_buf, err_cap, "unsupported encoder hidden_size/num_heads (expected head_dim=64, hidden<=2048)");
        return nullptr;
    }
    if (cfg->set_dim <= 0 || cfg->set_dim > EttinHipEngine::MAX_HIDDEN_SIZE ||
        cfg->set_heads <= 0 || (cfg->set_dim % cfg->set_heads) != 0 ||
        (cfg->set_dim / cfg->set_heads) <= 0 || (cfg->set_dim / cfg->set_heads) > 64) {
        write_err(err_buf, err_cap, "unsupported set_head dimensions (expected 1<=head_dim<=64, set_dim<=2048)");
        return nullptr;
    }

    auto* eng = new EttinHipEngine();
    eng->cfg = *cfg;

    hipDeviceProp_t prop{};
    if (hipSetDevice(0) != hipSuccess || hipGetDeviceProperties(&prop, 0) != hipSuccess) {
        write_err(err_buf, err_cap, "no ROCm HIP device 0 available");
        delete eng;
        return nullptr;
    }
    std::snprintf(eng->device_name, sizeof(eng->device_name), "%s", prop.name);
    std::snprintf(eng->arch_name, sizeof(eng->arch_name), "%s", prop.gcnArchName);

    if (hipStreamCreateWithFlags(&eng->stream, hipStreamNonBlocking) != hipSuccess) {
        write_err(err_buf, err_cap, "hipStreamCreateWithFlags failed");
        delete eng;
        return nullptr;
    }
    if (rocblas_create_handle(&eng->blas) != rocblas_status_success ||
        rocblas_set_stream(eng->blas, eng->stream) != rocblas_status_success ||
        rocblas_set_pointer_mode(eng->blas, rocblas_pointer_mode_host) != rocblas_status_success) {
        write_err(err_buf, err_cap, "rocblas handle setup failed");
        delete eng;
        return nullptr;
    }

    eng->blas_ws_bytes = 32ULL * 1024 * 1024;
    if (!eng->alloc_dev(reinterpret_cast<uint8_t**>(&eng->blas_ws), eng->blas_ws_bytes, false, err) ||
        rocblas_set_workspace(eng->blas, eng->blas_ws, eng->blas_ws_bytes) != rocblas_status_success) {
        write_err(err_buf, err_cap, err.empty() ? "rocblas_set_workspace failed" : err);
        delete eng;
        return nullptr;
    }

    const size_t h = (size_t)cfg->hidden_size;
    const size_t inter = (size_t)cfg->intermediate_size;
    const size_t d = (size_t)cfg->set_dim;
    const size_t ffn = (size_t)cfg->set_ffn;
    const size_t min_staging = 8U * 1024U * 1024U;
    const size_t staging_elems = std::max(min_staging, std::max(3 * h * h, 2 * inter * h));
    float* staging = nullptr;
    if (hipMalloc(&staging, staging_elems * sizeof(float)) != hipSuccess) {
        write_err(err_buf, err_cap, "hipMalloc staging failed");
        delete eng;
        return nullptr;
    }

    bool ok = true;

    ok = ok && eng->upload_f16(&eng->tok_embeddings, w->tok_embeddings, (size_t)cfg->vocab_size * h, staging, staging_elems, err);
    ok = ok && eng->upload_f32_async(&eng->emb_norm, w->emb_norm, h, err);
    ok = ok && eng->upload_f32_async(&eng->final_norm, w->final_norm, h, err);

    eng->layers.resize((size_t)cfg->num_layers);
    for (int l = 0; ok && l < cfg->num_layers; ++l) {
        const EttinLayerWeights& sw = w->layers[l];
        DevLayerWeights& dw = eng->layers[l];
        if (l > 0) {
            ok = ok && eng->upload_f32_async(&dw.attn_norm, sw.attn_norm, h, err);
        }
        ok = ok && eng->upload_f16_transposed(&dw.wqkv, sw.wqkv, (int)(3 * h), (int)h, staging, staging_elems, err);
        ok = ok && eng->upload_f16_transposed(&dw.wo, sw.wo, (int)h, (int)h, staging, staging_elems, err);
        ok = ok && eng->upload_f32_async(&dw.mlp_norm, sw.mlp_norm, h, err);
        ok = ok && eng->upload_f16_transposed(&dw.wi, sw.wi, (int)(2 * inter), (int)h, staging, staging_elems, err);
        ok = ok && eng->upload_f16_transposed(&dw.wo_mlp, sw.wo_mlp, (int)h, (int)inter, staging, staging_elems, err);
    }

    if (ok) {
        hipError_t sync_st = hipStreamSynchronize(eng->stream);
        if (sync_st != hipSuccess) {
            err = std::string("weight upload sync failed: ") + hipGetErrorString(sync_st);
            ok = false;
        }
    }
    (void)hipFree(staging);

    ok = ok && eng->upload_f32(&eng->dense_w, w->dense_w, h * h, err);
    ok = ok && eng->upload_f32(&eng->norm_w, w->norm_w, h, err);
    ok = ok && eng->upload_f32(&eng->norm_b, w->norm_b, h, err);
    ok = ok && eng->upload_f32(&eng->base_out_w, w->base_out_w, h, err);
    ok = ok && eng->upload_f32(&eng->base_out_b, w->base_out_b, 1, err);
    ok = ok && eng->upload_f32(&eng->proj_w, w->proj_w, d * h, err);
    ok = ok && eng->upload_f32(&eng->proj_b, w->proj_b, d, err);
    ok = ok && eng->upload_f32(&eng->none_vec, w->none_vec, d, err);
    ok = ok && eng->upload_f32(&eng->none_logit, w->none_logit, 1, err);

    eng->set_layers.resize((size_t)cfg->set_layers);
    for (int sl = 0; ok && sl < cfg->set_layers; ++sl) {
        const EttinSetLayerWeights& s = w->set_layers[sl];
        DevSetLayerWeights& dst = eng->set_layers[sl];
        ok = ok && eng->upload_f32(&dst.norm1_w, s.norm1_w, d, err);
        ok = ok && eng->upload_f32(&dst.norm1_b, s.norm1_b, d, err);
        ok = ok && eng->upload_f32(&dst.in_proj_w, s.in_proj_w, 3 * d * d, err);
        ok = ok && eng->upload_f32(&dst.in_proj_b, s.in_proj_b, 3 * d, err);
        ok = ok && eng->upload_f32(&dst.out_proj_w, s.out_proj_w, d * d, err);
        ok = ok && eng->upload_f32(&dst.out_proj_b, s.out_proj_b, d, err);
        ok = ok && eng->upload_f32(&dst.norm2_w, s.norm2_w, d, err);
        ok = ok && eng->upload_f32(&dst.norm2_b, s.norm2_b, d, err);
        ok = ok && eng->upload_f32(&dst.lin1_w, s.lin1_w, ffn * d, err);
        ok = ok && eng->upload_f32(&dst.lin1_b, s.lin1_b, ffn, err);
        ok = ok && eng->upload_f32(&dst.lin2_w, s.lin2_w, d * ffn, err);
        ok = ok && eng->upload_f32(&dst.lin2_b, s.lin2_b, d, err);
    }

    ok = ok && eng->upload_f32(&eng->delta_w, w->delta_w, d, err);
    ok = ok && eng->upload_f32(&eng->delta_b, w->delta_b, 1, err);

    const size_t full_tok = (size_t)cfg->max_chunk_pairs * (size_t)cfg->max_seq_len;
    const size_t max_tok = (cfg->max_chunk_tokens > 0 && (size_t)cfg->max_chunk_tokens < full_tok)
        ? (size_t)cfg->max_chunk_tokens
        : full_tok;
    const size_t max_pairs = (size_t)cfg->max_total_pairs;
    const size_t max_w = (size_t)EttinHipEngine::MAX_SET_WIDTH;
    const size_t half_hd = (size_t)(cfg->hidden_size / cfg->num_heads) / 2;
    const size_t scratch_a_elems = max_tok * std::max(3 * h, 2 * inter);
    const size_t scratch_b_elems = max_tok * std::max(3 * h, inter);

    ok = ok && eng->alloc_dev(&eng->cos_tbl, (size_t)cfg->max_seq_len * half_hd, false, err);
    ok = ok && eng->alloc_dev(&eng->sin_tbl, (size_t)cfg->max_seq_len * half_hd, false, err);
    ok = ok && eng->alloc_dev(&eng->d_ids, max_tok, false, err);
    ok = ok && eng->alloc_dev(&eng->d_lens, (size_t)cfg->max_chunk_pairs, false, err);
    ok = ok && eng->alloc_dev(&eng->d_restore, max_pairs, false, err);
    ok = ok && eng->alloc_dev(&eng->d_x, max_tok * h, false, err);
    ok = ok && eng->alloc_dev(&eng->d_norm, max_tok * h, false, err);
    ok = ok && eng->alloc_dev(&eng->d_scratch_a, scratch_a_elems, false, err);
    ok = ok && eng->alloc_dev(&eng->d_scratch_b, scratch_b_elems, false, err);
    if (ok) {
        eng->d_qkv = eng->d_scratch_a;
        eng->d_attn_out = eng->d_scratch_a;
        eng->d_wi_out = eng->d_scratch_a;
        eng->d_mlp_proj_out = eng->d_scratch_a;
        eng->d_q = eng->d_scratch_b;
        eng->d_k = eng->d_scratch_b + max_tok * h;
        eng->d_v = eng->d_scratch_b + 2 * max_tok * h;
        eng->d_proj_out = eng->d_scratch_b;
        eng->d_mlp_act = eng->d_scratch_b;
    }
    ok = ok && eng->alloc_dev(&eng->d_cls_x, (size_t)cfg->max_chunk_pairs * h, false, err);
    ok = ok && eng->alloc_dev(&eng->d_chunk_pooled, (size_t)cfg->max_chunk_pairs * h, false, err);
    if (cfg->use_cls_pooling == 0) {
        ok = ok && eng->alloc_dev(&eng->d_full_final, max_tok * h, false, err);
    }
    ok = ok && eng->alloc_dev(&eng->d_all_pooled, max_pairs * h, false, err);
    ok = ok && eng->alloc_dev(&eng->d_ordered_pooled, max_pairs * h, false, err);
    ok = ok && eng->alloc_dev(&eng->d_dense_out, max_pairs * h, false, err);
    ok = ok && eng->alloc_dev(&eng->d_vec, max_pairs * h, false, err);
    ok = ok && eng->alloc_dev(&eng->d_base, max_pairs, false, err);
    ok = ok && eng->alloc_dev(&eng->d_slots, max_pairs * d, false, err);
    ok = ok && eng->alloc_dev(&eng->d_set_x, max_w * d, false, err);
    ok = ok && eng->alloc_dev(&eng->d_set_xn, max_w * d, false, err);
    ok = ok && eng->alloc_dev(&eng->d_set_qkv, max_w * 3 * d, false, err);
    ok = ok && eng->alloc_dev(&eng->d_set_mha, max_w * d, false, err);
    ok = ok && eng->alloc_dev(&eng->d_set_proj, max_w * d, false, err);
    ok = ok && eng->alloc_dev(&eng->d_set_ff1, max_w * ffn, false, err);
    ok = ok && eng->alloc_dev(&eng->d_set_shift, max_w, false, err);
    ok = ok && eng->alloc_dev(&eng->d_set_logits, max_pairs + EttinHipEngine::MAX_SET_QUERIES, false, err);

    if (ok) {
        (void)hipGetLastError();
        hipLaunchKernelGGL(
            build_rope_tables_kernel, dim3(cfg->max_seq_len), dim3((unsigned)half_hd), 0, eng->stream,
            eng->cos_tbl, eng->sin_tbl, cfg->max_seq_len, (int)half_hd, cfg->rope_theta
        );
        hipError_t st = hipGetLastError();
        if (st == hipSuccess) {
            st = hipStreamSynchronize(eng->stream);
        }
        if (st != hipSuccess) {
            err = std::string("rope init failed: ") + hipGetErrorString(st);
            ok = false;
        }
    }

    if (!ok) {
        write_err(err_buf, err_cap, err);
        delete eng;
        return nullptr;
    }
    return eng;
}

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
) {
    std::string err;
    if (!eng || !chunks || !restore_idx || !query_sizes || !out_logits || num_chunks <= 0 || total_pairs <= 0 || num_queries <= 0) {
        write_err(err_buf, err_cap, "invalid arguments to ettin_hip_score");
        return -1;
    }
    if (total_pairs > eng->cfg.max_total_pairs || num_queries > EttinHipEngine::MAX_SET_QUERIES) {
        write_err(err_buf, err_cap, "total_pairs or num_queries exceeds engine limits");
        return -1;
    }
    int offset = 0;
    for (int i = 0; i < num_chunks; ++i) {
        if (offset + chunks[i].batch_size > total_pairs) {
            write_err(err_buf, err_cap, "chunk pair sum exceeds total_pairs");
            return -1;
        }
        if (!eng->run_encoder_chunk(chunks[i], offset, err)) {
            write_err(err_buf, err_cap, err);
            return -1;
        }
        offset += chunks[i].batch_size;
    }
    if (offset != total_pairs) {
        write_err(err_buf, err_cap, "chunk pair sum != total_pairs");
        return -1;
    }
    if (!eng->run_set_head(restore_idx, total_pairs, query_sizes, num_queries, out_logits, out_logits_cap, err)) {
        write_err(err_buf, err_cap, err);
        return -1;
    }
    return 0;
}

int32_t ettin_hip_info(const EttinHipEngine* eng, EttinHipInfo* info) {
    if (!eng || !info) {
        return -1;
    }
    info->vram_weights_bytes = eng->vram_weights_bytes;
    info->vram_workspace_bytes = eng->vram_workspace_bytes;
    info->graphs_enabled = eng->cfg.enable_graphs;
    info->cached_graphs = (int32_t)eng->graph_cache.size();
    std::snprintf(info->device_name, sizeof(info->device_name), "%s", eng->device_name);
    std::snprintf(info->arch_name, sizeof(info->arch_name), "%s", eng->arch_name);
    return 0;
}

void ettin_hip_destroy(EttinHipEngine* eng) {
    delete eng;
}

}
