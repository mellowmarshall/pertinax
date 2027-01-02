#include "encoder_kernels.hip"
#include "engine_state.h"

using namespace ettin_kernels;

bool EttinHipEngine::upload_f32_async(float** out, const float* src, size_t count, std::string& err) {
    if (!src) {
        err = "null f32 weight pointer";
        return false;
    }
    if (!alloc_dev(out, count, true, err)) {
        return false;
    }
    hipError_t st = hipMemcpyAsync(*out, src, count * sizeof(float), hipMemcpyHostToDevice, stream);
    if (st != hipSuccess) {
        err = std::string("hipMemcpyAsync f32 failed: ") + hipGetErrorString(st);
        return false;
    }
    return true;
}

bool EttinHipEngine::upload_f16(__half** out, const float* src, size_t count, float* staging, size_t staging_cap, std::string& err) {
    if (!src) {
        err = "null f16 weight pointer";
        return false;
    }
    if (!alloc_dev(out, count, true, err)) {
        return false;
    }
    size_t done = 0;
    while (done < count) {
        size_t n = std::min(staging_cap, count - done);
        hipError_t st = hipMemcpyAsync(staging, src + done, n * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st != hipSuccess) {
            err = std::string("hipMemcpyAsync staging failed: ") + hipGetErrorString(st);
            return false;
        }
        int blocks = (int)((n + 255) / 256);
        ETTIN_LAUNCH(err, "f32_to_f16", f32_to_f16_kernel, dim3(blocks), dim3(256), 0, stream, staging, *out + done, (int64_t)n);
        done += n;
    }
    return true;
}

bool EttinHipEngine::upload_f16_transposed(
    __half** out,
    const float* src,
    int rows_n,
    int cols_k,
    float* staging,
    size_t staging_cap,
    std::string& err
) {
    if (!src) {
        err = "null f16 weight pointer";
        return false;
    }
    size_t count = (size_t)rows_n * (size_t)cols_k;
    if (count > staging_cap) {
        err = "weight matrix exceeds staging buffer";
        return false;
    }
    if (!alloc_dev(out, count, true, err)) {
        return false;
    }
    hipError_t st = hipMemcpyAsync(staging, src, count * sizeof(float), hipMemcpyHostToDevice, stream);
    if (st != hipSuccess) {
        err = std::string("hipMemcpyAsync staging transpose failed: ") + hipGetErrorString(st);
        return false;
    }
    dim3 block(16, 16);
    dim3 grid((cols_k + 15) / 16, (rows_n + 15) / 16);
    ETTIN_LAUNCH(err, "f32_to_f16_transpose", f32_to_f16_transpose_kernel, grid, block, 0, stream, staging, *out, rows_n, cols_k);
    return true;
}

bool EttinHipEngine::enqueue_encoder_chunk(int batch, int seq_len, std::string& err) {
    const int h = cfg.hidden_size;
    const int inter = cfg.intermediate_size;
    const int nh = cfg.num_heads;
    const int hd = h / nh;
    const int bs = batch * seq_len;

    ETTIN_LAUNCH(
        err, "emb_layernorm",
        emb_layernorm_f16_kernel, dim3(bs), dim3(256), 0, stream,
        d_ids, tok_embeddings, emb_norm, d_x, bs, cfg.vocab_size, h, cfg.norm_eps
    );

    for (int l = 0; l < cfg.num_layers; ++l) {
        const DevLayerWeights& lw = layers[l];
        const bool is_last = (l + 1 == cfg.num_layers);
        const bool cls_tail = is_last && (cfg.use_cls_pooling != 0);
        const int half_win = (l % cfg.global_every_n == 0) ? -1 : cfg.local_half_window;
        const __half* attn_in = (l == 0) ? d_x : d_norm;

        if (!gemm_f16(attn_in, lw.wqkv, d_qkv, bs, 3 * h, h, err)) {
            return false;
        }
        ETTIN_LAUNCH(
            err, "qkv_rope",
            qkv_rope_f16_kernel, dim3(bs), dim3(hd / 2, nh), 0, stream,
            d_qkv, cos_tbl, sin_tbl, d_q, d_k, d_v, batch, seq_len, nh, hd
        );

        if (cls_tail) {
            ETTIN_LAUNCH(
                err, "flash_attn_cls",
                flash_attn_d64_wave32_kernel, dim3(1, batch * nh), dim3(128), 0, stream,
                d_q, d_k, d_v, d_lens, d_attn_out, batch, nh, seq_len, half_win, 1
            );
            if (!gemm_f16(d_attn_out, lw.wo, d_proj_out, batch, h, h, err)) {
                return false;
            }
            ETTIN_LAUNCH(
                err, "residual_layernorm_cls",
                residual_layernorm_cls_f16_kernel, dim3(batch), dim3(256), 0, stream,
                d_x, d_proj_out, lw.mlp_norm, d_cls_x, d_norm, batch, seq_len, h, cfg.norm_eps
            );
            if (!gemm_f16(d_norm, lw.wi, d_wi_out, batch, 2 * inter, h, err)) {
                return false;
            }
            ETTIN_LAUNCH(
                err, "geglu_cls",
                geglu_clamp_f16_kernel, dim3((inter + 255) / 256, batch), dim3(256), 0, stream,
                d_wi_out, d_mlp_act, batch, inter
            );
            if (!gemm_f16(d_mlp_act, lw.wo_mlp, d_mlp_proj_out, batch, h, inter, err)) {
                return false;
            }
            ETTIN_LAUNCH(
                err, "residual_final_norm_cls",
                residual_final_norm_f32_kernel, dim3(batch), dim3(256), 0, stream,
                d_cls_x, d_mlp_proj_out, final_norm, d_chunk_pooled, batch, h, cfg.norm_eps
            );
            break;
        }

        int q_blocks = (seq_len + 3) / 4;
        ETTIN_LAUNCH(
            err, "flash_attn",
            flash_attn_d64_wave32_kernel, dim3(q_blocks, batch * nh), dim3(128), 0, stream,
            d_q, d_k, d_v, d_lens, d_attn_out, batch, nh, seq_len, half_win, 0
        );
        if (!gemm_f16(d_attn_out, lw.wo, d_proj_out, bs, h, h, err)) {
            return false;
        }
        ETTIN_LAUNCH(
            err, "residual_layernorm_mlp",
            residual_layernorm_f16_kernel, dim3(bs), dim3(256), 0, stream,
            d_x, d_proj_out, lw.mlp_norm, d_norm, bs, h, cfg.norm_eps
        );
        if (!gemm_f16(d_norm, lw.wi, d_wi_out, bs, 2 * inter, h, err)) {
            return false;
        }
        ETTIN_LAUNCH(
            err, "geglu",
            geglu_clamp_f16_kernel, dim3((inter + 255) / 256, bs), dim3(256), 0, stream,
            d_wi_out, d_mlp_act, bs, inter
        );
        if (!gemm_f16(d_mlp_act, lw.wo_mlp, d_mlp_proj_out, bs, h, inter, err)) {
            return false;
        }
        if (!is_last) {
            ETTIN_LAUNCH(
                err, "residual_layernorm_attn",
                residual_layernorm_f16_kernel, dim3(bs), dim3(256), 0, stream,
                d_x, d_mlp_proj_out, layers[l + 1].attn_norm, d_norm, bs, h, cfg.norm_eps
            );
        } else {
            ETTIN_LAUNCH(
                err, "residual_final_norm",
                residual_final_norm_f32_kernel, dim3(bs), dim3(256), 0, stream,
                d_x, d_mlp_proj_out, final_norm, d_full_final, bs, h, cfg.norm_eps
            );
            ETTIN_LAUNCH(
                err, "mean_pool",
                mean_pool_f32_kernel, dim3(batch, (h + 255) / 256), dim3(256), 0, stream,
                d_full_final, d_lens, d_chunk_pooled, batch, seq_len, h
            );
        }
    }
    return true;
}

bool EttinHipEngine::run_encoder_chunk(const EttinChunkDesc& chunk, int dst_offset, std::string& err) {
    int batch = chunk.batch_size;
    int seq_len = chunk.seq_len;
    const size_t full_tok = (size_t)cfg.max_chunk_pairs * (size_t)cfg.max_seq_len;
    const size_t max_tok = (cfg.max_chunk_tokens > 0 && (size_t)cfg.max_chunk_tokens < full_tok)
        ? (size_t)cfg.max_chunk_tokens
        : full_tok;
    if (batch <= 0 || batch > cfg.max_chunk_pairs || seq_len <= 0 || seq_len > cfg.max_seq_len ||
        (size_t)batch * (size_t)seq_len > max_tok) {
        err = "chunk dimensions exceed engine limits";
        return false;
    }
    hipError_t st = hipMemcpyAsync(d_ids, chunk.input_ids, (size_t)batch * seq_len * sizeof(int32_t), hipMemcpyHostToDevice, stream);
    if (st == hipSuccess) {
        st = hipMemcpyAsync(d_lens, chunk.seq_lens, (size_t)batch * sizeof(int32_t), hipMemcpyHostToDevice, stream);
    }
    if (st != hipSuccess) {
        err = std::string("chunk H2D copy failed: ") + hipGetErrorString(st);
        return false;
    }

    bool launched_graph = false;
    if (cfg.enable_graphs != 0) {
        uint64_t key = ((uint64_t)(uint32_t)batch << 32) | (uint32_t)seq_len;
        auto it = graph_cache.find(key);
        if (it != graph_cache.end()) {
            it->second.lru = ++graph_tick;
            st = hipGraphLaunch(it->second.exec, stream);
            if (st == hipSuccess) {
                launched_graph = true;
            } else {
                (void)hipGraphExecDestroy(it->second.exec);
                graph_cache.erase(it);
                warmed_shapes.erase(key);
                (void)hipGetLastError();
            }
        } else if (warmed_shapes.count(key) > 0) {
            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            if (hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                std::string cap_err;
                bool ok = enqueue_encoder_chunk(batch, seq_len, cap_err);
                hipError_t end_st = hipStreamEndCapture(stream, &graph);
                if (ok && end_st == hipSuccess && graph != nullptr) {
                    if (hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess) {
                        (void)hipGraphDestroy(graph);
                        if (graph_cache.size() >= MAX_GRAPH_CACHE) {
                            auto victim = std::min_element(
                                graph_cache.begin(), graph_cache.end(),
                                [](const auto& a, const auto& b) { return a.second.lru < b.second.lru; }
                            );
                            if (victim != graph_cache.end()) {
                                (void)hipGraphExecDestroy(victim->second.exec);
                                graph_cache.erase(victim);
                            }
                        }
                        graph_cache[key] = GraphEntry{exec, ++graph_tick};
                        st = hipGraphLaunch(exec, stream);
                        if (st == hipSuccess) {
                            launched_graph = true;
                        } else {
                            (void)hipGraphExecDestroy(exec);
                            graph_cache.erase(key);
                            warmed_shapes.erase(key);
                            (void)hipGetLastError();
                        }
                    } else {
                        (void)hipGraphDestroy(graph);
                        (void)hipGetLastError();
                    }
                } else {
                    if (graph != nullptr) {
                        (void)hipGraphDestroy(graph);
                    }
                    (void)hipGetLastError();
                }
            } else {
                (void)hipGetLastError();
            }
        } else {
            if (warmed_shapes.size() < 256) {
                warmed_shapes.insert(key);
            }
        }
    }

    if (!launched_graph) {
        if (!enqueue_encoder_chunk(batch, seq_len, err)) {
            return false;
        }
    }

    st = hipMemcpyAsync(
        d_all_pooled + (size_t)dst_offset * cfg.hidden_size,
        d_chunk_pooled,
        (size_t)batch * cfg.hidden_size * sizeof(float),
        hipMemcpyDeviceToDevice,
        stream
    );
    if (st != hipSuccess) {
        err = std::string("pooled D2D copy failed: ") + hipGetErrorString(st);
        return false;
    }
    return true;
}
