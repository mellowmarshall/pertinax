#include "engine_state.h"
#include "set_head_kernels.hip"

using namespace ettin_kernels;

bool EttinHipEngine::run_set_head(
    const int32_t* restore_idx,
    int total_pairs,
    const int32_t* query_sizes,
    int num_queries,
    float* out_logits,
    int out_logits_cap,
    std::string& err
) {
    const int h = cfg.hidden_size;
    const int d = cfg.set_dim;
    const int nh = cfg.set_heads;
    const int hd = d / nh;
    const int ffn = cfg.set_ffn;

    const int max_dev_logits = cfg.max_total_pairs + MAX_SET_QUERIES;
    if (num_queries <= 0 || num_queries > MAX_SET_QUERIES) {
        err = "num_queries out of bounds";
        return false;
    }

    hipError_t st = hipMemcpyAsync(d_restore, restore_idx, (size_t)total_pairs * sizeof(int32_t), hipMemcpyHostToDevice, stream);
    if (st != hipSuccess) {
        err = std::string("restore H2D copy failed: ") + hipGetErrorString(st);
        return false;
    }

    ETTIN_LAUNCH(
        err, "gather_rows",
        gather_rows_f32_kernel, dim3((h + 255) / 256, total_pairs), dim3(256), 0, stream,
        d_all_pooled, d_restore, d_ordered_pooled, total_pairs, h
    );
    if (!gemm_f32(d_ordered_pooled, dense_w, d_dense_out, total_pairs, h, h, err)) {
        return false;
    }
    ETTIN_LAUNCH(
        err, "gelu_layernorm",
        gelu_layernorm_f32_kernel, dim3(total_pairs), dim3(256), 0, stream,
        d_dense_out, norm_w, norm_b, d_vec, total_pairs, h, 1e-5f
    );
    if (!gemm_f32(d_vec, base_out_w, d_base, total_pairs, 1, h, err)) {
        return false;
    }
    ETTIN_LAUNCH(err, "base_bias", add_bias_f32_kernel, dim3(1, total_pairs), dim3(32), 0, stream, d_base, base_out_b, total_pairs, 1);

    if (!gemm_f32(d_vec, proj_w, d_slots, total_pairs, d, h, err)) {
        return false;
    }
    ETTIN_LAUNCH(err, "proj_bias", add_bias_f32_kernel, dim3((d + 255) / 256, total_pairs), dim3(256), 0, stream, d_slots, proj_b, total_pairs, d);

    int pair_off = 0;
    int out_off = 0;
    for (int q = 0; q < num_queries; ++q) {
        int k = query_sizes[q];
        int w = k + 1;
        if (k < 0 || w > MAX_SET_WIDTH || pair_off + k > total_pairs || out_off + w > out_logits_cap || out_off + w > max_dev_logits) {
            err = "query_sizes out of bounds";
            return false;
        }
        ETTIN_LAUNCH(
            err, "prepend_none",
            prepend_none_f32_kernel, dim3((d + 255) / 256, w), dim3(256), 0, stream,
            none_vec, d_slots + (size_t)pair_off * d, d_set_x, k, d
        );
        for (int sl = 0; sl < cfg.set_layers; ++sl) {
            const DevSetLayerWeights& sw = set_layers[sl];
            ETTIN_LAUNCH(
                err, "set_norm1",
                layernorm_bias_f32_kernel, dim3(w), dim3(256), 0, stream,
                d_set_x, sw.norm1_w, sw.norm1_b, d_set_xn, w, d, 1e-5f
            );
            if (!gemm_f32(d_set_xn, sw.in_proj_w, d_set_qkv, w, 3 * d, d, err)) {
                return false;
            }
            ETTIN_LAUNCH(err, "set_qkv_bias", add_bias_f32_kernel, dim3((3 * d + 255) / 256, w), dim3(256), 0, stream, d_set_qkv, sw.in_proj_b, w, 3 * d);
            ETTIN_LAUNCH(
                err, "set_mha",
                set_mha_f32_kernel, dim3(w, nh), dim3(32), 0, stream,
                d_set_qkv, d_set_mha, w, nh, hd
            );
            if (!gemm_f32(d_set_mha, sw.out_proj_w, d_set_proj, w, d, d, err)) {
                return false;
            }
            ETTIN_LAUNCH(
                err, "set_attn_res",
                add_residual_bias_f32_kernel, dim3((d + 255) / 256, w), dim3(256), 0, stream,
                d_set_x, d_set_proj, sw.out_proj_b, w, d
            );
            ETTIN_LAUNCH(
                err, "set_norm2",
                layernorm_bias_f32_kernel, dim3(w), dim3(256), 0, stream,
                d_set_x, sw.norm2_w, sw.norm2_b, d_set_xn, w, d, 1e-5f
            );
            if (!gemm_f32(d_set_xn, sw.lin1_w, d_set_ff1, w, ffn, d, err)) {
                return false;
            }
            ETTIN_LAUNCH(err, "set_ff1_gelu", add_bias_gelu_f32_kernel, dim3((ffn + 255) / 256, w), dim3(256), 0, stream, d_set_ff1, sw.lin1_b, w, ffn);
            if (!gemm_f32(d_set_ff1, sw.lin2_w, d_set_proj, w, d, ffn, err)) {
                return false;
            }
            ETTIN_LAUNCH(
                err, "set_ff2_res",
                add_residual_bias_f32_kernel, dim3((d + 255) / 256, w), dim3(256), 0, stream,
                d_set_x, d_set_proj, sw.lin2_b, w, d
            );
        }
        if (!gemm_f32(d_set_x, delta_w, d_set_shift, w, 1, d, err)) {
            return false;
        }
        ETTIN_LAUNCH(
            err, "combine_prior_shift",
            combine_prior_shift_f32_kernel, dim3((w + 63) / 64), dim3(64), 0, stream,
            none_logit, d_base + pair_off, d_set_shift, delta_b, d_set_logits + out_off, k
        );
        pair_off += k;
        out_off += w;
    }

    st = hipMemcpyAsync(out_logits, d_set_logits, (size_t)out_off * sizeof(float), hipMemcpyDeviceToHost, stream);
    if (st == hipSuccess) {
        st = hipStreamSynchronize(stream);
    }
    if (st != hipSuccess) {
        err = std::string("logits D2H sync failed: ") + hipGetErrorString(st);
        return false;
    }
    return true;
}
