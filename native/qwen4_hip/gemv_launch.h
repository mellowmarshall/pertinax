#pragma once
#include "engine_state.h"
#include "gemv_kernels.hip"
#include "hc_kernels.hip"
#include "moe_kernels.hip"

namespace qwen4_dispatch {

using namespace qwen4_kernels;

static inline bool launch_gemv_any(
    hipStream_t stream,
    const DevTensor& w,
    const BlockQ8_16* xq,
    const float* xf,
    float* out,
    int m,
    int n_out,
    int k_in,
    const char* label,
    std::string& err
) {
    dim3 g((n_out + 3) / 4);
    dim3 b(128);
    const auto* wp = (const uint8_t*)w.ptr;
    if (m == 1) {
        QWEN4_LAUNCH(err, label, gemv_any_m_kernel<1>, g, b, 0, stream, wp, w.dtype, w.row_bytes, xq, xf, out, 1, n_out, k_in);
    } else if (m <= 4) {
        QWEN4_LAUNCH(err, label, gemv_any_m_kernel<4>, g, b, 0, stream, wp, w.dtype, w.row_bytes, xq, xf, out, m, n_out, k_in);
    } else {
        QWEN4_LAUNCH(err, label, gemv_any_m_kernel<16>, g, b, 0, stream, wp, w.dtype, w.row_bytes, xq, xf, out, m, n_out, k_in);
    }
    return true;
}

static inline bool launch_gemv_2way(
    hipStream_t stream,
    const DevTensor& w0,
    float* out0,
    int n0,
    const DevTensor& w1,
    float* out1,
    int n1,
    const BlockQ8_16* xq,
    const float* xf,
    int m,
    int k_in,
    const char* label,
    std::string& err
) {
    dim3 g((n0 + n1 + 3) / 4);
    dim3 b(128);
    const auto* p0 = (const uint8_t*)w0.ptr;
    const auto* p1 = (const uint8_t*)w1.ptr;
    if (m == 1) {
        QWEN4_LAUNCH(
            err, label, gemv_2way_m_kernel<1>, g, b, 0, stream,
            p0, w0.dtype, w0.row_bytes, out0, n0, p1, w1.dtype, w1.row_bytes, out1, n1, xq, xf, 1, k_in
        );
    } else if (m <= 4) {
        QWEN4_LAUNCH(
            err, label, gemv_2way_m_kernel<4>, g, b, 0, stream,
            p0, w0.dtype, w0.row_bytes, out0, n0, p1, w1.dtype, w1.row_bytes, out1, n1, xq, xf, m, k_in
        );
    } else {
        QWEN4_LAUNCH(
            err, label, gemv_2way_m_kernel<16>, g, b, 0, stream,
            p0, w0.dtype, w0.row_bytes, out0, n0, p1, w1.dtype, w1.row_bytes, out1, n1, xq, xf, m, k_in
        );
    }
    return true;
}

static inline bool launch_gemv_3way(
    hipStream_t stream,
    const DevTensor& w0,
    float* out0,
    int n0,
    const DevTensor& w1,
    float* out1,
    int n1,
    const DevTensor& w2,
    float* out2,
    int n2,
    const BlockQ8_16* xq,
    const float* xf,
    int m,
    int k_in,
    const char* label,
    std::string& err
) {
    dim3 g((n0 + n1 + n2 + 3) / 4);
    dim3 b(128);
    const auto* p0 = (const uint8_t*)w0.ptr;
    const auto* p1 = (const uint8_t*)w1.ptr;
    const auto* p2 = (const uint8_t*)w2.ptr;
    if (m == 1) {
        QWEN4_LAUNCH(
            err, label, gemv_3way_m_kernel<1>, g, b, 0, stream,
            p0, w0.dtype, w0.row_bytes, out0, n0, p1, w1.dtype, w1.row_bytes, out1, n1,
            p2, w2.dtype, w2.row_bytes, out2, n2, xq, xf, 1, k_in
        );
    } else if (m <= 4) {
        QWEN4_LAUNCH(
            err, label, gemv_3way_m_kernel<4>, g, b, 0, stream,
            p0, w0.dtype, w0.row_bytes, out0, n0, p1, w1.dtype, w1.row_bytes, out1, n1,
            p2, w2.dtype, w2.row_bytes, out2, n2, xq, xf, m, k_in
        );
    } else {
        QWEN4_LAUNCH(
            err, label, gemv_3way_m_kernel<16>, g, b, 0, stream,
            p0, w0.dtype, w0.row_bytes, out0, n0, p1, w1.dtype, w1.row_bytes, out1, n1,
            p2, w2.dtype, w2.row_bytes, out2, n2, xq, xf, m, k_in
        );
    }
    return true;
}

static inline bool launch_gemv_hc_post(
    hipStream_t stream,
    const DevTensor& w,
    const BlockQ8_16* xq,
    const float* xf,
    const float* inject,
    float* res_hc,
    int m,
    int n_embd,
    int hc,
    int k_in,
    const char* label,
    std::string& err
) {
    dim3 g((n_embd + 3) / 4);
    dim3 b(128);
    const auto* wp = (const uint8_t*)w.ptr;
    if (m == 1) {
        QWEN4_LAUNCH(
            err, label, gemv_hc_post_m_kernel<1>, g, b, 0, stream,
            wp, w.dtype, w.row_bytes, xq, xf, inject, res_hc, 1, n_embd, hc, k_in
        );
    } else if (m <= 4) {
        QWEN4_LAUNCH(
            err, label, gemv_hc_post_m_kernel<4>, g, b, 0, stream,
            wp, w.dtype, w.row_bytes, xq, xf, inject, res_hc, m, n_embd, hc, k_in
        );
    } else {
        QWEN4_LAUNCH(
            err, label, gemv_hc_post_m_kernel<16>, g, b, 0, stream,
            wp, w.dtype, w.row_bytes, xq, xf, inject, res_hc, m, n_embd, hc, k_in
        );
    }
    return true;
}

static inline bool launch_hc_down(
    hipStream_t stream,
    const DevTensor& w,
    const BlockQ8_16* xn_q8,
    const float* xn_f32,
    float* lo_out,
    float* inject_out,
    int m,
    int n_out,
    int hc_lr,
    int hc_dim,
    float inv_hc,
    const char* label,
    std::string& err
) {
    dim3 g(n_out);
    dim3 b(128);
    const auto* wp = (const uint8_t*)w.ptr;
    if (m == 1) {
        QWEN4_LAUNCH(
            err, label, hc_down_inject_silu_m_kernel<1>, g, b, 0, stream,
            wp, w.dtype, w.row_bytes, xn_q8, xn_f32, lo_out, inject_out, 1, n_out, hc_lr, hc_dim, inv_hc
        );
    } else if (m <= 4) {
        QWEN4_LAUNCH(
            err, label, hc_down_inject_silu_m_kernel<4>, g, b, 0, stream,
            wp, w.dtype, w.row_bytes, xn_q8, xn_f32, lo_out, inject_out, m, n_out, hc_lr, hc_dim, inv_hc
        );
    } else {
        QWEN4_LAUNCH(
            err, label, hc_down_inject_silu_m_kernel<16>, g, b, 0, stream,
            wp, w.dtype, w.row_bytes, xn_q8, xn_f32, lo_out, inject_out, m, n_out, hc_lr, hc_dim, inv_hc
        );
    }
    return true;
}

static inline bool launch_hc_up(
    hipStream_t stream,
    const DevTensor& w,
    const float* lo_f32,
    const float* xn_f32,
    float* cur_f32,
    BlockQ8_16* cur_q8,
    int m,
    int n_embd,
    int hc,
    int hc_lr,
    const char* label,
    std::string& err
) {
    dim3 g(n_embd / 16);
    dim3 b(256);
    const auto* wp = (const uint8_t*)w.ptr;
    if (m == 1) {
        QWEN4_LAUNCH(
            err, label, hc_up_pre_q8_m_kernel<1>, g, b, 0, stream,
            wp, w.dtype, w.row_bytes, lo_f32, xn_f32, cur_f32, cur_q8, 1, n_embd, hc, hc_lr
        );
    } else if (m <= 4) {
        QWEN4_LAUNCH(
            err, label, hc_up_pre_q8_m_kernel<4>, g, b, 0, stream,
            wp, w.dtype, w.row_bytes, lo_f32, xn_f32, cur_f32, cur_q8, m, n_embd, hc, hc_lr
        );
    } else {
        QWEN4_LAUNCH(
            err, label, hc_up_pre_q8_m_kernel<16>, g, b, 0, stream,
            wp, w.dtype, w.row_bytes, lo_f32, xn_f32, cur_f32, cur_q8, m, n_embd, hc, hc_lr
        );
    }
    return true;
}

static inline bool launch_router_gemv(
    hipStream_t stream,
    const DevTensor& w,
    const BlockQ8_16* xq,
    const float* xf,
    float* out,
    int m,
    int n_exp,
    int n_embd,
    std::string& err
) {
    if (w.dtype == QWEN4_F32) {
        dim3 g(n_exp);
        dim3 b(128);
        const auto* wp = (const float*)w.ptr;
        if (m == 1) {
            QWEN4_LAUNCH(err, "moe_router_f32", gemv_splitk_f32_m_kernel<1>, g, b, 0, stream, wp, xf, out, 1, n_exp, n_embd);
        } else if (m <= 4) {
            QWEN4_LAUNCH(err, "moe_router_f32", gemv_splitk_f32_m_kernel<4>, g, b, 0, stream, wp, xf, out, m, n_exp, n_embd);
        } else {
            QWEN4_LAUNCH(err, "moe_router_f32", gemv_splitk_f32_m_kernel<16>, g, b, 0, stream, wp, xf, out, m, n_exp, n_embd);
        }
        return true;
    }
    return launch_gemv_any(stream, w, xq, xf, out, m, n_exp, n_embd, "moe_router", err);
}

static inline bool launch_shexp_gate_up(
    hipStream_t stream,
    const DevLayerWeights& lw,
    const BlockQ8_16* cur_q8,
    const float* cur_f32,
    BlockQ8_16* shexp_act_q8,
    int m,
    int ffn_dim,
    int n_embd,
    std::string& err
) {
    dim3 g(ffn_dim / 16);
    dim3 b(256);
    const auto* gp = (const uint8_t*)lw.ffn_gate_shexp.ptr;
    const auto* up = (const uint8_t*)lw.ffn_up_shexp.ptr;
    if (m <= 4) {
        QWEN4_LAUNCH(
            err, "shexp_gu4", shexp_gate_up_swiglu_q8_m_kernel<4>, g, b, 0, stream,
            gp, lw.ffn_gate_shexp.dtype, lw.ffn_gate_shexp.row_bytes,
            up, lw.ffn_up_shexp.dtype, lw.ffn_up_shexp.row_bytes,
            cur_q8, cur_f32, shexp_act_q8, m, ffn_dim, n_embd
        );
    } else {
        QWEN4_LAUNCH(
            err, "shexp_gu16", shexp_gate_up_swiglu_q8_m_kernel<16>, g, b, 0, stream,
            gp, lw.ffn_gate_shexp.dtype, lw.ffn_gate_shexp.row_bytes,
            up, lw.ffn_up_shexp.dtype, lw.ffn_up_shexp.row_bytes,
            cur_q8, cur_f32, shexp_act_q8, m, ffn_dim, n_embd
        );
    }
    return true;
}

static inline bool launch_moe_down_hc(
    hipStream_t stream,
    const DevLayerWeights& lw,
    const int32_t* topk_ids,
    const float* topk_w,
    const float* shexp_gate,
    const BlockQ8_16* moe_act_q8,
    const BlockQ8_16* shexp_act_q8,
    const float* inject,
    float* res_buf,
    int m,
    int k_used,
    int n_embd,
    int hc,
    int ffn_dim,
    std::string& err
) {
    dim3 g((n_embd + 7) / 8);
    dim3 b(256);
    const auto* ep = (const uint8_t*)lw.ffn_down_exps.ptr;
    const auto* sp = (const uint8_t*)lw.ffn_down_shexp.ptr;
    if (m == 1) {
        QWEN4_LAUNCH(
            err, "moe_down_hc1", moe_shexp_down_hc_post_m_kernel<1>, g, b, 0, stream,
            ep, lw.ffn_down_exps.dtype, lw.ffn_down_exps.row_bytes, lw.ffn_down_exps.expert_bytes,
            sp, lw.ffn_down_shexp.dtype, lw.ffn_down_shexp.row_bytes,
            topk_ids, topk_w, shexp_gate, moe_act_q8, shexp_act_q8, inject, res_buf, 1, k_used, n_embd, hc, ffn_dim
        );
    } else if (m <= 4) {
        QWEN4_LAUNCH(
            err, "moe_down_hc4", moe_shexp_down_hc_post_m_kernel<4>, g, b, 0, stream,
            ep, lw.ffn_down_exps.dtype, lw.ffn_down_exps.row_bytes, lw.ffn_down_exps.expert_bytes,
            sp, lw.ffn_down_shexp.dtype, lw.ffn_down_shexp.row_bytes,
            topk_ids, topk_w, shexp_gate, moe_act_q8, shexp_act_q8, inject, res_buf, m, k_used, n_embd, hc, ffn_dim
        );
    } else {
        QWEN4_LAUNCH(
            err, "moe_down_hc16", moe_shexp_down_hc_post_m_kernel<16>, g, b, 0, stream,
            ep, lw.ffn_down_exps.dtype, lw.ffn_down_exps.row_bytes, lw.ffn_down_exps.expert_bytes,
            sp, lw.ffn_down_shexp.dtype, lw.ffn_down_shexp.row_bytes,
            topk_ids, topk_w, shexp_gate, moe_act_q8, shexp_act_q8, inject, res_buf, m, k_used, n_embd, hc, ffn_dim
        );
    }
    return true;
}

}
