#pragma once
#include "quant_dot_m.hip"

namespace qwen4_kernels {

__global__ void router_topk8_shexp_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ shexp_gate_w,
    const float* __restrict__ cur_f32,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    float* __restrict__ shexp_gate_out,
    int n_expert,
    int k_used,
    int n_embd
) {
    __shared__ float smem[8];
    __shared__ float s_cand_v[64];
    __shared__ int32_t s_cand_i[64];

    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    const float4* x4 = (const float4*)(cur_f32 + (size_t)t * n_embd);
    const float4* w4 = (const float4*)shexp_gate_w;
    int n4 = n_embd >> 2;
    float sh_dot = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 xv = x4[i];
        float4 wv = w4[i];
        sh_dot += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
    }
    float sh_sum = block_sum_n(sh_dot, smem);
    if (tid == 0) {
        shexp_gate_out[t] = 1.0f / (1.0f + expf(-sh_sum));
    }

    float logit = (tid < n_expert) ? router_logits[(size_t)t * n_expert + tid] : -1e30f;
    float mx = block_max_n(logit, smem);
    float ev = (tid < n_expert) ? expf(logit - mx) : 0.0f;
    float esum = block_sum_n(ev, smem);
    float my_p = (tid < n_expert) ? (ev / esum) : -2.0f;

    if (lane < 8) {
        s_cand_v[wid * 8 + lane] = -3.0f;
        s_cand_i[wid * 8 + lane] = 0;
    }
    for (int k = 0; k < k_used; ++k) {
        float bv = my_p;
        int32_t bi = tid;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float nv = __shfl_xor(bv, off, 32);
            int32_t ni = __shfl_xor(bi, off, 32);
            if (nv > bv || (nv == bv && ni < bi)) {
                bv = nv;
                bi = ni;
            }
        }
        if (lane == 0) {
            s_cand_v[wid * 8 + k] = bv;
            s_cand_i[wid * 8 + k] = bi;
        }
        if (tid == bi) {
            my_p = -2.0f;
        }
    }
    __syncthreads();

    if (wid == 0) {
        float v0 = s_cand_v[lane];
        int32_t i0 = s_cand_i[lane];
        float v1 = s_cand_v[lane + 32];
        int32_t i1 = s_cand_i[lane + 32];
        float win_v[8];
        int32_t win_i[8];
        float wsum = 0.0f;
        for (int k = 0; k < k_used; ++k) {
            bool pick0 = (v0 > v1) || (v0 == v1 && i0 < i1);
            float bv = pick0 ? v0 : v1;
            int32_t bi = pick0 ? i0 : i1;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float nv = __shfl_xor(bv, off, 32);
                int32_t ni = __shfl_xor(bi, off, 32);
                if (nv > bv || (nv == bv && ni < bi)) {
                    bv = nv;
                    bi = ni;
                }
            }
            win_v[k] = bv;
            win_i[k] = bi;
            wsum += bv;
            if (i0 == bi) {
                v0 = -3.0f;
            } else if (i1 == bi) {
                v1 = -3.0f;
            }
        }
        if (lane < k_used) {
            float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
            topk_ids[(size_t)t * k_used + lane] = win_i[lane];
            topk_w[(size_t)t * k_used + lane] = win_v[lane] * inv_w;
        }
    }
}

__global__ void moe_shexp_gate_up_swiglu_q8_kernel(
    const uint8_t* __restrict__ gate_exps,
    int32_t gate_exp_dtype,
    size_t gate_exp_rb,
    size_t gate_exp_eb,
    const uint8_t* __restrict__ up_exps,
    int32_t up_exp_dtype,
    size_t up_exp_rb,
    size_t up_exp_eb,
    const uint8_t* __restrict__ gate_sh,
    int32_t gate_sh_dtype,
    size_t gate_sh_rb,
    const uint8_t* __restrict__ up_sh,
    int32_t up_sh_dtype,
    size_t up_sh_rb,
    const int32_t* __restrict__ topk_ids,
    const BlockQ8_16* __restrict__ cur_q8,
    const float* __restrict__ cur_f32,
    BlockQ8_16* __restrict__ moe_act_q8,
    BlockQ8_16* __restrict__ shexp_act_q8,
    int k_used,
    int ffn_dim,
    int n_embd
) {
    __shared__ BlockQ8_16 s_xq[128];
    __shared__ float s_act[16];
    int base_r = (int)blockIdx.x * 16;
    int slot = (int)blockIdx.y;
    int t = (int)blockIdx.z;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int xq_stride = n_embd >> 4;
    const BlockQ8_16* xq_g = cur_q8 + (size_t)t * xq_stride;
    if (xq_stride == 128) {
        const uint32_t* src_u32 = (const uint32_t*)xq_g;
        uint32_t* dst_u32 = (uint32_t*)s_xq;
        for (int i = tid; i < 128 * 6; i += 256) {
            dst_u32[i] = src_u32[i];
        }
    }
    __syncthreads();

    const BlockQ8_16* xq = (xq_stride == 128) ? s_xq : xq_g;
    const float* xf = cur_f32 + (size_t)t * n_embd;

    const uint8_t* wg_base;
    const uint8_t* wu_base;
    int32_t dt_g, dt_u;
    size_t rb_g, rb_u;
    BlockQ8_16* dst_q;
    if (slot < k_used) {
        int exp_id = topk_ids[(size_t)t * k_used + slot];
        wg_base = gate_exps + (size_t)exp_id * gate_exp_eb;
        wu_base = up_exps + (size_t)exp_id * up_exp_eb;
        dt_g = gate_exp_dtype;
        dt_u = up_exp_dtype;
        rb_g = gate_exp_rb;
        rb_u = up_exp_rb;
        dst_q = moe_act_q8 + (((size_t)t * k_used + slot) * ffn_dim + base_r) / 16;
    } else {
        wg_base = gate_sh;
        wu_base = up_sh;
        dt_g = gate_sh_dtype;
        dt_u = up_sh_dtype;
        rb_g = gate_sh_rb;
        rb_u = up_sh_rb;
        dst_q = shexp_act_q8 + ((size_t)t * ffn_dim + base_r) / 16;
    }

    for (int off = wid; off < 16; off += 8) {
        int r = base_r + off;
        float g = warp_sum_32(dot_any_row(dt_g, wg_base + (size_t)r * rb_g, xq, xf, n_embd, lane));
        float u = warp_sum_32(dot_any_row(dt_u, wu_base + (size_t)r * rb_u, xq, xf, n_embd, lane));
        if (lane == 0) {
            s_act[off] = (g / (1.0f + expf(-g))) * u;
        }
    }
    __syncthreads();

    if (tid < 16) {
        quantize_block16_halfwarp(s_act[tid], dst_q, tid);
    }
}

template <int M>
__global__ void shexp_gate_up_swiglu_q8_m_kernel(
    const uint8_t* __restrict__ gate_sh,
    int32_t gate_sh_dtype,
    size_t gate_sh_rb,
    const uint8_t* __restrict__ up_sh,
    int32_t up_sh_dtype,
    size_t up_sh_rb,
    const BlockQ8_16* __restrict__ cur_q8,
    const float* __restrict__ cur_f32,
    BlockQ8_16* __restrict__ shexp_act_q8,
    int m_actual,
    int ffn_dim,
    int n_embd
) {
    __shared__ float s_act[M][16];
    int base_r = (int)blockIdx.x * 16;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    for (int off = wid; off < 16; off += 8) {
        int r = base_r + off;
        float gs[M], us[M];
        dot_any_row_m<M>(gate_sh_dtype, gate_sh + (size_t)r * gate_sh_rb, cur_q8, cur_f32, n_embd, lane, m_actual, gs);
        dot_any_row_m<M>(up_sh_dtype, up_sh + (size_t)r * up_sh_rb, cur_q8, cur_f32, n_embd, lane, m_actual, us);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            if (t < m_actual) {
                float g = warp_sum_32(gs[t]);
                float u = warp_sum_32(us[t]);
                if (lane == 0) {
                    s_act[t][off] = (g / (1.0f + expf(-g))) * u;
                }
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < m_actual * 16; idx += 256) {
        int t = idx >> 4;
        int sub = idx & 15;
        quantize_block16_halfwarp(s_act[t][sub], shexp_act_q8 + ((size_t)t * ffn_dim + base_r) / 16, sub);
    }
}

template <int M>
__global__ void moe_shexp_down_hc_post_m_kernel(
    const uint8_t* __restrict__ down_exps,
    int32_t down_exp_dtype,
    size_t down_exp_rb,
    size_t down_exp_eb,
    const uint8_t* __restrict__ down_sh,
    int32_t down_sh_dtype,
    size_t down_sh_rb,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const float* __restrict__ shexp_gate,
    const BlockQ8_16* __restrict__ moe_act_q8,
    const BlockQ8_16* __restrict__ shexp_act_q8,
    const float* __restrict__ inject,
    float* __restrict__ res_hc,
    int m_actual,
    int k_used,
    int n_embd,
    int hc,
    int ffn_dim
) {
    __shared__ BlockQ8_16 s_moe[256];
    __shared__ int32_t s_ids[8];
    __shared__ float s_ws[8];
    __shared__ float s_inj[4];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = (int)blockIdx.x * 8 + wid;
    int act_stride = ffn_dim >> 4;
    bool use_lds = (act_stride == 32 && k_used <= 8);

    float sh_acc[M];
    if (row < n_embd) {
        dot_any_row_m<M>(down_sh_dtype, down_sh + (size_t)row * down_sh_rb, shexp_act_q8, nullptr, ffn_dim, lane, m_actual, sh_acc);
    }

    for (int t = 0; t < m_actual; ++t) {
        if (tid < k_used) {
            s_ids[tid] = topk_ids[(size_t)t * k_used + tid];
            s_ws[tid] = topk_w[(size_t)t * k_used + tid];
        }
        if (tid < hc) {
            float v = inject[(size_t)t * hc + tid];
            s_inj[tid] = 2.0f / (1.0f + expf(-v));
        }
        if (use_lds) {
            int moe_u32 = k_used * 32 * 6;
            const uint32_t* m_src = (const uint32_t*)(moe_act_q8 + ((size_t)t * k_used) * 32);
            uint32_t* m_dst = (uint32_t*)s_moe;
            for (int i = tid; i < moe_u32; i += 256) {
                m_dst[i] = m_src[i];
            }
        }
        __syncthreads();

        if (row < n_embd) {
            const BlockQ8_16* moe_base = use_lds ? s_moe : (moe_act_q8 + ((size_t)t * k_used) * act_stride);
            float acc = shexp_gate[t] * sh_acc[t];

            if (down_exp_dtype == QWEN4_Q2_0 && ffn_dim == 512 && k_used == 8) {
                int es = lane >> 3;
                int b = lane & 7;
                int k0 = es;
                const uint8_t* p0 = down_exps + (size_t)s_ids[k0] * down_exp_eb + (size_t)row * down_exp_rb + (size_t)b * 18;
                acc += s_ws[k0] * dot_q2_0_block(p0, moe_base + k0 * 32 + b * 4);
                int k1 = 4 + es;
                const uint8_t* p1 = down_exps + (size_t)s_ids[k1] * down_exp_eb + (size_t)row * down_exp_rb + (size_t)b * 18;
                acc += s_ws[k1] * dot_q2_0_block(p1, moe_base + k1 * 32 + b * 4);
            } else {
                for (int k = 0; k < k_used; ++k) {
                    const uint8_t* rptr = down_exps + (size_t)s_ids[k] * down_exp_eb + (size_t)row * down_exp_rb;
                    acc += s_ws[k] * dot_any_row(down_exp_dtype, rptr, moe_base + k * act_stride, nullptr, ffn_dim, lane);
                }
            }
            acc = warp_sum_32(acc);
            if (lane == 0) {
                float* dst = res_hc + (size_t)t * (n_embd * hc);
                for (int c = 0; c < hc; ++c) {
                    dst[c * n_embd + row] += acc * s_inj[c];
                }
            }
        }
        if (m_actual > 1) {
            __syncthreads();
        }
    }
}

}
