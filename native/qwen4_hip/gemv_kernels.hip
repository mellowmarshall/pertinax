#pragma once
#include "quant_dot_m.hip"

namespace qwen4_kernels {

template <int M>
__global__ void gemv_any_m_kernel(
    const uint8_t* __restrict__ w,
    int32_t dtype,
    size_t row_bytes,
    const BlockQ8_16* __restrict__ xq,
    const float* __restrict__ xf,
    float* __restrict__ out,
    int m_actual,
    int n_out,
    int k_in
) {
    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int row = (int)blockIdx.x * 4 + wid;
    if (row >= n_out) {
        return;
    }
    const uint8_t* rptr = w + (size_t)row * row_bytes;
    float acc[M];
    dot_any_row_m<M>(dtype, rptr, xq, xf, k_in, lane, m_actual, acc);
#pragma unroll
    for (int t = 0; t < M; ++t) {
        if (t < m_actual) {
            float v = warp_sum_32(acc[t]);
            if (lane == 0) {
                out[(size_t)t * n_out + row] = v;
            }
        }
    }
}

template <int M>
__global__ void gemv_2way_m_kernel(
    const uint8_t* __restrict__ w0,
    int32_t dt0,
    size_t rb0,
    float* __restrict__ out0,
    int n0,
    const uint8_t* __restrict__ w1,
    int32_t dt1,
    size_t rb1,
    float* __restrict__ out1,
    int n1,
    const BlockQ8_16* __restrict__ xq,
    const float* __restrict__ xf,
    int m_actual,
    int k_in
) {
    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int g_row = (int)blockIdx.x * 4 + wid;
    if (g_row >= n0 + n1) {
        return;
    }
    const uint8_t* rptr;
    int32_t dtype;
    float* out;
    int n_out;
    int row;
    if (g_row < n0) {
        row = g_row;
        rptr = w0 + (size_t)row * rb0;
        dtype = dt0;
        out = out0;
        n_out = n0;
    } else {
        row = g_row - n0;
        rptr = w1 + (size_t)row * rb1;
        dtype = dt1;
        out = out1;
        n_out = n1;
    }
    float acc[M];
    dot_any_row_m<M>(dtype, rptr, xq, xf, k_in, lane, m_actual, acc);
#pragma unroll
    for (int t = 0; t < M; ++t) {
        if (t < m_actual) {
            float v = warp_sum_32(acc[t]);
            if (lane == 0) {
                out[(size_t)t * n_out + row] = v;
            }
        }
    }
}

template <int M>
__global__ void gemv_3way_m_kernel(
    const uint8_t* __restrict__ w0,
    int32_t dt0,
    size_t rb0,
    float* __restrict__ out0,
    int n0,
    const uint8_t* __restrict__ w1,
    int32_t dt1,
    size_t rb1,
    float* __restrict__ out1,
    int n1,
    const uint8_t* __restrict__ w2,
    int32_t dt2,
    size_t rb2,
    float* __restrict__ out2,
    int n2,
    const BlockQ8_16* __restrict__ xq,
    const float* __restrict__ xf,
    int m_actual,
    int k_in
) {
    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int g_row = (int)blockIdx.x * 4 + wid;
    if (g_row >= n0 + n1 + n2) {
        return;
    }
    const uint8_t* rptr;
    int32_t dtype;
    float* out;
    int n_out;
    int row;
    if (g_row < n0) {
        row = g_row;
        rptr = w0 + (size_t)row * rb0;
        dtype = dt0;
        out = out0;
        n_out = n0;
    } else if (g_row < n0 + n1) {
        row = g_row - n0;
        rptr = w1 + (size_t)row * rb1;
        dtype = dt1;
        out = out1;
        n_out = n1;
    } else {
        row = g_row - n0 - n1;
        rptr = w2 + (size_t)row * rb2;
        dtype = dt2;
        out = out2;
        n_out = n2;
    }
    float acc[M];
    dot_any_row_m<M>(dtype, rptr, xq, xf, k_in, lane, m_actual, acc);
#pragma unroll
    for (int t = 0; t < M; ++t) {
        if (t < m_actual) {
            float v = warp_sum_32(acc[t]);
            if (lane == 0) {
                out[(size_t)t * n_out + row] = v;
            }
        }
    }
}

template <int M>
__global__ void gemv_splitk_f32_m_kernel(
    const float* __restrict__ w,
    const float* __restrict__ xf,
    float* __restrict__ out,
    int m_actual,
    int n_out,
    int k_in
) {
    __shared__ float smem[4][M];
    int row = (int)blockIdx.x;
    if (row >= n_out) {
        return;
    }
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float4* w4 = (const float4*)(w + (size_t)row * k_in);
    int k4 = k_in >> 2;
    float acc[M];
#pragma unroll
    for (int t = 0; t < M; ++t) {
        acc[t] = 0.0f;
    }
    for (int i = tid; i < k4; i += 128) {
        float4 wv = w4[i];
#pragma unroll
        for (int t = 0; t < M; ++t) {
            if (t < m_actual) {
                float4 xv = ((const float4*)(xf + (size_t)t * k_in))[i];
                acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        if (t < m_actual) {
            float v = warp_sum_32(acc[t]);
            if (lane == 0) {
                smem[wid][t] = v;
            }
        }
    }
    __syncthreads();
    if (tid < m_actual) {
        out[(size_t)tid * n_out + row] = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
    }
}

template <int M>
__global__ void gemv_hc_post_m_kernel(
    const uint8_t* __restrict__ w,
    int32_t dtype,
    size_t row_bytes,
    const BlockQ8_16* __restrict__ xq,
    const float* __restrict__ xf,
    const float* __restrict__ inject,
    float* __restrict__ res_hc,
    int m_actual,
    int n_embd,
    int hc,
    int k_in
) {
    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int row = (int)blockIdx.x * 4 + wid;
    if (row >= n_embd) {
        return;
    }
    const uint8_t* rptr = w + (size_t)row * row_bytes;
    float acc[M];
    dot_any_row_m<M>(dtype, rptr, xq, xf, k_in, lane, m_actual, acc);
#pragma unroll
    for (int t = 0; t < M; ++t) {
        if (t < m_actual) {
            float v = warp_sum_32(acc[t]);
            if (lane == 0) {
                const float* inj = inject + (size_t)t * hc;
                float* dst = res_hc + (size_t)t * (n_embd * hc);
                for (int c = 0; c < hc; ++c) {
                    float iw = 2.0f / (1.0f + expf(-inj[c]));
                    dst[c * n_embd + row] += v * iw;
                }
            }
        }
    }
}

template <int M>
__global__ void lm_head_argmax_stage1_m_kernel(
    const uint8_t* __restrict__ w_out,
    int32_t dtype,
    size_t row_bytes,
    const BlockQ8_16* __restrict__ cur_q8,
    const float* __restrict__ cur_f32,
    const uint32_t* __restrict__ vocab_mask,
    const int32_t* __restrict__ use_mask,
    float* __restrict__ out_logits,
    float* __restrict__ blk_max_v,
    int32_t* __restrict__ blk_max_i,
    int m_actual,
    int n_vocab,
    int n_embd,
    int tok_offset
) {
    __shared__ BlockQ8_16 s_xq[M][128];
    __shared__ float s_v[M][8];
    __shared__ int32_t s_i[M][8];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int xq_stride = n_embd >> 4;

    if (xq_stride == 128) {
        int total_u32 = m_actual * 128 * 6;
        const uint32_t* src_u32 = (const uint32_t*)(cur_q8 + (size_t)tok_offset * 128);
        uint32_t* dst_u32 = (uint32_t*)&s_xq[0][0];
        for (int i = tid; i < total_u32; i += 256) {
            dst_u32[i] = src_u32[i];
        }
    }
    __syncthreads();

    const BlockQ8_16* xq_ptr = (xq_stride == 128) ? &s_xq[0][0] : (cur_q8 + (size_t)tok_offset * xq_stride);
    const float* xf_ptr = cur_f32 + (size_t)tok_offset * n_embd;
    int global_warp = (int)blockIdx.x * 8 + wid;
    int stride_warps = (int)gridDim.x * 8;
    int masked = (M == 1 && use_mask != nullptr && *use_mask != 0 && vocab_mask != nullptr) ? 1 : 0;

    float best_v[M];
    int32_t best_i[M];
#pragma unroll
    for (int t = 0; t < M; ++t) {
        best_v[t] = -1e30f;
        best_i[t] = 0;
    }

    for (int row = global_warp; row < n_vocab; row += stride_warps) {
        if (masked && ((vocab_mask[row >> 5] >> (row & 31)) & 1U) == 0U && out_logits == nullptr) {
            continue;
        }
        const uint8_t* rptr = w_out + (size_t)row * row_bytes;
        float acc[M];
        if (dtype == QWEN4_Q5_K) {
            int nb = n_embd >> 8;
            int total_sub = nb * 8;
#pragma unroll
            for (int t = 0; t < M; ++t) {
                acc[t] = 0.0f;
            }
            for (int sb = lane; sb < total_sub; sb += 32) {
                int b = sb >> 3;
                int is = sb & 7;
                const uint8_t* bp = rptr + (size_t)b * 176;
                float d = fp16_to_f32(ld_u16(bp + 0));
                float dmin = fp16_to_f32(ld_u16(bp + 2));
                uint8_t sc, mn;
                get_scale_min_k4_dev(is, bp + 4, sc, mn);
                float dsc = d * (float)sc;
                float dmn = dmin * (float)mn;
                const uint8_t* qh = bp + 16;
                int grp = is >> 1;
                int hi = is & 1;
                const uint8_t* ql = bp + 48 + grp * 32;
                int w0[4], w1[4];
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    uint32_t r0 = ld_u32(ql + g * 4);
                    uint32_t r1 = ld_u32(ql + 16 + g * 4);
                    uint32_t v0 = hi ? ((r0 >> 4) & 0x0F0F0F0FU) : (r0 & 0x0F0F0F0FU);
                    uint32_t v1 = hi ? ((r1 >> 4) & 0x0F0F0F0FU) : (r1 & 0x0F0F0F0FU);
                    uint32_t hb0 = ((ld_u32(qh + g * 4) >> is) & 0x01010101U) << 4;
                    uint32_t hb1 = ((ld_u32(qh + 16 + g * 4) >> is) & 0x01010101U) << 4;
                    w0[g] = (int)(v0 | hb0);
                    w1[g] = (int)(v1 | hb1);
                }
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    if (t < m_actual) {
                        const BlockQ8_16& x0 = xq_ptr[(size_t)t * xq_stride + sb * 2 + 0];
                        const BlockQ8_16& x1 = xq_ptr[(size_t)t * xq_stride + sb * 2 + 1];
                        int a0 = 0, a1 = 0;
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            a0 = sdot4_i8(w0[g], (int)ld_u32(x0.qs + g * 4), a0);
                            a1 = sdot4_i8(w1[g], (int)ld_u32(x1.qs + g * 4), a1);
                        }
                        acc[t] += dsc * (x0.d * (float)a0 + x1.d * (float)a1) - dmn * (x0.s + x1.s);
                    }
                }
            }
        } else {
            dot_any_row_m<M>(dtype, rptr, xq_ptr, xf_ptr, n_embd, lane, m_actual, acc);
        }
#pragma unroll
        for (int t = 0; t < M; ++t) {
            if (t < m_actual) {
                float v = warp_sum_32(acc[t]);
                if (lane == 0) {
                    if (M == 1 && out_logits != nullptr) {
                        out_logits[row] = v;
                    }
                    if (!masked || ((vocab_mask[row >> 5] >> (row & 31)) & 1U) != 0U) {
                        if (v > best_v[t] || (v == best_v[t] && row < best_i[t])) {
                            best_v[t] = v;
                            best_i[t] = row;
                        }
                    }
                }
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < M; ++t) {
            s_v[t][wid] = best_v[t];
            s_i[t][wid] = best_i[t];
        }
    }
    __syncthreads();

    if (tid < m_actual) {
        float bv = -1e30f;
        int32_t bi = 0;
        for (int w = 0; w < 8; ++w) {
            if (s_v[tid][w] > bv || (s_v[tid][w] == bv && s_i[tid][w] < bi)) {
                bv = s_v[tid][w];
                bi = s_i[tid][w];
            }
        }
        blk_max_v[(size_t)tid * gridDim.x + blockIdx.x] = bv;
        blk_max_i[(size_t)tid * gridDim.x + blockIdx.x] = bi;
    }
}

__global__ void lm_head_argmax_stage2_kernel(
    const float* __restrict__ blk_max_v,
    const int32_t* __restrict__ blk_max_i,
    int32_t* __restrict__ out_argmax,
    int n_blocks
) {
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    sv[tid] = (tid < n_blocks) ? blk_max_v[(size_t)t * n_blocks + tid] : -1e30f;
    si[tid] = (tid < n_blocks) ? blk_max_i[(size_t)t * n_blocks + tid] : 0;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid]))) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_argmax[t] = si[0];
    }
}

}
