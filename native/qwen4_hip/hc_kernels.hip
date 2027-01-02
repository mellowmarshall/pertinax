#pragma once
#include "quant_dot_m.hip"

namespace qwen4_kernels {

__global__ void init_res_hc_kernel(const float* __restrict__ tok_in, float* __restrict__ res_hc, int m_tokens, int n_embd, int hc) {
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int total = m_tokens * hc * n_embd;
    if (idx >= total) {
        return;
    }
    int d = idx % n_embd;
    int t = idx / (hc * n_embd);
    res_hc[idx] = tok_in[(size_t)t * n_embd + d];
}

__global__ void build_rope_tables_kernel(float* __restrict__ cos_t, float* __restrict__ sin_t, int max_ctx, int half_rope, float freq_base) {
    int pos = (int)blockIdx.x;
    int j = (int)threadIdx.x;
    if (pos >= max_ctx || j >= half_rope) {
        return;
    }
    float inv_freq = powf(freq_base, -2.0f * (float)j / (float)(half_rope * 2));
    float angle = (float)pos * inv_freq;
    cos_t[(size_t)pos * half_rope + j] = cosf(angle);
    sin_t[(size_t)pos * half_rope + j] = sinf(angle);
}

__global__ void hc_norm_q8_kernel(
    const float* __restrict__ res_hc,
    const float* __restrict__ w_norm,
    float* __restrict__ xn_f32,
    BlockQ8_16* __restrict__ xn_q8,
    int m_tokens,
    int n_embd,
    int hc,
    float eps
) {
    __shared__ float smem[16];
    int c = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int hc_dim = hc * n_embd;
    const float* src = res_hc + (size_t)t * hc_dim + c * n_embd;
    const float* wn = w_norm + c * n_embd;
    float* dst = xn_f32 + (size_t)t * hc_dim + c * n_embd;
    BlockQ8_16* dst_q = xn_q8 + ((size_t)t * hc_dim + c * n_embd) / 16;

    const float4* src4 = (const float4*)src;
    int n4 = n_embd >> 2;
    float ss = 0.0f;
    for (int i = tid; i < n4; i += 512) {
        float4 v = src4[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    float inv = rsqrtf(block_sum_n(ss, smem) / (float)n_embd + eps);
    int sub = tid & 15;
    for (int i = tid; i < n_embd; i += 512) {
        float v = src[i] * inv * wn[i];
        dst[i] = v;
        quantize_block16_halfwarp(v, dst_q + (i >> 4), sub);
    }
}

template <int M>
__global__ void hc_down_inject_silu_m_kernel(
    const uint8_t* __restrict__ w,
    int32_t dtype,
    size_t row_bytes,
    const BlockQ8_16* __restrict__ xn_q8,
    const float* __restrict__ xn_f32,
    float* __restrict__ lo_out,
    float* __restrict__ inject_out,
    int m_actual,
    int n_out,
    int hc_low_rank,
    int hc_dim,
    float inv_hc
) {
    __shared__ float smem[4][M];
    int row = (int)blockIdx.x;
    if (row >= n_out) {
        return;
    }
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const uint8_t* rptr = w + (size_t)row * row_bytes;
    int xq_stride = hc_dim >> 4;
    float partial[M];
#pragma unroll
    for (int t = 0; t < M; ++t) {
        partial[t] = 0.0f;
    }

    if (dtype == QWEN4_Q8_0) {
        int nb = hc_dim >> 5;
        for (int b = tid; b < nb; b += 128) {
            const uint8_t* bp = rptr + (size_t)b * 34;
            float wd = fp16_to_f32(ld_u16(bp));
            int w0 = (int)ld_u32(bp + 2);
            int w1 = (int)ld_u32(bp + 6);
            int w2 = (int)ld_u32(bp + 10);
            int w3 = (int)ld_u32(bp + 14);
            int w4 = (int)ld_u32(bp + 18);
            int w5 = (int)ld_u32(bp + 22);
            int w6 = (int)ld_u32(bp + 26);
            int w7 = (int)ld_u32(bp + 30);
#pragma unroll
            for (int t = 0; t < M; ++t) {
                if (t < m_actual) {
                    const BlockQ8_16& x0 = xn_q8[(size_t)t * xq_stride + b * 2 + 0];
                    const BlockQ8_16& x1 = xn_q8[(size_t)t * xq_stride + b * 2 + 1];
                    int d0 = sdot4_i8(w3, (int)ld_u32(x0.qs + 12), sdot4_i8(w2, (int)ld_u32(x0.qs + 8), sdot4_i8(w1, (int)ld_u32(x0.qs + 4), sdot4_i8(w0, (int)ld_u32(x0.qs + 0), 0))));
                    int d1 = sdot4_i8(w7, (int)ld_u32(x1.qs + 12), sdot4_i8(w6, (int)ld_u32(x1.qs + 8), sdot4_i8(w5, (int)ld_u32(x1.qs + 4), sdot4_i8(w4, (int)ld_u32(x1.qs + 0), 0))));
                    partial[t] += wd * (x0.d * (float)d0 + x1.d * (float)d1);
                }
            }
        }
    } else if (dtype == QWEN4_BF16) {
        const uint16_t* wp = (const uint16_t*)rptr;
        for (int i = tid * 4; i < hc_dim; i += 512) {
            uint32_t p0 = ld_u32(wp + i);
            uint32_t p1 = ld_u32(wp + i + 2);
            float f0 = bf16_to_f32((uint16_t)(p0 & 0xFFFFU));
            float f1 = bf16_to_f32((uint16_t)(p0 >> 16));
            float f2 = bf16_to_f32((uint16_t)(p1 & 0xFFFFU));
            float f3 = bf16_to_f32((uint16_t)(p1 >> 16));
#pragma unroll
            for (int t = 0; t < M; ++t) {
                if (t < m_actual) {
                    float4 xv = ((const float4*)(xn_f32 + (size_t)t * hc_dim))[i >> 2];
                    partial[t] += f0 * xv.x + f1 * xv.y + f2 * xv.z + f3 * xv.w;
                }
            }
        }
    } else {
        if (wid == 0) {
            dot_any_row_m<M>(dtype, rptr, xn_q8, xn_f32, hc_dim, lane, m_actual, partial);
        }
    }

#pragma unroll
    for (int t = 0; t < M; ++t) {
        if (t < m_actual) {
            float v = warp_sum_32(partial[t]);
            if (lane == 0) {
                smem[wid][t] = v;
            }
        }
    }
    __syncthreads();
    if (tid < m_actual) {
        float val = (smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid]) * inv_hc;
        if (row < hc_low_rank) {
            lo_out[(size_t)tid * hc_low_rank + row] = val / (1.0f + expf(-val));
        } else if (inject_out != nullptr) {
            int hc = n_out - hc_low_rank;
            inject_out[(size_t)tid * hc + (row - hc_low_rank)] = val;
        }
    }
}

template <int M>
__global__ void hc_up_pre_q8_m_kernel(
    const uint8_t* __restrict__ w_up,
    int32_t dtype,
    size_t row_bytes,
    const float* __restrict__ lo_f32,
    const float* __restrict__ xn_f32,
    float* __restrict__ cur_f32,
    BlockQ8_16* __restrict__ cur_q8,
    int m_actual,
    int n_embd,
    int hc,
    int hc_low_rank
) {
    __shared__ float s_lo_f[M][256];
    __shared__ BlockQ8_16 s_lo_q[M][16];
    __shared__ float s_out[M][16];

    int base_i = (int)blockIdx.x * 16;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    for (int t = 0; t < m_actual; ++t) {
        if (tid < hc_low_rank) {
            float v = lo_f32[(size_t)t * hc_low_rank + tid];
            s_lo_f[t][tid] = v;
            quantize_block16_halfwarp(v, &s_lo_q[t][tid >> 4], tid & 15);
        }
    }
    __syncthreads();

    int hc_dim = hc * n_embd;
    float inv_hc = 1.0f / (float)hc;

    if (dtype == QWEN4_Q8_0 && hc == 4 && hc_low_rank == 256) {
        int c = lane >> 3;
        int b = lane & 7;
        for (int off = wid; off < 16; off += 8) {
            int i = base_i + off;
            if (i < n_embd) {
                const uint8_t* bp = w_up + (size_t)(c * n_embd + i) * row_bytes + (size_t)b * 34;
                float wd = fp16_to_f32(ld_u16(bp));
                int w0 = (int)ld_u32(bp + 2);
                int w1 = (int)ld_u32(bp + 6);
                int w2 = (int)ld_u32(bp + 10);
                int w3 = (int)ld_u32(bp + 14);
                int w4 = (int)ld_u32(bp + 18);
                int w5 = (int)ld_u32(bp + 22);
                int w6 = (int)ld_u32(bp + 26);
                int w7 = (int)ld_u32(bp + 30);
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    if (t < m_actual) {
                        const BlockQ8_16& x0 = s_lo_q[t][b * 2 + 0];
                        const BlockQ8_16& x1 = s_lo_q[t][b * 2 + 1];
                        int d0 = sdot4_i8(w3, (int)ld_u32(x0.qs + 12), sdot4_i8(w2, (int)ld_u32(x0.qs + 8), sdot4_i8(w1, (int)ld_u32(x0.qs + 4), sdot4_i8(w0, (int)ld_u32(x0.qs + 0), 0))));
                        int d1 = sdot4_i8(w7, (int)ld_u32(x1.qs + 12), sdot4_i8(w6, (int)ld_u32(x1.qs + 8), sdot4_i8(w5, (int)ld_u32(x1.qs + 4), sdot4_i8(w4, (int)ld_u32(x1.qs + 0), 0))));
                        float part = wd * (x0.d * (float)d0 + x1.d * (float)d1);
                        part += __shfl_xor(part, 4, 8);
                        part += __shfl_xor(part, 2, 8);
                        part += __shfl_xor(part, 1, 8);
                        float term = ((lane & 7) == 0) ? (xn_f32[(size_t)t * hc_dim + c * n_embd + i] / (1.0f + expf(-part))) : 0.0f;
                        term += __shfl_xor(term, 16, 32);
                        term += __shfl_xor(term, 8, 32);
                        if (lane == 0) {
                            float mv = term * inv_hc;
                            s_out[t][off] = mv;
                            cur_f32[(size_t)t * n_embd + i] = mv;
                        }
                    }
                }
            }
        }
    } else {
        for (int off = wid; off < 16; off += 8) {
            int i = base_i + off;
            if (i < n_embd) {
                float acc_mix[M];
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    acc_mix[t] = 0.0f;
                }
                for (int c = 0; c < hc; ++c) {
                    const uint8_t* rptr = w_up + (size_t)(c * n_embd + i) * row_bytes;
                    float gs[M];
                    dot_any_row_m<M>(dtype, rptr, &s_lo_q[0][0], &s_lo_f[0][0], hc_low_rank, lane, m_actual, gs);
#pragma unroll
                    for (int t = 0; t < M; ++t) {
                        if (t < m_actual) {
                            float g = warp_sum_32(gs[t]);
                            if (lane == 0) {
                                acc_mix[t] += xn_f32[(size_t)t * hc_dim + c * n_embd + i] / (1.0f + expf(-g));
                            }
                        }
                    }
                }
                if (lane == 0) {
#pragma unroll
                    for (int t = 0; t < M; ++t) {
                        if (t < m_actual) {
                            float mv = acc_mix[t] * inv_hc;
                            s_out[t][off] = mv;
                            cur_f32[(size_t)t * n_embd + i] = mv;
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < m_actual * 16; idx += 256) {
        int t = idx >> 4;
        int sub = idx & 15;
        if (base_i + sub < n_embd) {
            quantize_block16_halfwarp(s_out[t][sub], cur_q8 + ((size_t)t * n_embd + base_i) / 16, sub);
        }
    }
}

__global__ void mtp_eh_norm_concat_q8_kernel(
    const float* __restrict__ tok_in,
    const float* __restrict__ h_first,
    const float* __restrict__ h_rest,
    const float* __restrict__ w_enorm,
    const float* __restrict__ w_hnorm,
    float* __restrict__ eh_f32,
    BlockQ8_16* __restrict__ eh_q8,
    int n_embd,
    int hc,
    float eps
) {
    __shared__ float smem[8];
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int hc_dim = hc * n_embd;

    const float* tok = tok_in + (size_t)t * n_embd;
    const float* h_src = (t == 0) ? h_first : (h_rest + (size_t)(t - 1) * hc_dim);

    float sse = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        float ve = tok[i];
        sse += ve * ve;
    }
    float inv_e = rsqrtf(block_sum_n(sse, smem) / (float)n_embd + eps);

    float ssh = 0.0f;
    for (int i = tid; i < hc_dim; i += 256) {
        float vh = h_src[i];
        ssh += vh * vh;
    }
    float inv_h = rsqrtf(block_sum_n(ssh, smem) / (float)hc_dim + eps);

    int sub = tid & 15;
    for (int c = 0; c < hc; ++c) {
        size_t row_idx = (size_t)t * hc + c;
        float* dst = eh_f32 + row_idx * (2 * n_embd);
        BlockQ8_16* dst_q = eh_q8 + (row_idx * (2 * n_embd)) / 16;
        const float* hc_ptr = h_src + c * n_embd;
        const float* wh_ptr = w_hnorm + c * n_embd;
        for (int i = tid; i < n_embd; i += 256) {
            float ve = tok[i] * inv_e * w_enorm[i];
            float vh = hc_ptr[i] * inv_h * wh_ptr[i];
            dst[i] = ve;
            dst[n_embd + i] = vh;
            quantize_block16_halfwarp(ve, dst_q + (i >> 4), sub);
            quantize_block16_halfwarp(vh, dst_q + ((n_embd + i) >> 4), sub);
        }
    }
}

}
