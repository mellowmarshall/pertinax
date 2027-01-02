#pragma once
#include "quant_dot.hip"

namespace qwen4_kernels {

template <int M>
static __device__ __forceinline__ void dot_any_row_m(
    int32_t dtype,
    const uint8_t* row,
    const BlockQ8_16* xq,
    const float* xf,
    int k,
    int lane,
    int m_actual,
    float out_acc[M]
) {
    int xq_stride = k >> 4;
#pragma unroll
    for (int t = 0; t < M; ++t) {
        out_acc[t] = 0.0f;
    }
    if (dtype == QWEN4_Q8_0) {
        int nb = k >> 5;
        for (int b = lane; b < nb; b += 32) {
            const uint8_t* bp = row + (size_t)b * 34;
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
                    const BlockQ8_16& x0 = xq[(size_t)t * xq_stride + b * 2 + 0];
                    const BlockQ8_16& x1 = xq[(size_t)t * xq_stride + b * 2 + 1];
                    int d0 = sdot4_i8(w3, (int)ld_u32(x0.qs + 12), sdot4_i8(w2, (int)ld_u32(x0.qs + 8), sdot4_i8(w1, (int)ld_u32(x0.qs + 4), sdot4_i8(w0, (int)ld_u32(x0.qs + 0), 0))));
                    int d1 = sdot4_i8(w7, (int)ld_u32(x1.qs + 12), sdot4_i8(w6, (int)ld_u32(x1.qs + 8), sdot4_i8(w5, (int)ld_u32(x1.qs + 4), sdot4_i8(w4, (int)ld_u32(x1.qs + 0), 0))));
                    out_acc[t] += wd * (x0.d * (float)d0 + x1.d * (float)d1);
                }
            }
        }
        return;
    }
    if (dtype == QWEN4_BF16) {
        const uint16_t* w = (const uint16_t*)row;
        for (int i = lane * 4; i < k; i += 128) {
            uint32_t p0 = ld_u32(w + i);
            uint32_t p1 = ld_u32(w + i + 2);
            float w0 = bf16_to_f32((uint16_t)(p0 & 0xFFFFU));
            float w1 = bf16_to_f32((uint16_t)(p0 >> 16));
            float w2 = bf16_to_f32((uint16_t)(p1 & 0xFFFFU));
            float w3 = bf16_to_f32((uint16_t)(p1 >> 16));
#pragma unroll
            for (int t = 0; t < M; ++t) {
                if (t < m_actual) {
                    float4 xv = ((const float4*)(xf + (size_t)t * k))[i >> 2];
                    out_acc[t] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
                }
            }
        }
        return;
    }
    if (dtype == QWEN4_F32) {
        const float4* w4 = (const float4*)row;
        int k4 = k >> 2;
        for (int i = lane; i < k4; i += 32) {
            float4 wv = w4[i];
#pragma unroll
            for (int t = 0; t < M; ++t) {
                if (t < m_actual) {
                    float4 xv = ((const float4*)(xf + (size_t)t * k))[i];
                    out_acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                }
            }
        }
        return;
    }
    if (dtype == QWEN4_Q4_K) {
        int nb = k >> 8;
        int total_sub = nb * 8;
        for (int sb = lane; sb < total_sub; sb += 32) {
            int b = sb >> 3;
            int is = sb & 7;
            const uint8_t* bp = row + (size_t)b * 144;
            float d = fp16_to_f32(ld_u16(bp + 0));
            float dmin = fp16_to_f32(ld_u16(bp + 2));
            uint8_t sc, mn;
            get_scale_min_k4_dev(is, bp + 4, sc, mn);
            float dsc = d * (float)sc;
            float dmn = dmin * (float)mn;
            int grp = is >> 1;
            int hi = is & 1;
            const uint8_t* q = bp + 16 + grp * 32;
            int v0[4], v1[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint32_t r0 = ld_u32(q + g * 4);
                uint32_t r1 = ld_u32(q + 16 + g * 4);
                v0[g] = (int)(hi ? ((r0 >> 4) & 0x0F0F0F0FU) : (r0 & 0x0F0F0F0FU));
                v1[g] = (int)(hi ? ((r1 >> 4) & 0x0F0F0F0FU) : (r1 & 0x0F0F0F0FU));
            }
#pragma unroll
            for (int t = 0; t < M; ++t) {
                if (t < m_actual) {
                    const BlockQ8_16& x0 = xq[(size_t)t * xq_stride + sb * 2 + 0];
                    const BlockQ8_16& x1 = xq[(size_t)t * xq_stride + sb * 2 + 1];
                    int a0 = 0, a1 = 0;
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        a0 = sdot4_i8(v0[g], (int)ld_u32(x0.qs + g * 4), a0);
                        a1 = sdot4_i8(v1[g], (int)ld_u32(x1.qs + g * 4), a1);
                    }
                    out_acc[t] += dsc * (x0.d * (float)a0 + x1.d * (float)a1) - dmn * (x0.s + x1.s);
                }
            }
        }
        return;
    }
    for (int t = 0; t < m_actual; ++t) {
        out_acc[t] = dot_any_row(dtype, row, xq ? (xq + (size_t)t * xq_stride) : nullptr, xf ? (xf + (size_t)t * k) : nullptr, k, lane);
    }
}

}
