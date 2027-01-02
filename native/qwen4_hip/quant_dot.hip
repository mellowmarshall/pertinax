#pragma once
#include "engine_state.h"

#include <cmath>

namespace qwen4_kernels {

static __device__ __forceinline__ uint32_t ld_u32(const void* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

static __device__ __forceinline__ uint16_t ld_u16(const void* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    return v;
}

static __device__ __forceinline__ float fp16_to_f32(uint16_t bits) {
    __half h;
    __builtin_memcpy(&h, &bits, 2);
    return __half2float(h);
}

static __device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    uint32_t u = (uint32_t)bits << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

static __device__ __forceinline__ int sdot4_i8(int a, int b, int c) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    int a0 = (int8_t)(a & 0xFF), a1 = (int8_t)((a >> 8) & 0xFF), a2 = (int8_t)((a >> 16) & 0xFF), a3 = (int8_t)((a >> 24) & 0xFF);
    int b0 = (int8_t)(b & 0xFF), b1 = (int8_t)((b >> 8) & 0xFF), b2 = (int8_t)((b >> 16) & 0xFF), b3 = (int8_t)((b >> 24) & 0xFF);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}

static __device__ __forceinline__ float warp_sum_32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

static __device__ __forceinline__ float warp_max_32(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

static __device__ __forceinline__ float half_warp_sum_16(float v) {
    v += __shfl_xor(v, 8, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 1, 16);
    return v;
}

static __device__ __forceinline__ float half_warp_max_16(float v) {
    v = fmaxf(v, __shfl_xor(v, 8, 16));
    v = fmaxf(v, __shfl_xor(v, 4, 16));
    v = fmaxf(v, __shfl_xor(v, 2, 16));
    v = fmaxf(v, __shfl_xor(v, 1, 16));
    return v;
}

static __device__ __forceinline__ float block_sum_n(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (int)(blockDim.x >> 5);
    v = warp_sum_32(v);
    if (lane == 0) {
        smem[wid] = v;
    }
    __syncthreads();
    if (wid == 0) {
        float x = (lane < nwarps) ? smem[lane] : 0.0f;
        x = warp_sum_32(x);
        if (lane == 0) {
            smem[0] = x;
        }
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

static __device__ __forceinline__ float block_max_n(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (int)(blockDim.x >> 5);
    v = warp_max_32(v);
    if (lane == 0) {
        smem[wid] = v;
    }
    __syncthreads();
    if (wid == 0) {
        float x = (lane < nwarps) ? smem[lane] : -1e30f;
        x = warp_max_32(x);
        if (lane == 0) {
            smem[0] = x;
        }
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

static __device__ __forceinline__ void quantize_block16_halfwarp(float v, BlockQ8_16* dst, int sub_lane) {
    float amax = half_warp_max_16(fabsf(v));
    float sum = half_warp_sum_16(v);
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    dst->qs[sub_lane] = (int8_t)q;
    if (sub_lane == 0) {
        dst->d = d;
        dst->s = sum;
    }
}

static __device__ __forceinline__ int dot_i8x16(const void* a16, const int8_t* b16) {
    int acc = 0;
    acc = sdot4_i8((int)ld_u32((const uint8_t*)a16 + 0), (int)ld_u32(b16 + 0), acc);
    acc = sdot4_i8((int)ld_u32((const uint8_t*)a16 + 4), (int)ld_u32(b16 + 4), acc);
    acc = sdot4_i8((int)ld_u32((const uint8_t*)a16 + 8), (int)ld_u32(b16 + 8), acc);
    acc = sdot4_i8((int)ld_u32((const uint8_t*)a16 + 12), (int)ld_u32(b16 + 12), acc);
    return acc;
}

static __device__ __forceinline__ int unpack_q2_4(uint8_t byte_val) {
    int b0 = byte_val & 3;
    int b1 = (byte_val >> 2) & 3;
    int b2 = (byte_val >> 4) & 3;
    int b3 = (byte_val >> 6) & 3;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

static __device__ __forceinline__ float dot_q2_0_block(const uint8_t* bp, const BlockQ8_16* xq4) {
    float wd = fp16_to_f32(ld_u16(bp));
    const uint8_t* qs = bp + 2;
    float blk_acc = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t q32 = ld_u32(qs + g * 4);
        const BlockQ8_16& xg = xq4[g];
        int a = 0;
        a = sdot4_i8(unpack_q2_4((uint8_t)(q32 & 0xFFU)), (int)ld_u32(xg.qs + 0), a);
        a = sdot4_i8(unpack_q2_4((uint8_t)((q32 >> 8) & 0xFFU)), (int)ld_u32(xg.qs + 4), a);
        a = sdot4_i8(unpack_q2_4((uint8_t)((q32 >> 16) & 0xFFU)), (int)ld_u32(xg.qs + 8), a);
        a = sdot4_i8(unpack_q2_4((uint8_t)((q32 >> 24) & 0xFFU)), (int)ld_u32(xg.qs + 12), a);
        blk_acc += xg.d * (float)a - xg.s;
    }
    return wd * blk_acc;
}

static __device__ __forceinline__ float dot_q8_0_row(const uint8_t* row, const BlockQ8_16* xq, int k, int lane) {
    int nb = k >> 5;
    float sum = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* bp = row + (size_t)b * 34;
        float wd = fp16_to_f32(ld_u16(bp));
        const BlockQ8_16& x0 = xq[b * 2 + 0];
        const BlockQ8_16& x1 = xq[b * 2 + 1];
        int d0 = dot_i8x16(bp + 2, x0.qs);
        int d1 = dot_i8x16(bp + 18, x1.qs);
        sum += wd * (x0.d * (float)d0 + x1.d * (float)d1);
    }
    return sum;
}

static __device__ __forceinline__ float dot_q2_0_row(const uint8_t* row, const BlockQ8_16* xq, int k, int lane) {
    int nb = k >> 6;
    float sum = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        sum += dot_q2_0_block(row + (size_t)b * 18, xq + b * 4);
    }
    return sum;
}

static __device__ __forceinline__ float dot_q2_k_row(const uint8_t* row, const BlockQ8_16* xq, int k, int lane) {
    int nb = k >> 8;
    int total_sub = nb * 16;
    float sum = 0.0f;
    for (int sb = lane; sb < total_sub; sb += 32) {
        int b = sb >> 4;
        int is = sb & 15;
        const uint8_t* bp = row + (size_t)b * 84;
        float d = fp16_to_f32(ld_u16(bp + 80));
        float dmin = fp16_to_f32(ld_u16(bp + 82));
        uint8_t sc = bp[is];
        float dl = d * (float)(sc & 0xF);
        float ml = dmin * (float)(sc >> 4);
        int half_blk = is >> 3;
        int j = (is >> 1) & 3;
        int odd = is & 1;
        int shift = j * 2;
        const uint8_t* q = bp + 16 + half_blk * 32 + odd * 16;
        const BlockQ8_16& x = xq[sb];
        int acc = 0;
#pragma unroll
        for (int g = 0; g < 16; g += 4) {
            uint32_t qv = (ld_u32(q + g) >> shift) & 0x03030303U;
            acc = sdot4_i8((int)qv, (int)ld_u32(x.qs + g), acc);
        }
        sum += dl * x.d * (float)acc - ml * x.s;
    }
    return sum;
}

static __device__ __forceinline__ float dot_q3_k_row(const uint8_t* row, const BlockQ8_16* xq, int k, int lane) {
    int nb = k >> 8;
    int total_sub = nb * 16;
    float sum = 0.0f;
    for (int sb = lane; sb < total_sub; sb += 32) {
        int b = sb >> 4;
        int is = sb & 15;
        const uint8_t* bp = row + (size_t)b * 110;
        const uint8_t* hm = bp;
        const uint8_t* qs = bp + 32;
        const uint8_t* sc_bytes = bp + 96;
        float d_all = fp16_to_f32(ld_u16(bp + 108));

        uint32_t a0 = ld_u32(sc_bytes + 0);
        uint32_t a1 = ld_u32(sc_bytes + 4);
        uint32_t a2 = ld_u32(sc_bytes + 8);
        const uint32_t km1 = 0x03030303U;
        const uint32_t km2 = 0x0F0F0F0FU;
        uint32_t aux[4];
        aux[0] = (a0 & km2) | (((a2 >> 0) & km1) << 4);
        aux[1] = (a1 & km2) | (((a2 >> 2) & km1) << 4);
        aux[2] = ((a0 >> 4) & km2) | (((a2 >> 4) & km1) << 4);
        aux[3] = ((a1 >> 4) & km2) | (((a2 >> 6) & km1) << 4);
        int sc_val = (int)((aux[is >> 2] >> ((is & 3) * 8)) & 0xFFU) - 32;

        int half_blk = is >> 3;
        int j = (is >> 1) & 3;
        int odd = is & 1;
        int shift = j * 2;
        int hbit_shift = half_blk * 4 + j;
        const uint8_t* q = qs + half_blk * 32 + odd * 16;
        const uint8_t* h = hm + odd * 16;
        const BlockQ8_16& x = xq[sb];
        int acc = 0;
#pragma unroll
        for (int g = 0; g < 16; g += 4) {
            uint32_t qv = (ld_u32(q + g) >> shift) & 0x03030303U;
            uint32_t mask0 = ((~ld_u32(h + g)) >> hbit_shift) & 0x01010101U;
            int packed = (int)(qv | (mask0 * 0xFCU));
            acc = sdot4_i8(packed, (int)ld_u32(x.qs + g), acc);
        }
        sum += d_all * (float)sc_val * x.d * (float)acc;
    }
    return sum;
}

static __device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static __device__ __forceinline__ float dot_q4_k_row(const uint8_t* row, const BlockQ8_16* xq, int k, int lane) {
    int nb = k >> 8;
    int total_sub = nb * 8;
    float sum = 0.0f;
    for (int sb = lane; sb < total_sub; sb += 32) {
        int b = sb >> 3;
        int is = sb & 7;
        const uint8_t* bp = row + (size_t)b * 144;
        float d = fp16_to_f32(ld_u16(bp + 0));
        float dmin = fp16_to_f32(ld_u16(bp + 2));
        uint8_t sc, mn;
        get_scale_min_k4_dev(is, bp + 4, sc, mn);
        int grp = is >> 1;
        int hi = is & 1;
        const uint8_t* q = bp + 16 + grp * 32;
        const BlockQ8_16& x0 = xq[sb * 2 + 0];
        const BlockQ8_16& x1 = xq[sb * 2 + 1];
        int a0 = 0, a1 = 0;
#pragma unroll
        for (int g = 0; g < 16; g += 4) {
            uint32_t r0 = ld_u32(q + g);
            uint32_t r1 = ld_u32(q + 16 + g);
            uint32_t v0 = hi ? ((r0 >> 4) & 0x0F0F0F0FU) : (r0 & 0x0F0F0F0FU);
            uint32_t v1 = hi ? ((r1 >> 4) & 0x0F0F0F0FU) : (r1 & 0x0F0F0F0FU);
            a0 = sdot4_i8((int)v0, (int)ld_u32(x0.qs + g), a0);
            a1 = sdot4_i8((int)v1, (int)ld_u32(x1.qs + g), a1);
        }
        sum += d * (float)sc * (x0.d * (float)a0 + x1.d * (float)a1)
             - dmin * (float)mn * (x0.s + x1.s);
    }
    return sum;
}

static __device__ __forceinline__ float dot_q5_k_row(const uint8_t* row, const BlockQ8_16* xq, int k, int lane) {
    int nb = k >> 8;
    int total_sub = nb * 8;
    float sum = 0.0f;
    for (int sb = lane; sb < total_sub; sb += 32) {
        int b = sb >> 3;
        int is = sb & 7;
        const uint8_t* bp = row + (size_t)b * 176;
        float d = fp16_to_f32(ld_u16(bp + 0));
        float dmin = fp16_to_f32(ld_u16(bp + 2));
        uint8_t sc, mn;
        get_scale_min_k4_dev(is, bp + 4, sc, mn);
        const uint8_t* qh = bp + 16;
        int grp = is >> 1;
        int hi = is & 1;
        const uint8_t* ql = bp + 48 + grp * 32;
        const BlockQ8_16& x0 = xq[sb * 2 + 0];
        const BlockQ8_16& x1 = xq[sb * 2 + 1];
        int a0 = 0, a1 = 0;
#pragma unroll
        for (int g = 0; g < 16; g += 4) {
            uint32_t r0 = ld_u32(ql + g);
            uint32_t r1 = ld_u32(ql + 16 + g);
            uint32_t v0 = hi ? ((r0 >> 4) & 0x0F0F0F0FU) : (r0 & 0x0F0F0F0FU);
            uint32_t v1 = hi ? ((r1 >> 4) & 0x0F0F0F0FU) : (r1 & 0x0F0F0F0FU);
            uint32_t hb0 = ((ld_u32(qh + g) >> is) & 0x01010101U) << 4;
            uint32_t hb1 = ((ld_u32(qh + 16 + g) >> is) & 0x01010101U) << 4;
            a0 = sdot4_i8((int)(v0 | hb0), (int)ld_u32(x0.qs + g), a0);
            a1 = sdot4_i8((int)(v1 | hb1), (int)ld_u32(x1.qs + g), a1);
        }
        sum += d * (float)sc * (x0.d * (float)a0 + x1.d * (float)a1)
             - dmin * (float)mn * (x0.s + x1.s);
    }
    return sum;
}

static __device__ __forceinline__ float dot_bf16_row(const uint8_t* row, const float* x, int k, int lane) {
    const uint16_t* w = (const uint16_t*)row;
    const float4* x4 = (const float4*)x;
    float sum = 0.0f;
    for (int i = lane * 4; i < k; i += 128) {
        uint32_t p0 = ld_u32(w + i);
        uint32_t p1 = ld_u32(w + i + 2);
        float4 xv = x4[i >> 2];
        sum += bf16_to_f32((uint16_t)(p0 & 0xFFFFU)) * xv.x
             + bf16_to_f32((uint16_t)(p0 >> 16)) * xv.y
             + bf16_to_f32((uint16_t)(p1 & 0xFFFFU)) * xv.z
             + bf16_to_f32((uint16_t)(p1 >> 16)) * xv.w;
    }
    return sum;
}

static __device__ __forceinline__ float dot_f32_row(const uint8_t* row, const float* x, int k, int lane) {
    const float4* w4 = (const float4*)row;
    const float4* x4 = (const float4*)x;
    int k4 = k >> 2;
    float sum = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        float4 wv = w4[i];
        float4 xv = x4[i];
        sum += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    return sum;
}

static __device__ __forceinline__ float dot_any_row(
    int32_t dtype,
    const uint8_t* row,
    const BlockQ8_16* xq,
    const float* xf,
    int k,
    int lane
) {
    switch (dtype) {
        case QWEN4_Q8_0: return dot_q8_0_row(row, xq, k, lane);
        case QWEN4_Q2_0: return dot_q2_0_row(row, xq, k, lane);
        case QWEN4_Q2_K: return dot_q2_k_row(row, xq, k, lane);
        case QWEN4_Q3_K: return dot_q3_k_row(row, xq, k, lane);
        case QWEN4_Q4_K: return dot_q4_k_row(row, xq, k, lane);
        case QWEN4_Q5_K: return dot_q5_k_row(row, xq, k, lane);
        case QWEN4_BF16: return dot_bf16_row(row, xf, k, lane);
        case QWEN4_F32:  return dot_f32_row(row, xf, k, lane);
        default: return 0.0f;
    }
}

}
