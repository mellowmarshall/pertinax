#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace ettin_kernels {

static constexpr int WAVE_SIZE = 32;
static constexpr float INV_SQRT2 = 0.70710678118654752440f;
static constexpr float LOG2E = 1.44269504088896340736f;

__device__ __forceinline__ float wave_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, WAVE_SIZE);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    v = wave_reduce_sum(v);
    if (lane == 0) {
        smem[wid] = v;
    }
    __syncthreads();
    float out = (threadIdx.x < nwarps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        out = wave_reduce_sum(out);
    }
    if (threadIdx.x == 0) {
        smem[0] = out;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * INV_SQRT2));
}

static __global__ void f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2half_rn(src[idx]);
    }
}

static __global__ void f32_to_f16_transpose_kernel(const float* __restrict__ src, __half* __restrict__ dst, int rows_n, int cols_k) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;
    if (n < rows_n && k < cols_k) {
        dst[(int64_t)k * rows_n + n] = __float2half_rn(src[(int64_t)n * cols_k + k]);
    }
}

static __global__ void build_rope_tables_kernel(float* __restrict__ cos_tbl, float* __restrict__ sin_tbl, int max_seq, int half_dim, float theta) {
    int pos = blockIdx.x;
    int j = threadIdx.x;
    if (pos >= max_seq || j >= half_dim) {
        return;
    }
    double inv_freq = 1.0 / pow((double)theta, (double)(2 * j) / (double)(2 * half_dim));
    double angle = (double)pos * inv_freq;
    cos_tbl[pos * half_dim + j] = (float)cos(angle);
    sin_tbl[pos * half_dim + j] = (float)sin(angle);
}

static __global__ void emb_layernorm_f16_kernel(
    const int32_t* __restrict__ ids,
    const __half* __restrict__ emb_table,
    const float* __restrict__ norm_w,
    __half* __restrict__ out,
    int total_tokens,
    int vocab_size,
    int hidden,
    float eps
) {
    int row = blockIdx.x;
    if (row >= total_tokens) {
        return;
    }
    int tid = ids[row];
    if (tid < 0 || tid >= vocab_size) {
        tid = 0;
    }
    const __half* src = emb_table + (int64_t)tid * hidden;
    __half* dst = out + (int64_t)row * hidden;
    __shared__ float smem[32];

    float vals[8];
    int n_vals = 0;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = __half2float(src[i]);
        vals[n_vals++] = v;
        sum += v;
    }
    float mean = block_reduce_sum(sum, smem) / (float)hidden;

    float vsum = 0.0f;
    for (int k = 0; k < n_vals; ++k) {
        float d = vals[k] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum(vsum, smem) / (float)hidden + eps);

    int k = 0;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = (vals[k++] - mean) * inv_std * norm_w[i];
        dst[i] = __float2half_rn(v);
    }
}

static __global__ void residual_layernorm_f16_kernel(
    __half* __restrict__ x,
    const __half* __restrict__ add,
    const float* __restrict__ norm_w,
    __half* __restrict__ norm_out,
    int rows,
    int hidden,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    __half* xrow = x + (int64_t)row * hidden;
    const __half* arow = add + (int64_t)row * hidden;
    __half* nout = norm_out + (int64_t)row * hidden;
    __shared__ float smem[32];

    float vals[8];
    int n_vals = 0;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        __half hv = __float2half_rn(__half2float(xrow[i]) + __half2float(arow[i]));
        xrow[i] = hv;
        float v = __half2float(hv);
        vals[n_vals++] = v;
        sum += v;
    }
    float mean = block_reduce_sum(sum, smem) / (float)hidden;

    float vsum = 0.0f;
    for (int k = 0; k < n_vals; ++k) {
        float d = vals[k] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum(vsum, smem) / (float)hidden + eps);

    int k = 0;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = (vals[k++] - mean) * inv_std * norm_w[i];
        nout[i] = __float2half_rn(v);
    }
}

static __global__ void residual_layernorm_cls_f16_kernel(
    const __half* __restrict__ x_seq,
    const __half* __restrict__ add_cls,
    const float* __restrict__ norm_w,
    __half* __restrict__ x_cls_out,
    __half* __restrict__ norm_out,
    int batch,
    int seq_len,
    int hidden,
    float eps
) {
    int b = blockIdx.x;
    if (b >= batch) {
        return;
    }
    const __half* xrow = x_seq + (int64_t)b * seq_len * hidden;
    const __half* arow = add_cls + (int64_t)b * hidden;
    __half* xout = x_cls_out + (int64_t)b * hidden;
    __half* nout = norm_out + (int64_t)b * hidden;
    __shared__ float smem[32];

    float vals[8];
    int n_vals = 0;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        __half hv = __float2half_rn(__half2float(xrow[i]) + __half2float(arow[i]));
        xout[i] = hv;
        float v = __half2float(hv);
        vals[n_vals++] = v;
        sum += v;
    }
    float mean = block_reduce_sum(sum, smem) / (float)hidden;

    float vsum = 0.0f;
    for (int k = 0; k < n_vals; ++k) {
        float d = vals[k] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum(vsum, smem) / (float)hidden + eps);

    int k = 0;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = (vals[k++] - mean) * inv_std * norm_w[i];
        nout[i] = __float2half_rn(v);
    }
}

static __global__ void residual_final_norm_f32_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ add,
    const float* __restrict__ norm_w,
    float* __restrict__ out_f32,
    int rows,
    int hidden,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const __half* xrow = x + (int64_t)row * hidden;
    const __half* arow = add + (int64_t)row * hidden;
    float* dst = out_f32 + (int64_t)row * hidden;
    __shared__ float smem[32];

    float vals[8];
    int n_vals = 0;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        __half hv = __float2half_rn(__half2float(xrow[i]) + __half2float(arow[i]));
        float v = __half2float(hv);
        vals[n_vals++] = v;
        sum += v;
    }
    float mean = block_reduce_sum(sum, smem) / (float)hidden;

    float vsum = 0.0f;
    for (int k = 0; k < n_vals; ++k) {
        float d = vals[k] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum(vsum, smem) / (float)hidden + eps);

    int k = 0;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = (vals[k++] - mean) * inv_std * norm_w[i];
        dst[i] = __half2float(__float2half_rn(v));
    }
}

static __global__ void mean_pool_f32_kernel(
    const float* __restrict__ hidden_f32,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ pooled,
    int batch,
    int seq_len,
    int hidden
) {
    int b = blockIdx.x;
    int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (b >= batch || d >= hidden) {
        return;
    }
    int len = seq_lens[b];
    if (len < 1) {
        len = 1;
    }
    if (len > seq_len) {
        len = seq_len;
    }
    float acc = 0.0f;
    const float* base = hidden_f32 + (int64_t)b * seq_len * hidden + d;
    for (int s = 0; s < len; ++s) {
        acc += base[(int64_t)s * hidden];
    }
    pooled[(int64_t)b * hidden + d] = acc / (float)len;
}

static __global__ void qkv_rope_f16_kernel(
    const __half* __restrict__ qkv,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    __half* __restrict__ v_out,
    int batch,
    int seq_len,
    int num_heads,
    int head_dim
) {
    int half_d = head_dim >> 1;
    int j = threadIdx.x;
    int h = threadIdx.y;
    int bs = blockIdx.x;
    if (j >= half_d || h >= num_heads || bs >= batch * seq_len) {
        return;
    }
    int b = bs / seq_len;
    int s = bs - b * seq_len;
    int hidden = num_heads * head_dim;
    const __half* row = qkv + (int64_t)bs * (3 * hidden);

    float c = cos_tbl[s * half_d + j];
    float sn = sin_tbl[s * half_d + j];

    int qoff = h * head_dim + j;
    int koff = hidden + qoff;
    int voff = 2 * hidden + qoff;

    float q0 = __half2float(row[qoff]);
    float q1 = __half2float(row[qoff + half_d]);
    float k0 = __half2float(row[koff]);
    float k1 = __half2float(row[koff + half_d]);

    int64_t dst = ((int64_t)(b * num_heads + h) * seq_len + s) * head_dim + j;
    q_out[dst] = __float2half_rn(q0 * c - q1 * sn);
    q_out[dst + half_d] = __float2half_rn(q1 * c + q0 * sn);
    k_out[dst] = __float2half_rn(k0 * c - k1 * sn);
    k_out[dst + half_d] = __float2half_rn(k1 * c + k0 * sn);
    v_out[dst] = row[voff];
    v_out[dst + half_d] = row[voff + half_d];
}

static __global__ void flash_attn_d64_wave32_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    const int32_t* __restrict__ seq_lens,
    __half* __restrict__ out,
    int batch,
    int num_heads,
    int seq_len,
    int half_win,
    int cls_only
) {
    constexpr int HD = 64;
    constexpr int BK = 32;
    constexpr int WPB = 4;

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int bh = blockIdx.y;
    int b = bh / num_heads;
    int h = bh - b * num_heads;
    int q_pos = cls_only ? 0 : (blockIdx.x * WPB + wid);
    int len = seq_lens[b];
    if (len > seq_len) {
        len = seq_len;
    }

    int k_start = 0;
    int k_end = len;
    if (half_win >= 0 && !cls_only) {
        int block_q0 = blockIdx.x * WPB;
        int block_q1 = block_q0 + WPB - 1;
        k_start = (block_q0 - half_win > 0) ? (block_q0 - half_win) : 0;
        k_end = (block_q1 + half_win + 1 < len) ? (block_q1 + half_win + 1) : len;
    } else if (half_win >= 0 && cls_only) {
        k_end = (half_win + 1 < len) ? (half_win + 1) : len;
    }

    const __half* q_bh = q + (int64_t)bh * seq_len * HD;
    const __half* k_bh = k + (int64_t)bh * seq_len * HD;
    const __half* v_bh = v + (int64_t)bh * seq_len * HD;

    bool active_q = (q_pos < len) && (!cls_only || wid == 0);
    float q0 = 0.0f;
    float q1 = 0.0f;
    if (active_q) {
        constexpr float Q_SCALE_LOG2 = 0.125f * LOG2E;
        q0 = __half2float(q_bh[(int64_t)q_pos * HD + lane]) * Q_SCALE_LOG2;
        q1 = __half2float(q_bh[(int64_t)q_pos * HD + lane + 32]) * Q_SCALE_LOG2;
    }

    __shared__ __half s_k[BK][HD + 4];
    __shared__ __half s_v[BK][HD + 4];

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int ks = k_start; ks < k_end; ks += BK) {
        int tile_n = (ks + BK <= k_end) ? BK : (k_end - ks);
        for (int idx = threadIdx.x; idx < tile_n * HD; idx += WPB * WAVE_SIZE) {
            int tk = idx >> 6;
            int td = idx & 63;
            int64_t g = (int64_t)(ks + tk) * HD + td;
            s_k[tk][td] = k_bh[g];
            s_v[tk][td] = v_bh[g];
        }
        __syncthreads();

        if (active_q) {
            float scores[BK];
            float tile_max = -1e30f;
            for (int tk = 0; tk < tile_n; ++tk) {
                int kp = ks + tk;
                if (half_win >= 0 && abs(q_pos - kp) > half_win) {
                    scores[tk] = -1e30f;
                    continue;
                }
                float dot = q0 * __half2float(s_k[tk][lane]) + q1 * __half2float(s_k[tk][lane + 32]);
                dot = wave_reduce_sum(dot);
                scores[tk] = dot;
                tile_max = fmaxf(tile_max, dot);
            }
            if (tile_max > -1e29f) {
                float m_new = fmaxf(m_val, tile_max);
                float alpha = exp2f(m_val - m_new);
                acc0 *= alpha;
                acc1 *= alpha;
                l_val *= alpha;
                m_val = m_new;
                for (int tk = 0; tk < tile_n; ++tk) {
                    if (scores[tk] > -1e29f) {
                        float p = exp2f(scores[tk] - m_new);
                        acc0 = fmaf(p, __half2float(s_v[tk][lane]), acc0);
                        acc1 = fmaf(p, __half2float(s_v[tk][lane + 32]), acc1);
                        l_val += p;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (cls_only) {
        if (wid == 0) {
            float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
            int64_t dst = (int64_t)b * (num_heads * HD) + (int64_t)h * HD;
            out[dst + lane] = __float2half_rn(acc0 * inv_l);
            out[dst + lane + 32] = __float2half_rn(acc1 * inv_l);
        }
        return;
    }

    if (q_pos < seq_len) {
        float inv_l = (active_q && l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        int64_t dst = ((int64_t)b * seq_len + q_pos) * (num_heads * HD) + (int64_t)h * HD;
        out[dst + lane] = __float2half_rn(active_q ? (acc0 * inv_l) : 0.0f);
        out[dst + lane + 32] = __float2half_rn(active_q ? (acc1 * inv_l) : 0.0f);
    }
}

static __global__ void geglu_clamp_f16_kernel(
    const __half* __restrict__ wi,
    __half* __restrict__ out,
    int rows,
    int inter
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (col >= inter || row >= rows) {
        return;
    }
    const __half* src = wi + (int64_t)row * (2 * inter);
    float a = __half2float(src[col]);
    float b = __half2float(src[col + inter]);
    float prod = gelu_exact(a) * b;
    prod = fminf(fmaxf(prod, -60000.0f), 60000.0f);
    out[(int64_t)row * inter + col] = __float2half_rn(prod);
}

}
