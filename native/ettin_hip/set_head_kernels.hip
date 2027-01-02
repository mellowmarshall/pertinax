#pragma once
#include "encoder_kernels.hip"

namespace ettin_kernels {

static __global__ void gather_rows_f32_kernel(
    const float* __restrict__ src,
    const int32_t* __restrict__ restore_idx,
    float* __restrict__ dst,
    int total_rows,
    int dim
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (d >= dim || r >= total_rows) {
        return;
    }
    int src_r = restore_idx[r];
    dst[(int64_t)r * dim + d] = src[(int64_t)src_r * dim + d];
}

static __global__ void gelu_layernorm_f32_kernel(
    const float* __restrict__ inp,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int rows,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const float* src = inp + (int64_t)row * dim;
    float* dst = out + (int64_t)row * dim;
    __shared__ float smem[32];

    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float g = gelu_exact(src[i]);
        dst[i] = g;
        sum += g;
    }
    float mean = block_reduce_sum(sum, smem) / (float)dim;

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float d = dst[i] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum(vsum, smem) / (float)dim + eps);

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        dst[i] = (dst[i] - mean) * inv_std * w[i] + b[i];
    }
}

static __global__ void layernorm_bias_f32_kernel(
    const float* __restrict__ inp,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int rows,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const float* src = inp + (int64_t)row * dim;
    float* dst = out + (int64_t)row * dim;
    __shared__ float smem[32];

    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        sum += src[i];
    }
    float mean = block_reduce_sum(sum, smem) / (float)dim;

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float d = src[i] - mean;
        vsum += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum(vsum, smem) / (float)dim + eps);

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        dst[i] = (src[i] - mean) * inv_std * w[i] + b[i];
    }
}

static __global__ void add_bias_f32_kernel(float* __restrict__ x, const float* __restrict__ bias, int rows, int dim) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (col < dim && row < rows) {
        x[(int64_t)row * dim + col] += bias[col];
    }
}

static __global__ void add_bias_gelu_f32_kernel(float* __restrict__ x, const float* __restrict__ bias, int rows, int dim) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (col < dim && row < rows) {
        int64_t idx = (int64_t)row * dim + col;
        x[idx] = gelu_exact(x[idx] + bias[col]);
    }
}

static __global__ void add_residual_bias_f32_kernel(
    float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ bias,
    int rows,
    int dim
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (col < dim && row < rows) {
        int64_t idx = (int64_t)row * dim + col;
        x[idx] += delta[idx] + bias[col];
    }
}

static __global__ void prepend_none_f32_kernel(
    const float* __restrict__ none_vec,
    const float* __restrict__ slots,
    float* __restrict__ x_out,
    int k,
    int dim
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (d >= dim || row > k) {
        return;
    }
    x_out[(int64_t)row * dim + d] = (row == 0) ? none_vec[d] : slots[(int64_t)(row - 1) * dim + d];
}

static __global__ void set_mha_f32_kernel(
    const float* __restrict__ qkv,
    float* __restrict__ out,
    int width,
    int num_heads,
    int head_dim
) {
    int lane = threadIdx.x;
    int h = blockIdx.y;
    int q_pos = blockIdx.x;
    if (q_pos >= width || h >= num_heads || lane >= WAVE_SIZE) {
        return;
    }
    int d = num_heads * head_dim;
    float scale = rsqrtf((float)head_dim);
    const float* q_row = qkv + (int64_t)q_pos * (3 * d) + (int64_t)h * head_dim;
    bool has0 = lane < head_dim;
    bool has1 = (lane + 32) < head_dim;
    float q0 = has0 ? (q_row[lane] * scale) : 0.0f;
    float q1 = has1 ? (q_row[lane + 32] * scale) : 0.0f;

    float m_val = -1e30f;
    float l_val = 0.0f;
    float a0 = 0.0f;
    float a1 = 0.0f;
    for (int kp = 0; kp < width; ++kp) {
        const float* k_row = qkv + (int64_t)kp * (3 * d) + d + (int64_t)h * head_dim;
        const float* v_row = qkv + (int64_t)kp * (3 * d) + 2 * d + (int64_t)h * head_dim;
        float dot = (has0 ? (q0 * k_row[lane]) : 0.0f) + (has1 ? (q1 * k_row[lane + 32]) : 0.0f);
        dot = wave_reduce_sum(dot);
        float m_new = fmaxf(m_val, dot);
        float alpha = expf(m_val - m_new);
        float p = expf(dot - m_new);
        if (has0) {
            a0 = a0 * alpha + p * v_row[lane];
        }
        if (has1) {
            a1 = a1 * alpha + p * v_row[lane + 32];
        }
        l_val = l_val * alpha + p;
        m_val = m_new;
    }
    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float* dst = out + (int64_t)q_pos * d + (int64_t)h * head_dim;
    if (has0) {
        dst[lane] = a0 * inv_l;
    }
    if (has1) {
        dst[lane + 32] = a1 * inv_l;
    }
}

static __global__ void combine_prior_shift_f32_kernel(
    const float* __restrict__ none_logit,
    const float* __restrict__ base,
    const float* __restrict__ shift,
    const float* __restrict__ delta_bias,
    float* __restrict__ out,
    int k
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= k) {
        float prior = (i == 0) ? none_logit[0] : base[i - 1];
        out[i] = prior + shift[i] + delta_bias[0];
    }
}

}
