#pragma once
#include "quant_dot.hip"

namespace qwen4_kernels {

__global__ void ple_gate_norm_kernel(
    const float* __restrict__ ple_k,
    const float* __restrict__ ple_v,
    const float* __restrict__ res_hc,
    const float* __restrict__ w_norm_k,
    const float* __restrict__ w_norm_q,
    const float* __restrict__ w_norm_conv,
    float* __restrict__ ple_gated,
    float* __restrict__ ple_normed,
    int n_embd,
    int hc,
    float eps
) {
    __shared__ float smem[8];
    int c = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int hc_dim = hc * n_embd;

    const float* pk = ple_k + (size_t)t * hc_dim + c * n_embd;
    const float* pq = res_hc + (size_t)t * hc_dim + c * n_embd;
    const float* pv = ple_v + (size_t)t * n_embd;
    const float* wk = w_norm_k + c * n_embd;
    const float* wq = w_norm_q + c * n_embd;
    const float* wc = w_norm_conv + c * n_embd;

    float ssk = 0.0f;
    float ssq = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        ssk += pk[i] * pk[i];
        ssq += pq[i] * pq[i];
    }
    float inv_k = rsqrtf(block_sum_n(ssk, smem) / (float)n_embd + eps);
    float inv_q = rsqrtf(block_sum_n(ssq, smem) / (float)n_embd + eps);

    float dot = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        dot += (pk[i] * inv_k * wk[i]) * (pq[i] * inv_q * wq[i]);
    }
    float s = block_sum_n(dot, smem) * rsqrtf((float)n_embd);
    float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    float gate = 1.0f / (1.0f + expf(-(sgn * mag)));

    float* dg = ple_gated + (size_t)t * hc_dim + c * n_embd;
    float* dn = ple_normed + (size_t)t * hc_dim + c * n_embd;
    float ssg = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        float gv = pv[i] * gate;
        dg[i] = gv;
        ssg += gv * gv;
    }
    float inv_g = rsqrtf(block_sum_n(ssg, smem) / (float)n_embd + eps);
    for (int i = tid; i < n_embd; i += 256) {
        dn[i] = dg[i] * inv_g * wc[i];
    }
}

__global__ void ple_dilated_conv_add_kernel(
    const float* __restrict__ ple_normed,
    const float* __restrict__ ple_gated,
    const uint16_t* __restrict__ w_conv_bf16,
    float* __restrict__ conv_hist,
    float* __restrict__ hist_out,
    size_t hist_slot_stride,
    float* __restrict__ res_hc,
    int m_tokens,
    int hc_dim,
    int kern,
    int dil
) {
    int ch = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (ch >= hc_dim) {
        return;
    }
    int hist_len = (kern - 1) * dil;
    float w0 = bf16_to_f32(w_conv_bf16[ch * kern + 0]);
    float w1 = bf16_to_f32(w_conv_bf16[ch * kern + 1]);
    float w2 = bf16_to_f32(w_conv_bf16[ch * kern + 2]);
    float w3 = bf16_to_f32(w_conv_bf16[ch * kern + 3]);

    float h[9];
    for (int i = 0; i < hist_len; ++i) {
        h[i] = conv_hist[(size_t)i * hc_dim + ch];
    }
    for (int t = 0; t < m_tokens; ++t) {
        float cur = ple_normed[(size_t)t * hc_dim + ch];
        float conv = w0 * h[0] + w1 * h[dil] + w2 * h[2 * dil] + w3 * cur;
        float act = conv / (1.0f + expf(-conv));
        res_hc[(size_t)t * hc_dim + ch] += ple_gated[(size_t)t * hc_dim + ch] + act;
        for (int i = 0; i < hist_len - 1; ++i) {
            h[i] = h[i + 1];
        }
        h[hist_len - 1] = cur;
        if (hist_out != nullptr && t + 1 < m_tokens) {
            float* dst = hist_out + (size_t)t * hist_slot_stride;
            for (int i = 0; i < hist_len; ++i) {
                dst[(size_t)i * hc_dim + ch] = h[i];
            }
        }
    }
    for (int i = 0; i < hist_len; ++i) {
        conv_hist[(size_t)i * hc_dim + ch] = h[i];
    }
}

__global__ void gdn_conv_silu_l2norm_kernel(
    const float* __restrict__ qkvz,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ hist_out,
    size_t hist_slot_stride,
    size_t layer_off,
    float* __restrict__ conv_out,
    int m_tokens,
    int n_qkv,
    int qkvz_stride,
    int head_dim,
    int n_qk_heads,
    float eps
) {
    __shared__ float smem[4];
    int head = (int)blockIdx.x;
    int d = (int)threadIdx.x;
    int ch = head * head_dim + d;
    if (ch >= n_qkv) {
        return;
    }
    float w0 = conv_w[ch * 4 + 0];
    float w1 = conv_w[ch * 4 + 1];
    float w2 = conv_w[ch * 4 + 2];
    float w3 = conv_w[ch * 4 + 3];

    float* st = conv_state + layer_off;
    float h0 = st[(size_t)0 * n_qkv + ch];
    float h1 = st[(size_t)1 * n_qkv + ch];
    float h2 = st[(size_t)2 * n_qkv + ch];
    bool is_qk = (head < 2 * n_qk_heads);

    for (int t = 0; t < m_tokens; ++t) {
        float x = qkvz[(size_t)t * qkvz_stride + ch];
        float c = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (hist_out != nullptr && t + 1 < m_tokens) {
            float* dst = hist_out + (size_t)t * hist_slot_stride + layer_off;
            dst[(size_t)0 * n_qkv + ch] = h0;
            dst[(size_t)1 * n_qkv + ch] = h1;
            dst[(size_t)2 * n_qkv + ch] = h2;
        }
        float y = c / (1.0f + expf(-c));
        if (is_qk) {
            float ss = warp_sum_32(y * y);
            int wid = d >> 5;
            int lane = d & 31;
            if (lane == 0) {
                smem[wid] = ss;
            }
            __syncthreads();
            float tot = smem[0] + smem[1] + smem[2] + smem[3];
            __syncthreads();
            y *= rsqrtf(tot + eps);
        }
        conv_out[(size_t)t * n_qkv + ch] = y;
    }
    st[(size_t)0 * n_qkv + ch] = h0;
    st[(size_t)1 * n_qkv + ch] = h1;
    st[(size_t)2 * n_qkv + ch] = h2;
}

__global__ void gdn_recurrent_step_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ ba,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_a,
    float* __restrict__ ssm_state,
    float* __restrict__ hist_out,
    size_t hist_slot_stride,
    size_t layer_off,
    float* __restrict__ gdn_out,
    int m_tokens,
    int n_qkv,
    int n_k_heads,
    int n_v_heads,
    int s_dim
) {
    int h = (int)blockIdx.x;
    int col_tile = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col_in_warp = lane >> 3;
    int lane_in_col = lane & 7;
    int col = col_tile * 16 + wid * 4 + col_in_warp;

    int qk_h = h % n_k_heads;
    float dt_b = ssm_dt[h];
    float a_val = ssm_a[h];
    float inv_sqrt_s = rsqrtf((float)s_dim);

    size_t col_off = ((size_t)h * s_dim + col) * s_dim;
    float* st_col = ssm_state + layer_off + col_off;
    float s_reg[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_reg[r] = st_col[r * 8 + lane_in_col];
    }

    int q_off = qk_h * s_dim;
    int k_off = n_k_heads * s_dim + qk_h * s_dim;
    int v_off = 2 * n_k_heads * s_dim + h * s_dim;

    for (int t = 0; t < m_tokens; ++t) {
        const float* base = conv_out + (size_t)t * n_qkv;
        const float* qt = base + q_off;
        const float* kt = base + k_off;
        float v_col = base[v_off + col];

        float beta_raw = ba[(size_t)t * (2 * n_v_heads) + h];
        float alpha_raw = ba[(size_t)t * (2 * n_v_heads) + n_v_heads + h];
        float beta = 1.0f / (1.0f + expf(-beta_raw));
        float ab = alpha_raw + dt_b;
        float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
        float g_val = expf(sp * a_val);

        float k_reg[16];
        float q_reg[16];
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            int i = r * 8 + lane_in_col;
            k_reg[r] = kt[i];
            q_reg[r] = qt[i];
            kv += s_reg[r] * k_reg[r];
        }
        kv += __shfl_xor(kv, 4, 8);
        kv += __shfl_xor(kv, 2, 8);
        kv += __shfl_xor(kv, 1, 8);

        float delta = (v_col - g_val * kv) * beta;
        float attn = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_reg[r] = g_val * s_reg[r] + k_reg[r] * delta;
            attn += s_reg[r] * q_reg[r];
        }
        attn += __shfl_xor(attn, 4, 8);
        attn += __shfl_xor(attn, 2, 8);
        attn += __shfl_xor(attn, 1, 8);

        if (lane_in_col == 0) {
            gdn_out[((size_t)t * n_v_heads + h) * s_dim + col] = attn * inv_sqrt_s;
        }
        if (hist_out != nullptr && t + 1 < m_tokens) {
            float* dst = hist_out + (size_t)t * hist_slot_stride + layer_off + col_off;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                dst[r * 8 + lane_in_col] = s_reg[r];
            }
        }
    }

#pragma unroll
    for (int r = 0; r < 16; ++r) {
        st_col[r * 8 + lane_in_col] = s_reg[r];
    }
}

__global__ void gdn_norm_gate_q8_kernel(
    const float* __restrict__ gdn_out,
    const float* __restrict__ qkvz,
    const float* __restrict__ ssm_norm,
    float* __restrict__ out_f32,
    BlockQ8_16* __restrict__ out_q8,
    int n_v_heads,
    int s_dim,
    int n_qkv,
    int qkvz_stride,
    float eps
) {
    __shared__ float smem[4];
    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int d = (int)threadIdx.x;

    int off = ((size_t)t * n_v_heads + h) * s_dim + d;
    float y = gdn_out[off];
    float z = qkvz[(size_t)t * qkvz_stride + n_qkv + h * s_dim + d];

    float ss = warp_sum_32(y * y);
    int wid = d >> 5;
    int lane = d & 31;
    if (lane == 0) {
        smem[wid] = ss;
    }
    __syncthreads();
    float inv = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / (float)s_dim + eps);
    __syncthreads();

    float val = (y * inv * ssm_norm[d]) / (1.0f + expf(-z));
    out_f32[off] = val;
    quantize_block16_halfwarp(val, out_q8 + (off >> 4), d & 15);
}

__global__ void full_attn_qknorm_rope_kv_kernel(
    float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ w_qnorm,
    const float* __restrict__ w_knorm,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos,
    int fixed_pos,
    int n_head,
    int n_head_kv,
    int head_dim,
    int rope_dim,
    float eps
) {
    __shared__ float smem[8];
    __shared__ float s_buf[256];
    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int d = (int)threadIdx.x;
    int pos = (d_pos != nullptr) ? (*d_pos + t) : (fixed_pos + t);
    int half_r = rope_dim >> 1;

    if (h < n_head) {
        float* qp = q_full + (size_t)t * (n_head * 2 * head_dim) + h * (2 * head_dim);
        float x = qp[d];
        float inv = rsqrtf(block_sum_n(x * x, smem) / (float)head_dim + eps);
        float nx = x * inv * w_qnorm[d];
        s_buf[d] = nx;
        __syncthreads();
        if (d < half_r) {
            float c = rope_cos[(size_t)pos * half_r + d];
            float s = rope_sin[(size_t)pos * half_r + d];
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            qp[d] = x0 * c - x1 * s;
            qp[d + half_r] = x0 * s + x1 * c;
        } else if (d >= rope_dim) {
            qp[d] = nx;
        }
    } else {
        int kh = h - n_head;
        const float* kp = k_in + (size_t)t * (n_head_kv * head_dim) + kh * head_dim;
        const float* vp = v_in + (size_t)t * (n_head_kv * head_dim) + kh * head_dim;
        float x = kp[d];
        float inv = rsqrtf(block_sum_n(x * x, smem) / (float)head_dim + eps);
        float nx = x * inv * w_knorm[d];
        s_buf[d] = nx;
        __syncthreads();
        float rk = nx;
        if (d < half_r) {
            float c = rope_cos[(size_t)pos * half_r + d];
            float s = rope_sin[(size_t)pos * half_r + d];
            rk = s_buf[d] * c - s_buf[d + half_r] * s;
        } else if (d < rope_dim) {
            int j = d - half_r;
            float c = rope_cos[(size_t)pos * half_r + j];
            float s = rope_sin[(size_t)pos * half_r + j];
            rk = s_buf[j] * s + s_buf[d] * c;
        }
        size_t kv_off = ((size_t)pos * n_head_kv + kh) * head_dim + d;
        k_cache[kv_off] = __float2half(rk);
        v_cache[kv_off] = __float2half(vp[d]);
    }
}

__global__ void full_attn_gqa_gate_q8_kernel(
    const float* __restrict__ q_full,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out_f32,
    BlockQ8_16* __restrict__ out_q8,
    const int32_t* __restrict__ d_pos,
    int fixed_pos,
    int n_head,
    int n_head_kv,
    int head_dim
) {
    __shared__ float s_acc[8][256];
    __shared__ float s_m[8];
    __shared__ float s_l[8];

    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int pos = (d_pos != nullptr) ? (*d_pos + t) : (fixed_pos + t);
    int gqa_ratio = n_head / n_head_kv;
    int kh = h / gqa_ratio;
    float scale = rsqrtf((float)head_dim);

    const float* qh = q_full + (size_t)t * (n_head * 2 * head_dim) + h * (2 * head_dim);
    float q0[4], q1[4], acc0[4], acc1[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = k * 64 + lane * 2;
        q0[k] = qh[idx];
        q1[k] = qh[idx + 1];
        acc0[k] = 0.0f;
        acc1[k] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int p = wid; p <= pos; p += 8) {
        size_t kv_base = ((size_t)p * n_head_kv + kh) * head_dim;
        const __half2* kh2 = (const __half2*)(k_cache + kv_base);
        const __half2* vh2 = (const __half2*)(v_cache + kv_base);
        float dot = 0.0f;
        float v0[4], v1[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int h2 = k * 32 + lane;
            float2 kf = __half22float2(kh2[h2]);
            float2 vf = __half22float2(vh2[h2]);
            dot += q0[k] * kf.x + q1[k] * kf.y;
            v0[k] = vf.x;
            v1[k] = vf.y;
        }
        float score = warp_sum_32(dot) * scale;
        float m_new = fmaxf(m_i, score);
        float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        float w = expf(score - m_new);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc0[k] = acc0[k] * alpha + w * v0[k];
            acc1[k] = acc1[k] * alpha + w * v1[k];
        }
        l_i = l_i * alpha + w;
        m_i = m_new;
    }

    if (lane == 0) {
        s_m[wid] = m_i;
        s_l[wid] = l_i;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = k * 64 + lane * 2;
        s_acc[wid][idx] = acc0[k];
        s_acc[wid][idx + 1] = acc1[k];
    }
    __syncthreads();

    float m_all = -1e30f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            m_all = fmaxf(m_all, s_m[w]);
        }
    }
    float acc_tot = 0.0f;
    float l_tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            float sc = expf(s_m[w] - m_all);
            acc_tot += s_acc[w][tid] * sc;
            l_tot += s_l[w] * sc;
        }
    }
    float gv = qh[head_dim + tid];
    float val = (l_tot > 0.0f ? (acc_tot / l_tot) : 0.0f) / (1.0f + expf(-gv));
    size_t out_off = ((size_t)t * n_head + h) * head_dim + tid;
    out_f32[out_off] = val;
    quantize_block16_halfwarp(val, out_q8 + (out_off >> 4), tid & 15);
}

}
