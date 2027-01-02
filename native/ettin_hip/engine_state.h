#pragma once
#include "ettin_hip.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct DevLayerWeights {
    float* attn_norm = nullptr;
    __half* wqkv = nullptr;
    __half* wo = nullptr;
    float* mlp_norm = nullptr;
    __half* wi = nullptr;
    __half* wo_mlp = nullptr;
};

struct DevSetLayerWeights {
    float* norm1_w = nullptr;
    float* norm1_b = nullptr;
    float* in_proj_w = nullptr;
    float* in_proj_b = nullptr;
    float* out_proj_w = nullptr;
    float* out_proj_b = nullptr;
    float* norm2_w = nullptr;
    float* norm2_b = nullptr;
    float* lin1_w = nullptr;
    float* lin1_b = nullptr;
    float* lin2_w = nullptr;
    float* lin2_b = nullptr;
};

struct GraphEntry {
    hipGraphExec_t exec = nullptr;
    uint64_t lru = 0;
};

struct EttinHipEngine {
    static constexpr size_t MAX_GRAPH_CACHE = 32;
    static constexpr int MAX_SET_WIDTH = 257;
    static constexpr int MAX_SET_QUERIES = 64;
    static constexpr int MAX_HIDDEN_SIZE = 2048;

    EttinConfig cfg{};
    hipStream_t stream = nullptr;
    rocblas_handle blas = nullptr;
    void* blas_ws = nullptr;
    size_t blas_ws_bytes = 0;

    std::vector<void*> owned_allocs;
    uint64_t vram_weights_bytes = 0;
    uint64_t vram_workspace_bytes = 0;
    char device_name[128]{};
    char arch_name[64]{};

    __half* tok_embeddings = nullptr;
    float* emb_norm = nullptr;
    float* final_norm = nullptr;
    float* cos_tbl = nullptr;
    float* sin_tbl = nullptr;
    std::vector<DevLayerWeights> layers;

    float* dense_w = nullptr;
    float* norm_w = nullptr;
    float* norm_b = nullptr;
    float* base_out_w = nullptr;
    float* base_out_b = nullptr;
    float* proj_w = nullptr;
    float* proj_b = nullptr;
    float* none_vec = nullptr;
    float* none_logit = nullptr;
    std::vector<DevSetLayerWeights> set_layers;
    float* delta_w = nullptr;
    float* delta_b = nullptr;

    int32_t* d_ids = nullptr;
    int32_t* d_lens = nullptr;
    int32_t* d_restore = nullptr;
    __half* d_x = nullptr;
    __half* d_norm = nullptr;
    __half* d_scratch_a = nullptr;
    __half* d_scratch_b = nullptr;
    __half* d_qkv = nullptr;
    __half* d_q = nullptr;
    __half* d_k = nullptr;
    __half* d_v = nullptr;
    __half* d_attn_out = nullptr;
    __half* d_proj_out = nullptr;
    __half* d_wi_out = nullptr;
    __half* d_mlp_act = nullptr;
    __half* d_mlp_proj_out = nullptr;
    __half* d_cls_x = nullptr;
    float* d_chunk_pooled = nullptr;
    float* d_full_final = nullptr;
    float* d_all_pooled = nullptr;
    float* d_ordered_pooled = nullptr;

    float* d_dense_out = nullptr;
    float* d_vec = nullptr;
    float* d_base = nullptr;
    float* d_slots = nullptr;
    float* d_set_x = nullptr;
    float* d_set_xn = nullptr;
    float* d_set_qkv = nullptr;
    float* d_set_mha = nullptr;
    float* d_set_proj = nullptr;
    float* d_set_ff1 = nullptr;
    float* d_set_shift = nullptr;
    float* d_set_logits = nullptr;

    std::unordered_set<uint64_t> warmed_shapes;
    std::unordered_map<uint64_t, GraphEntry> graph_cache;
    uint64_t graph_tick = 0;

    ~EttinHipEngine() {
        for (auto& kv : graph_cache) {
            if (kv.second.exec) {
                (void)hipGraphExecDestroy(kv.second.exec);
            }
        }
        if (blas) {
            (void)rocblas_destroy_handle(blas);
        }
        if (stream) {
            (void)hipStreamDestroy(stream);
        }
        for (void* p : owned_allocs) {
            (void)hipFree(p);
        }
    }

    template <typename T>
    bool alloc_dev(T** out, size_t count, bool is_weight, std::string& err) {
        size_t bytes = count * sizeof(T);
        void* ptr = nullptr;
        hipError_t st = hipMalloc(&ptr, bytes > 0 ? bytes : 16);
        if (st != hipSuccess) {
            err = std::string("hipMalloc failed: ") + hipGetErrorString(st);
            return false;
        }
        owned_allocs.push_back(ptr);
        if (is_weight) {
            vram_weights_bytes += bytes;
        } else {
            vram_workspace_bytes += bytes;
        }
        *out = static_cast<T*>(ptr);
        return true;
    }

    bool upload_f32(float** out, const float* src, size_t count, std::string& err) {
        if (!src) {
            err = "null f32 weight pointer";
            return false;
        }
        if (!alloc_dev(out, count, true, err)) {
            return false;
        }
        hipError_t st = hipMemcpy(*out, src, count * sizeof(float), hipMemcpyHostToDevice);
        if (st != hipSuccess) {
            err = std::string("hipMemcpy f32 failed: ") + hipGetErrorString(st);
            return false;
        }
        return true;
    }

    bool gemm_f16(const __half* a, const __half* w, __half* c, int m, int n, int k, std::string& err) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        rocblas_status st = rocblas_gemm_ex(
            blas,
            rocblas_operation_none,
            rocblas_operation_none,
            n, m, k,
            &alpha,
            w, rocblas_datatype_f16_r, n,
            a, rocblas_datatype_f16_r, k,
            &beta,
            c, rocblas_datatype_f16_r, n,
            c, rocblas_datatype_f16_r, n,
            rocblas_datatype_f32_r,
            rocblas_gemm_algo_standard,
            0, 0
        );
        if (st != rocblas_status_success) {
            err = "rocblas_gemm_ex failed: " + std::to_string((int)st);
            return false;
        }
        return true;
    }

    bool gemm_f32(const float* a, const float* w, float* c, int m, int n, int k, std::string& err) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        rocblas_status st = rocblas_sgemm(
            blas,
            rocblas_operation_transpose,
            rocblas_operation_none,
            n, m, k,
            &alpha,
            w, k,
            a, k,
            &beta,
            c, n
        );
        if (st != rocblas_status_success) {
            err = "rocblas_sgemm failed: " + std::to_string((int)st);
            return false;
        }
        return true;
    }

    bool upload_f16(__half** out, const float* src, size_t count, float* staging, size_t staging_cap, std::string& err);
    bool upload_f16_transposed(__half** out, const float* src, int rows_n, int cols_k, float* staging, size_t staging_cap, std::string& err);
    bool upload_f32_async(float** out, const float* src, size_t count, std::string& err);
    bool enqueue_encoder_chunk(int batch, int seq_len, std::string& err);
    bool run_encoder_chunk(const EttinChunkDesc& chunk, int dst_offset, std::string& err);
    bool run_set_head(const int32_t* restore_idx, int total_pairs, const int32_t* query_sizes, int num_queries, float* out_logits, int out_logits_cap, std::string& err);
};

static inline void write_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) {
        return;
    }
    size_t n = std::min(cap - 1, msg.size());
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

#define ETTIN_LAUNCH(err_out, label, kernel, grid, block, shmem, strm, ...) \
    do { \
        (void)hipGetLastError(); \
        hipLaunchKernelGGL(kernel, grid, block, shmem, strm, __VA_ARGS__); \
        hipError_t _ettin_launch_st = hipGetLastError(); \
        if (_ettin_launch_st != hipSuccess) { \
            (err_out) = std::string(label " launch failed: ") + hipGetErrorString(_ettin_launch_st); \
            return false; \
        } \
    } while (0)
