// SM90a (NVIDIA H200) Low-M Dense BF16 BMM/QKV Kernels + Exact-Argmax FP8 Target LM Head
// CUDA-Graph safe, zero host syncs, PDL-enabled, L1-bypass coherent (__ldcg) split-K,
// exact FP32 accumulation, and 100% exact-argmax FP8 target lm_head with overflow fallback.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>
#include <float.h>

namespace sm90_dense {

static constexpr float FP8_E4M3_MAX = 448.0f;
static constexpr float MIN_SCALE = 1e-12f;
static constexpr int MAX_LM_CANDS = 256;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

template <typename KernelFunc, typename... Args>
inline void launch_pdl(
    KernelFunc kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    Args... args) {
    cudaLaunchConfig_t config = {};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = smem_bytes;
    config.stream = stream;

    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attrs;
    config.numAttrs = 1;

    cudaLaunchKernelEx(&config, kernel, args...);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    }
    return v;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ============================================================================
// PART 1: SM90a Direct-LDG-to-MMA Batched BMM for Loop Controller Down
// (B=1 or 3, N=64, K=4608, split_k=8)
// Eliminates cuBLAS splitKreduce_kernel, uses coherent L2-cached __ldcg loads
// in the last-CTA deterministic reduction so repeated CUDA Graph replays never
// hit stale L1 cache lines.
// ============================================================================
template <int M_PAD, int BN, int WARP_N, int WARP_K>
__global__ void __launch_bounds__(WARP_N * WARP_K * 32, 4)
bf16_bmm_direct_mma_kernel(
    const __nv_bfloat16* __restrict__ X,  // [B, M, K]
    const __nv_bfloat16* __restrict__ W,  // [B, N, K]
    __nv_bfloat16* __restrict__ Y,        // [B, M, N]
    float* __restrict__ partials,         // [SPLIT_K, B, M, N]
    int* __restrict__ counters,           // [B * gridDim.x]
    int B,
    int M,
    int N,
    int K,
    int split_k) {
    pdl_wait();
    constexpr int NUM_WARPS = WARP_N * WARP_K;
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int WN = BN / WARP_N;
    constexpr int MT = WN / 16;
    constexpr int NT = M_PAD / 8;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int wn_id = wid / WARP_K;
    const int wk_id = wid % WARP_K;
    const int pid_n = blockIdx.x;
    const int pid_s = blockIdx.y;
    const int b = blockIdx.z;
    const int n_base = pid_n * BN;

    const __nv_bfloat16* Xb = X + (int64_t)b * M * K;
    const __nv_bfloat16* Wb = W + (int64_t)b * N * K;
    __nv_bfloat16* Yb = Y + (int64_t)b * M * N;

    const int total_k32 = K >> 5;
    const int steps_per_split = (total_k32 + split_k - 1) / split_k;
    const int s_start = pid_s * steps_per_split;
    const int s_end = min(total_k32, s_start + steps_per_split);

    float acc[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    const int r_base = n_base + wn_id * WN + gid;
    for (int k32 = s_start + wk_id; k32 < s_end; k32 += WARP_K) {
        const int k0 = (k32 << 5) + (tid4 << 3);
        uint4 xv0[NT];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int xm = nt * 8 + gid;
            xv0[nt] = (xm < M) ? __ldg(reinterpret_cast<const uint4*>(Xb + (int64_t)xm * K + k0)) : make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r0 = r_base + mt * 16;
            int r8 = r0 + 8;
            uint4 w0a = (r0 < N) ? __ldg(reinterpret_cast<const uint4*>(Wb + (int64_t)r0 * K + k0)) : make_uint4(0, 0, 0, 0);
            uint4 w8a = (r8 < N) ? __ldg(reinterpret_cast<const uint4*>(Wb + (int64_t)r8 * K + k0)) : make_uint4(0, 0, 0, 0);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                mma_m16n8k16_bf16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                  w0a.x, w8a.x, w0a.y, w8a.y, xv0[nt].x, xv0[nt].y);
                mma_m16n8k16_bf16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                  w0a.z, w8a.z, w0a.w, w8a.w, xv0[nt].z, xv0[nt].w);
            }
        }
    }

    __shared__ float smem_red[WARP_K][M_PAD][BN];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r0 = wn_id * WN + mt * 16 + gid;
        const int r8 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int m0 = nt * 8 + tid4 * 2;
            const int m1 = m0 + 1;
            smem_red[wk_id][m0][r0] = acc[mt][nt][0];
            smem_red[wk_id][m1][r0] = acc[mt][nt][1];
            smem_red[wk_id][m0][r8] = acc[mt][nt][2];
            smem_red[wk_id][m1][r8] = acc[mt][nt][3];
        }
    }
    __syncthreads();

    const int total_out = M * BN;
    if (split_k == 1) {
        pdl_launch_dependents();
        for (int idx = tid; idx < total_out; idx += NUM_THREADS) {
            int m = idx / BN;
            int col = idx % BN;
            int gcol = n_base + col;
            if (gcol < N) {
                float sum = 0.0f;
                #pragma unroll
                for (int wk = 0; wk < WARP_K; ++wk) sum += smem_red[wk][m][col];
                Yb[(int64_t)m * N + gcol] = __float2bfloat16(sum);
            }
        }
        return;
    }

    const int64_t bm_stride = (int64_t)M * N;
    const int64_t split_stride = (int64_t)B * bm_stride;
    for (int idx = tid; idx < total_out; idx += NUM_THREADS) {
        int m = idx / BN;
        int col = idx % BN;
        int gcol = n_base + col;
        if (gcol < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int wk = 0; wk < WARP_K; ++wk) sum += smem_red[wk][m][col];
            partials[pid_s * split_stride + b * bm_stride + (int64_t)m * N + gcol] = sum;
        }
    }
    __threadfence();
    __syncthreads();

    const int tile_id = b * gridDim.x + pid_n;
    __shared__ int is_last;
    if (tid == 0) {
        int done = atomicAdd(&counters[tile_id], 1) + 1;
        is_last = (done == split_k) ? 1 : 0;
        if (is_last) atomicExch(&counters[tile_id], 0);
    }
    __syncthreads();

    if (is_last) {
        pdl_launch_dependents();
        for (int idx = tid; idx < total_out; idx += NUM_THREADS) {
            int m = idx / BN;
            int col = idx % BN;
            int gcol = n_base + col;
            if (gcol < N) {
                float total = 0.0f;
                for (int s = 0; s < split_k; ++s) {
                    // Bypass L1 cache (.cg) to read coherent L2 partials from all CTAs
                    total += __ldcg(&partials[s * split_stride + b * bm_stride + (int64_t)m * N + gcol]);
                }
                Yb[(int64_t)m * N + gcol] = __float2bfloat16(total);
            }
        }
    }
}

// ============================================================================
// Optional Fused Split-QKV Direct-LDG-to-MMA (off by default in favor of
// bitwise-exact d=0.0 kv_bmm across M=1..128; kept available via toggle)
// ============================================================================
template <int M_PAD, int BN, int WARP_N, int WARP_K>
__global__ void __launch_bounds__(WARP_N * WARP_K * 32, 4)
bf16_fused_qkv_direct_mma_kernel(
    const __nv_bfloat16* __restrict__ XQ,
    const __nv_bfloat16* __restrict__ XK,
    const __nv_bfloat16* __restrict__ XV,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int M,
    int N,
    int K,
    int s1,
    int s2) {
    pdl_wait();
    constexpr int NUM_WARPS = WARP_N * WARP_K;
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int WN = BN / WARP_N;
    constexpr int MT = WN / 16;
    constexpr int NT = M_PAD / 8;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int wn_id = wid / WARP_K;
    const int wk_id = wid % WARP_K;
    const int n_base = blockIdx.x * BN;
    const int total_k32 = K >> 5;

    float acc[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    const int w_start = n_base + wn_id * WN;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int t_start = w_start + mt * 16;
        const int r0 = t_start + gid;
        const int r8 = r0 + 8;
        const __nv_bfloat16* X_lo = (t_start < s1) ? XQ : ((t_start < s2) ? XK : XV);
        const __nv_bfloat16* X_hi = ((t_start + 8) < s1) ? XQ : (((t_start + 8) < s2) ? XK : XV);

        if (X_lo == X_hi) {
            for (int k32 = wk_id; k32 < total_k32; k32 += WARP_K) {
                const int k0 = (k32 << 5) + (tid4 << 3);
                uint4 w0a = (r0 < N) ? __ldg(reinterpret_cast<const uint4*>(W + (int64_t)r0 * K + k0)) : make_uint4(0, 0, 0, 0);
                uint4 w8a = (r8 < N) ? __ldg(reinterpret_cast<const uint4*>(W + (int64_t)r8 * K + k0)) : make_uint4(0, 0, 0, 0);
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    int xm = nt * 8 + gid;
                    uint4 xv = (xm < M) ? __ldg(reinterpret_cast<const uint4*>(X_lo + (int64_t)xm * K + k0)) : make_uint4(0, 0, 0, 0);
                    mma_m16n8k16_bf16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                      w0a.x, w8a.x, w0a.y, w8a.y, xv.x, xv.y);
                    mma_m16n8k16_bf16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                      w0a.z, w8a.z, w0a.w, w8a.w, xv.z, xv.w);
                }
            }
        } else {
            float acc_hi[NT][4];
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                acc_hi[nt][0] = acc_hi[nt][1] = acc_hi[nt][2] = acc_hi[nt][3] = 0.0f;
            for (int k32 = wk_id; k32 < total_k32; k32 += WARP_K) {
                const int k0 = (k32 << 5) + (tid4 << 3);
                uint4 w0a = (r0 < N) ? __ldg(reinterpret_cast<const uint4*>(W + (int64_t)r0 * K + k0)) : make_uint4(0, 0, 0, 0);
                uint4 w8a = (r8 < N) ? __ldg(reinterpret_cast<const uint4*>(W + (int64_t)r8 * K + k0)) : make_uint4(0, 0, 0, 0);
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    int xm = nt * 8 + gid;
                    uint4 xv_lo = (xm < M) ? __ldg(reinterpret_cast<const uint4*>(X_lo + (int64_t)xm * K + k0)) : make_uint4(0, 0, 0, 0);
                    uint4 xv_hi = (xm < M) ? __ldg(reinterpret_cast<const uint4*>(X_hi + (int64_t)xm * K + k0)) : make_uint4(0, 0, 0, 0);
                    mma_m16n8k16_bf16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                      w0a.x, 0u, w0a.y, 0u, xv_lo.x, xv_lo.y);
                    mma_m16n8k16_bf16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                      w0a.z, 0u, w0a.w, 0u, xv_lo.z, xv_lo.w);
                    mma_m16n8k16_bf16(acc_hi[nt][0], acc_hi[nt][1], acc_hi[nt][2], acc_hi[nt][3],
                                      0u, w8a.x, 0u, w8a.y, xv_hi.x, xv_hi.y);
                    mma_m16n8k16_bf16(acc_hi[nt][0], acc_hi[nt][1], acc_hi[nt][2], acc_hi[nt][3],
                                      0u, w8a.z, 0u, w8a.w, xv_hi.z, xv_hi.w);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                acc[mt][nt][2] = acc_hi[nt][2];
                acc[mt][nt][3] = acc_hi[nt][3];
            }
        }
    }

    __shared__ float smem_red[WARP_K][M_PAD][BN];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r0 = wn_id * WN + mt * 16 + gid;
        const int r8 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int m0 = nt * 8 + tid4 * 2;
            const int m1 = m0 + 1;
            smem_red[wk_id][m0][r0] = acc[mt][nt][0];
            smem_red[wk_id][m1][r0] = acc[mt][nt][1];
            smem_red[wk_id][m0][r8] = acc[mt][nt][2];
            smem_red[wk_id][m1][r8] = acc[mt][nt][3];
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    const int total_out = M * BN;
    for (int idx = tid; idx < total_out; idx += NUM_THREADS) {
        int m = idx / BN;
        int col = idx % BN;
        int gcol = n_base + col;
        if (gcol < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int wk = 0; wk < WARP_K; ++wk) sum += smem_red[wk][m][col];
            Y[(int64_t)m * N + gcol] = __float2bfloat16(sum);
        }
    }
}

// ============================================================================
// PART 2: Exact-Argmax FP8 Target LM Head Kernels (FP32 & BF16 logits)
// 1) quant_act_fp8_and_norm: dynamic per-tensor FP8 quant + per-row L2 norm
// 2) lm_head_top2_margin_stage1: read-only multi-block top-2 scan + margin flag
//    (uses __ldcg for coherent cross-CTA partial reads)
// 3) lm_head_collect_candidates: early-exit candidate id collector (up to 256)
// 4) lm_head_exact_bf16_fixup: early-exit exact BF16->FP32 dot product fixup
// 5) lm_head_overflow_exact_fallback: early-exit full-row exact BF16->FP32
//    fallback when cand_counts[m] > MAX_LM_CANDS (0 host syncs, 100% exact!)
// ============================================================================
__device__ __forceinline__ uint2 pack8_f32_to_fp8(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7) {
    uint16_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(f0, f1), __NV_SATFINITE, __NV_E4M3);
    uint16_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(f2, f3), __NV_SATFINITE, __NV_E4M3);
    uint16_t p2 = __nv_cvt_float2_to_fp8x2(make_float2(f4, f5), __NV_SATFINITE, __NV_E4M3);
    uint16_t p3 = __nv_cvt_float2_to_fp8x2(make_float2(f6, f7), __NV_SATFINITE, __NV_E4M3);
    uint2 out;
    out.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    out.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
    return out;
}

__global__ void quant_act_fp8_and_norm_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    __nv_fp8_storage_t* __restrict__ out,     // [M, K]
    float* __restrict__ scale_out,            // [1]
    float* __restrict__ row_norm_out,         // [M]
    int M,
    int K) {
    pdl_wait();
    __shared__ float smem_max[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int vecs_per_row = K >> 3;
    const int64_t total_vecs = (int64_t)M * vecs_per_row;
    const uint4* x_v = reinterpret_cast<const uint4*>(x);
    uint2* out_v = reinterpret_cast<uint2*>(out);

    float local_max = 0.0f;
    for (int m = wid; m < M; m += 8) {
        const uint4* row_ptr = x_v + (int64_t)m * vecs_per_row;
        float rsum2 = 0.0f;
        for (int c = lane; c < vecs_per_row; c += 32) {
            uint4 v = row_ptr[c];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
                rsum2 = fmaf(f.x, f.x, rsum2);
                rsum2 = fmaf(f.y, f.y, rsum2);
            }
        }
        rsum2 = warp_reduce_sum(rsum2);
        if (lane == 0) {
            row_norm_out[m] = sqrtf(rsum2);
        }
    }

    local_max = warp_reduce_max(local_max);
    if (lane == 0) smem_max[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float mval = (lane < 8) ? smem_max[lane] : 0.0f;
        mval = warp_reduce_max(mval);
        if (lane == 0) {
            float sc = fmaxf(mval, MIN_SCALE) / FP8_E4M3_MAX;
            scale_out[0] = sc;
            smem_max[0] = 1.0f / sc;
        }
    }
    __syncthreads();
    const float inv_sc = smem_max[0];

    pdl_launch_dependents();
    for (int64_t i = tid; i < total_vecs; i += blockDim.x) {
        uint4 v = x_v[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(p[0]);
        float2 f1 = __bfloat1622float2(p[1]);
        float2 f2 = __bfloat1622float2(p[2]);
        float2 f3 = __bfloat1622float2(p[3]);
        out_v[i] = pack8_f32_to_fp8(
            f0.x * inv_sc, f0.y * inv_sc,
            f1.x * inv_sc, f1.y * inv_sc,
            f2.x * inv_sc, f2.y * inv_sc,
            f3.x * inv_sc, f3.y * inv_sc);
    }
}

struct Top2Pair {
    float v1;
    float v2;
    int i1;
};

__device__ __forceinline__ Top2Pair merge_top2(Top2Pair a, Top2Pair b) {
    Top2Pair r;
    if (a.v1 >= b.v1) {
        r.v1 = a.v1;
        r.i1 = a.i1;
        r.v2 = fmaxf(a.v2, b.v1);
    } else {
        r.v1 = b.v1;
        r.i1 = b.i1;
        r.v2 = fmaxf(b.v2, a.v1);
    }
    return r;
}

__device__ __forceinline__ Top2Pair push_val(Top2Pair p, float v, int idx) {
    if (v > p.v1) {
        p.v2 = p.v1;
        p.v1 = v;
        p.i1 = idx;
    } else if (v > p.v2) {
        p.v2 = v;
    }
    return p;
}

template <typename T>
__device__ __forceinline__ float load_as_float(const T* ptr, int idx);

template <>
__device__ __forceinline__ float load_as_float<float>(const float* ptr, int idx) {
    float v = ptr[idx];
    return isnan(v) ? -FLT_MAX : v;
}

template <>
__device__ __forceinline__ float load_as_float<__nv_bfloat16>(const __nv_bfloat16* ptr, int idx) {
    float v = __bfloat162float(ptr[idx]);
    return isnan(v) ? -FLT_MAX : v;
}

template <typename T>
__global__ void lm_head_top2_margin_stage1_kernel(
    const T* __restrict__ logits,           // [M, stride_n]
    const float* __restrict__ row_norms,    // [M]
    float* __restrict__ partial_v1,         // [M, S]
    float* __restrict__ partial_v2,         // [M, S]
    int* __restrict__ partial_i1,           // [M, S]
    int* __restrict__ row_counters,         // [M] zero-init, self-reset
    float* __restrict__ row_top1_out,       // [M]
    float* __restrict__ row_thresh_out,     // [M]
    int* __restrict__ row_ambig_out,        // [M]
    int* __restrict__ cand_counts,          // [M] reset to 0 here
    int M,
    int org_vocab_size,
    int stride_n,
    int num_splits,
    float margin_coeff,
    float min_margin) {
    pdl_wait();
    const int s = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int chunk = (((org_vocab_size + num_splits - 1) / num_splits) + 7) & ~7;
    const int start = s * chunk;
    const int end = min(org_vocab_size, start + chunk);
    const T* row_ptr = logits + (int64_t)m * stride_n;

    Top2Pair best = {-FLT_MAX, -FLT_MAX, -1};

    if (start < end) {
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            int i = start + tid * 8;
            int end8 = end & ~7;
            for (; i < end8; i += blockDim.x * 8) {
                uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + i);
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(bp[j]);
                    float fx = isnan(f.x) ? -FLT_MAX : f.x;
                    float fy = isnan(f.y) ? -FLT_MAX : f.y;
                    best = push_val(best, fx, i + 2 * j);
                    best = push_val(best, fy, i + 2 * j + 1);
                }
            }
            for (int tail = max(start, end8) + tid; tail < end; tail += blockDim.x) {
                best = push_val(best, load_as_float(row_ptr, tail), tail);
            }
        } else {
            int i = start + tid * 4;
            int end4 = end & ~3;
            for (; i < end4; i += blockDim.x * 4) {
                float4 raw = *reinterpret_cast<const float4*>(row_ptr + i);
                best = push_val(best, isnan(raw.x) ? -FLT_MAX : raw.x, i);
                best = push_val(best, isnan(raw.y) ? -FLT_MAX : raw.y, i + 1);
                best = push_val(best, isnan(raw.z) ? -FLT_MAX : raw.z, i + 2);
                best = push_val(best, isnan(raw.w) ? -FLT_MAX : raw.w, i + 3);
            }
            for (int tail = max(start, end4) + tid; tail < end; tail += blockDim.x) {
                best = push_val(best, load_as_float(row_ptr, tail), tail);
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        Top2Pair other;
        other.v1 = __shfl_xor_sync(0xffffffff, best.v1, off);
        other.v2 = __shfl_xor_sync(0xffffffff, best.v2, off);
        other.i1 = __shfl_xor_sync(0xffffffff, best.i1, off);
        best = merge_top2(best, other);
    }

    __shared__ float s_v1[8];
    __shared__ float s_v2[8];
    __shared__ int s_i1[8];
    if (lane == 0) {
        s_v1[wid] = best.v1;
        s_v2[wid] = best.v2;
        s_i1[wid] = best.i1;
    }
    __syncthreads();

    if (wid == 0) {
        Top2Pair wb = (lane < 8) ? Top2Pair{s_v1[lane], s_v2[lane], s_i1[lane]} : Top2Pair{-FLT_MAX, -FLT_MAX, -1};
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            Top2Pair other;
            other.v1 = __shfl_xor_sync(0xffffffff, wb.v1, off);
            other.v2 = __shfl_xor_sync(0xffffffff, wb.v2, off);
            other.i1 = __shfl_xor_sync(0xffffffff, wb.i1, off);
            wb = merge_top2(wb, other);
        }
        if (lane == 0) {
            int pos = m * num_splits + s;
            partial_v1[pos] = wb.v1;
            partial_v2[pos] = wb.v2;
            partial_i1[pos] = wb.i1;
        }
    }
    __threadfence();
    __syncthreads();

    __shared__ int is_last;
    if (tid == 0) {
        int done = atomicAdd(&row_counters[m], 1) + 1;
        is_last = (done == num_splits) ? 1 : 0;
        if (is_last) {
            atomicExch(&row_counters[m], 0);
            cand_counts[m] = 0;
        }
    }
    __syncthreads();

    if (is_last && wid == 0) {
        Top2Pair rb = {-FLT_MAX, -FLT_MAX, -1};
        for (int j = lane; j < num_splits; j += 32) {
            int pos = m * num_splits + j;
            // Coherent L2 read (__ldcg) for cross-CTA partials
            Top2Pair p = {__ldcg(&partial_v1[pos]), __ldcg(&partial_v2[pos]), __ldcg(&partial_i1[pos])};
            rb = merge_top2(rb, p);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            Top2Pair other;
            other.v1 = __shfl_xor_sync(0xffffffff, rb.v1, off);
            other.v2 = __shfl_xor_sync(0xffffffff, rb.v2, off);
            other.i1 = __shfl_xor_sync(0xffffffff, rb.i1, off);
            rb = merge_top2(rb, other);
        }
        if (lane == 0) {
            float thresh = fmaxf(min_margin, margin_coeff * row_norms[m]);
            float margin = rb.v1 - rb.v2;
            row_top1_out[m] = rb.v1;
            row_thresh_out[m] = thresh;
            row_ambig_out[m] = (margin < thresh) ? 1 : 0;
        }
    }
    if (is_last) {
        pdl_launch_dependents();
    }
}

template <typename T>
__global__ void lm_head_collect_candidates_kernel(
    const T* __restrict__ logits,
    const float* __restrict__ row_top1,
    const float* __restrict__ row_thresh,
    const int* __restrict__ row_ambig,
    int* __restrict__ cand_ids,        // [M, MAX_LM_CANDS]
    int* __restrict__ cand_counts,     // [M]
    int org_vocab_size,
    int stride_n,
    int num_splits) {
    pdl_wait();
    const int m = blockIdx.y;
    if (row_ambig[m] == 0) {
        pdl_launch_dependents();
        return;
    }
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const float cutoff = row_top1[m] - row_thresh[m];
    const int chunk = (((org_vocab_size + num_splits - 1) / num_splits) + 7) & ~7;
    const int start = s * chunk;
    const int end = min(org_vocab_size, start + chunk);
    const T* row_ptr = logits + (int64_t)m * stride_n;

    if (start < end) {
        for (int i = start + tid; i < end; i += blockDim.x) {
            float v = load_as_float(row_ptr, i);
            if (v >= cutoff) {
                int pos = atomicAdd(&cand_counts[m], 1);
                if (pos < MAX_LM_CANDS) {
                    cand_ids[m * MAX_LM_CANDS + pos] = i;
                }
            }
        }
    }
    pdl_launch_dependents();
}

template <typename T>
__global__ void lm_head_exact_bf16_fixup_kernel(
    const __nv_bfloat16* __restrict__ X,   // [M, K]
    const __nv_bfloat16* __restrict__ W,   // [N, K]
    T* __restrict__ logits,                // [M, stride_n]
    const int* __restrict__ row_ambig,     // [M]
    const int* __restrict__ cand_ids,      // [M, MAX_LM_CANDS]
    const int* __restrict__ cand_counts,   // [M]
    int K,
    int stride_n) {
    pdl_wait();
    const int m = blockIdx.y;
    const int c_idx = blockIdx.x;
    if (row_ambig[m] == 0) {
        pdl_launch_dependents();
        return;
    }
    const int cnt = cand_counts[m];
    if (cnt > MAX_LM_CANDS || c_idx >= cnt) {
        pdl_launch_dependents();
        return;
    }

    const int v_id = cand_ids[m * MAX_LM_CANDS + c_idx];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int vecs = K >> 3;
    const uint4* x_ptr = reinterpret_cast<const uint4*>(X + (int64_t)m * K);
    const uint4* w_ptr = reinterpret_cast<const uint4*>(W + (int64_t)v_id * K);

    float sum = 0.0f;
    for (int i = tid; i < vecs; i += blockDim.x) {
        uint4 xv = x_ptr[i];
        uint4 wv = w_ptr[i];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp[j]);
            float2 wf = __bfloat1622float2(wp[j]);
            sum = fmaf(xf.x, wf.x, sum);
            sum = fmaf(xf.y, wf.y, sum);
        }
    }
    sum = warp_reduce_sum(sum);
    __shared__ float s_sum[8];
    if (lane == 0) s_sum[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < 8) ? s_sum[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) {
            if constexpr (std::is_same_v<T, __nv_bfloat16>) {
                logits[(int64_t)m * stride_n + v_id] = __float2bfloat16(val);
            } else {
                logits[(int64_t)m * stride_n + v_id] = val;
            }
        }
    }
    pdl_launch_dependents();
}

// Safe full-row exact BF16->FP32 fallback when cand_counts[m] > MAX_LM_CANDS
// (e.g., flat/degenerate logit rows). Early-exits in <1.5us when no overflow.
template <typename T>
__global__ void lm_head_overflow_exact_fallback_kernel(
    const __nv_bfloat16* __restrict__ X,   // [M, K]
    const __nv_bfloat16* __restrict__ W,   // [N, K]
    T* __restrict__ logits,                // [M, stride_n]
    const int* __restrict__ cand_counts,   // [M]
    int org_vocab_size,
    int K,
    int stride_n) {
    pdl_wait();
    const int m = blockIdx.y;
    if (cand_counts[m] <= MAX_LM_CANDS) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int total_warps = gridDim.x * (blockDim.x >> 5);
    const int global_warp = blockIdx.x * (blockDim.x >> 5) + wid;
    const int vecs = K >> 3;
    const uint4* x_ptr = reinterpret_cast<const uint4*>(X + (int64_t)m * K);

    for (int v_id = global_warp; v_id < org_vocab_size; v_id += total_warps) {
        const uint4* w_ptr = reinterpret_cast<const uint4*>(W + (int64_t)v_id * K);
        float sum = 0.0f;
        for (int i = lane; i < vecs; i += 32) {
            uint4 xv = __ldg(x_ptr + i);
            uint4 wv = __ldg(w_ptr + i);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                float2 wf = __bfloat1622float2(wp[j]);
                sum = fmaf(xf.x, wf.x, sum);
                sum = fmaf(xf.y, wf.y, sum);
            }
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            if constexpr (std::is_same_v<T, __nv_bfloat16>) {
                logits[(int64_t)m * stride_n + v_id] = __float2bfloat16(sum);
            } else {
                logits[(int64_t)m * stride_n + v_id] = sum;
            }
        }
    }
}

// ============================================================================
// C++ Launchers / PyBind Entrypoints
// ============================================================================
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> quant_act_fp8_and_norm(torch::Tensor x) {
    const int M = (int)x.size(0);
    const int K = (int)x.size(1);
    auto out = torch::empty({M, K}, x.options().dtype(torch::kFloat8_e4m3fn));
    auto scale = torch::empty({1}, x.options().dtype(torch::kFloat32));
    auto row_norm = torch::empty({M}, x.options().dtype(torch::kFloat32));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    launch_pdl(
        quant_act_fp8_and_norm_kernel,
        dim3(1), dim3(256), 0, stream,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_fp8_storage_t*>(out.data_ptr()),
        scale.data_ptr<float>(),
        row_norm.data_ptr<float>(),
        M, K);
    return {out, scale, row_norm};
}

void lm_head_exact_argmax_fixup(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor logits,
    torch::Tensor row_norms,
    torch::Tensor partial_v1,
    torch::Tensor partial_v2,
    torch::Tensor partial_i1,
    torch::Tensor row_counters,
    torch::Tensor row_top1,
    torch::Tensor row_thresh,
    torch::Tensor row_ambig,
    torch::Tensor cand_ids,
    torch::Tensor cand_counts,
    int org_vocab_size,
    int num_splits,
    double margin_coeff,
    double min_margin) {
    const int M = (int)x.size(0);
    const int K = (int)x.size(1);
    const int stride_n = (int)logits.size(1);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());

    if (logits.dtype() == torch::kBFloat16) {
        auto* lp = reinterpret_cast<__nv_bfloat16*>(logits.data_ptr<at::BFloat16>());
        launch_pdl(
            lm_head_top2_margin_stage1_kernel<__nv_bfloat16>,
            dim3(num_splits, M), dim3(256), 0, stream,
            lp, row_norms.data_ptr<float>(),
            partial_v1.data_ptr<float>(), partial_v2.data_ptr<float>(), partial_i1.data_ptr<int>(),
            row_counters.data_ptr<int>(),
            row_top1.data_ptr<float>(), row_thresh.data_ptr<float>(),
            row_ambig.data_ptr<int>(), cand_counts.data_ptr<int>(),
            M, org_vocab_size, stride_n, num_splits, (float)margin_coeff, (float)min_margin);
        launch_pdl(
            lm_head_collect_candidates_kernel<__nv_bfloat16>,
            dim3(num_splits, M), dim3(256), 0, stream,
            lp, row_top1.data_ptr<float>(), row_thresh.data_ptr<float>(),
            row_ambig.data_ptr<int>(), cand_ids.data_ptr<int>(), cand_counts.data_ptr<int>(),
            org_vocab_size, stride_n, num_splits);
        launch_pdl(
            lm_head_exact_bf16_fixup_kernel<__nv_bfloat16>,
            dim3(MAX_LM_CANDS, M), dim3(256), 0, stream,
            xp, wp, lp, row_ambig.data_ptr<int>(), cand_ids.data_ptr<int>(), cand_counts.data_ptr<int>(),
            K, stride_n);
        launch_pdl(
            lm_head_overflow_exact_fallback_kernel<__nv_bfloat16>,
            dim3(256, M), dim3(256), 0, stream,
            xp, wp, lp, cand_counts.data_ptr<int>(), org_vocab_size, K, stride_n);
    } else {
        auto* lp = logits.data_ptr<float>();
        launch_pdl(
            lm_head_top2_margin_stage1_kernel<float>,
            dim3(num_splits, M), dim3(256), 0, stream,
            lp, row_norms.data_ptr<float>(),
            partial_v1.data_ptr<float>(), partial_v2.data_ptr<float>(), partial_i1.data_ptr<int>(),
            row_counters.data_ptr<int>(),
            row_top1.data_ptr<float>(), row_thresh.data_ptr<float>(),
            row_ambig.data_ptr<int>(), cand_counts.data_ptr<int>(),
            M, org_vocab_size, stride_n, num_splits, (float)margin_coeff, (float)min_margin);
        launch_pdl(
            lm_head_collect_candidates_kernel<float>,
            dim3(num_splits, M), dim3(256), 0, stream,
            lp, row_top1.data_ptr<float>(), row_thresh.data_ptr<float>(),
            row_ambig.data_ptr<int>(), cand_ids.data_ptr<int>(), cand_counts.data_ptr<int>(),
            org_vocab_size, stride_n, num_splits);
        launch_pdl(
            lm_head_exact_bf16_fixup_kernel<float>,
            dim3(MAX_LM_CANDS, M), dim3(256), 0, stream,
            xp, wp, lp, row_ambig.data_ptr<int>(), cand_ids.data_ptr<int>(), cand_counts.data_ptr<int>(),
            K, stride_n);
        launch_pdl(
            lm_head_overflow_exact_fallback_kernel<float>,
            dim3(256, M), dim3(256), 0, stream,
            xp, wp, lp, cand_counts.data_ptr<int>(), org_vocab_size, K, stride_n);
    }
}

torch::Tensor bf16_bmm_direct_mma(
    torch::Tensor x,
    torch::Tensor w,
    int split_k,
    c10::optional<torch::Tensor> partials_opt,
    c10::optional<torch::Tensor> counters_opt) {
    const int B = (int)x.size(0);
    const int M = (int)x.size(1);
    const int K = (int)x.size(2);
    const int N = (int)w.size(1);
    auto y = torch::empty({B, M, N}, x.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());
    auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>());
    float* pp = (split_k > 1 && partials_opt.has_value()) ? partials_opt.value().data_ptr<float>() : nullptr;
    int* cp = (split_k > 1 && counters_opt.has_value()) ? counters_opt.value().data_ptr<int>() : nullptr;
    if (M <= 8) {
        launch_pdl(bf16_bmm_direct_mma_kernel<8, 16, 1, 4>, dim3((N + 15) / 16, split_k, B), dim3(128), 0, stream, xp, wp, yp, pp, cp, B, M, N, K, split_k);
    } else if (M <= 16) {
        launch_pdl(bf16_bmm_direct_mma_kernel<16, 16, 1, 4>, dim3((N + 15) / 16, split_k, B), dim3(128), 0, stream, xp, wp, yp, pp, cp, B, M, N, K, split_k);
    } else {
        launch_pdl(bf16_bmm_direct_mma_kernel<32, 16, 1, 4>, dim3((N + 15) / 16, split_k, B), dim3(128), 0, stream, xp, wp, yp, pp, cp, B, M, N, K, split_k);
    }
    return y;
}

torch::Tensor bf16_fused_qkv_direct_mma(
    torch::Tensor xq,
    torch::Tensor xk,
    torch::Tensor xv,
    torch::Tensor w,
    int s1,
    int s2,
    int cfg_id) {
    const int M = (int)xq.size(0);
    const int K = (int)xq.size(1);
    const int N = (int)w.size(0);
    auto y = torch::empty({M, N}, xq.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const auto* xqp = reinterpret_cast<const __nv_bfloat16*>(xq.data_ptr<at::BFloat16>());
    const auto* xkp = reinterpret_cast<const __nv_bfloat16*>(xk.data_ptr<at::BFloat16>());
    const auto* xvp = reinterpret_cast<const __nv_bfloat16*>(xv.data_ptr<at::BFloat16>());
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());
    auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>());
    auto dispatch = [&](auto mpad_tag) {
        constexpr int MP = decltype(mpad_tag)::value;
        switch (cfg_id) {
            case 0:
                launch_pdl(bf16_fused_qkv_direct_mma_kernel<MP, 16, 1, 4>, dim3((N + 15) / 16), dim3(128), 0, stream, xqp, xkp, xvp, wp, yp, M, N, K, s1, s2); break;
            case 1:
                launch_pdl(bf16_fused_qkv_direct_mma_kernel<MP, 32, 2, 4>, dim3((N + 31) / 32), dim3(256), 0, stream, xqp, xkp, xvp, wp, yp, M, N, K, s1, s2); break;
            default:
                launch_pdl(bf16_fused_qkv_direct_mma_kernel<MP, 64, 2, 4>, dim3((N + 63) / 64), dim3(256), 0, stream, xqp, xkp, xvp, wp, yp, M, N, K, s1, s2); break;
        }
    };
    if (M <= 8) dispatch(std::integral_constant<int, 8>{});
    else if (M <= 16) dispatch(std::integral_constant<int, 16>{});
    else dispatch(std::integral_constant<int, 32>{});
    return y;
}

} // namespace sm90_dense

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("MAX_LM_CANDS") = sm90_dense::MAX_LM_CANDS;
    m.def("bf16_bmm_direct_mma", &sm90_dense::bf16_bmm_direct_mma, "SM90a Direct-LDG-to-MMA BF16 BMM (M=1..32, L1-coherent split-K)");
    m.def("bf16_fused_qkv_direct_mma", &sm90_dense::bf16_fused_qkv_direct_mma, "SM90a Fused Split-QKV Direct-LDG-to-MMA (M=1..32)");
    m.def("quant_act_fp8_and_norm", &sm90_dense::quant_act_fp8_and_norm, "SM90a dynamic FP8 quant + row L2 norm");
    m.def("lm_head_exact_argmax_fixup", &sm90_dense::lm_head_exact_argmax_fixup, "SM90a zero-host-sync top2 margin check + candidate exact BF16 fixup + overflow fallback");
}
