// Custom sm_90a Hopper CUDA kernels for DSpark Drafter FP8 Quantization & Markov Head Fusion
// CUDA-Graph safe, zero host syncs, PDL-enabled.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>
#include <float.h>

namespace dspark_fp8 {

static constexpr float FP8_E4M3_MAX = 448.0f;
static constexpr float MIN_SCALE = 1e-12f;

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

__device__ __forceinline__ float block_reduce_max(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;
    v = warp_reduce_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < num_warps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
        out = warp_reduce_max(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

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

__device__ __forceinline__ float round_bf16_f32(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

// ============================================================================
// 1. Single-CTA Fast Dynamic Per-Tensor FP8 Quantization (vectorized 8x bf16)
//    For small/medium activations (numel <= 131072, divisible by 8).
// ============================================================================
__global__ void fast_dynamic_fp8_quant_1cta_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_fp8_storage_t* __restrict__ out,
    float* __restrict__ scale_out,
    int64_t num_vec8) {
    pdl_wait();
    __shared__ float smem[32];
    const uint4* x_v = reinterpret_cast<const uint4*>(x);
    uint2* out_v = reinterpret_cast<uint2*>(out);

    float local_max = 0.0f;
    for (int64_t i = threadIdx.x; i < num_vec8; i += blockDim.x) {
        uint4 v = x_v[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    float amax = block_reduce_max(local_max, smem);
    float scale = fmaxf(amax / FP8_E4M3_MAX, MIN_SCALE);
    float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) {
        scale_out[0] = scale;
    }

    for (int64_t i = threadIdx.x; i < num_vec8; i += blockDim.x) {
        uint4 v = x_v[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(p[0]);
        float2 f1 = __bfloat1622float2(p[1]);
        float2 f2 = __bfloat1622float2(p[2]);
        float2 f3 = __bfloat1622float2(p[3]);
        out_v[i] = pack8_f32_to_fp8(
            f0.x * inv_scale, f0.y * inv_scale,
            f1.x * inv_scale, f1.y * inv_scale,
            f2.x * inv_scale, f2.y * inv_scale,
            f3.x * inv_scale, f3.y * inv_scale);
    }
    pdl_launch_dependents();
}

static constexpr int MAX_FUSED_M = 256;

// ============================================================================
// 2. Fused (Add +) RMSNorm + Dynamic Per-Tensor FP8 Quantization (1 CTA)
//    Supports M <= 256, D divisible by 8 (D=2304).
//    When HAS_RESIDUAL=true: residual += x (in-place bf16), norm of unrounded sum.
// ============================================================================
template <bool HAS_RESIDUAL>
__global__ void fused_rmsnorm_fp8_1cta_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_fp8_storage_t* __restrict__ out,
    float* __restrict__ scale_out,
    int M,
    int D_vec8,
    float eps) {
    pdl_wait();
    __shared__ float s_rstd[MAX_FUSED_M];
    __shared__ float smem[32];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_warps = blockDim.x >> 5;
    int D = D_vec8 * 8;
    float inv_D = 1.0f / static_cast<float>(D);

    const uint4* w_v = reinterpret_cast<const uint4*>(weight);
    float local_max = 0.0f;

    // Pass 1: compute per-row rstd (+ update residual in-place), and per-tensor amax
    for (int r = wid; r < M; r += num_warps) {
        const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r) * D);
        uint4* res_row = HAS_RESIDUAL ? reinterpret_cast<uint4*>(residual + static_cast<int64_t>(r) * D) : nullptr;
        float ss = 0.0f;
        for (int c = lane; c < D_vec8; c += 32) {
            uint4 xv = x_row[c];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            if constexpr (HAS_RESIDUAL) {
                uint4 rv = res_row[c];
                __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&rv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp[j]);
                    float2 rf = __bfloat1622float2(rp[j]);
                    float s0 = xf.x + rf.x;
                    float s1 = xf.y + rf.y;
                    ss = fmaf(s0, s0, ss);
                    ss = fmaf(s1, s1, ss);
                    rp[j] = __floats2bfloat162_rn(s0, s1);
                }
                res_row[c] = rv;
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp[j]);
                    ss = fmaf(xf.x, xf.x, ss);
                    ss = fmaf(xf.y, xf.y, ss);
                }
            }
        }
        ss = warp_reduce_sum(ss);
        float rstd = rsqrtf(ss * inv_D + eps);
        if (lane == 0) s_rstd[r] = rstd;

        // Compute amax of normalized row from L1-cached residual (or x)
        const uint4* src_row = HAS_RESIDUAL ? res_row : x_row;
        for (int c = lane; c < D_vec8; c += 32) {
            uint4 sv = src_row[c];
            uint4 wv = w_v[c];
            const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 sf = __bfloat1622float2(sp[j]);
                float2 wf = __bfloat1622float2(wp[j]);
                local_max = fmaxf(local_max, fabsf(sf.x * rstd * wf.x));
                local_max = fmaxf(local_max, fabsf(sf.y * rstd * wf.y));
            }
        }
    }

    float amax = block_reduce_max(local_max, smem);
    float scale = fmaxf(amax / FP8_E4M3_MAX, MIN_SCALE);
    float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) {
        scale_out[0] = scale;
    }

    // Pass 2: write FP8 outputs
    for (int r = wid; r < M; r += num_warps) {
        float rstd_scaled = s_rstd[r] * inv_scale;
        const uint4* src_row = reinterpret_cast<const uint4*>(
            (HAS_RESIDUAL ? residual : x) + static_cast<int64_t>(r) * D);
        uint2* out_row = reinterpret_cast<uint2*>(out + static_cast<int64_t>(r) * D);
        for (int c = lane; c < D_vec8; c += 32) {
            uint4 sv = src_row[c];
            uint4 wv = w_v[c];
            const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 s0 = __bfloat1622float2(sp[0]); float2 w0 = __bfloat1622float2(wp[0]);
            float2 s1 = __bfloat1622float2(sp[1]); float2 w1 = __bfloat1622float2(wp[1]);
            float2 s2 = __bfloat1622float2(sp[2]); float2 w2 = __bfloat1622float2(wp[2]);
            float2 s3 = __bfloat1622float2(sp[3]); float2 w3 = __bfloat1622float2(wp[3]);
            out_row[c] = pack8_f32_to_fp8(
                s0.x * w0.x * rstd_scaled, s0.y * w0.y * rstd_scaled,
                s1.x * w1.x * rstd_scaled, s1.y * w1.y * rstd_scaled,
                s2.x * w2.x * rstd_scaled, s2.y * w2.y * rstd_scaled,
                s3.x * w3.x * rstd_scaled, s3.y * w3.y * rstd_scaled);
        }
    }
    pdl_launch_dependents();
}

// ============================================================================
// 3. Fused SiLU-and-Mul + Dynamic Per-Tensor FP8 Quantization (1 CTA)
//    x: [M, 2*N] bf16 -> out: [M, N] fp8, scale: [1] fp32
// ============================================================================
__global__ void fused_silu_mul_fp8_1cta_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_fp8_storage_t* __restrict__ out,
    float* __restrict__ scale_out,
    int M,
    int N_vec8,
    int64_t stride_x_vec8) {
    pdl_wait();
    __shared__ float smem[32];
    int64_t total_vec8 = static_cast<int64_t>(M) * N_vec8;
    const uint4* x_v = reinterpret_cast<const uint4*>(x);
    uint2* out_v = reinterpret_cast<uint2*>(out);

    float local_max = 0.0f;
    for (int64_t idx = threadIdx.x; idx < total_vec8; idx += blockDim.x) {
        int r = static_cast<int>(idx / N_vec8);
        int c = static_cast<int>(idx - static_cast<int64_t>(r) * N_vec8);
        uint4 gv = x_v[static_cast<int64_t>(r) * stride_x_vec8 + c];
        uint4 uv = x_v[static_cast<int64_t>(r) * stride_x_vec8 + N_vec8 + c];
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 gf = __bfloat1622float2(gp[j]);
            float2 uf = __bfloat1622float2(up[j]);
            float y0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
            float y1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
            local_max = fmaxf(local_max, fmaxf(fabsf(y0), fabsf(y1)));
        }
    }

    float amax = block_reduce_max(local_max, smem);
    float scale = fmaxf(amax / FP8_E4M3_MAX, MIN_SCALE);
    float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) {
        scale_out[0] = scale;
    }

    for (int64_t idx = threadIdx.x; idx < total_vec8; idx += blockDim.x) {
        int r = static_cast<int>(idx / N_vec8);
        int c = static_cast<int>(idx - static_cast<int64_t>(r) * N_vec8);
        uint4 gv = x_v[static_cast<int64_t>(r) * stride_x_vec8 + c];
        uint4 uv = x_v[static_cast<int64_t>(r) * stride_x_vec8 + N_vec8 + c];
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
        float y[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 gf = __bfloat1622float2(gp[j]);
            float2 uf = __bfloat1622float2(up[j]);
            y[2 * j]     = (gf.x / (1.0f + __expf(-gf.x))) * uf.x * inv_scale;
            y[2 * j + 1] = (gf.y / (1.0f + __expf(-gf.y))) * uf.y * inv_scale;
        }
        out_v[idx] = pack8_f32_to_fp8(y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    }
    pdl_launch_dependents();
}

// ============================================================================
// 4. Fused Mix-RMSNorm + Dynamic Per-Tensor FP8 Quantization (1 CTA)
//    targets: [M, TAPS, D] bf16, alpha: [TAPS] fp32, weight: [D] bf16
//    Supports M <= 64, TAPS <= 8, D divisible by 8.
// ============================================================================
__global__ void fused_mix_rmsnorm_fp8_1cta_kernel(
    const __nv_bfloat16* __restrict__ targets,
    const float* __restrict__ alpha,
    const __nv_bfloat16* __restrict__ weight,
    __nv_fp8_storage_t* __restrict__ out,
    float* __restrict__ scale_out,
    int M,
    int TAPS,
    int D_vec8,
    int64_t row_stride,
    int64_t tap_stride,
    float eps) {
    pdl_wait();
    __shared__ float s_rstd[MAX_FUSED_M];
    __shared__ float s_alpha[8];
    __shared__ float smem[32];

    if (threadIdx.x < TAPS) {
        s_alpha[threadIdx.x] = alpha[threadIdx.x];
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_warps = blockDim.x >> 5;
    int D = D_vec8 * 8;
    float inv_D = 1.0f / static_cast<float>(D);
    const uint4* w_v = reinterpret_cast<const uint4*>(weight);

    float local_max = 0.0f;

    // Pass 1: compute per-row rstd and amax
    for (int r = wid; r < M; r += num_warps) {
        float ss = 0.0f;
        const __nv_bfloat16* row_base = targets + static_cast<int64_t>(r) * row_stride;
        for (int c = lane; c < D_vec8; c += 32) {
            float m[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int t = 0; t < TAPS; ++t) {
                float a = s_alpha[t];
                uint4 tv = reinterpret_cast<const uint4*>(row_base + t * tap_stride)[c];
                const __nv_bfloat162* tp = reinterpret_cast<const __nv_bfloat162*>(&tv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(tp[j]);
                    m[2 * j]     = fmaf(f.x, a, m[2 * j]);
                    m[2 * j + 1] = fmaf(f.y, a, m[2 * j + 1]);
                }
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) ss = fmaf(m[k], m[k], ss);
        }
        ss = warp_reduce_sum(ss);
        float rstd = rsqrtf(ss * inv_D + eps);
        if (lane == 0) s_rstd[r] = rstd;

        for (int c = lane; c < D_vec8; c += 32) {
            float m[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int t = 0; t < TAPS; ++t) {
                float a = s_alpha[t];
                uint4 tv = reinterpret_cast<const uint4*>(row_base + t * tap_stride)[c];
                const __nv_bfloat162* tp = reinterpret_cast<const __nv_bfloat162*>(&tv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(tp[j]);
                    m[2 * j]     = fmaf(f.x, a, m[2 * j]);
                    m[2 * j + 1] = fmaf(f.y, a, m[2 * j + 1]);
                }
            }
            uint4 wv = w_v[c];
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(wp[j]);
                local_max = fmaxf(local_max, fabsf(m[2 * j] * rstd * wf.x));
                local_max = fmaxf(local_max, fabsf(m[2 * j + 1] * rstd * wf.y));
            }
        }
    }

    float amax = block_reduce_max(local_max, smem);
    float scale = fmaxf(amax / FP8_E4M3_MAX, MIN_SCALE);
    float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) {
        scale_out[0] = scale;
    }

    // Pass 2: quantize and store
    for (int r = wid; r < M; r += num_warps) {
        float rstd_scaled = s_rstd[r] * inv_scale;
        const __nv_bfloat16* row_base = targets + static_cast<int64_t>(r) * row_stride;
        uint2* out_row = reinterpret_cast<uint2*>(out + static_cast<int64_t>(r) * D);
        for (int c = lane; c < D_vec8; c += 32) {
            float m[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int t = 0; t < TAPS; ++t) {
                float a = s_alpha[t];
                uint4 tv = reinterpret_cast<const uint4*>(row_base + t * tap_stride)[c];
                const __nv_bfloat162* tp = reinterpret_cast<const __nv_bfloat162*>(&tv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(tp[j]);
                    m[2 * j]     = fmaf(f.x, a, m[2 * j]);
                    m[2 * j + 1] = fmaf(f.y, a, m[2 * j + 1]);
                }
            }
            uint4 wv = w_v[c];
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 w0 = __bfloat1622float2(wp[0]);
            float2 w1 = __bfloat1622float2(wp[1]);
            float2 w2 = __bfloat1622float2(wp[2]);
            float2 w3 = __bfloat1622float2(wp[3]);
            out_row[c] = pack8_f32_to_fp8(
                m[0] * w0.x * rstd_scaled, m[1] * w0.y * rstd_scaled,
                m[2] * w1.x * rstd_scaled, m[3] * w1.y * rstd_scaled,
                m[4] * w2.x * rstd_scaled, m[5] * w2.y * rstd_scaled,
                m[6] * w3.x * rstd_scaled, m[7] * w3.y * rstd_scaled);
        }
    }
    pdl_launch_dependents();
}

// ============================================================================
// 5. Fused Markov Gate + Dynamic Per-Tensor FP8 Quantization (1 CTA)
//    raw: [B, 3*R] fp32, state: [B, R] bf16 (R=256)
//    out_state: [B, R] bf16, latent_fp8: [B, R] fp8, scale: [1] fp32
// ============================================================================
__global__ void fused_markov_gate_fp8_1cta_kernel(
    const float* __restrict__ raw,
    const __nv_bfloat16* __restrict__ state,
    __nv_bfloat16* __restrict__ out_state,
    __nv_fp8_storage_t* __restrict__ latent_fp8,
    float* __restrict__ scale_out,
    int B,
    int R) {
    pdl_wait();
    __shared__ float smem[32];
    // For B <= 64, R=256 -> max 16384 elements. 256 threads => <= 64 elements/thread.
    // We compute new_state + latent in pass 1 (storing latent in smem if B<=32, or recomputing tanh).
    // Even cleaner: 256 threads, each element is independent; tanh is tiny, or store in register for B<=16!
    int total = B * R;
    float local_max = 0.0f;

    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        int row = idx / R;
        int col = idx - row * R;
        const float* rptr = raw + row * 3 * R + col;
        float gate = round_bf16_f32(rptr[0]);
        float cand = round_bf16_f32(rptr[R]);
        float outv = round_bf16_f32(rptr[2 * R]);
        float st = __bfloat162float(state[idx]);

        gate = round_bf16_f32(1.0f / (1.0f + expf(-gate)));
        cand = round_bf16_f32(tanhf(cand));
        float keep = round_bf16_f32(gate * st);
        float upd = round_bf16_f32(round_bf16_f32(1.0f - gate) * cand);
        out_state[idx] = __float2bfloat16(keep + upd);

        float lat = round_bf16_f32(tanhf(outv));
        local_max = fmaxf(local_max, fabsf(lat));
    }

    float amax = block_reduce_max(local_max, smem);
    float scale = fmaxf(amax / FP8_E4M3_MAX, MIN_SCALE);
    float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) {
        scale_out[0] = scale;
    }

    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        int row = idx / R;
        int col = idx - row * R;
        float outv = round_bf16_f32(raw[row * 3 * R + 2 * R + col]);
        float lat = round_bf16_f32(tanhf(outv));
        latent_fp8[idx] = __nv_cvt_float_to_fp8(lat * inv_scale, __NV_SATFINITE, __NV_E4M3);
    }
    pdl_launch_dependents();
}

// ============================================================================
// 6. Fused Add + Softcap + Greedy Argmax (2-stage high-BW kernel, no logits write)
//    base_logits: [B, V_pad] bf16, bias: [B, V_pad] bf16 -> tokens: [B] int64
//    Stage 1: grid (NUM_PARTS, B), block 256 -> writes partial max val/idx to scratch
//    Stage 2: grid (B,), block 128 -> reduces NUM_PARTS to tokens[B]
// ============================================================================
static constexpr int ARGMAX_PARTS = 128;

__global__ void fused_add_softcap_argmax_stage1_kernel(
    const __nv_bfloat16* __restrict__ base_logits,
    const __nv_bfloat16* __restrict__ bias,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_idxs,
    int64_t stride_a,
    int64_t stride_b,
    int32_t vocab_size,
    float softcap) {
    pdl_wait();
    int part = blockIdx.x;
    int row = blockIdx.y;

    const __nv_bfloat16* a_row = base_logits + static_cast<int64_t>(row) * stride_a;
    const __nv_bfloat16* b_row = bias + static_cast<int64_t>(row) * stride_b;

    int chunk = (vocab_size + ARGMAX_PARTS - 1) / ARGMAX_PARTS;
    // Align chunk to 8 for vectorized loads
    chunk = (chunk + 7) & ~7;
    int start = part * chunk;
    int end = min(start + chunk, vocab_size);

    float best_val = -INFINITY;
    int32_t best_idx = 0;

    // Note: softcap * tanh(x / softcap) is monotonically non-decreasing in x!
    // We still compute bf16(a + b) (exact rounding) and compare in float;
    // since tanh(x / 30) only saturates in bf16 for |x| > ~135, let's compute
    // exact softcapped bf16 value only when needed or directly: tanhf is cheap vs HBM!
    float inv_sc = 1.0f / softcap;
    int vec_end = end & ~7;
    for (int col = start + threadIdx.x * 8; col < vec_end; col += blockDim.x * 8) {
        uint4 av = *reinterpret_cast<const uint4*>(a_row + col);
        uint4 bv = *reinterpret_cast<const uint4*>(b_row + col);
        const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 af = __bfloat1622float2(ap[j]);
            float2 bf = __bfloat1622float2(bp[j]);
            float s0 = round_bf16_f32(af.x + bf.x);
            float s1 = round_bf16_f32(af.y + bf.y);
            // NaN treated as -inf (matching greedy_argmax)
            if (isnan(s0)) s0 = -INFINITY;
            if (isnan(s1)) s1 = -INFINITY;
            // Strict monotonicity of bf16(sc * tanh(s / sc)) preserves argmax;
            // apply softcap to match tie-breaking on saturated bf16 logits exactly.
            float v0 = (s0 == -INFINITY) ? -INFINITY : round_bf16_f32(softcap * tanhf(s0 * inv_sc));
            float v1 = (s1 == -INFINITY) ? -INFINITY : round_bf16_f32(softcap * tanhf(s1 * inv_sc));
            int32_t i0 = col + 2 * j;
            int32_t i1 = i0 + 1;
            if (v0 > best_val || (v0 == best_val && i0 < best_idx)) {
                best_val = v0;
                best_idx = i0;
            }
            if (v1 > best_val || (v1 == best_val && i1 < best_idx)) {
                best_val = v1;
                best_idx = i1;
            }
        }
    }
    // Tail elements (< 8)
    for (int col = max(start, vec_end) + threadIdx.x; col < end; col += blockDim.x) {
        float s = round_bf16_f32(__bfloat162float(a_row[col]) + __bfloat162float(b_row[col]));
        float v = isnan(s) ? -INFINITY : round_bf16_f32(softcap * tanhf(s * inv_sc));
        if (v > best_val || (v == best_val && col < best_idx)) {
            best_val = v;
            best_idx = col;
        }
    }

    // Block reduce (val, idx)
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, best_val, offset);
        int32_t oi = __shfl_xor_sync(0xffffffff, best_idx, offset);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
    if (lane == 0) {
        s_val[wid] = best_val;
        s_idx[wid] = best_idx;
    }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_val[lane] : -INFINITY;
        int32_t idx = (lane < 8) ? s_idx[lane] : INT32_MAX;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, v, offset);
            int32_t oi = __shfl_xor_sync(0xffffffff, idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            part_vals[row * ARGMAX_PARTS + part] = v;
            part_idxs[row * ARGMAX_PARTS + part] = idx;
        }
    }
    pdl_launch_dependents();
}

__global__ void fused_add_softcap_argmax_stage2_kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_idxs,
    int64_t* __restrict__ out_tokens) {
    pdl_wait();
    int row = blockIdx.x;
    int tid = threadIdx.x; // 0..127
    float v = part_vals[row * ARGMAX_PARTS + tid];
    int32_t idx = part_idxs[row * ARGMAX_PARTS + tid];

    __shared__ float s_val[4];
    __shared__ int32_t s_idx[4];
    int lane = tid & 31;
    int wid = tid >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, v, offset);
        int32_t oi = __shfl_xor_sync(0xffffffff, idx, offset);
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
    if (lane == 0) {
        s_val[wid] = v;
        s_idx[wid] = idx;
    }
    __syncthreads();
    if (wid == 0) {
        float rv = (lane < 4) ? s_val[lane] : -INFINITY;
        int32_t ri = (lane < 4) ? s_idx[lane] : INT32_MAX;
        #pragma unroll
        for (int offset = 2; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, rv, offset);
            int32_t oi = __shfl_xor_sync(0xffffffff, ri, offset);
            if (ov > rv || (ov == rv && oi < ri)) {
                rv = ov;
                ri = oi;
            }
        }
        if (lane == 0) {
            out_tokens[row] = static_cast<int64_t>(ri);
        }
    }
    pdl_launch_dependents();
}

// ============================================================================
// PyTorch Bindings
// ============================================================================
std::tuple<torch::Tensor, torch::Tensor> fast_dynamic_fp8_quant(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
    int64_t numel = x.numel();
    TORCH_CHECK(numel % 8 == 0, "numel must be divisible by 8");
    auto out = torch::empty(x.sizes(), x.options().dtype(torch::kFloat8_e4m3fn));
    auto scale = torch::empty({1}, x.options().dtype(torch::kFloat32));
    if (numel > 0) {
        int64_t num_vec8 = numel / 8;
        int threads = (num_vec8 < 256) ? 256 : (num_vec8 < 1024 ? 512 : 1024);
        auto stream = at::cuda::getCurrentCUDAStream().stream();
        launch_pdl(
            fast_dynamic_fp8_quant_1cta_kernel,
            dim3(1), dim3(threads), 0, stream,
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<__nv_fp8_storage_t*>(out.data_ptr()),
            scale.data_ptr<float>(),
            num_vec8);
    }
    return {out, scale};
}

std::tuple<torch::Tensor, torch::Tensor> fused_rmsnorm_fp8(
    torch::Tensor x, torch::Tensor weight, double eps) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(x.dim() == 2 && x.size(0) <= MAX_FUSED_M && x.size(1) % 8 == 0);
    int M = static_cast<int>(x.size(0));
    int D = static_cast<int>(x.size(1));
    auto out = torch::empty(x.sizes(), x.options().dtype(torch::kFloat8_e4m3fn));
    auto scale = torch::empty({1}, x.options().dtype(torch::kFloat32));
    if (M > 0) {
        int warps = std::min(M, 32);
        auto stream = at::cuda::getCurrentCUDAStream().stream();
        launch_pdl(
            fused_rmsnorm_fp8_1cta_kernel<false>,
            dim3(1), dim3(warps * 32), 0, stream,
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            nullptr,
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
            reinterpret_cast<__nv_fp8_storage_t*>(out.data_ptr()),
            scale.data_ptr<float>(),
            M, D / 8, static_cast<float>(eps));
    }
    return {out, scale};
}

std::tuple<torch::Tensor, torch::Tensor> fused_add_rmsnorm_fp8(
    torch::Tensor x, torch::Tensor residual, torch::Tensor weight, double eps) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(residual.is_cuda() && residual.is_contiguous() && residual.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(x.dim() == 2 && x.size(0) <= MAX_FUSED_M && x.size(1) % 8 == 0);
    int M = static_cast<int>(x.size(0));
    int D = static_cast<int>(x.size(1));
    auto out = torch::empty(x.sizes(), x.options().dtype(torch::kFloat8_e4m3fn));
    auto scale = torch::empty({1}, x.options().dtype(torch::kFloat32));
    if (M > 0) {
        int warps = std::min(M, 32);
        auto stream = at::cuda::getCurrentCUDAStream().stream();
        launch_pdl(
            fused_rmsnorm_fp8_1cta_kernel<true>,
            dim3(1), dim3(warps * 32), 0, stream,
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(residual.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
            reinterpret_cast<__nv_fp8_storage_t*>(out.data_ptr()),
            scale.data_ptr<float>(),
            M, D / 8, static_cast<float>(eps));
    }
    return {out, scale};
}

std::tuple<torch::Tensor, torch::Tensor> fused_silu_mul_fp8(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2);
    TORCH_CHECK(x.stride(1) == 1 && x.size(1) % 16 == 0 && x.stride(0) % 8 == 0);
    int M = static_cast<int>(x.size(0));
    int N = static_cast<int>(x.size(1) / 2);
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat8_e4m3fn));
    auto scale = torch::empty({1}, x.options().dtype(torch::kFloat32));
    if (M > 0) {
        auto stream = at::cuda::getCurrentCUDAStream().stream();
        launch_pdl(
            fused_silu_mul_fp8_1cta_kernel,
            dim3(1), dim3(1024), 0, stream,
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<__nv_fp8_storage_t*>(out.data_ptr()),
            scale.data_ptr<float>(),
            M, N / 8, x.stride(0) / 8);
    }
    return {out, scale};
}

std::tuple<torch::Tensor, torch::Tensor> fused_mix_rmsnorm_fp8(
    torch::Tensor targets, torch::Tensor alpha, torch::Tensor weight, double eps) {
    TORCH_CHECK(targets.is_cuda() && targets.scalar_type() == torch::kBFloat16 && targets.dim() == 3);
    TORCH_CHECK(targets.size(0) <= MAX_FUSED_M && targets.size(1) <= 8 && targets.size(2) % 8 == 0);
    TORCH_CHECK(targets.stride(2) == 1 && targets.stride(0) % 8 == 0 && targets.stride(1) % 8 == 0);
    int M = static_cast<int>(targets.size(0));
    int TAPS = static_cast<int>(targets.size(1));
    int D = static_cast<int>(targets.size(2));
    auto out = torch::empty({M, D}, targets.options().dtype(torch::kFloat8_e4m3fn));
    auto scale = torch::empty({1}, targets.options().dtype(torch::kFloat32));
    if (M > 0) {
        int warps = std::min(M, 32);
        auto stream = at::cuda::getCurrentCUDAStream().stream();
        launch_pdl(
            fused_mix_rmsnorm_fp8_1cta_kernel,
            dim3(1), dim3(warps * 32), 0, stream,
            reinterpret_cast<const __nv_bfloat16*>(targets.data_ptr()),
            alpha.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
            reinterpret_cast<__nv_fp8_storage_t*>(out.data_ptr()),
            scale.data_ptr<float>(),
            M, TAPS, D / 8, targets.stride(0), targets.stride(1), static_cast<float>(eps));
    }
    return {out, scale};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fused_markov_gate_fp8(
    torch::Tensor raw, torch::Tensor state) {
    TORCH_CHECK(raw.is_cuda() && raw.is_contiguous() && raw.scalar_type() == torch::kFloat32);
    TORCH_CHECK(state.is_cuda() && state.is_contiguous() && state.scalar_type() == torch::kBFloat16);
    int B = static_cast<int>(state.size(0));
    int R = static_cast<int>(state.size(1));
    auto out_state = torch::empty_like(state);
    auto latent_fp8 = torch::empty(state.sizes(), state.options().dtype(torch::kFloat8_e4m3fn));
    auto scale = torch::empty({1}, state.options().dtype(torch::kFloat32));
    if (B > 0) {
        auto stream = at::cuda::getCurrentCUDAStream().stream();
        int threads = (B * R <= 256) ? 256 : 512;
        launch_pdl(
            fused_markov_gate_fp8_1cta_kernel,
            dim3(1), dim3(threads), 0, stream,
            raw.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(state.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out_state.data_ptr()),
            reinterpret_cast<__nv_fp8_storage_t*>(latent_fp8.data_ptr()),
            scale.data_ptr<float>(),
            B, R);
    }
    return {out_state, latent_fp8, scale};
}

torch::Tensor fused_add_softcap_argmax(
    torch::Tensor base_logits,
    torch::Tensor bias,
    double softcap,
    int64_t vocab_size) {
    TORCH_CHECK(base_logits.is_cuda() && base_logits.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(base_logits.stride(1) == 1 && bias.stride(1) == 1);
    int B = static_cast<int>(base_logits.size(0));
    auto out_tokens = torch::empty({B}, base_logits.options().dtype(torch::kInt64));
    if (B > 0) {
        auto part_vals = torch::empty({B, ARGMAX_PARTS}, base_logits.options().dtype(torch::kFloat32));
        auto part_idxs = torch::empty({B, ARGMAX_PARTS}, base_logits.options().dtype(torch::kInt32));
        auto stream = at::cuda::getCurrentCUDAStream().stream();
        launch_pdl(
            fused_add_softcap_argmax_stage1_kernel,
            dim3(ARGMAX_PARTS, B), dim3(256), 0, stream,
            reinterpret_cast<const __nv_bfloat16*>(base_logits.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr()),
            part_vals.data_ptr<float>(),
            part_idxs.data_ptr<int32_t>(),
            base_logits.stride(0),
            bias.stride(0),
            static_cast<int32_t>(vocab_size),
            static_cast<float>(softcap));
        launch_pdl(
            fused_add_softcap_argmax_stage2_kernel,
            dim3(B), dim3(ARGMAX_PARTS), 0, stream,
            part_vals.data_ptr<float>(),
            part_idxs.data_ptr<int32_t>(),
            out_tokens.data_ptr<int64_t>());
    }
    return out_tokens;
}

} // namespace dspark_fp8

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fast_dynamic_fp8_quant", &dspark_fp8::fast_dynamic_fp8_quant, "Fast 1-CTA dynamic per-tensor FP8 quant");
    m.def("fused_rmsnorm_fp8", &dspark_fp8::fused_rmsnorm_fp8, "Fused RMSNorm + dynamic per-tensor FP8 quant");
    m.def("fused_add_rmsnorm_fp8", &dspark_fp8::fused_add_rmsnorm_fp8, "Fused Add + RMSNorm + dynamic per-tensor FP8 quant");
    m.def("fused_silu_mul_fp8", &dspark_fp8::fused_silu_mul_fp8, "Fused SiLU*Mul + dynamic per-tensor FP8 quant");
    m.def("fused_mix_rmsnorm_fp8", &dspark_fp8::fused_mix_rmsnorm_fp8, "Fused Mix + RMSNorm + dynamic per-tensor FP8 quant");
    m.def("fused_markov_gate_fp8", &dspark_fp8::fused_markov_gate_fp8, "Fused Markov Gate + dynamic per-tensor FP8 quant");
    m.def("fused_add_softcap_argmax", &dspark_fp8::fused_add_softcap_argmax, "Fused Add + Softcap + Greedy Argmax");
    m.attr("MAX_FUSED_M") = dspark_fp8::MAX_FUSED_M;
}
