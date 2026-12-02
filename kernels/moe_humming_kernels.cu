#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace {

__device__ __forceinline__ uint32_t float2_to_bf16x2_u32(float f0, float f1) {
    uint32_t out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(f1), "f"(f0));
#else
    __nv_bfloat162 b2 = __floats2bfloat162_rn(f0, f1);
    memcpy(&out, &b2, sizeof(out));
#endif
    return out;
}

// Exact PTX sigmoid approx matching vllm ops/activation.py:_sigmoid_approx
__device__ __forceinline__ float ptx_sigmoid_approx(float x) {
    float r;
    asm(
        "{ .reg .f32 t; mul.rn.f32 t, %1, 0fBFB8AA3B; "
        "ex2.approx.ftz.f32 t, t; add.rn.f32 t, t, 0f3F800000; "
        "rcp.approx.ftz.f32 %0, t; }"
        : "=f"(r) : "f"(x)
    );
    return r;
}

__device__ __forceinline__ float ptx_tanh_approx(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Exact bitwise _div_rn + _softcap matching vllm ops/activation.py
__device__ __forceinline__ float exact_softcap(float x, float cap) {
    if (cap <= 0.0f) return x;
    float inv_cap = 1.0f / cap;
    float q = x * inv_cap;
    if (cap != 4.0f) {
        float res = fmaxf(fmaf(q, cap, -x), -3.4028234663852886e38f);
        q = fmaf(-res, inv_cap, q);
    }
    return cap * ptx_tanh_approx(q);
}

__device__ __forceinline__ float eval_situ(
    float gate, float up, float gamma, float gate_cap, float up_cap
) {
    float sig = ptx_sigmoid_approx(gate);
    float g = exact_softcap(gate, gate_cap);
    float u = exact_softcap(up, up_cap);
    return ((g * sig) * u) * gamma;
}

// ============================================================================
// Interleaved Softcapped SwiGLU (sm_90a, bitwise-exact with Triton _swiglu_kernel)
// Input:  gate_up [R, 2304] bf16 (interleaved gate, up), weights [R] fp32, src2dst [R] int32
// Output: out [R, 1152] bf16
// Grid uses row in blockIdx.x (supports up to 2^31 - 1 rows).
// ============================================================================
__global__ void swiglu_interleaved_sm90_kernel(
    const uint4* __restrict__ GateUp,    // [R, 288] uint4 (4 (gate, up) bf16 pairs)
    const float* __restrict__ Weights,   // [R]
    const int32_t* __restrict__ Src2Dst, // [R]
    uint2* __restrict__ Out,             // [R, 288] uint2 (4 bf16 outputs)
    float gate_cap,
    float up_cap
) {
    const int row = blockIdx.x;
    if (Src2Dst[row] < 0) return;

    const int col = blockIdx.y * blockDim.x + threadIdx.x; // 0..287
    if (col >= 288) return;

    const float gamma = __ldg(Weights + row);
    const uint4 gu = GateUp[(size_t)row * 288 + col];

    auto eval_one = [&](uint32_t pair) -> float {
        float g = __uint_as_float(pair << 16);
        float u = __uint_as_float(pair & 0xFFFF0000u);
        return eval_situ(g, u, gamma, gate_cap, up_cap);
    };

    float y0 = eval_one(gu.x);
    float y1 = eval_one(gu.y);
    float y2 = eval_one(gu.z);
    float y3 = eval_one(gu.w);

    uint2 out_v;
    out_v.x = float2_to_bf16x2_u32(y0, y1);
    out_v.y = float2_to_bf16x2_u32(y2, y3);
    Out[(size_t)row * 288 + col] = out_v;
}

} // anonymous namespace

void swiglu_interleaved_sm90(
    torch::Tensor gate_up,
    torch::Tensor weights,
    torch::Tensor src2dst,
    torch::Tensor out,
    double gate_cap,
    double up_cap
) {
    int rows = gate_up.size(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (rows <= 128) {
        swiglu_interleaved_sm90_kernel<<<dim3(rows, 3), dim3(96), 0, stream>>>(
            reinterpret_cast<const uint4*>(gate_up.data_ptr()),
            weights.data_ptr<float>(),
            src2dst.data_ptr<int32_t>(),
            reinterpret_cast<uint2*>(out.data_ptr()),
            static_cast<float>(gate_cap),
            static_cast<float>(up_cap)
        );
    } else {
        swiglu_interleaved_sm90_kernel<<<dim3(rows, 1), dim3(288), 0, stream>>>(
            reinterpret_cast<const uint4*>(gate_up.data_ptr()),
            weights.data_ptr<float>(),
            src2dst.data_ptr<int32_t>(),
            reinterpret_cast<uint2*>(out.data_ptr()),
            static_cast<float>(gate_cap),
            static_cast<float>(up_cap)
        );
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("swiglu_interleaved_sm90", &swiglu_interleaved_sm90);
}
