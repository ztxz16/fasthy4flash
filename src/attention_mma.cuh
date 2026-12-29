#pragma once
#include "primitives.cuh"
#include <cuda_fp16.h>

namespace hy {
// SM75 has no native BF16 MMA. Keep the resident inputs unmodified,
// and only use the packed path when all operands round-trip exactly.
// The FP32 accumulator and softmax reduction order are unchanged.
inline bool turingAttention(int device) {
#ifdef __CUDA_ARCH_LIST__
    // A compute_70 image can run on Turing but has no SM75 kernel bodies.
    constexpr int targets[] = {__CUDA_ARCH_LIST__};
    bool built = false;
    for (int target : targets)
        built |= target == 750;
    if (!built)
        return false;
#endif
    int major, minor;
    GPU(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    GPU(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    return major == 7 && minor == 5;
}

constexpr float AttentionShift = 1024.f;
constexpr float ProbabilityShift = 32768.f;

__device__ inline Vec shiftedAttention(Vec v, bool &wide, float shift = AttentionShift) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
    wide = true; // A compute_70 image may be JIT-compiled for Turing.
#endif
#pragma unroll
    for (auto &val : v.x) {
        float x = f(val) * shift;
        auto h = __float2half_rn(x);
        wide |= !isfinite(x) || __half2float(h) != x;
        val = __half_as_ushort(h);
    }
    return v;
}

template <bool Packed> __device__ inline B attentionProb(float val) {
    if constexpr (!Packed)
        return b(val);
    // After BF16 rounding only probabilities below 2^-32 can lose bits.
    // The absolute error from rounding in the subnormal range is <= 2^-40.
    return __half_as_ushort(__float2half_rn(roundB(val) * ProbabilityShift));
}

template <bool Packed>
__device__ inline void attentionMma(Acc &a, unsigned x0, unsigned x1, unsigned x2, unsigned x3, unsigned y0,
                                   unsigned y1) {
    if constexpr (!Packed)
        return mma(a, x0, x1, x2, x3, y0, y1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    auto step = [&](unsigned x, unsigned z, unsigned y) {
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                     : "+f"(a.x), "+f"(a.y), "+f"(a.z), "+f"(a.w)
                     : "r"(x), "r"(z), "r"(y));
    };
    step(x0, x1, y0);
    step(x2, x3, y1);
#endif
}
} // namespace hy
