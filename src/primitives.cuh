#pragma once
#include "weights.h"
#include "check.h"
#include "mma.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

namespace hy {
using BF = __nv_bfloat16;
__device__ inline float f(B v) {
    return __bfloat162float(__ushort_as_bfloat16(v));
}
__device__ inline B b(float x) {
    return __bfloat16_as_ushort(__float2bfloat16(x));
}
__device__ inline float roundB(float x) {
    return f(b(x));
}
__device__ inline float sig(float x) {
    return 1.f / (1.f + __expf(-x));
}
__device__ inline B silu(float gate, float up, bool clamp) {
    if (clamp) {
        gate = fminf(gate, 10.f);
        up = fmaxf(-10.f, fminf(up, 10.f));
    }
    return b(roundB(gate * sig(gate)) * up);
}
template <bool Max = false> __device__ inline float warp(float v) {
#pragma unroll
    for (int n = 16; n; n >>= 1) {
        float x = __shfl_xor_sync(0xffffffff, v, n);
        v = Max ? fmaxf(v, x) : v + x;
    }
    return v;
}
template <bool Max = false> __device__ inline float reduce(float v) {
    __shared__ float data[32];
    const int tid = threadIdx.x, lane = tid % 32;
    v = warp<Max>(v);
    __syncthreads();
    if (lane == 0)
        data[tid / 32] = v;
    __syncthreads();
    return warp<Max>(lane < blockDim.x / 32 ? data[lane] : (Max ? -CUDART_INF_F : 0.f));
}
__device__ inline float rms(const B *x, int n, float eps = 1e-5f) {
    float sum = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = f(x[i]);
        sum = fmaf(v, v, sum);
    }
    return rsqrtf(reduce(sum) / n + eps);
}
__device__ inline B norm(B x, float r, B weight) {
    return b(roundB(f(x) * r) * f(weight));
}
struct alignas(16) Vec {
    B x[8];
};
__device__ inline Vec vec(const B *x) {
    return *reinterpret_cast<const Vec *>(x);
}
__device__ inline float f8(Byte x) {
    return __half2float(__nv_cvt_fp8_to_halfraw(x, __NV_E4M3));
}
__device__ inline void unpack4(unsigned bits, float (&values)[4]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        auto pair = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(bits >> (16 * i), __NV_E4M3)));
        values[2 * i] = pair.x;
        values[2 * i + 1] = pair.y;
    }
}

// Reassemble a lane's eight BF16s. The common high exponent bits
// come from the constant unless this lane is in the exception bitmap.
__device__ __forceinline__ Vec restore(MatrixView w, int i) {
    auto p = static_cast<const unsigned *>(w.w);
    int group = i / 256, lane = (i / 8) % 32;
    auto h = reinterpret_cast<const uint2 *>(p + group * 96)[lane];
    unsigned z = p[group * 96 + 64 + lane];
    uint2 idx = reinterpret_cast<const uint2 *>(w.tails)[group];
    unsigned other = 0xbbbbbbbbU;
    if (idx.x & (1u << lane)) {
        unsigned before = __popc(idx.x & ((1u << lane) - 1));
        other = w.tails[(w.n * w.k / 256) * 2 + idx.y + before];
    }
    unsigned a = (z & 0x87878787u) | (other & 0x78787878u);
    unsigned b = (z & 0x78787878u) | (other & 0x87878787u);
    b = __funnelshift_r(b, b, 4);
    uint4 v{__byte_perm(h.x, a, 0x5140), __byte_perm(h.x, a, 0x7362), __byte_perm(h.y, b, 0x5140),
            __byte_perm(h.y, b, 0x7362)};
    return *reinterpret_cast<Vec *>(&v);
}
__device__ inline float dot8(Vec a, Vec z, float sum) {
#pragma unroll
    for (int j = 0; j < 8; ++j)
        sum = fmaf(f(a.x[j]), f(z.x[j]), sum);
    return sum;
}
template <bool FP8, int K = 0> __device__ inline float dotRow(MatrixView w, const B *x, int row) {
    float v = 0;
    if constexpr (!FP8) {
        // Unpacked rows stream once. Avoid displacing the activation
        // vector and the following projection's inputs from the cache.
        if (!w.tails) {
            auto q = static_cast<const B *>(w.w) + size_t(row) * w.k;
#pragma unroll 4
            for (int col = (threadIdx.x % 32) * 8; col < w.k; col += 256) {
                auto words = __ldcs(reinterpret_cast<const uint4 *>(q + col));
                v = dot8(*reinterpret_cast<const Vec *>(&words), vec(x + col), v);
            }
            return warp(v);
        }
        for (int col = (threadIdx.x % 32) * 8; col < w.k; col += 256)
            v = dot8(restore(w, row * w.k + col), vec(x + col), v);
    } else {
        int width = K ? K : w.k;
        auto q = static_cast<const Byte *>(w.w) + size_t(row) * width;
        auto scale = w.scale + (row / 128) * (width / 128);
        for (int col = (threadIdx.x % 32) * 4; col < width; col += 128) {
            auto src = reinterpret_cast<const unsigned *>(q + col);
            unsigned block = K ? __ldcs(src) : *src;
            auto z = *reinterpret_cast<const unsigned long long *>(x + col);
            float partial = 0, values[4];
            unpack4(block, values);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                partial = fmaf(values[j], f(B(z >> (16 * j))), partial);
            v = fmaf(partial, f(scale[col / 128]), v);
        }
    }
    return warp(v);
}
__device__ inline unsigned bits(B x, B y) {
    return unsigned(x) | (unsigned(y) << 16);
}
__device__ inline unsigned pairB(const B *p) {
    return *reinterpret_cast<const unsigned *>(p);
}

struct ImageSpan {
    int begin, rows, cols;
    __device__ bool contains(int pos) const { return pos >= begin && pos < begin + rows * cols; }
    __device__ int position(int pos, int channel) const {
        if (!rows || pos < begin)
            return pos;
        if (!contains(pos))
            return pos - rows * cols + max(rows, cols);
        int pair = channel / 2, axis = pair < 30 ? pair % 3 : 0;
        return begin + (axis == 1 ? (pos - begin) / cols : axis == 2 ? (pos - begin) % cols : 0);
    }
};
} // namespace hy
