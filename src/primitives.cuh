#pragma once
#include "weights.h"
#include "quant_blocks.h"
#include "check.h"
#include "mma.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

namespace hy {
// Track configuration per kernel and device. Different kernels can have the
// same function signature, and prefill workers can initialize them concurrently.
template <auto Kernel, cudaFuncAttribute Attribute, int Value> inline void configureKernel() {
    static thread_local unsigned configured = 0;
    int device = 0;
    GPU(cudaGetDevice(&device));
    unsigned bit = unsigned(device) < 32 ? 1u << device : 0;
    if (!(configured & bit)) {
        GPU(cudaFuncSetAttribute(Kernel, Attribute, Value));
        configured |= bit;
    }
}

// Extra CTAs issue one hint per L2 line. Grid Y divides a single
// weight prefix among all tokens, so a batch never rereads it per row.
constexpr int WeightLine = 128;
__device__ inline void prefetchTile(const void *weight, int first) {
    int tile = (blockIdx.x - first) * gridDim.y + blockIdx.y;
    int line = tile * blockDim.x + threadIdx.x;
    auto p = static_cast<const Byte *>(weight) + line * WeightLine;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}

// Full CPU, single-GPU and transient prefill matrices carry their own
// multiplier in the trailer. Shards use a common per-layer scale table.
struct NvWeights {
    const Byte *w, *sc;
    float global;
    __device__ NvWeights(const void *data, int slot, int plane, int row, int width, const NvScale *scale) {
        size_t matrix = plane == 2 ? slot : 2 * slot + plane;
        size_t bytes = scale ? size_t(width) * NvRowBytes : NvMatrix;
        auto p = static_cast<const Byte *>(data) + matrix * bytes;
        w = p + row * (Width / 2);
        sc = p + width * (Width / 2) + row * (Width / 16);
        global = scale ? scale[slot].v[plane] : *reinterpret_cast<const float *>(p + Matrix / 2 + Matrix / 16);
    }
};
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
// Only populated if every pair of devices can access each other.
struct PeerRows {
    B *dst[3]{};
    __device__ void publish(int index, B value) const {
        if (dst[0]) {
#pragma unroll
            for (int i = 0; i < 3; ++i)
                if (dst[i])
                    dst[i][index] = value;
        }
    }
    __device__ void store(int index, Vec v) const {
        if (dst[0]) {
#pragma unroll
            for (int i = 0; i < 3; ++i)
                if (dst[i])
                    reinterpret_cast<Vec *>(dst[i])[index] = v;
        }
    }
};
__device__ inline Vec vec(const B *x) {
    return *reinterpret_cast<const Vec *>(x);
}
__device__ inline float f8(Byte x) {
    return __half2float(__nv_cvt_fp8_to_halfraw(x, __NV_E4M3));
}
__device__ inline void unpack4(unsigned bits, float (&values)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    // Align each E4M3 payload with the low four exponent bits of
    // binary16. The two biases differ by eight. Rescale in FP32
    // before the first FMA, including for subnormals and signed zero.
    auto pair = [](unsigned code) {
        unsigned u = ((code & 0x007f007fu) << 7) | ((code & 0x00800080u) << 8);
        return __half22float2(*reinterpret_cast<__half2 *>(&u));
    };
    float2 even = pair(bits), odd = pair(bits >> 8);
    values[0] = even.x * 256.f;
    values[1] = odd.x * 256.f;
    values[2] = even.y * 256.f;
    values[3] = odd.y * 256.f;
    unsigned nanMask = ((bits & 0x7f7f7f7fu) + 0x01010101u) & 0x80808080u;
    if (nanMask) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (nanMask & (128u << (8 * j)))
                values[j] = __uint_as_float(0x7fffffff);
    }
#else
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        auto pair = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(bits >> (16 * i), __NV_E4M3)));
        values[2 * i] = pair.x;
        values[2 * i + 1] = pair.y;
    }
#endif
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
// The two half lanes encode exact integers in [1024,1039]. Remove
// the base and the INT4 zero point before the original FP32 FMAs.
__device__ __forceinline__ float2 unpackSignedPair(unsigned codes) {
    unsigned pair = (codes & 0x000f000fu) | 0x64006400u;
    return __half22float2(__hsub2(*reinterpret_cast<const __half2 *>(&pair), __float2half2_rn(1032.f)));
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
        if constexpr (K)
            w.k = K;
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
#pragma unroll (K == Hidden ? 6 : 3)
        for (int col = (threadIdx.x % 32) * 8; col < w.k; col += 256)
            v = dot8(restore(w, row * w.k + col), vec(x + col), v);
    } else {
        int width = K ? K : w.k;
        auto q = static_cast<const Byte *>(w.w) + size_t(row) * width;
        auto scale = w.scale + (row / 128) * (width / 128);
#pragma unroll (K == 1024 || K == Hidden ? 8 : 2)
        for (int col = (threadIdx.x % 32) * 4; col < width; col += 128) {
            auto src = reinterpret_cast<const unsigned *>(q + col);
            unsigned block = K ? __ldcs(src) : *src;
            auto z = *reinterpret_cast<const uint2 *>(x + col);
            float partial = 0, values[4];
            unpack4(block, values);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                partial = fmaf(values[j], f(B((j < 2 ? z.x : z.y) >> (16 * (j & 1)))), partial);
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

// Compact per-request layout. M-RoPE compresses each preceding grid into
// max(rows,cols) positions. Encoder outputs are packed without text gaps.
struct ImageSpan {
    int count, used;
    struct Grid {
        int begin, rows, cols, offset;
    } grids[8];
    __device__ int pixel(int pos) const {
        for (int j = 0; j < count; ++j) {
            const auto &g = grids[j];
            if (pos < g.begin)
                break;
            if (pos - g.begin < g.rows * g.cols)
                return g.offset + pos - g.begin;
        }
        return -1;
    }
    __device__ int position(int pos, int channel) const {
        int shift = 0;
        for (int j = 0; j < count; ++j) {
            const auto &g = grids[j];
            if (pos < g.begin)
                break;
            int relative = pos - g.begin;
            if (relative < g.rows * g.cols) {
                int pair = channel / 2, axis = pair < 30 ? pair % 3 : 0;
                return g.begin - shift + (axis == 1 ? relative / g.cols : axis == 2 ? relative % g.cols : 0);
            }
            shift += g.rows * g.cols - max(g.rows, g.cols);
        }
        return pos - shift;
    }
};
} // namespace hy
