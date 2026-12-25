#pragma once
#include "primitives.cuh"

namespace hy {
static __global__ void expand(MatrixView w, B *out) {
    int col = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    int row = col / w.k;
    if (row >= w.n)
        return;
    auto bits = *(const unsigned long long *)(static_cast<const Byte *>(w.w) + col);
    float s = f(w.scale[(row / 128) * (w.k / 128) + col % w.k / 128]);
    Vec v;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        v.x[j] = b(f8(bits >> (j * 8)) * s);
    *reinterpret_cast<Vec *>(out + col) = v;
}

// Sign + E4M3 magnitude occupy the BF16 sign and the low exponent/mantissa
// bits. The resulting value is smaller by exactly 2^120, including the
// subnormals. The loader checks that scaling by 2^120 fits in BF16.
__device__ inline unsigned projectionPair(unsigned word, int high, unsigned scaled) {
    unsigned v = __byte_perm(word, 0, high ? 0x3322 : 0x1100);
    unsigned raw = ((v & 0x007f007fu) << 4) | (v & 0x80008000u);
#if __CUDA_ARCH__ >= 900
    unsigned result;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(raw), "r"(scaled));
    return result;
#else
    auto v2 = __hmul2(*reinterpret_cast<__nv_bfloat162 *>(&raw), *reinterpret_cast<__nv_bfloat162 *>(&scaled));
    return *reinterpret_cast<unsigned *>(&v2);
#endif
}

// Two alternating 64-column tiles. Each warp produces 64x64 outputs.
// Convert each weight once per 256 input rows, before (not after) BF16 MMA.
constexpr int ProjectionBytes = 2 * (256 + 128) * 64 * sizeof(B);
template <int Columns, int K>
__global__ void projectW8(const B *__restrict__ x, const Byte *__restrict__ w, const B *__restrict__ scales,
                          B *__restrict__ y) {
    extern __shared__ __align__(16) B sm[];
    int m = blockIdx.y * 256, n = blockIdx.x * 128;
    int t = threadIdx.x, lane = t % 32, warp = t / 32;
    int row = warp / 2 * 64, col = warp % 2 * 64;
    auto addr = [](int r, int v) { return r * 64 + ((v ^ (r & 7)) * 8); };
    auto stage = [&](int i) { return sm + (i & 1) * (256 + 128) * 64; };
    auto fetch = [&](int i) {
#pragma unroll
        for (int j = t; j < 256 * 8; j += 256)
            copyAsync16(__cvta_generic_to_shared(stage(i) + addr(j / 8, j % 8)),
                        x + (m + j / 8) * K + i * 64 + j % 8 * 8);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    struct Packed {
        uint4 data[2];
        unsigned scale;
    };
    auto load = [&](int i) {
        Packed p;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int o = t + j * 256;
            p.data[j] = *reinterpret_cast<const uint4 *>(w + (n + o / 4) * K + i * 64 + o % 4 * 16);
        }
        unsigned scale = scales[n / 128 * (K / 128) + i / 2] + (120 << 7);
        p.scale = scale | (scale << 16);
        return p;
    };
    auto unpack = [&](int i, Packed p) {
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            int o = t + l * 256;
            auto d = p.data[l];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                unsigned a = j ? d.z : d.x, b = j ? d.w : d.y;
                uint4 v = {projectionPair(a, 0, p.scale), projectionPair(a, 1, p.scale),
                           projectionPair(b, 0, p.scale), projectionPair(b, 1, p.scale)};
                *reinterpret_cast<uint4 *>(stage(i) + 256 * 64 + addr(o / 4, o % 4 * 2 + j)) = v;
            }
        }
    };
    Acc out[4][8]{};
    fetch(0);
    unpack(0, load(0));
    Packed future = load(1);
#pragma unroll 2
    for (int i = 0; i < K / 64; ++i) {
        auto next = future;
        future = load(min(i + 2, K / 64 - 1));
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (i + 1 < K / 64)
            fetch(i + 1);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint4 a[4], b[4];
            int v = l * 2 + lane / 16;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int r = j * 16 + lane % 16;
                a[j] = loadMatrix4(__cvta_generic_to_shared(stage(i) + addr(row + r, v)));
                b[j] = loadMatrix4(__cvta_generic_to_shared(stage(i) + 256 * 64 + addr(col + r, v)));
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                auto u = a[j];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    auto z = b[k];
                    mma(out[j][2 * k], u.x, u.y, u.z, u.w, z.x, z.z);
                    mma(out[j][2 * k + 1], u.x, u.y, u.z, u.w, z.y, z.w);
                }
            }
        }
        if (i + 1 < K / 64)
            unpack(i + 1, next);
    }
#pragma unroll
    for (int a = 0; a < 4; ++a) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int r = m + row + a * 16 + lane / 4, c = n + col + j * 8 + 2 * (lane % 4);
            auto v = out[a][j];
            *reinterpret_cast<__nv_bfloat162 *>(y + r * Columns + c) = __floats2bfloat162_rn(v.x, v.y);
            *reinterpret_cast<__nv_bfloat162 *>(y + (r + 8) * Columns + c) = __floats2bfloat162_rn(v.z, v.w);
        }
    }
}

inline bool prepareProjection(int device) {
    int limit = 0, major = 0;
    GPU(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    GPU(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (limit < ProjectionBytes || major != 12)
        return false;
    GPU(cudaFuncSetAttribute(projectW8<16384, Hidden>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             ProjectionBytes));
    GPU(cudaFuncSetAttribute(projectW8<Hidden, 16384>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             ProjectionBytes));
    return true;
}
} // namespace hy
