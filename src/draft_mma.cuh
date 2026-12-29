#pragma once
#include "attention_mma.cuh"
#include "matmul.h"

namespace hy {
// DFly only. Pack eight activation rows into the idle MMA scratch. FP8
// weights stay in place. The mantissa and sign map to half with a bias
// difference of 8. Apply the compensation once per 128-column group.
__global__ void draftPack(Op a, Op b1, int n, B *scratch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.mat.k / 8) {
        i -= a.mat.k / 8;
        scratch += a.mat.k * 8;
        a = b1;
    }
    if (i >= a.mat.k / 8)
        return;
    int t = blockIdx.y;
    auto z = vec(a.x + min(t, n - 1) * a.mat.k + i * 8);
#pragma unroll
    for (auto &v : z.x)
        v = __half_as_ushort(__float2half_rn(f(v)));
    reinterpret_cast<Vec *>(scratch + t * a.mat.k)[i] = z;
}
__device__ inline unsigned draftPair(unsigned bits) {
    unsigned code = __byte_perm(bits, 0, 0x4140);
    return ((code & 0x007f007fu) << 7) | ((code & 0x00800080u) << 8);
}
__global__ void draftMma(Op a, Op b1, int n, const B *scratch, float *logits) {
    constexpr int Parts = 8;
    int row = blockIdx.x * 16;
    if (row >= a.mat.n) {
        row -= a.mat.n;
        scratch += a.mat.k * 8;
        a = b1;
    }
    const int lane = threadIdx.x % 32, warpId = threadIdx.x / 32;
    const int r = lane / 4, t = (lane % 4) * 2, k = a.mat.k;
    auto w = static_cast<const Byte *>(a.mat.w) + (row + r) * k;
    const B *scales = a.mat.scale + (row / 128) * (k / 128);
    Acc sum{};
    for (int offset = warpId * 128; offset < k; offset += Parts * 128) {
        Acc v{};
#pragma unroll
        for (int j = 0; j < 128; j += 32) {
            int pos = offset + j + (lane % 4) * 8;
            uint2 lo = *reinterpret_cast<const uint2 *>(w + pos);
            uint2 hi = *reinterpret_cast<const uint2 *>(w + 8 * k + pos);
            uint4 x = *reinterpret_cast<const uint4 *>(scratch + r * k + pos);
            attentionMma<true>(v, draftPair(lo.x), draftPair(hi.x), draftPair(lo.x >> 16),
                               draftPair(hi.x >> 16), x.x, x.y);
            attentionMma<true>(v, draftPair(lo.y), draftPair(hi.y), draftPair(lo.y >> 16),
                               draftPair(hi.y >> 16), x.z, x.w);
        }
        float scale = f(scales[offset / 128]) * 256.f;
        sum.x = fmaf(v.x, scale, sum.x);
        sum.y = fmaf(v.y, scale, sum.y);
        sum.z = fmaf(v.z, scale, sum.z);
        sum.w = fmaf(v.w, scale, sum.w);
    }
    __shared__ float4 partial[Parts][32];
    partial[warpId][lane] = make_float4(sum.x, sum.y, sum.z, sum.w);
    __syncthreads();
    if (warpId)
        return;
#pragma unroll
    for (int j = 1; j < Parts; ++j) {
        float4 p = partial[j][lane];
        sum.x += p.x;
        sum.y += p.y;
        sum.z += p.z;
        sum.w += p.w;
    }
    auto store = [&](int token, int idx, float val) {
        if (token < n) {
            if (logits)
                logits[token * Vocab + row + idx] = val;
            else
                a.y[token * a.mat.n + row + idx] = b(val);
        }
    };
    store(t, r, sum.x);
    store(t + 1, r, sum.y);
    store(t, r + 8, sum.z);
    store(t + 1, r + 8, sum.w);
}
__global__ void draftActivate(B *gate, const B *up) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    gate[i] = silu(f(gate[i]), f(up[i]), false);
}
inline void draftProject(Matmul &mm, int n, Op a, Op b1 = {}, float *logits = nullptr) {
    if (!mm.imma || n < 5 || !a.mat.scale || (b1.mat.n && !b1.mat.scale))
        return logits ? projectHead(mm.stream, a.mat, a.x, n, logits) : mm.run(n, a, b1);
    draftPack<<<dim3((a.mat.k + b1.mat.k + 2047) / 2048, 8), 256, 0, mm.stream>>>(a, b1, n, mm.scratch);
    int blocks = (a.mat.n + b1.mat.n) / 16;
    draftMma<<<blocks, 256, 0, mm.stream>>>(a, b1, n, mm.scratch, logits);
}
} // namespace hy
