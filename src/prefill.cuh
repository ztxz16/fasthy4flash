#pragma once
#include "cache.cuh"

namespace hy {
// A long sliding chunk already has the projected [row,head,448] layout.
// Rotate just the positional columns and defer updating the history until
// all readers of the old ring have finished.
__global__ void rotateSliding(Cache cache, const int *base, B *q, const B *kva, B *pe) {
    int row = blockIdx.y, head = blockIdx.x * 4 + threadIdx.x / 64, t = threadIdx.x % 64;
    int phase = cache.rotary(*base + row, t);
    B *x = q + (row * 64 + head) * 256 + 192;
    B rotated = rope(x, t, phase, 1e4f);
    if (!head)
        pe[row * 64 + t] = rope(kva + row * 576 + 512, t, phase, 1e4f);
    __syncwarp();
    x[t] = rotated;
}

__global__ void commitSliding(Cache cache, const int *base, const B *kv, const B *pe, int n) {
    int row = n - 1 - blockIdx.y, slot = (*base + row) % cache.capacity;
    constexpr int vectors = 64 * 448 / 8;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    reinterpret_cast<Vec *>(cache.kv)[slot * vectors + i] =
        reinterpret_cast<const Vec *>(kv)[row * vectors + i];
    if (i < 8)
        reinterpret_cast<Vec *>(cache.pe)[slot * 8 + i] = reinterpret_cast<const Vec *>(pe)[row * 8 + i];
}

// Pair two full 16-row sliding windows when the second starts exactly
// 16 keys later. Share both K and V loads, but retain each window's
// original softmax reduction and MMA order.
constexpr int PairStride = 544 + 8;
constexpr int PairBytes = 32 * PairStride * sizeof(float);

// A CTA processes one or two groups of causal queries of a single head.
// The union of the sliding windows fits in on-chip memory. Longer global
// windows use the indexer scratch, which is free until the next layer.
// Normalize once with the attention sink before rounding P to BF16 for PV.
template <int Heads, int Limit, bool Direct = false, bool Paired = false>
__global__ void tiledAttention(const int *base, Cache cache, const B *q, const B *gate, const float *sinks,
                               int n, B *output, float *work, int offset = 0, const B *chunk = nullptr,
                               const B *rotated = nullptr) {
    constexpr bool local = Heads == 64;
    static_assert(!Paired || (local && Direct && Limit == 528));
    constexpr int sets = Paired ? 2 : 1;
    // Stagger the eight score rows read by each MMA warp across banks.
    constexpr int stride = Paired ? PairStride : Direct ? Limit + 8 : Limit;
    constexpr bool onChip = Limit == 528;
    __shared__ float shared[onChip && !Paired ? 16 * stride : 1];
    extern __shared__ float windows[];
    int head = blockIdx.x, first = blockIdx.y * sets * 16;
    float *scores = Paired ? windows : onChip ? shared : work + (blockIdx.y * Heads + head) * 16 * stride;
    int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    int row = lane / 4, part = (lane % 4) * 2;
    int position = *base + offset;
    int start = Paired ? position + first - 511 : local ? max(0, position + first - 511) : 0;
    int stop = Paired ? position + first + 32 : position + min(n, first + 16);
    int length = Paired ? 528 : (stop - start + 15) & ~15;
    int relative = position + first - start;
    int ring = local ? start % cache.capacity : 0;
    auto index = [&](int i) {
        int j = min(i, stop - start - 1);
        if constexpr (Direct) {
            if (start + j >= position)
                return start + j - position;
            int slot = ring + j;
            return (slot >= cache.capacity ? slot - cache.capacity : slot) - cache.capacity;
        } else if constexpr (local) {
            int slot = ring + j;
            return slot >= cache.capacity ? slot - cache.capacity : slot;
        } else
            return j;
    };
    auto address = [&](int i) -> const B * {
        int idx = index(i);
        if constexpr (Direct)
            return (idx < 0 ? cache.kv + (idx + cache.capacity) * Heads * 448 : chunk + idx * Heads * 448) +
                   head * 448;
        return cache.read(idx, Heads, base[-1]) + head * 448;
    };
    auto query = [&](int r) { return q + (min(n - 1, first + r) * Heads + head) * 256; };
    uint4 qr[sets][16];
#pragma unroll
    for (int h = 0; h < sets; ++h) {
        const B *q0 = query(h * 16 + row) + part, *q1 = query(h * 16 + row + 8) + part;
#pragma unroll
        for (int k = 0; k < 256; k += 16)
            qr[h][k / 16] = {pairB(q0 + k), pairB(q1 + k), pairB(q0 + k + 8), pairB(q1 + k + 8)};
    }
#pragma unroll 1
    for (int j = 8 * w; j < length + (sets - 1) * 16; j += 64) {
        int token = j + row;
        const B *key = address(token) + part;
        int idx = index(token);
        const B *pe =
            (Direct && idx >= 0 ? rotated + idx * 64 : cache.pe + (idx + (Direct ? cache.capacity : 0)) * 64) +
            part;
        Acc a[sets]{};
#pragma unroll
        for (int k = 0; k < 256; k += 16) {
            const B *p = k < 192 ? key + k : pe + (k - 192);
            unsigned u = pairB(p), v = pairB(p + 8);
#pragma unroll
            for (int h = 0; h < sets; ++h) {
                auto x = qr[h][k / 16];
                mma(a[h], x.x, x.y, x.z, x.w, u, v);
            }
        }
        auto write = [&](int r, int col, float val) {
            int delta = relative + r - col;
            scores[r * stride + col] =
                delta >= 0 && (!local || delta < 512) && col < stop - start ? val * (1.f / 16) : -CUDART_INF_F;
        };
#pragma unroll
        for (int h = 0; h < sets; ++h) {
            int r = row + h * 16;
            write(r, j + part, a[h].x);
            write(r, j + part + 1, a[h].y);
            write(r + 8, j + part, a[h].z);
            write(r + 8, j + part + 1, a[h].w);
        }
    }
    __syncthreads();
    for (int r = w; r < sets * 16; r += 8) {
        float *p = scores + r * stride + (r & 16);
        float mx = sinks[head];
        for (int i = 2 * lane; i < length; i += 64)
            mx = fmaxf(mx, fmaxf(p[i], p[i + 1]));
        mx = warp<true>(mx);
        float sum = 0;
        for (int i = 2 * lane; i < length; i += 64) {
            float a = __expf(p[i] - mx), b1 = __expf(p[i + 1] - mx);
            p[i] = a;
            p[i + 1] = b1;
            sum += a + b1;
        }
        float inv = 1.f / (warp(sum) + __expf(sinks[head] - mx));
        for (int i = 2 * lane; i < length; i += 64)
            p[i] = __uint_as_float(bits(b(p[i] * inv), b(p[i + 1] * inv)));
    }
    __syncthreads();
    Acc acc[sets][4]{};
    int col = w * 32 + row * 4;
    auto accumulate = [&](int k, int begin, int end) {
        auto value = [&](int j) {
            return *reinterpret_cast<const ushort4 *>(address(k + part + j) + 192 + col);
        };
        ushort4 x = value(0), y = value(1), z = value(8), u = value(9);
#pragma unroll
        for (int h = begin; h < end; ++h) {
            auto prob = [&](int r, int j) {
                return __float_as_uint(scores[(r + h * 16) * stride + k + part + j]);
            };
            auto step = [&](int j, B a, B b1, B c, B d) {
                mma(acc[h][j], prob(row, 0), prob(row + 8, 0), prob(row, 8), prob(row + 8, 8), bits(a, b1),
                    bits(c, d));
            };
            step(0, x.x, y.x, z.x, u.x);
            step(1, x.y, y.y, z.y, u.y);
            step(2, x.z, y.z, z.z, u.z);
            step(3, x.w, y.w, z.w, u.w);
        }
    };
    // Only the first window sees the first 16 keys, and only the
    // second sees the last 16. The middle 512 keys feed both.
    if constexpr (Paired)
        accumulate(0, 0, 1);
    constexpr int unrollPV = Direct ? 8 : 1;
#pragma unroll unrollPV
    for (int k = (sets - 1) * 16; k < length; k += 16)
        accumulate(k, 0, sets);
    if constexpr (Paired)
        accumulate(528, 1, 2);
    auto write = [&](int r, int c, float v) {
        if (first + r >= n)
            return;
        int offset = ((first + r) * Heads + head) * 256 + w * 32 + c;
        output[offset] = b(roundB(v) * roundB(sig(f(gate[offset]))));
    };
#pragma unroll
    for (int h = 0; h < sets; ++h) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c = part * 4 + j, r = row + h * 16;
            write(r, c, acc[h][j].x);
            write(r, c + 4, acc[h][j].y);
            write(r + 8, c, acc[h][j].z);
            write(r + 8, c + 4, acc[h][j].w);
        }
    }
}

inline bool prepareSliding(int device) {
    int limit = 0;
    GPU(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    if (limit < PairBytes)
        return false;
    GPU(cudaFuncSetAttribute(tiledAttention<64, 528, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             PairBytes));
    return true;
}
} // namespace hy
