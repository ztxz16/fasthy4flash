#pragma once
#include "cache.cuh"
#include "attention_mma.cuh"

namespace hy {
// A long sliding chunk already has the projected [row,head,448] layout.
// Rotate just the positional columns and defer updating the history until
// all readers of the old ring have finished.
__global__ void rotateSliding(Cache cache, const int *base, B *q, const B *kva, B *pe) {
    int row = blockIdx.y, head = blockIdx.x * 4 + threadIdx.x / 64, t = threadIdx.x % 64;
    int phase = cache.rotary(*base + row, t);
    B *x = q + (row * gridDim.x * 4 + head) * 256 + 192;
    B rotated = rope(x, t, phase, 1e4f);
    if (!head)
        pe[row * 64 + t] = rope(kva + row * 576 + 512, t, phase, 1e4f);
    __syncwarp();
    x[t] = rotated;
}

// Compute cos/sin once per token across all sliding heads. Supports compact 64-wide
// PE input (kvaStride=64, kvaOff=0) as well as full 576-wide kva (576, 512).
__global__ void rotateSlidingFast(Cache cache, const int *base, B *q, const B *kva, B *pe, int heads,
                                  int kvaStride = 576, int kvaOff = 512) {
    int row = blockIdx.x, t = threadIdx.x;
    int pos = *base + row;
    __shared__ float cs[32], sn[32];
    if (t < 32) {
        float angle = pos * __powf(1e4f, -float(t) / 32.f);
        __sincosf(angle, &sn[t], &cs[t]);
    }
    __syncthreads();
    if (t < 32) {
        unsigned u = reinterpret_cast<const unsigned *>(kva + row * kvaStride + kvaOff)[t];
        float x0 = f(B(u)), x1 = f(B(u >> 16));
        reinterpret_cast<unsigned *>(pe + row * 64)[t] =
            bits(b(x0 * cs[t] - x1 * sn[t]), b(x1 * cs[t] + x0 * sn[t]));
    }
    for (int idx = t; idx < heads * 32; idx += 256) {
        int h = idx / 32, pair = idx % 32;
        auto *ptr = reinterpret_cast<unsigned *>(q + (row * heads + h) * 256 + 192) + pair;
        unsigned u = *ptr;
        float x0 = f(B(u)), x1 = f(B(u >> 16));
        *ptr = bits(b(x0 * cs[pair] - x1 * sn[pair]), b(x1 * cs[pair] + x0 * sn[pair]));
    }
}

__global__ void commitSliding(Cache cache, const int *base, const B *kv, const B *pe, int n) {
    int row = n - 1 - blockIdx.y, slot = (*base + row) % cache.capacity;
    int vectors = gridDim.x * blockDim.x;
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
template <int Heads, int Limit, bool Direct = false, bool Paired = false, bool Packed = false,
          bool Window = Direct || Heads != 32>
__global__ void tiledAttention(const int *base, Cache cache, const B *q, const B *gate, const float *sinks,
                               int n, B *output, float *work, int offset = 0, const B *chunk = nullptr,
                               const B *rotated = nullptr, int rowOffset = 0,
                               const int *wide = nullptr, int headOffset = 0) {
    constexpr bool local = Window;
    static_assert(!Packed || (Direct && !Paired && local));
    static_assert(!Paired || (local && Direct && Limit == 528));
    constexpr int sets = Paired ? 2 : 1;
    // Stagger the eight score rows read by each MMA warp across banks.
    constexpr int stride = Paired ? PairStride : Direct ? Limit + 8 : Limit;
    constexpr bool onChip = Limit == 528;
    __shared__ float shared[onChip && !Paired ? 16 * stride : 1];
    extern __shared__ __align__(8) float windows[];
    int head = (Packed ? blockIdx.y : blockIdx.x) + headOffset;
    int first = rowOffset + (Packed ? blockIdx.x : blockIdx.y) * sets * 16;
    if (wide && bool(wide[head - headOffset]) == Packed)
        return;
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
        if constexpr (Packed)
            return chunk + ((head - headOffset) * n + min(n - 1, first - 511 + i)) * 448;
        // Paired CTAs are entirely inside this chunk. Their 544th
        // load is masked, but must still have a valid address.
        if constexpr (Paired)
            return chunk + ((first - 511 + i) * Heads + head) * 448;
        int idx = index(i);
        if constexpr (Direct)
            return (idx < 0 ? cache.kv + (idx + cache.capacity) * Heads * 448 : chunk + idx * Heads * 448) +
                   head * 448;
        return cache.read(idx, Heads, base[-1]) + head * 448;
    };
    auto query = [&](int r) { return q + (min(n - 1, first + r) * Heads + head) * 256; };
    auto queryPair = [](const B *p) {
        if constexpr (Packed) {
            auto x = __floats2half2_rn(f(p[0]) * AttentionShift, f(p[1]) * AttentionShift);
            return bits(__half_as_ushort(x.x), __half_as_ushort(x.y));
        }
        return pairB(p);
    };
    uint4 qr[sets][16];
#pragma unroll
    for (int h = 0; h < sets; ++h) {
        const B *q0 = query(h * 16 + row) + part, *q1 = query(h * 16 + row + 8) + part;
#pragma unroll
        for (int k = 0; k < 256; k += 16)
            qr[h][k / 16] = {queryPair(q0 + k), queryPair(q1 + k), queryPair(q0 + k + 8), queryPair(q1 + k + 8)};
    }
#pragma unroll 1
    for (int j = 8 * w; j < length + (sets - 1) * 16; j += 64) {
        int token = j + row;
        const B *key = address(token) + part;
        int idx = Paired ? first - 511 + token : index(token);
        const B *pe = (Paired || (Direct && idx >= 0) ? rotated + idx * 64
                                                      : cache.pe + (idx + (Direct ? cache.capacity : 0)) * 64) +
                      part;
        Acc a[sets]{};
#pragma unroll
        for (int k = 0; k < 256; k += 16) {
            const B *p = k < 192 ? key + k : pe + (k - 192);
            unsigned u = k < 192 ? pairB(p) : queryPair(p);
            unsigned v = k < 192 ? pairB(p + 8) : queryPair(p + 8);
#pragma unroll
            for (int h = 0; h < sets; ++h) {
                auto x = qr[h][k / 16];
                attentionMma<Packed>(a[h], x.x, x.y, x.z, x.w, u, v);
            }
        }
        auto write = [&](int r, int col, float val) {
            int delta = relative + r - col;
            scores[r * stride + col] =
                delta >= 0 && (!local || delta < 512) && col < stop - start ? val * (Packed ? 1.f / (16 * AttentionShift * AttentionShift) : 1.f / 16) : -CUDART_INF_F;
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
    if constexpr (Paired) {
        // A full 528-key window has nine pairs per lane at most.
        // Keep them live through max, sum and normalization, leaving
        // the order of both warp reductions unchanged.
#pragma unroll 1
        for (int r = w; r < sets * 16; r += 8) {
            constexpr int pairs = (Limit + 63) / 64;
            float2 z[pairs];
            float *p = scores + r * stride + (r & 16);
            float mx = sinks[head];
#pragma unroll
            for (int j = 0; j < pairs; ++j) {
                int i = j * 64 + 2 * lane;
                z[j] = (i < length) ? *reinterpret_cast<float2 *>(p + i)
                                    : make_float2(-CUDART_INF_F, -CUDART_INF_F);
                mx = fmaxf(mx, fmaxf(z[j].x, z[j].y));
            }
            mx = warp<true>(mx);
            float sum = 0;
#pragma unroll
            for (int j = 0; j < pairs; ++j) {
                z[j].x = __expf(z[j].x - mx);
                z[j].y = __expf(z[j].y - mx);
                sum += z[j].x + z[j].y;
            }
            float inv = 1.f / (warp(sum) + __expf(sinks[head] - mx));
#pragma unroll
            for (int j = 0; j < pairs; ++j) {
                int i = j * 64 + 2 * lane;
                if (i < length)
                    p[i] = __uint_as_float(bits(b(z[j].x * inv), b(z[j].y * inv)));
            }
        }
    } else {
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
                p[i] = __uint_as_float(bits(attentionProb<Packed>(p[i] * inv), attentionProb<Packed>(p[i + 1] * inv)));
        }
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
                attentionMma<Packed>(acc[h][j], prob(row, 0), prob(row + 8, 0), prob(row, 8), prob(row + 8, 8), bits(a, b1),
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
    constexpr int unrollPV = Paired ? 4 : Direct ? 8 : 1;
#pragma unroll unrollPV
    for (int k = (sets - 1) * 16; k < length; k += 16)
        accumulate(k, 0, sets);
    if constexpr (Paired)
        accumulate(528, 1, 2);
    auto write = [&](int r, int c, float v) {
        if (first + r >= n)
            return;
        int offset = ((first + r) * Heads + head) * 256 + w * 32 + c;
        if constexpr (Packed)
            v *= 1.f / (ProbabilityShift * AttentionShift);
        constexpr int extra = local ? 64 - Heads : 0;
        output[offset + (first + r) * extra * 256] = b(roundB(v) * roundB(sig(f(gate[offset]))));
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

// Pack half the heads at a time, grouped by head to keep adjacent
// windows in L2. Check the Q and rotary operands in the same pass.
template <int Heads>
static __global__ void packSliding(const B *q, const B *kv, const B *pe, int n, int first, B *dst, int *wide) {
    int h = blockIdx.x;
    bool bad = false;
    for (int i = threadIdx.x; i < 8 * 56; i += 256) {
        int row = blockIdx.y * 8 + i / 56, v = i % 56;
        if (row >= n)
            continue;
        int src = row * Heads + first + h;
        Vec a = shiftedAttention(vec(kv + (src * 56 + v) * 8), bad);
        reinterpret_cast<Vec *>(dst)[(h * n + row) * 56 + v] = a;
        if (v < 32)
            shiftedAttention(vec(q + (src * 32 + v) * 8), bad);
        else if (v < 40)
            shiftedAttention(vec(pe + row * 64 + (v - 32) * 8), bad);
    }
    if (__syncthreads_or(bad) && !threadIdx.x)
        atomicExch(wide + h, 1);
}

// A short prefix can still need the previous ring. Leave the final
// partial window (including the masked lookahead) on the guarded path.
template <int Heads = 64>
inline void slidingTiles(cudaStream_t stream, Cache c, const int *base, int n, const B *q, const B *kv,
                         const B *keys, const B *gate, const float *sink, B *att, bool pair, B *work = nullptr) {
    int pairs = pair && n > 544 ? (n - 513) / 32 : 0;
    auto single = [&](int start, int count) {
        tiledAttention<Heads, 528, true><<<dim3(Heads, (count + 15) / 16), 256, 0, stream>>>(
            base, c, q, gate, sink, n, att, nullptr, 0, kv, keys, start);
    };
    if (work && n >= 1024) {
        // The first 512 queries may refer to the previous ring. Never
        // overwrite that ring until both halves of the chunk are done.
        single(0, 512);
        constexpr int heads = Heads < 32 ? Heads : 32;
        static_assert(heads * 448 + 2 * heads <= Routes * Width);
        auto wide = reinterpret_cast<int *>(work + size_t(n) * heads * 448);
        int tiles = (n - 512 + 15) / 16;
        for (int h = 0; h < Heads; h += heads) {
            GPU(cudaMemsetAsync(wide, 0, heads * sizeof(int), stream));
            packSliding<Heads><<<dim3(heads, (n + 7) / 8), 256, 0, stream>>>(q, kv, keys, n, h, work, wide);
            tiledAttention<Heads, 528, true, false, true><<<dim3(tiles, heads), 256, 0, stream>>>(
                base, c, q, gate, sink, n, att, nullptr, 0, work, keys, 512, wide, h);
            tiledAttention<Heads, 528, true><<<dim3(heads, tiles), 256, 0, stream>>>(
                base, c, q, gate, sink, n, att, nullptr, 0, kv, keys, 512, wide, h);
        }
        return;
    }
    if (!pairs)
        return single(0, n);
    single(0, 512);
    tiledAttention<Heads, 528, true, true><<<dim3(Heads, pairs), 256, PairBytes, stream>>>(
        base, c, q, gate, sink, n, att, nullptr, 0, kv, keys, 512);
    int tail = 512 + pairs * 32;
    single(tail, n - tail);
}

template <int Heads = 64> inline bool prepareSliding(int device) {
    int limit = 0;
    GPU(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    if (limit < PairBytes)
        return false;
    GPU(cudaFuncSetAttribute(tiledAttention<Heads, 528, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             PairBytes));
    return true;
}
} // namespace hy
