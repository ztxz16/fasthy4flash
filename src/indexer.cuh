#pragma once
#include "attention_mma.cuh"
#include "selection.h"
#include <cuda_fp16.h>

namespace hy {
__global__ void scoreGroups(const int *base, const B *query, const B *weights, Cache cache, float *scores,
                            int stride) {
    int pos = cache.bind(base, blockIdx.y, 32);
    int group = blockIdx.x * 8 + threadIdx.x / 32;
    if (pos < 2048 || group >= pos / 4)
        return;
    scoreGroup(query, weights, cache.groups, scores, stride, blockIdx.y, group);
}
// A warp reuses all 16 query heads across adjacent pooled keys.
// The four FMA terms and XOR reduction retain the scalar indexer's order.
template <int Pack, bool Refine = false>
__global__ void scoreGroupTile(const int *base, const B *query, const B *weights, const B *keys, float *scores,
                               int stride, const GroupList *list = nullptr) {
    const int pos = *base + blockIdx.y;
    if (pos < 2048)
        return;
    const int count = Refine ? list[blockIdx.y].count : pos / 4;
    const int lane = threadIdx.x % 32;
    query += blockIdx.y * 2048 + lane;
    weights += blockIdx.y * 16;
    // A compact list fits sixteen CTAs. If more than 1024 candidates
    // compete at the cutoff, the same grid walks the full history.
    int first = (blockIdx.x * 8 + threadIdx.x / 32) * Pack;
    for (; first < count; first += gridDim.x * 8 * Pack) {
        float key[Pack][4], sum[Pack] = {};
#pragma unroll
        for (int g = 0; g < Pack; g++) {
            int idx = min(first + g, count - 1);
            if (Refine && count < pos / 4)
                idx = list[blockIdx.y].id[idx];
#pragma unroll
            for (int j = 0; j < 4; j++)
                key[g][j] = f(keys[idx * 128 + lane + j * 32]);
        }
#pragma unroll 4
        for (int h = 0; h < 16; h++) {
            float q[4];
#pragma unroll
            for (int j = 0; j < 4; j++)
                q[j] = f(query[h * 128 + j * 32]);
#pragma unroll
            for (int g = 0; g < Pack; g++) {
                float dot = 0;
#pragma unroll
                for (int j = 0; j < 4; j++)
                    dot = fmaf(q[j], key[g][j], dot);
                sum[g] += fmaxf(warp(dot), 0.f) * f(weights[h]);
            }
        }
#pragma unroll
        for (int g = 0; g < Pack; g++)
            if (lane == 0 && first + g < count)
                scores[size_t(blockIdx.y) * stride + first + g] = sum[g];
    }
}
// The indexer takes the original BF16 projections and pooled keys. Unlike
// attention each query has 16 signed head weights and only one shared key.
__global__ void indexMma(const int *base, const B *q, const B *weights, const B *keys, float *scores, int n,
                         int stride) {
    constexpr int Rows = 32, Stages = 2;
    constexpr int threads = Rows * 4;
    const int first = blockIdx.y * Rows, col = blockIdx.x * 64;
    const int last = *base + min(first + Rows, n) - 1;
    if (last < 2048 || col >= last / 4)
        return;
    __shared__ __align__(16) B qs[Stages][Rows][128], ks[64][128];
    int tid = threadIdx.x, lane = tid % 32, warpId = tid / 32;
    int m = warpId % (Rows / 16) * 16, k = warpId / (Rows / 16) * 32;
    int r = first + m + lane / 4;
    for (int i = tid; i < 64 * 16; i += threads) {
        int key = min(col + i / 16, last / 4 - 1);
        copyAsync16(matrixAddr(ks, i / 16, i % 16), keys + key * 128 + (i % 16) * 8);
    }
    auto load = [&](int h) {
#pragma unroll
        for (int i = tid; i < Rows * 16; i += threads) {
            int row = min(first + i / 16, n - 1);
            copyAsync16(matrixAddr(qs[h % Stages], i / 16, i % 16), q + row * 2048 + h * 128 + (i % 16) * 8);
        }
        commitCopies();
    };
    load(0);
    Acc result[4]{};
#pragma unroll 1
    for (int h = 0; h < 16; ++h) {
        waitCopies();
        __syncthreads();
        if (h != 15)
            load(h + 1);
        float w0 = f(weights[min(r, n - 1) * 16 + h]);
        float w1 = f(weights[min(r + 8, n - 1) * 16 + h]);
        Acc dot[4]{};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int v = i * 2 + lane / 16;
            auto a = loadMatrix4(matrixAddr(qs[h % Stages], m + lane % 16, v));
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                auto b = loadMatrix4(matrixAddr(ks, k + j * 16 + lane % 16, v));
                mma(dot[j * 2], a.x, a.y, a.z, a.w, b.x, b.z);
                mma(dot[j * 2 + 1], a.x, a.y, a.z, a.w, b.y, b.w);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            result[j].x += fmaxf(dot[j].x, 0.f) * w0;
            result[j].y += fmaxf(dot[j].y, 0.f) * w0;
            result[j].z += fmaxf(dot[j].z, 0.f) * w1;
            result[j].w += fmaxf(dot[j].w, 0.f) * w1;
        }
    }
    auto store = [&](int i, int j, float value) {
        if (i < n && j < stride)
            scores[size_t(i) * stride + j] = value;
    };
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = col + k + j * 8 + (lane % 4) * 2;
        store(r, c, result[j].x);
        store(r, c + 1, result[j].y);
        store(r + 8, c, result[j].z);
        store(r + 8, c + 1, result[j].w);
    }
}

__device__ inline Vec indexHalfRow(const B *src, int hLane, float &inv) {
    Vec v = vec(src + hLane * 8);
    float peak = 0.f;
#pragma unroll
    for (int c = 0; c < 8; ++c)
        peak = fmaxf(peak, fabsf(f(v.x[c])));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 1));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 2));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 4));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 8));
    int e = __float_as_uint(peak) >> 23;
    int power = min(48, max(-48, 135 - e));
    float shift = __uint_as_float((127 + power) << 23);
    inv = __uint_as_float((127 - power) << 23);
    Vec h;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        *reinterpret_cast<half2 *>(&h.x[2 * i]) = __floats2half2_rn(f(v.x[2 * i]) * shift, f(v.x[2 * i + 1]) * shift);
    return h;
}

// Each 64-key tile used to scale and convert the same query again. Store
// it once in the idle attention output, folding the inverse into the weight.
__global__ void packIndexQueries(const B *q, const B *weights, B *dst, float *scaled, int step = 1) {
    int head = blockIdx.x * 16 + threadIdx.x / 16, lane = threadIdx.x % 16;
    float inv;
    int src = blockIdx.x * step * 16 + threadIdx.x / 16;
    Vec h = indexHalfRow(q + src * 128, lane, inv);
    *reinterpret_cast<Vec *>(dst + head * 128 + lane * 8) = h;
    if (!lane)
        scaled[head] = f(weights[src]) * inv;
}

// SM75 FP16 Tensor Core indexer: per-row and per-key power-of-two scaling
// preserves exact 7-bit BF16 mantissas in 10-bit FP16 with FP32 accumulation.
__global__ void __launch_bounds__(128, 2)
indexMmaSm75(const int *base, const B *q, const B *weights, const B *keys, float *scores, int n, int stride,
             int offset = 0, const float *scaled = nullptr, int step = 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int Rows = 32, Cols = 64;
    const int first = blockIdx.y * Rows, col = blockIdx.x * Cols;
    const int last = *base + offset + (min(first + Rows, n) - 1) * step;
    if (last < 2048 || col >= last / 4)
        return;
    const int maxKey = last / 4 - 1;
    __shared__ __align__(16) B ks[Cols][128], qs[Rows][128];
    __shared__ float kInv[Cols], qInv[Rows];
    const int tid = threadIdx.x, lane = tid % 32, warpId = tid / 32;
    const int halfId = tid / 16, hLane = tid % 16; // 8 half-warps of 16 lanes (16 * 8 = 128 elems)
    const int wm = warpId / 2, wn = warpId % 2;    // 2 M-warps x 2 N-warps (16 x 32 per warp)
    const int g = lane / 4, p = (lane % 4) * 2;
    const int r0 = first + wm * 16 + g, r1 = r0 + 8;

    auto scaleRow = [&](const B *src, B *dstRow, float *invSlot, int rowIdx) {
        float inv;
        Vec h = indexHalfRow(src, hLane, inv);
        *reinterpret_cast<Vec *>(dstRow + (hLane ^ (rowIdx & 7)) * 8) = h;
        if (!hLane)
            *invSlot = inv;
    };

    // Load 64 keys once (8 iterations across 8 half-warps).
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        int row = it * 8 + halfId;
        int keyIdx = min(col + row, maxKey);
        scaleRow(keys + size_t(keyIdx) * 128, ks[row], &kInv[row], row);
    }
    __syncthreads();

    float ki0[4], ki1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c0 = wn * 32 + j * 8 + p;
        ki0[j] = kInv[c0];
        ki1[j] = kInv[c0 + 1];
    }

    auto smAddr = [](const void *basePtr, int row, int vecIdx) -> unsigned {
        return static_cast<unsigned>(__cvta_generic_to_shared(basePtr)) + (row * 16 + (vecIdx ^ (row & 7))) * 16u;
    };

    Acc result[4]{};
#pragma unroll 1
    for (int h = 0; h < 16; ++h) {
        // Load 32 queries for head h (4 iterations across 8 half-warps).
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            int row = it * 8 + halfId;
            int qRow = min(first + row, n - 1);
            auto src = q + size_t(qRow) * 2048 + h * 128;
            if (scaled)
                *reinterpret_cast<Vec *>(qs[row] + (hLane ^ (row & 7)) * 8) = vec(src + hLane * 8);
            else
                scaleRow(src, qs[row], &qInv[row], row);
        }
        __syncthreads();

        int id0 = min(r0, n - 1) * 16 + h;
        float w0 = scaled ? scaled[id0] : f(weights[id0]) * qInv[wm * 16 + g];
        int id1 = min(r1, n - 1) * 16 + h;
        float w1 = scaled ? scaled[id1] : f(weights[id1]) * qInv[wm * 16 + g + 8];
        Acc dot[4]{};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint4 qa;
            unsigned aAddr = smAddr(qs, wm * 16 + lane % 16, i * 2 + lane / 16);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(qa.x), "=r"(qa.y), "=r"(qa.z), "=r"(qa.w)
                         : "r"(aAddr));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint2 kb;
                unsigned bAddr = smAddr(ks, wn * 32 + j * 8 + lane % 8, i * 2 + (lane / 8) % 2);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(kb.x), "=r"(kb.y)
                             : "r"(bAddr));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                             : "+f"(dot[j].x), "+f"(dot[j].y), "+f"(dot[j].z), "+f"(dot[j].w)
                             : "r"(qa.x), "r"(qa.y), "r"(kb.x));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                             : "+f"(dot[j].x), "+f"(dot[j].y), "+f"(dot[j].z), "+f"(dot[j].w)
                             : "r"(qa.z), "r"(qa.w), "r"(kb.y));
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            result[j].x = fmaf(fmaxf(dot[j].x, 0.f), w0 * ki0[j], result[j].x);
            result[j].y = fmaf(fmaxf(dot[j].y, 0.f), w0 * ki1[j], result[j].y);
            result[j].z = fmaf(fmaxf(dot[j].z, 0.f), w1 * ki0[j], result[j].z);
            result[j].w = fmaf(fmaxf(dot[j].w, 0.f), w1 * ki1[j], result[j].w);
        }
        __syncthreads();
    }

    auto store = [&](int i, int j, float value) {
        if (i < n && j < stride)
            scores[size_t(i) * stride + j] = value;
    };
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = col + wn * 32 + j * 8 + p;
        store(r0, c, result[j].x);
        store(r0, c + 1, result[j].y);
        store(r1, c, result[j].z);
        store(r1, c + 1, result[j].w);
    }
#endif
}

// Only the first query of a block can influence earlier history. Slots
// freed from the low-score tail cover every group from that anchor up to
// the current position, including the incomplete current group in slot 511.
__global__ void expandIndexAnchors(const int *base, int step, const int *anchors, int *chosen) {
    int r = blockIdx.x, first = r / step;
    int anchor = (*base + first * step) / 4, own = (*base + r) / 4;
    int count = 511 - (own - anchor);
    for (int i = threadIdx.x; i < 512; i += blockDim.x)
        chosen[r * 512 + i] = i < count ? anchors[first * 512 + i] : anchor + i - count;
}

inline GroupList *scorePrefill(cudaStream_t stream, const int *base, int n, int past, const B *queries,
                               const B *weights, const B *keys, float *scores, int stride, B *att) {
    int count = (past + n - 1) / 4;
    int tiles = (count + 63) / 64;
    int dev = 0;
    GPU(cudaGetDevice(&dev));
    if (count >= 128 && n >= 32 && turingAttention(dev)) {
        indexMmaSm75<<<dim3(tiles, (n + 31) / 32), 128, 0, stream>>>(base, queries, weights, keys, scores, n, stride);
        return nullptr;
    }
    if (count <= 1536) {
        scoreGroupTile<8><<<dim3(tiles, n), 256, 0, stream>>>(base, queries, weights, keys, scores, stride);
        return nullptr;
    }
    // The attention output is idle until selection finishes.
    static_assert(sizeof(GroupList) + sizeof(unsigned) <= 8192 * sizeof(B));
    auto lists = reinterpret_cast<GroupList *>(att);
    auto maximum = reinterpret_cast<unsigned *>(lists + n);
    GPU(cudaMemsetAsync(maximum, 0, sizeof(unsigned), stream));
    launchNorm(stream, keys, count, maximum);
    indexMma<<<dim3(tiles, (n + 31) / 32), 128, 0, stream>>>(base, queries, weights, keys, scores, n, stride);
    launchFilter(stream, n, base, queries, weights, scores, stride, maximum, lists);
    scoreGroupTile<8, true>
        <<<dim3(16, n), 256, 0, stream>>>(base, queries, weights, keys, scores, stride, lists);
    return lists;
}
} // namespace hy
