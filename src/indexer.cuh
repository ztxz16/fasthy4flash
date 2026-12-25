#pragma once
#include "selection.h"

namespace hy {
__global__ void scoreGroups(const int *base, const B *query, const B *weights, Cache cache, float *scores,
                            int stride) {
    int pos = cache.bind(base, blockIdx.y, 32);
    int group = blockIdx.x * 8 + threadIdx.x / 32;
    if (pos < 2048 || group >= pos / 4)
        return;
    int lane = threadIdx.x % 32;
    auto key = cache.groups + group * 128;
    float v = 0;
    for (int h = 0; h < 16; ++h) {
        float dot = 0;
#pragma unroll
        for (int i = lane; i < 128; i += 32)
            dot = fmaf(f(query[blockIdx.y * 2048 + h * 128 + i]), f(key[i]), dot);
        v += fmaxf(warp(dot), 0.f) * f(weights[blockIdx.y * 16 + h]);
    }
    if (!lane)
        scores[size_t(blockIdx.y) * stride + group] = v;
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
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load(0);
    Acc result[4]{};
#pragma unroll 1
    for (int h = 0; h < 16; ++h) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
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

inline GroupList *scorePrefill(cudaStream_t stream, const int *base, int n, int past, const B *queries,
                               const B *weights, const B *keys, float *scores, int stride, B *att) {
    int count = (past + n - 1) / 4;
    int tiles = (count + 63) / 64;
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
