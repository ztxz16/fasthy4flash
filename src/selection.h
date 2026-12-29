#pragma once
#include "cache.cuh"

namespace hy {
struct GroupList {
    int id[1024], count;
};
__device__ inline void scoreGroup(const B *query, const B *weights, const B *groups, float *scores,
                                  int stride, int row, int g) {
    int lane = threadIdx.x % 32;
    auto key = groups + g * 128;
    float v = 0;
#pragma unroll 4
    for (int h = 0; h < 16; ++h) {
        float dot = 0;
#pragma unroll
        for (int i = lane; i < 128; i += 32)
            dot = fmaf(f(query[row * 2048 + h * 128 + i]), f(key[i]), dot);
        v += fmaxf(warp(dot), 0.f) * f(weights[row * 16 + h]);
    }
    if (!lane)
        scores[size_t(row) * stride + g] = v;
}
// One 128-thread CTA for each four historical groups. New groups are
// private to their pooling CTA until this kernel completes. That CTA
// scores them for the strictly later rows of the verification block.
constexpr int HistoryTiles = 128;
__device__ inline void scoreIndexTile(int tile, int start, const B *queries, const B *weights,
                                      const B *groups, float *scores, int stride) {
    int pos = start + blockIdx.y, warpId = threadIdx.x / 32;
    if (tile < 0) {
        if (pos % 4 == 3) {
            __syncthreads();
            for (int r = blockIdx.y + 1 + warpId; r < gridDim.y; r += 4)
                if (start + r >= 2048)
                    scoreGroup(queries, weights, groups, scores, stride, r, pos / 4);
        }
    } else if (pos >= 2048)
        for (int g = tile * 4 + warpId; g < start / 4; g += HistoryTiles * 4)
            scoreGroup(queries, weights, groups, scores, stride, blockIdx.y, g);
}
void launchNorm(cudaStream_t stream, const B *keys, int count, unsigned *maximum);
void launchFilter(cudaStream_t stream, int n, const int *base, const B *q, const B *weights,
                  const float *scores, int stride, const unsigned *maximum, GroupList *lists);
void launchSelect(cudaStream_t stream, int n, const int *base, const float *scores, int stride, int *chosen,
                  const Placement *rows = nullptr, const GroupList *list = nullptr, int offset = 0, int step = 1);
void selectSharedIndex(cudaStream_t stream, const int *base, int n, int past, int block, const B *q,
                       const B *weights, const B *keys, float *scores, int groups, B *scratch, int *chosen);
} // namespace hy
