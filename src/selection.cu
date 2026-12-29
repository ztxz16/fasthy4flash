#include "selection.h"
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

namespace hy {
// Sort 1024 or 2048 scores per CTA. Keep the leading 512 across
// successive stable merges, then reserve the last slot for this group.
template <int N>
__device__ inline void rankGroups(int own, const float *scores, int stride, int *chosen,
                                  const GroupList *list) {
    int count = list ? list[blockIdx.x].count : own;
    chosen += blockIdx.x * 512;
    scores += size_t(blockIdx.x) * stride;
    using Sort = cub::BlockRadixSort<float, 256, N, int>;
    __shared__ typename Sort::TempStorage buf;
    float keys[N];
    int ids[N];
    for (int offset = 512; offset == 512 || offset < count; offset += (256 * N - 512)) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            int idx = threadIdx.x * N + j;
            if (idx < 512 && offset > 512)
                continue;
            int g = offset + idx - 512;
            keys[j] = g >= count ? -CUDART_INF_F : scores[g];
            ids[j] = g;
        }
        Sort(buf).SortDescending(keys, ids);
        __syncthreads();
    }
    if (threadIdx.x < 512 / N)
        for (int j = 0; j < N; ++j) {
            int k = threadIdx.x * N + j;
            if (k == 511)
                chosen[k] = own;
            else
                chosen[k] = count < own ? list[blockIdx.x].id[ids[j]] : ids[j];
        }
}
template <int N>
__global__ void selectGroups(const int *base, const float *scores, int stride, int *chosen,
                             const Placement *rows, const GroupList *list, int offset) {
    int pos = rows ? rows[blockIdx.x].position : *base + offset + blockIdx.x;
    if (pos < 2048)
        return;
    int own = pos / 4;
    if (N == 8 && own <= 1024)
        rankGroups<4>(own, scores, stride, chosen, list);
    else
        rankGroups<N>(own, scores, stride, chosen, list);
}
__device__ inline float indexNorm(const B *p) {
    float s = 0;
#pragma unroll
    for (int j = 0; j < 128; j += 32) {
        float v = f(p[threadIdx.x % 32 + j]);
        s = fmaf(v, v, s);
    }
    return sqrtf(warp(s));
}
__global__ void indexMaxNorm(const B *keys, int count, unsigned *maximum) {
    int key = blockIdx.x * 8 + threadIdx.x / 32;
    float norm = key < count ? indexNorm(keys + key * 128) : 0.f;
    float mx = reduce<true>(norm);
    if (!threadIdx.x)
        atomicMax(maximum, __float_as_uint(mx));
}

__device__ inline unsigned indexOrder(float x) {
    unsigned bits = __float_as_uint(x);
    return bits ^ (int(bits) < 0 ? ~0u : 0x80000000u);
}

// For long prefills, radix-select a superset of the first 511 groups,
// then sort just one tile. Scanning candidates in group order preserves
// the stable tie break of rankGroups, even for a row of identical scores.
__global__ void selectLongGroups(const int *base, const float *scores, int stride, int *chosen, int offset, int step) {
    int row = blockIdx.x, own = (*base + offset + row * step) / 4, t = threadIdx.x;
    if (own < 512)
        return;
    scores += size_t(row) * stride;
    chosen += row * 512;
    using Scan = cub::BlockScan<int, 256>;
    using Sort = cub::BlockRadixSort<float, 256, 4, int>;
    __shared__ union {
        struct {
            typename Scan::TempStorage scan;
            unsigned bins[256];
            int ids[1024];
        } work;
        typename Sort::TempStorage sort;
    } tmp;
    __shared__ unsigned prefix;
    __shared__ int rank, candidates;
    if (!t) {
        prefix = 0;
        rank = 511;
        candidates = own;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0 && candidates > 1024; shift -= 8) {
        unsigned p = prefix, mask = ~(0xffffffffu >> (24 - shift));
        int target = rank;
        tmp.work.bins[t] = 0;
        __syncthreads();
        for (int i = t; i < own; i += 256) {
            float x = scores[i];
            unsigned key = indexOrder(x == 0.f ? 0.f : x);
            if ((key & mask) == p) {
                unsigned digit = (key >> shift) & 255;
                unsigned peers = __match_any_sync(__activemask(), digit);
                if ((t & 31) == __ffs(peers) - 1)
                    atomicAdd(&tmp.work.bins[digit], __popc(peers));
            }
        }
        __syncthreads();
        int hits = tmp.work.bins[255 - t], before;
        Scan(tmp.work.scan).ExclusiveSum(hits, before);
        if (before < target && before + hits >= target) {
            prefix = p | ((255u - t) << shift);
            rank = target - before;
            candidates = 511 - rank + hits;
        }
        __syncthreads();
    }
    unsigned cut = prefix;
    int ties = candidates > 1024 ? rank : 1024;
    int found = 0;
    for (int start = 0; start < own; start += 2048) {
        int first = start + t * 8;
        unsigned greater = 0, equal = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (first + j < own) {
                float x = scores[first + j];
                unsigned key = indexOrder(x == 0.f ? 0.f : x);
                greater |= unsigned(key > cut) << j;
                equal |= unsigned(key == cut) << j;
            }
        }
        int before, total;
        Scan(tmp.work.scan).ExclusiveSum((__popc(greater) << 16) + __popc(equal), before, total);
        __syncthreads();
        int quota = max(0, ties - (before & 65535));
        int dst = found + (before >> 16) + min(ties, before & 65535);
        unsigned bits = greater | equal;
        while (bits) {
            int j = __ffs(bits) - 1;
            if ((greater & (1u << j)) || quota-- > 0)
                tmp.work.ids[dst++] = first + j;
            bits &= bits - 1;
        }
        int used = min(ties, total & 65535);
        ties -= used;
        found += (total >> 16) + used;
    }
    __syncthreads();
    float keys[4];
    int ids[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = t * 4 + j;
        ids[j] = i < found ? tmp.work.ids[i] : -1;
        keys[j] = i < found ? scores[ids[j]] : -CUDART_INF_F;
    }
    __syncthreads();
    Sort(tmp.sort).SortDescending(keys, ids);
    if (t < 128)
        for (int j = 0; j < 4; ++j)
            chosen[t * 4 + j] = t * 4 + j == 511 ? own : ids[j];
}

// Only the lower edge of the rank-511 bucket is needed. A score below
// that edge by more than both rounding margins cannot reach rank 511.
// Compact in original group order so stable sorting preserves ties.
__global__ void indexFilter(const int *base, const B *q, const B *weights, const float *scores, int stride,
                            const unsigned *maxNorm, GroupList *lists) {
    int row = blockIdx.x, pos = *base + row, count = pos / 4;
    if (pos < 2048)
        return;
    int t = threadIdx.x, lane = t % 32, w = t / 32;
    GroupList &list = lists[row];
    if (count <= 1024) {
        if (!t)
            list.count = count;
        return;
    }
    float bound = 0;
    for (int h = w; h < 16; h += 8)
        bound += fabsf(f(weights[row * 16 + h])) * indexNorm(q + row * 2048 + h * 128);
    __shared__ unsigned hist[256], prefix;
    __shared__ int rank;
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ float margin;
    float total = reduce(lane == 0 ? bound : 0.f);
    if (!t) {
        // Cauchy-Schwarz bounds the absolute product sum, even for
        // cancellation and negative weights. Allow 2^-14 per score for
        // FP32 reduction differences and include both sides of the cut.
        margin = total * __uint_as_float(*maxNorm) * 0x1p-13f + 1e-28f;
        prefix = 0;
        rank = 511;
    }
    scores += size_t(row) * stride;
    __syncthreads();
    for (int shift = 24; shift >= 16; shift -= 8) {
        hist[t] = 0;
        unsigned mask = shift == 24 ? 0 : 0xff000000u;
        unsigned p = prefix;
        int target = rank;
        __syncthreads();
        for (int i = t; i < count; i += 256) {
            unsigned key = indexOrder(scores[i]);
            if ((key & mask) == p) {
                unsigned digit = (key >> shift) & 255;
                unsigned peers = __match_any_sync(__activemask(), digit);
                if (lane == __ffs(peers) - 1)
                    atomicAdd(&hist[digit], __popc(peers));
            }
        }
        __syncthreads();
        int num = hist[255 - t], before;
        Scan(tmp).ExclusiveSum(num, before);
        if (before < target && before + num >= target) {
            prefix = p | ((255u - t) << shift);
            rank = target - before;
        }
        __syncthreads();
    }
    float threshold = __uint_as_float(prefix ^ (prefix >> 31 ? 0x80000000u : ~0u)) - margin;
    if (!isfinite(threshold)) {
        if (!t)
            list.count = count;
        return;
    }
    int found = 0;
    for (int start = 0; start < count && found <= 1024; start += 1024) {
        int i = start + 4 * t, num = 0, ids[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int id = i + j;
            if (id < count && scores[id] >= threshold)
                ids[num++] = id;
        }
        int off, sum;
        Scan(tmp).ExclusiveSum(num, off, sum);
        __syncthreads();
        if (found + sum <= 1024) {
            for (int j = 0; j < num; ++j)
                list.id[found + off + j] = ids[j];
        }
        found += sum;
    }
    if (!t)
        list.count = found < 511 || found > 1024 ? count : found;
}

void launchNorm(cudaStream_t stream, const B *keys, int count, unsigned *maximum) {
    indexMaxNorm<<<(count + 7) / 8, 256, 0, stream>>>(keys, count, maximum);
}
void launchFilter(cudaStream_t stream, int n, const int *base, const B *q, const B *weights,
                  const float *scores, int stride, const unsigned *maximum, GroupList *lists) {
    indexFilter<<<n, 256, 0, stream>>>(base, q, weights, scores, stride, maximum, lists);
}
void launchSelect(cudaStream_t stream, int n, const int *base, const float *scores, int stride, int *chosen,
                  const Placement *rows, const GroupList *list, int offset, int step) {
    if (step > 1 || (n >= 32 && stride > 2048 && !list && !rows))
        selectLongGroups<<<n, 256, 0, stream>>>(base, scores, stride, chosen, offset, step);
    else if (n <= 8)
        selectGroups<8><<<n, 256, 0, stream>>>(base, scores, stride, chosen, rows, list, offset);
    else
        selectGroups<4><<<n, 256, 0, stream>>>(base, scores, stride, chosen, rows, list, offset);
}
} // namespace hy
