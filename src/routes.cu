#include "grouped.h"
#include "check.h"
#include <cub/block/block_scan.cuh>

namespace hy {
// Host launch and device grouping must agree on who fills the slot counts.
constexpr int ParallelScatterRows = 4096;
// Top-k is unique per token. Slot order within an expert is immaterial:
// each projection writes to the original token and route before reduction.
template <class TaskT>
__device__ inline void scatter(const TaskT *tasks, int n, int begin, int keep, const int *map, int *slots,
                               int *counts, int i) {
    int e = tasks[i / Routes].id[i % Routes];
    if (map)
        e = map[e];
    if (e >= begin && e < keep)
        slots[e * n + atomicAdd(counts + e, 1)] = i;
}
template <class TaskT>
__global__ void scatterRoutes(const TaskT *tasks, int n, int begin, int keep, const int *map, int *slots,
                              int *counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * Routes)
        scatter(tasks, n, begin, keep, map, slots, counts, i);
}
template <int Packs, class TaskT>
__global__ void groupRoutes(const TaskT *tasks, int n, int keep, int *slots, Tile *tiles, int *total, int begin,
                            const int *map) {
    using Scan = cub::BlockScan<int, Experts>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ int counts[Experts];
    int tid = threadIdx.x, count, offset = 0, sum = 0;
    if (n >= ParallelScatterRows) {
        count = total[Grouped::Counters + tid];
    } else {
        counts[tid] = 0;
        __syncthreads();
        for (int i = tid; i < n * Routes; i += Experts)
            scatter(tasks, n, begin, keep, map, slots, counts, i);
        __syncthreads();
        count = counts[tid];
    }
    constexpr int rows = Packs * 8;
    if constexpr (Packs == 8) {
        // Each wide tile consumes at least 33 slots. Store at most one
        // short tile per expert after the wide list, in the same scratch.
        int r = count % rows;
        int tail = r > 0 && r <= 32;
        auto shortTiles = Grouped{slots, tiles, total}.tails(n);
        Scan(scan).ExclusiveSum(tail, offset, sum);
        if (!tid)
            *shortTiles.total = sum;
        if (tail) {
            count -= r;
            shortTiles.tiles[offset] = {tid, tid * n + count, r};
        }
        __syncthreads();
    }
    Scan(scan).ExclusiveSum((count + rows - 1) / rows, offset, sum);
    if (!tid)
        *total = sum;
    for (int j = 0; j < count; j += rows)
        tiles[offset + j / rows] = {tid, tid * n + j, min(rows, count - j)};
}
template <int Packs>
void Grouped::route(cudaStream_t stream, int n, Partition part, const Task *tasks, const int *map) const {
    if (n >= ParallelScatterRows) {
        int *counts = total + Counters;
        GPU(cudaMemsetAsync(counts, 0, Experts * sizeof(int), stream));
        scatterRoutes<<<(n * Routes + 255) / 256, 256, 0, stream>>>(tasks, n, part.begin, part.end, map, slots,
                                                                    counts);
    }
    groupRoutes<Packs><<<1, Experts, 0, stream>>>(tasks, n, part.end, slots, tiles, total, part.begin, map);
}
template <int Packs>
void Grouped::routeCompact(cudaStream_t stream, int n, Partition part, const CompactTask *tasks,
                           const int *map) const {
    if (n >= ParallelScatterRows) {
        int *counts = total + Counters;
        GPU(cudaMemsetAsync(counts, 0, Experts * sizeof(int), stream));
        scatterRoutes<<<(n * Routes + 255) / 256, 256, 0, stream>>>(tasks, n, part.begin, part.end, map, slots,
                                                                    counts);
    }
    groupRoutes<Packs><<<1, Experts, 0, stream>>>(tasks, n, part.end, slots, tiles, total, part.begin, map);
}
template void Grouped::route<1>(cudaStream_t, int, Partition, const Task *, const int *) const;
template void Grouped::route<2>(cudaStream_t, int, Partition, const Task *, const int *) const;
template void Grouped::route<4>(cudaStream_t, int, Partition, const Task *, const int *) const;
template void Grouped::route<8>(cudaStream_t, int, Partition, const Task *, const int *) const;
template void Grouped::routeCompact<8>(cudaStream_t, int, Partition, const CompactTask *, const int *) const;
} // namespace hy
