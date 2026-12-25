#include "grouped.h"
#include <cub/block/block_scan.cuh>

namespace hy {
// One entry per (expert, token). Top-k is unique within each token.
// The rightmost incomplete group is zero-padded in registers.
template <int Packs>
__global__ void groupRoutes(const Task *tasks, int n, int keep, int *slots, Tile *tiles, int *total,
                            int begin = 0) {
    using Scan = cub::BlockScan<int, Experts>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ int counts[Experts];
    int tid = threadIdx.x;
    counts[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n * Routes; i += Experts) {
        int e = tasks[i / Routes].id[i % Routes];
        if (e >= begin && e < keep)
            slots[e * n + atomicAdd(&counts[e], 1)] = i;
    }
    __syncthreads();
    int count = counts[tid], offset = 0, sum = 0;
    constexpr int rows = Packs * 8;
    Scan(scan).ExclusiveSum((count + rows - 1) / rows, offset, sum);
    if (!tid)
        *total = sum;
    for (int j = 0; j < count; j += rows)
        tiles[offset + j / rows] = {tid, tid * n + j, min(rows, count - j)};
}
template <int Packs> void Grouped::route(cudaStream_t stream, int n, Partition part, const Task *tasks) const {
    groupRoutes<Packs><<<1, Experts, 0, stream>>>(tasks, n, part.end, slots, tiles, total, part.begin);
}
template void Grouped::route<1>(cudaStream_t, int, Partition, const Task *) const;
template void Grouped::route<2>(cudaStream_t, int, Partition, const Task *) const;
template void Grouped::route<4>(cudaStream_t, int, Partition, const Task *) const;
} // namespace hy
