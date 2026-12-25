#pragma once
#include "weights.h"
#include <cuda_runtime.h>

namespace hy {
struct Tile {
    int expert, first, valid;
};
struct Grouped {
    int *slots;
    Tile *tiles;
    int *total;
    template <int Packs> void route(cudaStream_t stream, int n, Partition part, const Task *tasks) const;
    template <bool Gate, bool Packed, int Packs, bool Split = false>
    void project(cudaStream_t stream, int n, Partition part, Expert e, const Task *p, B *mid, B *out) const;
    template <bool Packed = true, int Packs = Packed ? 4 : 1>
    void launch(cudaStream_t stream, int n, int keep, Expert e, const Task *p, B *mid, B *out) const;
    void run(cudaStream_t s, int n, int keep, Expert e, const Task *p, B *mid, B *out, bool packed) const;
    void shard(cudaStream_t s, int n, const Shard &part, const Task *p, B *mid, B *out, bool gate,
               bool packed) const;
};
} // namespace hy
