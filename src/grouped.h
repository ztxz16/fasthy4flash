#pragma once
#include "weights.h"
#include <cuda_runtime.h>

namespace hy {
struct PeerRows;
struct Tile {
    int expert, first, valid;
};
struct Grouped {
    int *slots;
    Tile *tiles;
    static constexpr int Counters = 2; // Wide tiles and short tails.
    static constexpr int Counts = Counters + Experts;
    int *total;
    __host__ __device__ Grouped tails(int n) const { return {slots, tiles + n * Routes / 32, total + 1}; }
    template <int Packs>
    void route(cudaStream_t stream, int n, Partition part, const Task *tasks, const int *map = nullptr) const;
    template <bool Gate, bool Packed, int Packs, bool Split = false>
    void project(cudaStream_t stream, int n, Partition part, Expert e, const Task *p, B *mid, B *out,
                 const PeerRows *peers = nullptr) const;
    template <bool Packed = true, int Packs = Packed ? 4 : 1>
    void launch(cudaStream_t stream, int n, int keep, Expert e, const Task *p, B *mid, B *out) const;
    void quantizedPhase(cudaStream_t s, int n, Partition part, Expert e, const Task *p, B *mid, B *out,
                        bool gate, const int *map = nullptr) const;
    void stagedInt4(cudaStream_t s, int n, int keep, Expert e, const Task *p, B *mid, B *out,
                    const int *map) const;
    void quantized(cudaStream_t s, int n, int keep, Expert e, const Task *p, B *mid, B *out,
                   const int *map = nullptr) const;
    void run(cudaStream_t s, int n, int keep, Expert e, const Task *p, B *mid, B *out, bool packed) const;
    void shard(cudaStream_t s, int n, const Shard &part, const Task *p, B *mid, B *out, bool gate,
               bool packed, const PeerRows *peers = nullptr) const;
};
} // namespace hy
