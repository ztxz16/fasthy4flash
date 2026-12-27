#pragma once
#include "attention.cuh"
#include "matmul.h"

namespace hy {
// Map the union of the selected four-token pages. The map is scratch for a
// single attention call. Pages beyond the staging capacity stay addressable
// in pinned memory, so no query loses a key even for disjoint selections.
__global__ void markPages(const int *base, const int *selection, int hot, int limit, int *map, int *pages,
                          int *count) {
    int pos = *base + int(blockIdx.x);
    int k = threadIdx.x;
    if (pos < 2048 && k > pos / 4)
        return;
    int id = pos < 2048 ? k : selection[blockIdx.x * 512 + k];
    if (id * 4 >= base[-1] - hot)
        return;
    if (atomicCAS(map + id, -1, -2) == -1) {
        int slot = atomicAdd(count, 1);
        if (slot < limit) {
            pages[slot] = id;
            atomicExch(map + id, slot);
        }
    }
}
__global__ void gatherPages(const int *base, Cache c, int limit, const int *pages, const int *count, B *out) {
    int last = base[-1] - c.hot;
    int n = min(*count, limit);
    int vectors = c.rowUnits(32) / 8;
    auto src = reinterpret_cast<const Vec *>(c.cold);
    auto dst = reinterpret_cast<Vec *>(out);
    for (int i = blockIdx.x; i < n * 4; i += gridDim.x) {
        int pos = pages[i / 4] * 4 + i % 4;
        if (pos < last)
            for (int j = threadIdx.x; j < vectors; j += blockDim.x)
                dst[i * vectors + j] = src[size_t(pos) * vectors + j];
    }
}
struct ColdWorkspace {
    int groups = 0, limit = 0;
    int *map = nullptr, *pages = nullptr, *count = nullptr;
    B *data = nullptr;
    template <class Pool> void init(Pool &pool, const Options &o) {
        if (!o.kvmem || o.kvmem == o.context)
            return;
        groups = (o.context + 3) / 4;
        limit = std::min(2048, (o.context - o.kvmem + 3) / 4);
        map = pool.template allocate<int>(groups);
        pages = pool.template allocate<int>(limit);
        count = pool.template allocate<int>(1);
        data = pool.template allocate<B>(limit * 4 * globalRowUnits(o.kvBits, o.mla != Mla::Off));
    }
    void stage(const Matmul &mm, Cache &c, const int *input, const int *chosen, int n, int high) const {
        if (!c.cold || c.rows || n == 1)
            return;
        auto s = mm.stream;
        if (high >= 0) {
            int cold = high - c.hot;
            if (cold <= 0)
                return;
            // Large MLA chunks often touch far more than 2048 distinct pages.
            // Between the input and output projections the FP8 expansion
            // buffer is idle. Stage the whole latent prefix once on the same
            // stream, avoiding repeated PCIe reads from individual warps.
            size_t elements = size_t(cold) * c.rowUnits(32);
            B *dst = cold <= limit * 4 ? data : nullptr;
            if (!dst && n >= 512 && c.latent() && elements <= Matmul::ScratchElements)
                dst = mm.scratch;
            if (dst) {
                GPU(cudaMemcpyAsync(dst, c.cold, elements * sizeof(B), cudaMemcpyHostToDevice, s));
                c.cold = dst;
                return;
            }
        }
        GPU(cudaMemsetAsync(map, 255, groups * sizeof(int), s));
        GPU(cudaMemsetAsync(count, 0, sizeof(int), s));
        markPages<<<n, 512, 0, s>>>(input, chosen, c.hot, limit, map, pages, count);
        gatherPages<<<512, 256, 0, s>>>(input, c, limit, pages, count, data);
        c.staged = data;
        c.remap = map;
    }
};
} // namespace hy
