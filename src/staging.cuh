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
__global__ void gatherPages(const int *base, Cache c, int limit, const int *pages, const int *count, B *out,
                            const int *slots = nullptr) {
    int last = base[-1] - c.hot;
    int n = min(*count, limit);
    int vectors = c.units * 32 / 8;
    auto src = reinterpret_cast<const Vec *>(c.cold);
    auto dst = reinterpret_cast<Vec *>(out);
    for (int i = blockIdx.x; i < n * 4; i += gridDim.x) {
        int pos = pages[i / 4] * 4 + i % 4;
        int row = slots ? 4 * slots[i / 4] + i % 4 : i;
        if (pos < last)
            for (int j = threadIdx.x; j < vectors; j += blockDim.x)
                dst[row * vectors + j] = src[size_t(pos) * vectors + j];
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
        data = pool.template allocate<B>(limit * 4 * 32 * cacheUnits(o, 32, false));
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
            size_t elements = size_t(cold) * 32 * c.units;
            B *dst = cold <= limit * 4 ? data : nullptr;
            if (!dst && n >= 512 && c.units == 512 / 32 && elements <= Matmul::ScratchElements)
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

// Draft positions attend to the same 512 selected four-token groups.
// Keep a private working set for each provider. Only fully spilled pages
// are immutable. Refill a partially spilled page even if its tag matches.
// The single CTA marks retained slots before assigning the vacant slots.
__global__ void planDraftPages(const int *base, const int *selected, int hot, int *map, int *tags, int *page,
                               int *dst, int *miss, int *last) {
    __shared__ int used[512], vacant[512], freeN, need;
    int k = threadIdx.x;
    if (k == 0)
        freeN = need = 0;
    used[k] = 0;
    int pos = *base - 1;
    int id = pos < 2048 ? k : selected[(pos % 8) * 512 + k];
    int cut = base[-1] - hot;
    int slot = id * 4 < cut ? map[id] : -1;
    int old = *last;
    __syncthreads();
    bool hit = slot >= 0 && id * 4 + 4 <= old;
    if (hit)
        used[slot] = 1;
    __syncthreads();
    if (!used[k]) {
        if (tags[k] >= 0)
            map[tags[k]] = -1;
        tags[k] = -1;
        vacant[atomicAdd(&freeN, 1)] = k;
    }
    __syncthreads();
    if (!hit && id * 4 < cut) {
        int i = atomicAdd(&need, 1);
        int t = vacant[i];
        tags[t] = id;
        map[id] = t;
        page[i] = id;
        dst[i] = t;
    }
    __syncthreads();
    if (!k) {
        *miss = need;
        *last = cut;
    }
}
struct DraftPages {
    int groups = 0;
    int *map = nullptr, *tags = nullptr, *pages = nullptr, *dst = nullptr, *miss = nullptr, *last = nullptr;
    B *data = nullptr;
    void reset(cudaStream_t s) {
        if (!map)
            return;
        GPU(cudaMemsetAsync(map, 255, (groups + 512 * 3 + 2) * sizeof(int), s));
    }
    template <class Pool> void init(Pool &p, cudaStream_t s, int len) {
        groups = (len + 3) / 4;
        map = p.template allocate<int>(groups + 512 * 3 + 2);
        tags = map + groups;
        pages = tags + 512;
        dst = pages + 512;
        miss = dst + 512;
        last = miss + 1;
        data = p.template allocate<B>(512 * 4 * 32 * 448);
        reset(s);
    }
    void gather(cudaStream_t s, Cache &c, const int *base, const int *sel) {
        planDraftPages<<<1, 512, 0, s>>>(base, sel, c.hot, map, tags, pages, dst, miss, last);
        gatherPages<<<512, 256, 0, s>>>(base, c, 512, pages, miss, data, dst);
        c.remap = map;
        c.staged = data;
    }
};
} // namespace hy
