#pragma once
#include "ssd.h"

namespace hy::host {
struct Work;
struct Kernels {
    HostIsa isa;
    const char *name;
    int (*batchSize)(Format);
    void (*compute)(const Work &, int tid, bool gate);
    void (*sum)(const Task &, const B *, B *);
};
extern const Kernels generic, avx2, avx512bw, avx512bf16;
const Kernels &select(HostIsa ceiling);

// All backends operate on the same route list and the original packed weights.
// Only the controller owns these buffers. Workers borrow them for one phase.
struct Work {
    const int threads;
    const Format format;
    const Kernels &kernels;
    const int batchLimit;
    struct alignas(64) Intermediate {
        B data[Width];
    };
    std::unique_ptr<Intermediate[]> mid;
    std::vector<int> jobs, ordered;
    struct Batch {
        int first, n;
    };
    std::vector<Batch> batches;
    Expert source;
    std::unique_ptr<SsdCache> cache;
    const Task *tasks = nullptr;
    B *out = nullptr;
    int skip = 0, count = 0;

    Work(int workers, int chunk, Format type, const Kernels &backend)
        : threads(workers), format(type), kernels(backend), batchLimit(backend.batchSize(type)),
          mid(new Intermediate[size_t(chunk) * Routes]), jobs(chunk * Routes) {
        if (batchLimit > 1) {
            ordered.resize(jobs.size());
            batches.reserve(jobs.size());
        }
    }
    SsdCache::View resolve(int id) const {
        return cache ? cache->resolved[id] : SsdCache::View{source, size_t(id - skip) * Width};
    }
};

} // namespace hy::host
