#pragma once
#include "check.h"
#include "weights.h"
#include <cstdio>

namespace hy {
// Long-lived KV and weights have separate ownership. Scratch pointers in
// graph nodes must never move. Explicit arenas are hard limits per rank.
class Workspace {
    std::vector<void *> storage;
    Byte *base = nullptr;
    size_t capacity = 0, used = 0;
    int rank = 0;
    bool sealed = false;

  public:
    Workspace() = default;
    Workspace(const Workspace &) = delete;
    ~Workspace() {
        if (storage.empty())
            return;
        int prev = rank;
        cudaGetDevice(&prev);
        cudaSetDevice(rank);
        for (void *p : storage)
            cudaFree(p);
        if (prev != rank)
            cudaSetDevice(prev);
    }
    void init(int device, int mb) {
        rank = device;
        capacity = size_t(mb) << 20;
        if (capacity)
            base = persistent<Byte>(capacity);
    }
    template <class T> T *persistent(size_t n) {
        require(!sealed, "Device memory is sealed");
        auto &p = storage.emplace_back(nullptr);
        GPU(cudaMalloc(&p, n * sizeof(T)));
        return static_cast<T *>(p);
    }
    template <class T> T *allocate(size_t n) {
        require(!sealed, "Device workspace is sealed");
        auto offset = (used + 255) & ~size_t(255);
        used = offset + sizeof(T) * n;
        if (!base)
            return persistent<T>(n);
        if (used > capacity)
            throw std::runtime_error("--device-mb too small on GPU " + std::to_string(rank) + " (at least " +
                                     std::to_string((used + 1048575) >> 20) + " MiB so far)");
        return reinterpret_cast<T *>(base + offset);
    }
    void seal() {
        sealed = true;
        fprintf(stderr, "WORKSPACE gpu=%d used_mib=%.2f reserve_mib=%zu\n", rank, used / 1048576.,
                capacity >> 20);
    }
};
} // namespace hy
