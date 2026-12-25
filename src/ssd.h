#pragma once
#include "weights.h"
#include <fastllm_runtime/host.h>
#include <algorithm>
#include <cstring>

namespace hy {
// Persistent CPU payload for hot experts backed by a read-only checkpoint.
// The LRU is shared across this team's layers. Requests in the current
// dispatch pin their slots until both linear transformations have finished.
class SsdCache {
    struct Entry {
        int key = -1, prev = -1, next = -1;
        uint64_t generation = 0;
    };
    struct Load {
        int expert, slot;
    };
    std::vector<Entry> slots;
    std::array<int, Layers * Experts> index;
    std::array<Load, Experts> misses;
    int first = -1, last = -1, used = 0;
    uint64_t turn = 0;
    Byte *data = nullptr;
    size_t matrix, scale, stride;

    void touch(int id) {
        auto &e = slots[id];
        e.generation = turn;
        if (id == last)
            return;
        if (e.prev >= 0)
            slots[e.prev].next = e.next;
        if (e.next >= 0)
            slots[e.next].prev = e.prev;
        if (first == id)
            first = e.next;
        e.prev = last;
        e.next = -1;
        if (last >= 0)
            slots[last].next = id;
        last = id;
        if (first < 0)
            first = id;
    }

  public:
    struct View {
        Expert weight;
        size_t row;
    };
    std::array<View, Experts> resolved{};
    int pending = 0;
    uint64_t lookups = 0, hits = 0;
    SsdCache(size_t bytes, Format format) {
        matrix = format == Format::Int4 ? Matrix / 2 : Matrix * 2;
        scale = format == Format::Int4 ? Width * Groups * sizeof(B) : 0;
        stride = expertBytes(format);
        auto count = std::min<size_t>(bytes / stride, Layers * Experts);
        require(count > 0, "SSD cache must hold at least one expert");
        slots.resize(count);
        index.fill(-1);
        data = static_cast<Byte *>(flrt::host::allocate(count * stride));
        if (!data)
            throw std::bad_alloc();
    }
    ~SsdCache() { flrt::host::release(data, slots.size() * stride); }
    SsdCache(const SsdCache &) = delete;
    size_t capacity() const { return slots.size(); }
    void prepare(int layer, Expert src, int skip, const Task *tasks, int n) {
        ++turn;
        pending = 0;
        bool selected[Experts]{};
        for (int row = 0; row < n; ++row)
            for (int id : tasks[row].id)
                if (id >= skip)
                    selected[id] = true;
        // Pin hits first. An earlier miss must not evict a later hit.
        for (int id = skip; id < Experts; ++id)
            if (selected[id]) {
                ++lookups;
                int k = index[layer * Experts + id];
                if (k >= 0) {
                    touch(k);
                    ++hits;
                }
            }
        for (int id = skip; id < Experts; ++id)
            if (selected[id]) {
                int key = layer * Experts + id;
                int slot = index[key];
                if (slot < 0) {
                    if (used < int(slots.size()))
                        slot = used++;
                    else {
                        slot = first;
                        if (slots[slot].generation == turn) {
                            resolved[id] = {src, size_t(id - skip) * Width};
                            continue;
                        }
                        index[slots[slot].key] = -1;
                    }
                    index[key] = slot;
                    slots[slot].key = key;
                    touch(slot);
                    misses[pending++] = {id - skip, slot};
                }
                auto base = data + stride * slot;
                auto s = reinterpret_cast<const B *>(base + 3 * matrix);
                resolved[id] = {
                    {base, base + 2 * matrix, scale ? s : nullptr, scale ? s + 2 * Width * Groups : nullptr},
                    0};
            }
    }
    // First touch and subsequent CPU work use the same 16-row tile order.
    void populate(Expert src, int worker, int workers) const {
        constexpr int tiles = Width / HostTile;
        for (int j = worker; j < pending * tiles; j += workers) {
            auto load = misses[j / tiles];
            int t = j % tiles;
            auto dst = data + load.slot * stride;
            auto copy = [&](size_t bytes, const void *source, int blocks, Byte *target) {
                size_t width = bytes / tiles;
                for (int b = 0; b < blocks; ++b) {
                    auto p = static_cast<const Byte *>(source) + size_t(load.expert * blocks + b) * bytes;
                    std::memcpy(target + b * bytes + t * width, p + t * width, width);
                }
            };
            copy(matrix, src.gu, 2, dst);
            copy(matrix, src.down, 1, dst + 2 * matrix);
            if (scale) {
                copy(scale, src.guScale, 2, dst + 3 * matrix);
                copy(scale, src.downScale, 1, dst + 3 * matrix + 2 * scale);
            }
        }
    }
};
} // namespace hy
