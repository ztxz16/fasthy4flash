#pragma once
#include "weights.h"
#include <fastllm_runtime/host.h>
#include <algorithm>
#include <cstring>
#ifdef __linux__
#include <sys/mman.h>
#endif

namespace hy {
// Persistent CPU payload for hot experts backed by a read-only checkpoint.
// The LRU is shared across this team's layers. Requests in the current
// dispatch pin their slots until both linear transformations have finished.
class SsdCache {
  public:
    struct View {
        Expert weight;
        size_t row;
    };

  private:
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
    const bool owns;

    // Sparse faults must not fetch neighbouring experts on machines with
    // large block-device readahead. Submit the selected ranges in file
    // order before the CPU workers fan out to their individual tiles.
    static void prefetch(const void *base, size_t bytes, const int *ids, int count, int skip) {
#ifdef __linux__
        const size_t pageSize = flrt::host::pageSize();
        if (!bytes || !pageSize)
            return;
        for (int i = 0; i < count;) {
            int start = i++;
            while (i < count && ids[i] == ids[i - 1] + 1)
                ++i;
            auto p = reinterpret_cast<uintptr_t>(base) + bytes * (ids[start] - skip);
            auto offset = p % pageSize;
            constexpr size_t block = 2u << 20;
            size_t len = (i - start) * bytes + offset;
            for (size_t off = 0; off < len; off += block)
                madvise(reinterpret_cast<void *>(p - offset + off), std::min(block, len - off), MADV_WILLNEED);
        }
#endif
    }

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

    View view(int slot) const {
        auto base = data + stride * slot;
        auto s = reinterpret_cast<const B *>(base + 3 * matrix);
        return {{base, base + 2 * matrix, scale ? s : nullptr, scale ? s + 2 * Width * Groups : nullptr}, 0};
    }

  public:
    std::array<View, Experts> resolved{};
    int pending = 0;
    uint64_t lookups = 0, hits = 0;
    SsdCache(size_t bytes, Format format, Byte *storage) : owns(!storage) {
        matrix = format == Format::Int4 ? Matrix / 2 : Matrix * 2;
        scale = format == Format::Int4 ? Width * Groups * sizeof(B) : 0;
        stride = expertBytes(format);
        auto count = std::min<size_t>(bytes / stride, Layers * Experts);
        require(count > 0, "SSD cache must hold at least one expert");
        slots.resize(count);
        index.fill(-1);
        data = storage ? storage : static_cast<Byte *>(flrt::host::allocate(count * stride));
        if (!data)
            throw std::bad_alloc();
    }
    ~SsdCache() {
        if (owns)
            flrt::host::release(data, slots.size() * stride);
    }
    SsdCache(const SsdCache &) = delete;
    size_t capacity() const { return slots.size(); }
    void prepare(int layer, Expert src, int skip, const Task *tasks, int n) {
        ++turn;
        pending = 0;
        int selected[Experts]{};
        for (int row = 0; row < n; ++row)
            for (int id : tasks[row].id)
                if (id >= skip)
                    ++selected[id];
        int ids[Experts], count = 0;
        // Pin hits first. An earlier miss must not evict a later hit.
        for (int id = skip; id < Experts; ++id) {
            if (!selected[id])
                continue;
            ++lookups;
            int slot = index[layer * Experts + id];
            if (slot >= 0) {
                touch(slot);
                resolved[id] = view(slot);
                ++hits;
            } else {
                ids[count++] = id;
                resolved[id] = {src, size_t(id - skip) * Width};
            }
        }
        if (!count)
            return;
        prefetch(src.gu, 2 * matrix, ids, count, skip);
        prefetch(src.down, matrix, ids, count, skip);
        prefetch(src.guScale, 2 * scale, ids, count, skip);
        prefetch(src.downScale, scale, ids, count, skip);
        // A prompt scans almost all experts. Split free slots between the
        // remaining layers and admit their most frequent routes. Bypass
        // overflow without evicting the previous layers on every prompt.
        if (n >= 128) {
            int admit = (int(slots.size()) - used) / (Layers - layer);
            if (!admit)
                return;
            if (admit < count) {
                std::partial_sort(ids, ids + admit, ids + count, [&](int a, int b) {
                    return selected[a] == selected[b] ? a < b : selected[a] > selected[b];
                });
                count = admit;
            }
        }
        for (int i = 0; i < count; ++i) {
            int id = ids[i];
            int key = layer * Experts + id;
            int slot;
            if (used < int(slots.size()))
                slot = used++;
            else {
                slot = first;
                if (slots[slot].generation == turn)
                    break; // All remaining candidates use the original mapping.
                index[slots[slot].key] = -1;
            }
            index[key] = slot;
            slots[slot].key = key;
            touch(slot);
            misses[pending++] = {id - skip, slot};
            resolved[id] = view(slot);
        }
    }
    // First touch and subsequent CPU work use the same tile order.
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
