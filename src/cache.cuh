#pragma once
#include "primitives.cuh"
#include "kv_layout.h"

namespace hy {
struct Placement {
    int slot, position, previous, high;
};
struct Cache {
    B *kv, *pe, *tokens, *groups;
    int capacity, hot;
    B *cold;
    const Placement *rows = nullptr;
    int units = 448;
    const ImageSpan *image = nullptr;
    const B *staged = nullptr;
    const int *remap = nullptr;
    int owners = 1, rank = 0;
    B *peer[7]{};
    int tokenRows = 0;
    __host__ __device__ bool latent() const { return units == LatentBF16 || units == LatentFP8; }
    __host__ __device__ int rowUnits(int heads) const { return latent() ? units : heads * units; }
    static constexpr int poolRows(int chunk) { return ((chunk + 3) + 3) & ~3; }
    __device__ B *unpooled(int pos) const { return tokens + (pos % tokenRows) * 128; }
    __device__ int rotary(int pos, int channel) const { return image ? image->position(pos, channel) : pos; }
    __host__ __device__ Cache slot(int id, int heads) const {
        Cache c = *this;
        int owner = id % owners;
        if (owner)
            c.kv = peer[owner - 1];
        if (owners > 1) {
            size_t payload = size_t(hot) * rowUnits(heads);
            c.kv += size_t(id / owners) * (payload + size_t(capacity) * 64);
            c.pe = c.kv + payload;
        } else {
            c.kv += size_t(id) * hot * rowUnits(heads);
            c.pe += size_t(id) * capacity * 64;
        }
        if (c.cold)
            c.cold += size_t(id) * (capacity - hot) * rowUnits(heads);
        if (c.tokens)
            c.tokens += size_t(id) * tokenRows * 128;
        if (c.groups)
            c.groups += size_t(id) * ((capacity + 3) / 4) * 128;
        return c;
    }
    __device__ int bind(const int *base, int row, int heads) {
        if (!rows)
            return *base + row;
        Placement entry = rows[row];
        *this = slot(entry.slot, heads);
        return entry.position;
    }
    // Only indexed attention has a cold tier. Sliding attention uses its
    // natural circular cache. Position keys remain on the device.
    __device__ B *write(int pos, int heads) const { return kv + size_t(pos % hot) * rowUnits(heads); }
    __device__ const B *read(int pos, int heads, int high) const {
        if (!cold)
            return kv + size_t(pos) * rowUnits(heads);
        if (pos < high - hot) {
            if (remap) {
                int page = remap[pos / 4];
                if (page >= 0)
                    return staged + size_t(page * 4 + pos % 4) * rowUnits(heads);
            }
            return cold + size_t(pos) * rowUnits(heads);
        }
        return write(pos, heads);
    }
};
__device__ inline B rope(const B *p, int i, int position, float theta) {
    float angle = position * __powf(theta, -float(i / 2) / 32.f);
    float cs, sn;
    __sincosf(angle, &sn, &cs);
    return b(f(p[i]) * cs + f(p[i ^ 1]) * ((i & 1) ? sn : -sn));
}
__device__ inline int visibleKeys(int pos) {
    return pos >= 2048 ? 2045 + pos % 4 : pos + 1;
}
} // namespace hy
