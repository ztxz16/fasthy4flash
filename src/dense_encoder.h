#pragma once
#include "weights.h"
#include <atomic>
#include <cstring>

namespace hy {
// One warp processes 256 BF16s. Most exponents are in [112, 127].
// Save the low byte plus the sign and three exponent bits unconditionally.
// Store all remaining bits for exceptional lanes, including zeros, subnormals
// and NaN payloads. No truncation, scale estimates or codebook training.
class DenseEncoder {
    static constexpr int Values = 256, Words = 96;
    static constexpr int Spare = Values * sizeof(B) / sizeof(unsigned) - Words - 2;
    unsigned groups;
    std::atomic<unsigned> extra{0};
    // Bound staging to the original tensor size. When the exception
    // stream would exceed this buffer, the loader uses the raw tensor.
    std::unique_ptr<unsigned[]> buffer;

    static unsigned gather(uint64_t a) {
        a &= 0x00ff00ff00ff00ffULL;
        a = (a | (a >> 8)) & 0x0000ffff0000ffffULL;
        return unsigned(a | (a >> 16));
    }

  public:
    static constexpr size_t Tile = Values * sizeof(B);
    explicit DenseEncoder(size_t bytes) : groups(bytes / Tile), buffer(new unsigned[bytes / sizeof(unsigned)]) {
        require(bytes % Tile == 0, "Unaligned dense matrix");
    }

    // Reader workers own disjoint tiles. Tail addresses can be allocated in
    // any order, since the lookup uses a per-tile offset and a lane mask.
    void append(const Byte *data, size_t offset, size_t bytes) {
        for (unsigned g = offset / Tile; bytes; ++g, bytes -= Tile, data += Tile) {
            unsigned exceptions[32], count = 0, mask = 0;
            auto dst = buffer.get() + g * Words;
            for (int lane = 0; lane < 32; ++lane) {
                uint64_t v[2];
                std::memcpy(v, data + lane * 16, 16);
                dst[2 * lane] = gather(v[0]);
                dst[2 * lane + 1] = gather(v[1]);
                unsigned a = gather(v[0] >> 8), b = gather(v[1] >> 8);
                b = (b << 4) | (b >> 28);
                dst[64 + lane] = (a & 0x87878787u) | (b & 0x78787878u);
                unsigned rest = (a & 0x78787878u) | (b & 0x87878787u);
                if (rest != 0xbbbbbbbbu) {
                    mask |= 1u << lane;
                    exceptions[count++] = rest;
                }
            }
            auto index = buffer.get() + Words * groups;
            unsigned start = count ? extra.fetch_add(count, std::memory_order_relaxed) : 0;
            index[g * 2] = mask;
            index[g * 2 + 1] = start;
            if (count && start + count <= Spare * groups)
                std::memcpy(index + 2 * groups + start, exceptions, count * sizeof(unsigned));
        }
    }
    size_t size() const { return ((Words + 2) * groups + extra.load()) * sizeof(unsigned); }
    const Byte *data() const { return reinterpret_cast<const Byte *>(buffer.get()); }
    MatrixView view(const void *device, int n, int k) const {
        return {device, nullptr, n, k, static_cast<const unsigned *>(device) + Words * groups};
    }
};
} // namespace hy
