#pragma once

namespace hy {
// Widths in 16-bit words. Expanded formats are per head. MLA stores one
// latent per token, including 16 BF16 scales for E4M3.
inline constexpr int ExpandedFP8 = 448 / 2 + 16;
inline constexpr int LatentBF16 = 512;
inline constexpr int LatentFP8 = 512 / 2 + 512 / 32;
inline constexpr int latentUnits(int bits) { return bits == 8 ? LatentFP8 : LatentBF16; }
inline constexpr int kvUnits(int bits) { return bits == 16 ? 448 : bits == 8 ? ExpandedFP8 : 128; }
inline constexpr int globalRowUnits(int bits, bool mla) {
    return mla ? latentUnits(bits) : 32 * kvUnits(bits);
}

// The indexer borrows the Q/KV buffer beyond the MLA query heads.
// SM75 can also reuse this storage one tile of queries at a time.
inline int sharedIndexRows(int n, int groups, bool tiled) {
    constexpr int floats = (64 * (256 + 448) - 32 * 256) / 2;
    int rows = n * floats / groups;
    if (rows >= n)
        return n;
    return tiled && rows >= 128 ? rows / 32 * 32 : 0;
}
} // namespace hy
