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
} // namespace hy
