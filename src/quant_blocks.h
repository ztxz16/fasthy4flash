#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <type_traits>
#ifdef __CUDACC__
#include <cuda_fp16.h>
#define HY4_SHARED __host__ __device__ inline
namespace hy::quant {
__device__ inline unsigned fp4pair(unsigned codes) {
    // Two independent PRMT lookups map the low three bits to BF16
    // exponent and fraction bytes. Bit 3 is a sign, including -0.
    unsigned idx = codes & 0x77;
    unsigned hi = __byte_perm(0x3f3f3f00u, 0x40404040u, idx);
    unsigned lo = __byte_perm(0xc0800000u, 0xc0804000u, idx);
    return __byte_perm(lo, hi, 0x5140) | ((codes & 8) << 12) | ((codes & 128) << 24);
}
} // namespace hy::quant
#elif defined(HY4_AVX2) || defined(HY4_BW) || defined(HY4_BF16)
// Do not let the linker pick an ISA-specific out-of-line copy of a
// quantization helper (e.g. halfBits) for a call from the baseline CPU.
#define HY4_SHARED static inline
#else
#define HY4_SHARED inline
#endif
namespace hy::gg {
using u8 = uint8_t;
struct Layout {
    int count, bytes;
};
// Keep the serialized block layout and CPU/GPU dispatch in sync. Gaps
// in the ggml enum are intentional. Columns are id, name, values, bytes.
// clang-format off
#define HY4_GG_TYPES(X) \
    X(  0, F32,         1,   4) \
    X(  1, F16,         1,   2) \
    X(  2, Q4_0,       32,  18) \
    X(  3, Q4_1,       32,  20) \
    X(  6, Q5_0,       32,  22) \
    X(  7, Q5_1,       32,  24) \
    X(  8, Q8_0,       32,  34) \
    X(  9, Q8_1,       32,  36) \
    X( 10, Q2_K,      256,  84) \
    X( 11, Q3_K,      256, 110) \
    X( 12, Q4_K,      256, 144) \
    X( 13, Q5_K,      256, 176) \
    X( 14, Q6_K,      256, 210) \
    X( 15, Q8_K,      256, 292) \
    X( 16, IQ2_XXS,   256,  66) \
    X( 17, IQ2_XS,    256,  74) \
    X( 18, IQ3_XXS,   256,  98) \
    X( 19, IQ1_S,     256,  50) \
    X( 20, IQ4_NL,     32,  18) \
    X( 21, IQ3_S,     256, 110) \
    X( 22, IQ2_S,     256,  82) \
    X( 23, IQ4_XS,    256, 136) \
    X( 29, IQ1_M,     256,  56) \
    X( 30, BF16,        1,   2) \
    X( 34, TQ1_0,     256,  54) \
    X( 35, TQ2_0,     256,  66) \
    X( 39, MXFP4,      32,  17) \
    X( 40, NVFP4,      64,  36) \
    X( 41, Q1_0,      128,  18) \
    X( 42, Q2_0,       64,  18) \
    X( 43, F8_E4M3,     1,   1) \
    X(133, Q6_0,       32,  26) \
    X(143, PTQ1_0,    128,  28)
// clang-format on

HY4_SHARED constexpr Layout layout(int type) {
    switch (type) {
#define HY4_LAYOUT_CASE(id, name, count, bytes)                                                                \
    case id:                                                                                                   \
        return {count, bytes};
        HY4_GG_TYPES(HY4_LAYOUT_CASE)
#undef HY4_LAYOUT_CASE
    default:
        return {0, 0};
    }
}
// The manifest rejects unknown types before row or kernel dispatch.
template <class F> HY4_SHARED void visit(int type, F fn) {
    switch (type) {
#define HY4_VISIT_CASE(id, name, count, bytes)                                                                 \
    case id:                                                                                                   \
        return fn(std::integral_constant<int, id>{});
        HY4_GG_TYPES(HY4_VISIT_CASE)
#undef HY4_VISIT_CASE
    }
}
#undef HY4_GG_TYPES

HY4_SHARED constexpr int blockBytes(int type) {
    return layout(type).bytes;
}
HY4_SHARED constexpr int blockSize(int type) {
    return layout(type).count;
}
HY4_SHARED unsigned word(const u8 *p) {
    return p[0] | (unsigned(p[1]) << 8);
}
HY4_SHARED unsigned bits32(const u8 *p) {
    return word(p) | (word(p + 2) << 16);
}
HY4_SHARED float fromBits(unsigned bits) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float x;
    std::memcpy(&x, &bits, 4);
    return x;
#endif
}
HY4_SHARED float halfBits(unsigned bits) {
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
#else
    unsigned e = (bits >> 10) & 31;
    if (e == 0)
        return float(bits & 1023) * (bits & 32768 ? -0x1p-24f : 0x1p-24f);
    unsigned w = ((bits & 32768) << 16) + ((e == 31 ? 255u : e + 112) << 23) + ((bits & 1023) << 13);
    float v;
    std::memcpy(&v, &w, 4);
    return v;
#endif
}
HY4_SHARED float halfValue(const u8 *p) {
    return halfBits(word(p));
}
// Share the CPU codebook with the 16-byte SIMD shuffle.
inline constexpr int8_t iq4Levels[] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                       1,    13,   25,  38,  53,  69,  89,  113};
HY4_SHARED int iq4Level(unsigned i) {
#ifdef __CUDA_ARCH__
    // Two 8-byte halves of GGML's signed IQ4_XS codebook. PRMT keeps
    // dynamic lookups in registers on GPUs without a native IQ4 type.
    auto lo = __byte_perm(0xbfad9881u, 0xf6eaddcfu, i & 7);
    auto hi = __byte_perm(0x26190d01u, 0x71594535u, i & 7);
    return int(int8_t(i & 8 ? hi : lo));
#else
    return iq4Levels[i];
#endif
}
HY4_SHARED int iqScale(const u8 *p, int g) {
    return (((p[4 + g / 2] >> (4 * (g % 2))) & 15) | (((p[2 + g / 4] >> (2 * (g % 4))) & 3) << 4)) - 32;
}
// Q4_K and Q5_K share the packed, six-bit sub-block scale and minimum.
HY4_SHARED int kScale(const u8 *p, int g) {
    auto s = p + 4;
    return g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
}
HY4_SHARED int kMin(const u8 *p, int g) {
    auto s = p + 4;
    return g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
}
// GGML block layouts. i addresses a single column of a 256-value block.
HY4_SHARED float kWeight(const u8 *p, int type, int i) {
    int g = i / 32, lane = i % 32;
    if (type == 23) {
        int q = (p[8 + g * 16 + lane % 16] >> (4 * (lane / 16))) & 15;
        return halfValue(p) * float(iqScale(p, g) * iq4Level(q));
    }
    if (type == 14) {
        int r = g % 4, h = g / 4;
        int lo = (p[64 * h + 32 * (r % 2) + lane] >> (4 * (r / 2))) & 15;
        int hi = (p[128 + 32 * h + lane] >> (2 * r)) & 3;
        return halfValue(p + 208) * float(int(int8_t(p[192 + i / 16])) * ((lo + 16 * hi) - 32));
    }
    int scale = kScale(p, g), minval = kMin(p, g);
    int q = (p[(type == 13 ? 48 : 16) + 32 * (g / 2) + lane] >> (4 * (g % 2))) & 15;
    if (type == 13)
        q += ((p[16 + lane] >> g) & 1) * 16;
    return halfValue(p) * float(scale * q) - halfValue(p + 2) * float(minval);
}
#include "iq_grids.inc"
HY4_SHARED float e4m3(unsigned v) {
    int a = v & 127;
    float x = a < 8 ? a * 0x1p-9f : fromBits((a + 960) << 20);
    return v & 128 ? -x : x;
}
HY4_SHARED int nibble(int x, int hi) {
    return (x >> (hi * 4)) & 15;
}
HY4_SHARED constexpr int e2m1x2(int c) {
    int a = c & 7;
    int q = (a < 4 ? a : (2 + (a & 1)) << ((a >> 1) - 1));
    return c & 8 ? -q : q;
}
HY4_SHARED int withSign(unsigned value, int signs, int j) {
    int x = int(value & 255);
    return signs & (1 << (j % 8)) ? -x : x;
}
// Quantized sub-block size for the grouped dot product. Each span uses
// a single FP32 multiplier and additive term.
HY4_SHARED constexpr int span(int type) {
    return type == 10 || type == 11 || type == 14 || type == 17 || type == 22 || type == 29 || type == 40 ? 16
                                                                                                          : 32;
}
// The quantized code (including IQ1's eighth-unit offset) fits exactly
// in BF16. Keep multipliers and additive constants in FP32.
struct Code {
    float value, scale, bias = 0;
};
// A runtime type is used by scalar readers. A compile-time tag from
// visit() specializes the same codebook for the projection loops.
// p is one serialized block. All byte reads are valid for unaligned
// blocks as well (in particular the 17-byte MXFP4 encoding).
template <class Type> HY4_SHARED Code split(const u8 *p, Type type, int i) {
    int g = i / 32, j = i % 32, h = i / 16, o = i / 8, l = o % 4;
    switch (type) {
    case 41:
        return {float(((p[i / 8 + 2] >> (i % 8)) & 1) * 2 - 1), halfValue(p)};
    case 42:
        return {float(((p[i / 4 + 2] >> (2 * (i % 4))) & 3) - 1), halfValue(p)};
    case 2:
    case 3:
    case 6:
    case 7: {
        int a = type & 1, f = type >= 6;
        int q = nibble(p[2 + 2 * a + 4 * f + i % 16], h);
        if (f)
            q |= ((p[2 + 2 * a + i / 8] >> (i % 8)) & 1) << 4;
        return {float(a ? q : q - (8 << f)), halfValue(p), a ? halfValue(p + 2) : 0.f};
    }
    case 133: {
        int q = nibble(p[10 + i % 16], h);
        int hi = (p[2 + i % 8] >> (4 * (o % 2) + 2 * h)) & 3;
        return {float(q + 16 * hi - 32), halfValue(p)};
    }
    case 8:
    case 9:
        return {float(int8_t(p[(type == 8 ? 2 : 4) + i])), halfValue(p)};
    case 15:
        return {float(int8_t(p[4 + i])), fromBits(bits32(p))};
    case 10: {
        int q = (p[16 + 32 * (i / 128) + j] >> (2 * (g % 4))) & 3;
        return {float(q), halfValue(p + 80) * (p[h] & 15), -halfValue(p + 82) * (p[h] >> 4)};
    }
    case 11: {
        int s = nibble(p[96 + h % 8], h / 8) | (((p[104 + h % 4] >> (2 * (h / 4))) & 3) << 4);
        int q = (p[32 + 32 * (i / 128) + j] >> (2 * (g % 4))) & 3;
        return {float(q - ((p[j] >> g) & 1 ? 0 : 4)), halfValue(p + 108) * (s - 32)};
    }
    case 16:
    case 18: {
        unsigned a = bits32(p + (type == 16 ? 6 + 8 * g : 66 + 4 * g));
        int signs = ksigns_iq2xs[(a >> (7 * l)) & 127];
        float scale = halfValue(p) * (0.5f + (a >> 28));
        if (type == 16)
            return {float(withSign(iq2xxs_grid[p[2 + 8 * g + l]] >> (8 * (i % 8)), signs, i)), scale * 0.25f};
        return {float(withSign(iq3xxs_grid[p[2 + i / 4]] >> (8 * (i % 4)), signs, i)), scale * 0.5f};
    }
    case 17:
    case 22: {
        int s = nibble(p[(type == 17 ? 66 : 74) + g], h % 2);
        float scale = halfValue(p) * (0.5f + s) * 0.25f;
        if (type == 17) {
            unsigned a = word(p + 2 + o * 2);
            return {float(withSign(iq2xs_grid[a & 511] >> (8 * (i % 8)), ksigns_iq2xs[a >> 9], i)), scale};
        }
        int q = p[2 + o] + 256 * ((p[66 + g] >> (2 * l)) & 3);
        return {float(withSign(iq2s_grid[q] >> (8 * (i % 8)), p[34 + o], i)), scale};
    }
    case 21: {
        int s = nibble(p[106 + g / 2], g % 2);
        int q = p[2 + i / 4] + 256 * ((p[66 + g] >> (j / 4)) & 1);
        return {float(withSign(iq3s_grid[q] >> (8 * (i % 4)), p[74 + o], i)), halfValue(p) * (1 + 2 * s)};
    }
    case 19:
    case 29: {
        unsigned a;
        int index, m;
        float d;
        if (type == 19) {
            a = word(p + 34 + 2 * g);
            index = p[2 + o] + 256 * ((a >> (3 * l)) & 7);
            m = (a >> 12) & 7;
            a >>= 12;
            d = halfValue(p);
        } else {
            a = nibble(p[32 + h], o % 2);
            index = p[o] + 256 * (a & 7);
            m = (word(p + 48 + (g / 2) * 2) >> (3 * (h % 4))) & 7;
            d = halfBits((p[49] >> 4) | (p[51] & 240) | ((p[53] & 240) << 4) | ((p[55] & 240) << 8));
        }
        int code = int8_t(iq1s_grid[index] >> (8 * (i % 8)));
        return {code + (a & 8 ? -0.125f : 0.125f), d * (1 + 2 * m)};
    }
    case 20:
        return {float(iq4Level(nibble(p[2 + i % 16], h))), halfValue(p)};
    case 34:
    case 143: {
        int a = type == 34 ? 32 : 16;
        int b = i < 5 * a ? a : i < 5 * a + 5 * a / 2 ? a / 2 : a / 8;
        int start = i < 5 * a ? 0 : i < 5 * a + 5 * a / 2 ? a : a + a / 2;
        int n = (i - 5 * start) / b;
        int mul = n == 0 ? 1 : n == 1 ? 3 : n == 2 ? 9 : n == 3 ? 27 : 81;
        int q = u8(p[start + i % b] * mul);
        return {float(((q * 3) >> 8) - 1), halfValue(p + (type == 34 ? 52 : 26))};
    }
    case 35:
        return {float(((p[32 * (i / 128) + j] >> (2 * (g % 4))) & 3) - 1), halfValue(p + 64)};
    case 39: {
        unsigned e = p[0];
        return {float(e2m1x2(nibble(p[1 + i % 16], h))), fromBits(e < 2 ? 0x200000u << e : (e - 1) << 23)};
    }
    case 40: {
        int s = p[h];
        float scale = s == 127 ? 0.f : e4m3(s & 127) * 0.5f;
        return {float(e2m1x2(nibble(p[4 + 8 * h + i % 8], o % 2))), scale};
    }
    default:
        return {fromBits(0x7fc00000u), 1.f};
    }
}
template <class Type> HY4_SHARED float weight(const u8 *p, Type type, int i) {
    switch (type) {
    case 0:
        return fromBits(bits32(p));
    case 1:
        return halfValue(p);
    case 30:
        return fromBits(word(p) << 16);
    case 43:
        return (p[0] & 127) == 127 ? fromBits(0x7fc00000) : e4m3(p[0]);
    case 12:
    case 13:
    case 14:
    case 23:
        return kWeight(p, type, i);
    default: {
        auto c = split(p, type, i);
        return c.value * c.scale + c.bias;
    }
    }
}
HY4_SHARED float element(const u8 *p, int type, std::size_t i) {
    auto a = layout(type);
    return weight(p + i / a.count * a.bytes, type, int(i % a.count));
}
} // namespace hy::gg
#undef HY4_SHARED
