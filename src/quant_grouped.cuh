#pragma once
#include "quant_blocks.h"
#include "grouped.h"
#include "primitives.cuh"
#include <type_traits>
namespace hy {
namespace quant {
// Assign 16 output channels to A and eight routed tokens to B.
// Keep GGUF sub-block scales outside the integer-code MMA.
constexpr int NV = -1;
struct Pair {
    unsigned lo, hi;
};
struct Scale {
    float s, m;
};
// Every finite E2M1 * E4M3 product is exactly representable in BF16.
// Multiply in pairs before the MMA so its FP32 accumulator stays live
// over the entire projection. The FP32 global multiplier stays outside.
struct NvRow : NvWeights {
    using NvWeights::NvWeights;
    __device__ uint4 fragment(int k) const {
        unsigned code = sc[k / 16 + threadIdx.x % 4 / 2];
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ == 1200
        // Broadcast a finite E4M3 scale to the two BF16 lanes.
        unsigned raw;
        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(raw) : "h"(static_cast<unsigned short>(code * 257)));
        auto s = *reinterpret_cast<__nv_bfloat162 *>(&raw);
#else
        auto s = __float2bfloat162_rn(gg::e4m3(code));
#endif
        unsigned v = *reinterpret_cast<const unsigned *>(w + k / 2 + (threadIdx.x % 4) * 4);
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ == 1200
        auto convert = [&](unsigned value) {
            unsigned x;
            asm("{ .reg .b8 lo, hi; mov.b16 {lo,hi}, %1; cvt.rn.bf16x2.e2m1x2 %0, lo; }"
                : "=r"(x)
                : "h"(static_cast<unsigned short>(value)));
            auto z = __hmul2(*reinterpret_cast<__nv_bfloat162 *>(&x), s);
            return *reinterpret_cast<unsigned *>(&z);
        };
        return {convert(v), convert(v >> 8), convert(v >> 16), convert(v >> 24)};
#else
        // Four E2M1 values share the two byte-table lookups. Insert
        // all sign bits before interleaving the BF16 pairs for the MMA.
        auto four = [&](unsigned val) {
            unsigned idx = val & 0x7777;
            unsigned hi = __byte_perm(0x3f3f3f00u, 0x40404040u, idx);
            unsigned lo = __byte_perm(0xc0800000u, 0xc0804000u, idx);
            unsigned signs = __byte_perm(0, 0xffffffffu, (val >> 1) & 0x4444);
            hi |= signs & 0x80808080u;
            auto mul = [&](unsigned x) {
                auto z = __hmul2(*reinterpret_cast<__nv_bfloat162 *>(&x), s);
                return *reinterpret_cast<unsigned *>(&z);
            };
            return uint2{mul(__byte_perm(lo, hi, 0x5140)), mul(__byte_perm(lo, hi, 0x7362))};
        };
        auto a = four(v), d = four(v >> 16);
        return {a.x, a.y, d.x, d.y};
#endif
    }
};
template <bool Gate, int Packs>
__device__ inline void nvProject(const void *data, int slot, int row, int width, const NvScale *scale,
                                 const B *(&input)[Packs], Acc (&y)[Packs], Acc (&z)[Packs]) {
    // For W1 the pair is gate and up. For W2 it is two adjacent
    // groups of 16 output channels using the same routed inputs.
    NvRow a(data, slot, Gate ? 0 : 2, row, width, scale), c(data, slot, Gate ? 0 : 2, row + 8, width, scale),
        u(data, slot, Gate ? 1 : 2, row + (Gate ? 0 : 16), width, scale),
        v(data, slot, Gate ? 1 : 2, row + (Gate ? 8 : 24), width, scale);
#pragma unroll 1
    for (int k = 0; k < Width; k += 32) {
        uint4 p = a.fragment(k), q = c.fragment(k);
        uint4 h = u.fragment(k), j = v.fragment(k);
#pragma unroll
        for (int i = 0; i < Packs; ++i) {
            auto x = *reinterpret_cast<const uint4 *>(input[i] + k + threadIdx.x % 4 * 8);
            mma(y[i], p.x, q.x, p.y, q.y, x.x, x.y);
            mma(y[i], p.z, q.z, p.w, q.w, x.z, x.w);
            mma(z[i], h.x, j.x, h.y, j.y, x.x, x.y);
            mma(z[i], h.z, j.z, h.w, j.w, x.z, x.w);
        }
    }
#pragma unroll
    for (int i = 0; i < Packs; ++i) {
        auto finish = [](Acc &d, float a, float c) {
            d.x *= a;
            d.y *= a;
            d.z *= c;
            d.w *= c;
        };
        finish(y[i], a.global, c.global);
        finish(z[i], u.global, v.global);
    }
}
template <int Type> struct KRow {
    const Byte *w;

    __device__ KRow(const void *data, int row) {
        auto p = static_cast<const Byte *>(data);
        w = p + size_t(row) * (Width / 256) * gg::blockBytes(Type);
    }
    __device__ Scale scale(int k) const {
        auto p = w + (k / 256) * gg::blockBytes(Type);
        int g = k % 256 / 32;
        if constexpr (Type == 14)
            return {gg::halfValue(p + 208) * int8_t(p[192 + k % 256 / 16]), 0};
        else if constexpr (Type == 23) {
            // The IQ4_XS header is aligned to 8 bytes. Each scale
            // combines four low bits with two bits above the FP16 base.
            static_assert(gg::blockBytes(Type) % 8 == 0);
            auto u = *reinterpret_cast<const uint2 *>(p);
            int sc = ((u.y >> (4 * g)) & 15) | (((u.x >> (16 + 2 * g)) & 3) << 4);
            return {gg::halfBits(u.x & 65535) * float(sc - 32), 0};
        } else {
            // Load both FP16 bases and all 12 scale/min bytes together.
            // The high bits of sub-blocks 4..7 live in bytes 0..7.
            static_assert(gg::blockBytes(Type) % 16 == 0);
            auto u = *reinterpret_cast<const uint4 *>(p);
            int shift = (g & 3) * 8;
            unsigned a = u.y >> shift, b = u.z >> shift, c = u.w >> shift;
            int scale = g < 4 ? a & 63 : ((a >> 2) & 48) | (c & 15);
            int minimum = g < 4 ? b & 63 : ((b >> 2) & 48) | ((c >> 4) & 15);
            return {gg::halfBits(u.x & 65535) * scale, gg::halfBits(u.x >> 16) * minimum};
        }
    }
    // 0x43xx encodes 128 + xx exactly for these 4/5/6-bit codes.
    // Subtract the bias and the Q6_K zero point in paired BF16.
    __device__ static unsigned integer(unsigned q) {
        unsigned w = __byte_perm(q, 0x43434343u, 0x5140);
        auto val =
            __hsub2(*reinterpret_cast<__nv_bfloat162 *>(&w), __float2bfloat162_rn(Type == 14 ? 160.f : 128.f));
        return *reinterpret_cast<unsigned *>(&val);
    }
    // A Q6_K block has a two-byte aligned stride. Keep the loads
    // aligned even on the second block, which starts at byte 210.
    __device__ unsigned q6(const Byte *p, int k) const {
        auto get = [](const Byte *b) { return unsigned(*reinterpret_cast<const uint16_t *>(b)); };
        int h = k / 128, r = k % 128 / 32, j = k % 32;
        unsigned q = (get(p + 64 * h + 32 * (r % 2) + j) >> (4 * (r / 2))) & 0xf0f;
        q |= ((get(p + 128 + 32 * h + j) >> (2 * r)) & 0x303) << 4;
        return integer(q);
    }

    // Extract four 4-bit indices, then select the low or high half
    // of the 16-entry BF16 table independently for each output byte.
    __device__ static uint2 iq4(unsigned x) {
        unsigned t = (x & 0x000f000f) | ((x >> 4) & 0x00f000f0);
        unsigned q = __byte_perm(t, t, 0x20);
        unsigned sel = q & 0x7777;
        unsigned r = 0x3210 + ((q & 0x8888) >> 1);
        auto lookup = [&](unsigned a, unsigned b, unsigned c, unsigned d) {
            return __byte_perm(__byte_perm(a, b, sel), __byte_perm(c, d, sel), r);
        };
        unsigned lo = lookup(0x82a6d0feu, 0x20b00c44u, 0x18c85080u, 0xe2b28a54u);
        unsigned hi = lookup(0xc2c2c2c2u, 0xc1c1c2c2u, 0x4241413fu, 0x42424242u);
        return {__byte_perm(lo, hi, 0x5140), __byte_perm(lo, hi, 0x7362)};
    }

    // Q4_K and Q5_K use one byte per unsigned code after unpacking.
    __device__ uint2 codes(int k) const {
        static_assert(Type == 12 || Type == 13);
        int lane = threadIdx.x % 4, g = k % 256 / 32;
        auto p = w + k / 256 * gg::blockBytes(Type);
        auto d = *reinterpret_cast<const uint2 *>(p + (Type == 12 ? 16 : 48) + g / 2 * 32 + lane * 8);
        auto extract = [&](unsigned q, int b) {
            unsigned bits = (q >> (4 * (g % 2))) & 0x0f0f0f0fu;
            if constexpr (Type == 13) {
                auto high = *reinterpret_cast<const unsigned *>(p + 16 + lane * 8 + b);
                bits |= ((high >> g) & 0x01010101) << 4;
            }
            return bits;
        };
        return {extract(d.x, 0), extract(d.y, 4)};
    }
    __device__ uint4 fragment(int k) const {
        int lane = threadIdx.x % 4, g = k % 256 / 32;
        auto p = w + k / 256 * gg::blockBytes(Type);
        if constexpr (Type == 14) {
            int offset = k % 256 + 4 * lane;
            return {q6(p, offset), q6(p, offset + 2), 0, 0};
        } else if constexpr (Type == 23) {
            auto d = *reinterpret_cast<const uint2 *>(p + 8 + g * 16 + lane % 2 * 8);
            uint2 x = iq4(d.x >> (lane / 2 * 4)), y = iq4(d.y >> (lane / 2 * 4));
            return {x.x, x.y, y.x, y.y};
        } else {
            auto u = codes(k);
            return {integer(u.x), integer(u.x >> 16), integer(u.y), integer(u.y >> 16)};
        }
    }
};
// A row never crosses a block boundary within a 16-value fragment.
// Constant Type lets the compiler discard unused scale / codebook loads.
template <int Type> struct CodeRow {
    static constexpr auto block = gg::layout(Type);
    const Byte *w;
    __device__ CodeRow(const void *data, int row) {
        w = static_cast<const Byte *>(data) + size_t(row) * (Width / block.count) * block.bytes;
    }
    __device__ gg::Code get(int k) const {
        auto p = w + k / block.count * block.bytes;
        if constexpr (block.count == 1)
            return {gg::weight(p, std::integral_constant<int, Type>{}, 0), 1.f};
        return gg::split(p, std::integral_constant<int, Type>{}, k % block.count);
    }
    __device__ Scale scale(int k) const {
        auto c = get(k);
        return {c.scale, -c.bias};
    }
    __device__ Pair fragment(int k) const {
        auto pack = [&](int j) { return bits(b(get(j).value), b(get(j + 1).value)); };
        return {pack(k), pack(k + 8)};
    }
};
template <int Type, int Packs>
__device__ inline void project(const void *data, int row, const B *(&input)[Packs], Acc (&sum)[Packs]) {
    using Row = CodeRow<Type>;
    Row a(data, row), c(data, row + 8);
    constexpr int span = gg::span(Type);
    constexpr bool affine = Type == 3 || Type == 7 || Type == 10;
    int lane = threadIdx.x % 4;
#pragma unroll 2
    for (int k = 0; k < Width; k += span) {
        Scale s = a.scale(k), t = c.scale(k);
        Acc dot[Packs]{}, ones[Packs]{};
#pragma unroll
        for (int n = 0; n < span; n += 16) {
            int j = k + n + 2 * lane;
            Pair m = a.fragment(j), v = c.fragment(j);
#pragma unroll
            for (int i = 0; i < Packs; ++i) {
                auto x = reinterpret_cast<const unsigned *>(input[i] + j);
                mma(dot[i], m.lo, v.lo, m.hi, v.hi, x[0], x[4]);
                if constexpr (affine) {
                    constexpr unsigned one = 0x3f803f80;
                    mma(ones[i], one, one, one, one, x[0], x[4]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < Packs; ++i) {
            auto u = dot[i];
            auto &y = sum[i];
            y.x = fmaf(u.x, s.s, y.x);
            y.y = fmaf(u.y, s.s, y.y);
            y.z = fmaf(u.z, t.s, y.z);
            y.w = fmaf(u.w, t.s, y.w);
            if constexpr (affine) {
                y.x = fmaf(ones[i].x, -s.m, y.x);
                y.y = fmaf(ones[i].y, -s.m, y.y);
                y.z = fmaf(ones[i].x, -t.m, y.z);
                y.w = fmaf(ones[i].y, -t.m, y.w);
            }
        }
    }
}
__host__ __device__ constexpr bool kQuant(int type) {
    return type == 12 || type == 13 || type == 14 || type == 23;
}
constexpr bool wide(int type) {
    return type == NV || kQuant(type);
}
template <int Type, bool Pair, int Packs>
__device__ inline void kProject(const void *data, int row, int stride, const B *(&input)[Packs],
                                Acc (&y)[Packs], Acc (&z)[Packs]) {
    static_assert(kQuant(Type));
    constexpr bool q6 = Type == 14;
    constexpr bool affine = Type == 12 || Type == 13;
    constexpr int span = gg::span(Type);
    int lane = threadIdx.x % 4;
    KRow<Type> a(data, row), c(data, row + 8), h(data, row + (Pair ? stride : 0)),
        j(data, row + (Pair ? stride : 0) + 8);
    // Paired 64-token tiles already keep two banks of FP32
    // accumulators live. Unroll only where the register file allows it.
    constexpr int unrollK = Packs == 4 || q6 || (!Pair && Type == 23) ? 2 : 1;
#pragma unroll unrollK
    for (int k = 0; k < Width; k += span) {
        using X = std::conditional_t<q6, uint2, uint4>;
        // Limit live values in the Q4_K paired projection.
        // Loading all activations first spills registers on SM120.
        constexpr bool late = Type == 12 && Pair && Packs == 8;
        auto load = [&](int i) { return *reinterpret_cast<const X *>(input[i] + k + lane * (span / 4)); };
        X vals[Packs];
        if constexpr (!late) {
#pragma unroll
            for (int i = 0; i < Packs; ++i)
                vals[i] = load(i);
        }
        auto m = a.fragment(k), v = c.fragment(k);
        auto s = a.scale(k), t = c.scale(k);
        uint4 r{}, o{};
        Scale ss{}, tt{};
        if constexpr (Pair) {
            r = h.fragment(k);
            o = j.fragment(k);
            ss = h.scale(k);
            tt = j.scale(k);
        }
#pragma unroll
        for (int i = 0; i < Packs; ++i) {
            X x = late ? load(i) : vals[i];
            auto dot = [&](uint4 l, uint4 u) {
                Acc d{};
                mma(d, l.x, u.x, l.y, u.y, x.x, x.y);
                if constexpr (!q6)
                    mma(d, l.z, u.z, l.w, u.w, x.z, x.w);
                return d;
            };
            // Both projections share the same activations. Q4_K and
            // Q5_K also share the FP32 sum for their minimum terms.
            // Q4_K needs an extra correction. Issue it first on large paired
            // tiles so each subsequent dot can be consumed immediately.
            constexpr bool correctionFirst = Type == 12 && Pair && Packs == 8;
            Acc gate{}, up{}, ones{};
            if constexpr (!correctionFirst) {
                gate = dot(m, v);
                if constexpr (Pair)
                    up = dot(r, o);
            }
            if constexpr (affine) {
                constexpr unsigned one = 0x3f803f80;
                auto l = uint4{one, one, one, one};
                ones = dot(l, l);
            }
            auto update = [&](Acc &a, Acc u, Scale s, Scale t) {
                a.x = fmaf(u.x, s.s, a.x);
                a.y = fmaf(u.y, s.s, a.y);
                a.z = fmaf(u.z, t.s, a.z);
                a.w = fmaf(u.w, t.s, a.w);
                if constexpr (affine) {
                    a.x = fmaf(ones.x, -s.m, a.x);
                    a.y = fmaf(ones.y, -s.m, a.y);
                    a.z = fmaf(ones.x, -t.m, a.z);
                    a.w = fmaf(ones.y, -t.m, a.w);
                }
            };
            update(y[i], correctionFirst ? dot(m, v) : gate, s, t);
            if constexpr (Pair)
                update(z[i], correctionFirst ? dot(r, o) : up, ss, tt);
        }
    }
}

// W2 can reuse a token tile for two independent 16-column projections.
// Keep both outputs in registers, just like the two W1 matrices.
template <int Type, bool Gate, int Packs>
constexpr bool pairedDown = !Gate && (Type == NV || (Packs == 8 && (Type == 12 || Type == 13 || Type == 14)));

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
template <int Type> constexpr bool simtTile = Type == NV || Type == 12 || Type == 13 || Type == 23;

// On SM70/75 each thread keeps a 4x4 to 8x8 FP32 output tile.
// Transpose one group into shared memory once for all four warps.
// Stage pairs in legacy8 order (0,1,8,9,16,17,24,25, then 2,3,10,11,
// etc.). This preserves every FMA, including the Q4_K/Q5_K correction.
template <int Tokens, int Rows, bool Affine> struct SimtTile {
    alignas(16) float x[32][Tokens + 4], w[32][Rows + 4];
    float scale[Rows], bias[Affine ? Rows : 1];

    // Neighboring lanes stage eight adjacent values each. A pad of four
    // floats avoids bank conflicts when writing the transposed pairs.
    __device__ static int index(int i) { return i / 2 * 8 + (threadIdx.x % 4) * 2 + i % 2; }
    template <int Stride> __device__ static void stage(float (&dst)[32][Stride], int r, uint4 v) {
        unsigned pair[] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int k = index(i * 2);
            dst[k][r] = bfLow(pair[i]);
            dst[k + 1][r] = bfHigh(pair[i]);
        }
    }
    template <int Step, int Size> __device__ static void load(const float *p, float (&values)[Size]) {
#pragma unroll
        for (int i = 0; i < Size; i += 4) {
            auto v = *reinterpret_cast<const float4 *>(p + i / 4 * Step);
            values[i] = v.x;
            values[i + 1] = v.y;
            values[i + 2] = v.z;
            values[i + 3] = v.w;
        }
    }
};

template <int Type, bool Gate, int Packs>
__device__ inline void simtProject(const void *data, const Task *tasks, const int *slots, Tile tile,
                                   const B *input, B *out, Partition part, const NvScale *scale) {
    constexpr bool nv = Type == NV, affine = Type == 12 || Type == 13;
    static_assert(nv || affine || Type == 23);
    constexpr int rows = Gate || pairedDown<Type, Gate, Packs> ? 128 : 64;
    constexpr int tokens = Packs * 8, channels = rows / 16;
    using TileData = SimtTile<tokens, rows, affine>;
    __shared__ TileData s;

    int tid = threadIdx.x, lane = tid % 4;
    int expert = tile.expert - part.begin;
    int start = blockIdx.x * (Gate ? 64 : rows);
    int col = tid % 16 * 4, token = tid / 16 * 4;
    // Paired W2 on an odd number of stripes still needs the entire
    // CTA at the barriers. Duplicate the last stripe only in scratch.
    bool tail = !Gate && rows == 128 && start + 64 >= part.width;
    auto weightRow = [&](int r) {
        return expert * (Gate ? 2 : 1) * part.width + start + r % 64 +
               (tail ? 0 : r / 64 * (Gate ? part.width : 64));
    };
    float y[Packs][channels]{};
#pragma unroll 1
    for (int k = 0; k < Width; k += 32) {
        __syncthreads();
#pragma unroll
        for (int r = tid / 4; r < tokens; r += 32) {
            int id = slots[min(r, tile.valid - 1)];
            auto x = Gate ? tasks[id / Routes].x : input + id * Width;
            TileData::stage(s.x, r, *reinterpret_cast<const uint4 *>(x + k + lane * 8));
        }
#pragma unroll
        for (int r = tid / 4; r < rows; r += 32) {
            if constexpr (nv) {
                // E2M1 * E4M3 is exactly representable in BF16. Decode
                // directly to FP32 instead of emulating BF16x2 arithmetic.
                NvWeights w(data, expert, Gate ? r / 64 : 2, start + (Gate || tail ? r % 64 : r), part.width,
                            scale);
                unsigned raw = *reinterpret_cast<const unsigned *>(w.w + k / 2 + lane * 4);
                float factor = gg::e4m3(w.sc[k / 16 + lane / 2]) * 0.5f;
#pragma unroll
                for (int i = 0; i < 8; i++)
                    s.w[TileData::index(i)][r] = gg::e2m1x2((raw >> (4 * i)) & 15) * factor;
            } else if constexpr (affine) {
                auto bytes = KRow<Type>(data, weightRow(r)).codes(k);
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    unsigned v = i < 4 ? bytes.x : bytes.y;
                    s.w[TileData::index(i)][r] = float((v >> (8 * (i % 4))) & 31);
                }
            } else {
                KRow<Type> w(data, weightRow(r));
                TileData::stage(s.w, r, w.fragment(k));
            }
        }
        if constexpr (!nv) {
            if (tid < rows) {
                auto m = KRow<Type>(data, weightRow(tid)).scale(k);
                s.scale[tid] = m.s;
                if constexpr (affine)
                    s.bias[tid] = -m.m;
            }
        }
        __syncthreads();
        float dot[Packs][channels]{}, sum[Packs]{};
#pragma unroll
        for (int j = 0; j < 32; j++) {
            float x[Packs], w[channels];
            TileData::template load<64>(&s.w[j][col], w);
            TileData::template load<32>(&s.x[j][token], x);
#pragma unroll
            for (int i = 0; i < Packs; i++) {
                if constexpr (affine)
                    sum[i] += x[i];
#pragma unroll
                for (int a = 0; a < channels; a++) {
                    auto &v = nv ? y[i][a] : dot[i][a];
                    v = fmaf(w[a], x[i], v);
                }
            }
        }
        if constexpr (!nv) {
#pragma unroll
            for (int a = 0; a < channels; a++) {
                int r = col + a % 4 + a / 4 * 64;
#pragma unroll
                for (int i = 0; i < Packs; i++) {
                    y[i][a] = fmaf(dot[i][a], s.scale[r], y[i][a]);
                    if constexpr (affine)
                        y[i][a] = fmaf(sum[i], s.bias[r], y[i][a]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < Packs; i++) {
        int t = token + i % 4 + i / 4 * 32;
        if (t >= tile.valid)
            continue;
        auto dst = out + slots[t] * Width + part.col + start + col;
        if constexpr (nv) {
#pragma unroll
            for (int a = 0; a < channels; a++)
                y[i][a] *= NvWeights(data, expert, Gate ? a / 4 : 2, 0, part.width, scale).global;
        }
#pragma unroll
        for (int a = 0; a < 4; a++) {
            if constexpr (Gate)
                dst[a] = silu(roundB(y[i][a]), roundB(y[i][a + 4]), true);
            else {
                dst[a] = b(y[i][a]);
                if constexpr (channels == 8) {
                    if (!tail)
                        dst[64 + a] = b(y[i][a + 4]);
                }
            }
        }
    }
}

#endif

template <int Type, bool Gate, int Packs> constexpr int groupedBlocks() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    if (simtTile<Type>)
        return 2;
#endif
    if (!kQuant(Type))
        return 1;
    if (Type == 14 && Packs == 8)
        return 2;
    // IQ4_XS W1 benefits from four resident blocks to cover table
    // lookup and routed activation latency on Blackwell.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && __CUDA_ARCH__ < 1300
    if (Type == 23 && Gate && Packs == 8)
        return 4;
#endif
    return 3;
}
template <int Type, bool Gate, int Packs>
__global__ __launch_bounds__(128, (groupedBlocks<Type, Gate, Packs>())) void grouped(
    const void *data, const Task *tasks, const int *slots, const Tile *tiles, const int *total, const B *input,
    B *out, Partition part, const NvScale *scale) {
    if (blockIdx.y >= *total)
        return;
    auto tile = tiles[blockIdx.y];
    slots += tile.first;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    if constexpr (simtTile<Type>) {
        simtProject<Type, Gate, Packs>(data, tasks, slots, tile, input, out, part, scale);
        return;
    }
#endif
    int lane = threadIdx.x % 32;
    constexpr bool dual = pairedDown<Type, Gate, Packs>;
    int delta = dual ? 16 : part.width;
    int col = (blockIdx.x * 4 + threadIdx.x / 32) * (dual ? 32 : 16) + lane / 4;
    // Paired W2 tiles span two stripes. Only the last two warps may
    // be outside an odd-sized partition.
    if (dual && col >= part.width)
        return;
    int slot = tile.expert - part.begin;
    int row = slot * (Gate ? 2 : 1) * part.width + col;
    const B *in[Packs];
#pragma unroll
    for (int i = 0; i < Packs; ++i) {
        int id = slots[min(lane / 4 + 8 * i, tile.valid - 1)];
        in[i] = Gate ? tasks[id / Routes].x : input + id * Width;
    }
    Acc y[Packs]{}, z[Packs]{};
    if constexpr (Type == NV)
        nvProject<Gate, Packs>(data, slot, col, part.width, scale, in, y, z);
    else if constexpr (kQuant(Type))
        kProject<Type, Gate || dual, Packs>(data, row, delta, in, y, z);
    else {
        project<Type, Packs>(data, row, in, y);
        if constexpr (Gate)
            project<Type, Packs>(data, row + part.width, in, z);
    }
    auto write = [&](int t, int c, float v, float u) {
        if (t < tile.valid) {
            B *p = out + slots[t] * Width + part.col + col + c;
            *p = Gate ? silu(roundB(v), roundB(u), true) : b(v);
            if constexpr (dual)
                p[delta] = b(u);
        }
    };
#pragma unroll
    for (int i = 0; i < Packs; ++i) {
        int t = 8 * i + (lane % 4) * 2;
        write(t, 0, y[i].x, z[i].x);
        write(t + 1, 0, y[i].y, z[i].y);
        write(t, 8, y[i].z, z[i].z);
        write(t + 1, 8, y[i].w, z[i].w);
    }
}
// Preserve the full significand of F32 and F16 experts. Their values
// need not be representable as a BF16 code times a common scale.
// Eight warps cover 64 columns by 32 tokens. Each lane owns one column
// and eight independent tokens, with a broadcast of each activation.
template <bool Gate, int Type>
__global__ void blockProject(const Byte *data, const Task *tasks, const int *slots, const Tile *tiles,
                             const int *total, const B *input, B *out, Partition shard) {
    if (blockIdx.y >= *total)
        return;
    auto tile = tiles[blockIdx.y];
    slots += tile.first;
    int tid = threadIdx.x;
    int first = blockIdx.x * 64;
    int row = first + tid % 64;
    int token = tid / 64 * 8;
    int slot = slots[min(tid / 16, tile.valid - 1)];
    int other = slots[min(tid / 16 + 16, tile.valid - 1)];
    auto get = [&](int id) { return Gate ? tasks[id / Routes].x : input + id * Width; };
    const B *x = get(slot), *z = get(other);
    __shared__ float weights[16][65], acts[16][33];
    float gate[8] = {};
    constexpr auto a = gg::layout(Type);
    size_t stride = Width / a.count * a.bytes;
    for (int part = 0; part < (Gate ? 2 : 1); ++part) {
        const Byte *base =
            data + (((tile.expert - shard.begin) * (Gate ? 2 : 1) + part) * shard.width + first) * stride;
        float sum[8] = {};
        for (int k = 0; k < Width; k += 16) {
            int j = tid % 16;
            __syncthreads();
            acts[j][tid / 16] = f(x[k + j]);
            acts[j][tid / 16 + 16] = f(z[k + j]);
#pragma unroll 1
            for (int r = tid / 16; r < 64; r += 16)
                weights[j][r] = gg::element(base + r * stride, Type, k + j);
            __syncthreads();
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                float w = weights[c][tid % 64];
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    sum[i] = fmaf(w, acts[c][token + i], sum[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (Gate && !part)
                gate[i] = roundB(sum[i]);
            else if (token + i < tile.valid)
                out[slots[token + i] * Width + shard.col + row] =
                    Gate ? silu(gate[i], roundB(sum[i]), true) : b(sum[i]);
        }
    }
}
template <bool Gate, int Packs>
void launch(cudaStream_t s, int limit, Partition part, Grouped group, Expert e, const Task *p, B *mid, B *out) {
    int type = Gate ? e.guType : e.downType;
    auto data = static_cast<const Byte *>(Gate ? e.gu : e.down);
    auto run = [&](auto tag) {
        constexpr int T = decltype(tag)::value;
        if constexpr (T == 0 || T == 1)
            blockProject<Gate, T><<<dim3(part.width / 64, limit), 256, 0, s>>>(
                data, p, group.slots, group.tiles, group.total, mid, Gate ? mid : out, part);
        else if constexpr (Packs == 4 || wide(T)) {
            constexpr int columns = pairedDown<T, Gate, Packs> ? 128 : 64;
            grouped<T, Gate, Packs><<<dim3((part.width + columns - 1) / columns, limit), 128, 0, s>>>(
                data, p, group.slots, group.tiles, group.total, mid, Gate ? mid : out, part, e.nv);
        }
    };
    if (type == NV)
        return run(std::integral_constant<int, NV>{});
    gg::visit(type, run);
}
} // namespace quant
} // namespace hy
