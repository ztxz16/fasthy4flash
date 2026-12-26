// Several tokens often route to one expert in a prompt. Load/decode each
// cache line once and keep independent accumulators with the single-token
// summation order. No expert padding or second copy of the weights.
template <int N, bool Packed, int Rows = 1>
inline void dotBatch(const void *weight, const B *scales, size_t row, const B **x, float *dst) {
    __m512 sum[Rows * N] = {};
    if constexpr (Packed) {
        const Byte *p = static_cast<const Byte *>(weight) + row * (Width / 2);
        const B *s = scales + row * Groups;
        const __m512i table = _mm512_setr_epi32(
            0xc0e0c100, 0xc0a0c0c0, 0xc040c080, 0xbf80c000, 0x3f800000, 0x40404000, 0x40a04080, 0x40e040c0,
            0xc0e0c100, 0xc0a0c0c0, 0xc040c080, 0xbf80c000, 0x3f800000, 0x40404000, 0x40a04080, 0x40e040c0);
        // VPERMW takes five low index bits. Duplicating the sixteen-entry
        // table makes bit four irrelevant for both nibbles.
        for (int g = 0; g < Groups; ++g) {
            __m512 v[Rows * N] = {};
            for (int j = 0; j < 4; ++j) {
                __m512bh w[Rows];
                for (int r = 0; r < Rows; ++r) {
                    auto src = p + r * (Width / 2) + g * 64 + j * 16;
                    auto a = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src)));
                    // Copy bits 4..7 to bits 16..19 without a carry.
                    auto idx = _mm512_mullo_epi32(a, _mm512_set1_epi32(0x1001));
                    w[r] = (__m512bh)_mm512_permutexvar_epi16(idx, table);
                }
                for (int k = 0; k < N; ++k) {
                    auto act = (__m512bh)_mm512_loadu_si512(x[k] + g * 128 + j * 32);
#if defined(__GNUC__) && !defined(__clang__)
                    // Keep one activation load for both output channels.
                    // Otherwise GCC folds it into each VDPBF16PS separately.
                    if constexpr (Rows > 1)
                        asm("" : "+v"(act));
#endif
                    for (int r = 0; r < Rows; ++r)
                        v[r * N + k] = _mm512_dpbf16_ps(v[r * N + k], w[r], act);
                }
            }
            for (int r = 0; r < Rows; ++r)
                for (int k = 0; k < N; ++k)
                    sum[r * N + k] =
                        _mm512_fmadd_ps(v[r * N + k], _mm512_set1_ps(f32(s[r * Groups + g])), sum[r * N + k]);
        }
    } else {
        const B *p = static_cast<const B *>(weight) + row * Width;
        static_assert(Rows == 1);
        __m512 acc[4][N] = {};
        for (int i = 0; i < Width; i += 128) {
            for (int j = 0; j < 4; ++j) {
                int pos = i + j * 32;
                auto w = (__m512bh)_mm512_loadu_si512(p + pos);
                for (int k = 0; k < N; ++k)
                    acc[j][k] = _mm512_dpbf16_ps(acc[j][k], w, (__m512bh)_mm512_loadu_si512(x[k] + pos));
            }
        }
        for (int k = 0; k < N; ++k)
            sum[k] = _mm512_add_ps(_mm512_add_ps(acc[0][k], acc[1][k]), _mm512_add_ps(acc[2][k], acc[3][k]));
    }
    for (int k = 0; k < N * Rows; ++k)
        dst[k] = _mm512_reduce_add_ps(sum[k]);
}
// Expand one sub-block at a time. The original GGML blocks are shared by
// all routed inputs. Scales, minima and accumulators remain FP32.
template <int Type, int N, bool Pair = false>
void ggDot(const void *weight, size_t row, const B **x, float *result, float *up = nullptr) {
    constexpr int bytes = gg::blockBytes(Type);
    const auto *p = static_cast<const Byte *>(weight) + row * (Width / 256) * bytes;
    // IQ4_XS and K-quants use exact integers, so the same BF16 dot
    // instructions as INT4 can be used before applying FP32 scales.
    alignas(64) static const auto table = [] {
        std::array<B, 64> lut{};
        for (int i = 0; i < 64; ++i) {
            int v = Type == 23 ? gg::iq4Level(i % 16) : Type == 14 ? i - 32 : Type == 12 ? i % 16 : i;
            lut[i] = bf(float(v));
        }
        return lut;
    }();
    auto digits = _mm512_load_si512(table.data());
    // The Q4_K gate and up matrices share the same activation and
    // sum of BF16 pairs. Preserve separate FP32 accumulator chains.
    static_assert(!Pair || Type == 12);
    __m512 sums[N]{}, second[N]{};
    for (int b = 0; b < Width; b += 256, p += bytes) {
        float d = gg::halfValue(p + (Type == 14 ? 208 : 0)), dm = 0;
        if constexpr (Type == 12 || Type == 13)
            dm = gg::halfValue(p + 2);
        [[maybe_unused]] const auto *u = p;
        [[maybe_unused]] float ud = 0, um = 0;
        if constexpr (Pair) {
            u += Width * (Width / 256) * bytes;
            ud = gg::halfValue(u);
            um = gg::halfValue(u + 2);
        }
        for (int g = 0; g < 8; ++g) {
            float scale, minimum = 0;
            if constexpr (Type == 12 || Type == 13) {
                scale = d * gg::kScale(p, g);
                minimum = dm * gg::kMin(p, g);
            } else if constexpr (Type == 23)
                scale = d * gg::iqScale(p, g);
            auto get32 = [](const Byte *src) {
                return _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src)));
            };
            auto shift = [](__m512i x, int n) { return _mm512_srl_epi16(x, _mm_cvtsi32_si128(n)); };
            __m512i val;
            if constexpr (Type == 14) {
                int r = g % 4, h = g / 4;
                auto lo = _mm512_and_si512(shift(get32(p + 64 * h + 32 * (r % 2)), 4 * (r / 2)),
                                           _mm512_set1_epi16(15));
                auto hi = _mm512_and_si512(shift(get32(p + 128 + 32 * h), 2 * r), _mm512_set1_epi16(3));
                val = _mm512_permutex2var_epi16(digits, _mm512_or_si512(lo, _mm512_slli_epi16(hi, 4)),
                                                _mm512_load_si512(table.data() + 32));
            } else if constexpr (Type == 23) {
                auto q =
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 8 + g * 16)));
                auto idx = _mm512_inserti64x4(_mm512_castsi256_si512(q), _mm256_srli_epi16(q, 4), 1);
                val = _mm512_permutexvar_epi16(idx, digits);
            } else {
                auto q = shift(get32(p + (Type == 13 ? 48 : 16) + 32 * (g / 2)), 4 * (g % 2));
                if constexpr (Type == 13)
                    q = _mm512_or_si512(_mm512_and_si512(q, _mm512_set1_epi16(15)),
                                        _mm512_slli_epi16(shift(get32(p + 16), g), 4));
                val = _mm512_permutexvar_epi16(q, digits);
            }
            __m512i upper;
            __m512 us, umin;
            if constexpr (Pair) {
                auto code = shift(get32(u + 16 + 32 * (g / 2)), 4 * (g % 2));
                upper = _mm512_permutexvar_epi16(code, digits);
                us = _mm512_set1_ps(ud * gg::kScale(u, g));
                umin = _mm512_set1_ps(um * gg::kMin(u, g));
            }
            __m512 scales;
            if constexpr (Type == 14) {
                scales = _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(d * int8_t(p[192 + 2 * g])),
                                              _mm512_set1_ps(d * int8_t(p[193 + 2 * g])));
            } else
                scales = _mm512_set1_ps(scale);
            for (int r = 0; r < N; ++r) {
                auto a = (__m512bh)_mm512_loadu_si512(x[r] + b + g * 32);
                auto dot = _mm512_dpbf16_ps(_mm512_setzero_ps(), (__m512bh)val, a);
                sums[r] = _mm512_fmadd_ps(dot, scales, sums[r]);
                if constexpr (Type == 12 || Type == 13) {
                    auto ones = (__m512bh)_mm512_set1_epi16(0x3f80);
                    auto sumX = _mm512_dpbf16_ps(_mm512_setzero_ps(), ones, a);
                    sums[r] = _mm512_fnmadd_ps(sumX, _mm512_set1_ps(minimum), sums[r]);
                    if constexpr (Pair) {
                        auto z = _mm512_dpbf16_ps(_mm512_setzero_ps(), (__m512bh)upper, a);
                        second[r] = _mm512_fmadd_ps(z, us, second[r]);
                        second[r] = _mm512_fnmadd_ps(sumX, umin, second[r]);
                    }
                }
            }
        }
    }
    for (int r = 0; r < N; ++r)
        result[r] = _mm512_reduce_add_ps(sums[r]);
    if constexpr (Pair)
        for (int r = 0; r < N; ++r)
            up[r] = _mm512_reduce_add_ps(second[r]);
}
// The product of E4M3 and E2M1 fits exactly in BF16. Fuse the
// two lookups in a small table, independent of the checkpoint.
inline const auto &nvTable() {
    alignas(64) static const auto table = [] {
        std::array<std::array<B, 16>, 256> lut{};
        for (int s = 0; s < 256; ++s)
            for (int v = 0; v < 16; ++v)
                lut[s][v] = bf(gg::e4m3(s) * nvValues[v]);
        return lut;
    }();
    return table;
}
// Accumulate BF16 activations against the exact E2M1 values. Each
// microblock shares an E4M3 scale; apply the FP32 matrix scale once.
template <int N, int Rows = 1> inline void nvDot(const void *weight, size_t row, const B **x, float *result) {
    const auto [w, s, global] = NvRow(weight, row);
    const auto &lut = nvTable();
    // Reuse the same BF16 activation load across consecutive output
    // rows. Each accumulator keeps the single-row reduction order.
    __m512 sum[Rows][N]{};
    for (int i = 0; i < Width; i += 32) {
        auto load = [&lut](Byte code) {
            return _mm256_load_si256(reinterpret_cast<const __m256i *>(lut[code].data()));
        };
        __m512bh decoded[Rows];
        for (int r = 0; r < Rows; ++r) {
            auto scale = s + r * (Width / 16) + i / 16;
            auto lo = load(scale[0]), hi = load(scale[1]);
            auto digits = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            auto bytes = _mm512_cvtepu8_epi32(
                _mm_loadu_si128(reinterpret_cast<const __m128i *>(w + r * (Width / 2) + i / 2)));
            auto codes = _mm512_mullo_epi32(bytes, _mm512_set1_epi32(0x1001));
            // Each 16-bit selector uses four digit bits. Bit four selects
            // the second 16-element scale table for the upper half.
            const auto upper = _mm512_maskz_set1_epi32(0xff00, 0x100010);
            auto idx = _mm512_ternarylogic_epi32(codes, _mm512_set1_epi32(0xf000f), upper, 0xea);
            decoded[r] = (__m512bh)_mm512_permutexvar_epi16(idx, digits);
        }
        for (int j = 0; j < N; ++j) {
            auto v = (__m512bh)_mm512_loadu_si512(x[j] + i);
            for (int r = 0; r < Rows; ++r)
                sum[r][j] = _mm512_dpbf16_ps(sum[r][j], decoded[r], v);
        }
    }
    for (int r = 0; r < Rows; ++r)
        for (int j = 0; j < N; ++j)
            result[r * N + j] = _mm512_reduce_add_ps(sum[r][j]) * global;
}
