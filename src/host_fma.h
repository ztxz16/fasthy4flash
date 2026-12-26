// A lane corresponds to one adjacent pair of BF16 values. Reproduce
// VDPBF16PS by accumulating the high element before the low element.
// AVX2 evaluates the two halves of a 16-lane reduction independently.
#ifdef HY4_BW
using Vec = __m512;
inline Vec add(Vec a, Vec b) {
    return _mm512_add_ps(a, b);
}
inline Vec mul(Vec a, Vec b) {
    return _mm512_mul_ps(a, b);
}
inline Vec fmadd(Vec a, Vec b, Vec c) {
    return _mm512_fmadd_ps(a, b, c);
}
inline Vec broadcast(float f) {
    return _mm512_set1_ps(f);
}
inline Vec byteValues(__m128i v) {
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v));
}
inline Vec scales(float a, float b) {
    return _mm512_mask_blend_ps(0xff00, broadcast(a), broadcast(b));
}
inline float reduce(Vec v) {
    return _mm512_reduce_add_ps(v);
}
#else
using Vec = __m256;
inline Vec add(Vec a, Vec b) {
    return _mm256_add_ps(a, b);
}
inline Vec mul(Vec a, Vec b) {
    return _mm256_mul_ps(a, b);
}
inline Vec fmadd(Vec a, Vec b, Vec c) {
    return _mm256_fmadd_ps(a, b, c);
}
inline Vec broadcast(float f) {
    return _mm256_set1_ps(f);
}
inline Vec byteValues(__m128i v) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
}
inline float reduce(Vec x) {
    auto a = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_shuffle_ps(a, a, 0x55)));
}
#endif
constexpr int lanes = sizeof(Vec) / sizeof(float);
constexpr int step = 2 * lanes;
struct Pair {
    Vec low, high;
};
inline Pair input(const B *x) {
#ifdef HY4_BW
    auto v = _mm512_loadu_si512(x);
    return {_mm512_castsi512_ps(_mm512_slli_epi32(v, 16)),
            _mm512_castsi512_ps(_mm512_and_si512(v, _mm512_set1_epi32(-65536)))};
#else
    auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x));
    return {_mm256_castsi256_ps(_mm256_slli_epi32(v, 16)),
            _mm256_castsi256_ps(_mm256_and_si256(v, _mm256_set1_epi32(-65536)))};
#endif
}
inline Vec accumulate(Pair a, Pair b, Vec sum) {
    return fmadd(a.low, b.low, fmadd(a.high, b.high, sum));
}
inline __m128i load16(const void *p) {
    return _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
}
inline __m128i codes(const Byte *p) {
    if constexpr (lanes == 16)
        return load16(p);
    return _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p));
}
inline __m128i extract(__m128i bytes, int shift, int mask = 15) {
    return _mm_and_si128(_mm_srl_epi16(bytes, _mm_cvtsi32_si128(shift)), _mm_set1_epi8(char(mask)));
}
inline Pair activation(const B *const *x, int i, int r) {
    return input(x[r] + i);
}
#ifdef HY4_AVX2
// Expand once per output tile. Store halves separately in the order in
// which the AVX2 dot products consume them, keeping paired FMA order.
template <int N> struct PackedInput {
    struct Group {
        Vec high[N], low[N];
    };
    alignas(64) Group data[2][Width / 32];
    explicit PackedInput(const B **x) {
        for (int i = 0; i < Width; i += 32)
            for (int h = 0; h < 2; ++h)
                for (int r = 0; r < N; ++r) {
                    auto a = input(x[r] + i + h * 16);
                    data[h][i / 32].high[r] = a.high;
                    data[h][i / 32].low[r] = a.low;
                }
    }
};
template <int N> inline Pair activation(const PackedInput<N> &x, int i, int r) {
    const auto &g = x.data[(i / 16) % 2][i / 32];
    return {g.low[r], g.high[r]};
}
#endif
template <int N, class Input>
inline void int4Dot(const void *weight, const B *s, size_t row, const Input &x, float *dst) {
    const auto *p = static_cast<const Byte *>(weight) + row * (Width / 2);
    Vec total[N]{};
    for (int half = 0; half < 32; half += step) {
        Vec part[N]{};
        for (int g = 0; g < Groups; ++g) {
            Vec a[N]{};
            for (int i = g * 128 + half; i < (g + 1) * 128; i += 32) {
#ifdef HY4_BW
                auto q = codes(p + i / 2);
                Pair w{byteValues(_mm_sub_epi8(extract(q, 0), _mm_set1_epi8(8))),
                       byteValues(_mm_sub_epi8(extract(q, 4), _mm_set1_epi8(8)))};
#else
                auto q = _mm256_cvtepu8_epi32(codes(p + i / 2));
                auto center = [](__m256i z) {
                    return _mm256_cvtepi32_ps(_mm256_sub_epi32(z, _mm256_set1_epi32(8)));
                };
                Pair w{center(_mm256_and_si256(q, _mm256_set1_epi32(15))), center(_mm256_srli_epi32(q, 4))};
#endif
                for (int r = 0; r < N; ++r)
                    a[r] = accumulate(w, activation(x, i, r), a[r]);
            }
            Vec scale = broadcast(f32(s[row * Groups + g]));
            for (int r = 0; r < N; ++r)
                part[r] = fmadd(a[r], scale, part[r]);
        }
        for (int r = 0; r < N; ++r)
            total[r] = add(total[r], part[r]);
    }
    for (int r = 0; r < N; ++r)
        dst[r] = reduce(total[r]);
}
template <int N> inline void bf16Dot(const void *weight, size_t row, const B **x, float *dst) {
    auto p = static_cast<const B *>(weight) + row * Width;
    Vec total[N]{};
    for (int h = 0; h < 32; h += step) {
        Vec v[4][N]{};
        for (int i = h; i < Width; i += 128) {
            for (int j = 0; j < 4; ++j) {
                auto w = input(p + i + j * 32);
                for (int r = 0; r < N; ++r)
                    v[j][r] = accumulate(w, input(x[r] + i + j * 32), v[j][r]);
            }
        }
        for (int r = 0; r < N; ++r)
            total[r] = add(total[r], add(add(v[0][r], v[1][r]), add(v[2][r], v[3][r])));
    }
    for (int r = 0; r < N; ++r)
        dst[r] = reduce(total[r]);
}
template <int N, class Input> inline void nvDot(const void *weight, size_t row, const Input &x, float *dst) {
    const auto [w, s, global] = NvRow(weight, row);
    const auto &table = nvScales();
    auto lut = load16(nvDigits.data());
    Vec total[N]{};
    for (int h = 0; h < 32; h += step) {
        Vec a[N]{};
        for (int i = h; i < Width; i += 32) {
            auto q = codes(w + i / 2);
#ifdef HY4_BW
            auto scale = scales(0.5f * table[s[i / 16]], 0.5f * table[s[i / 16 + 1]]);
#else
            auto scale = broadcast(0.5f * table[s[i / 16]]);
#endif
            auto val = [&](int shift) {
                return mul(scale, byteValues(_mm_shuffle_epi8(lut, extract(q, shift))));
            };
            Pair d{val(0), val(4)};
            for (int r = 0; r < N; ++r)
                a[r] = accumulate(d, activation(x, i, r), a[r]);
        }
        for (int r = 0; r < N; ++r)
            total[r] = add(total[r], a[r]);
    }
    for (int r = 0; r < N; ++r)
        dst[r] = reduce(total[r]) * global;
}
// Decode a 16-column slice into signed bytes. Subtract Q6_K's zero
// point within each byte so borrows cannot cross column boundaries.
template <int T> inline __m128i decode16(const Byte *p, int g, int h) {
    if constexpr (T == 23) {
        auto lut = load16(gg::iq4Levels);
        return _mm_shuffle_epi8(lut, extract(load16(p + 8 + g * 16), 4 * h));
    } else if constexpr (T == 14) {
        int r = g % 4;
        auto low = extract(load16(p + 64 * (g / 4) + 32 * (r % 2) + h * 16), 4 * (r / 2));
        auto high = extract(load16(p + 128 + 32 * (g / 4) + h * 16), 2 * r, 3);
        return _mm_sub_epi8(_mm_or_si128(low, _mm_slli_epi16(high, 4)), _mm_set1_epi8(32));
    } else {
        auto q = extract(load16(p + (T == 12 ? 16 : 48) + 32 * (g / 2) + 16 * h), 4 * (g % 2));
        if constexpr (T == 13)
            q = _mm_or_si128(q, _mm_slli_epi16(extract(load16(p + 16 + 16 * h), g, 1), 4));
        return q;
    }
}
template <int T> inline Pair ggPair(const Byte *p, int g, int h) {
#ifdef HY4_BW
    auto bytes = _mm256_inserti128_si256(_mm256_castsi128_si256(decode16<T>(p, g, 0)), decode16<T>(p, g, 1), 1);
    auto z = _mm512_cvtepi8_epi16(bytes);
    return {_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(z, 16), 16)),
            _mm512_cvtepi32_ps(_mm512_srai_epi32(z, 16))};
#else
    auto z = _mm256_cvtepi8_epi16(decode16<T>(p, g, h));
    return {_mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(z, 16), 16)),
            _mm256_cvtepi32_ps(_mm256_srai_epi32(z, 16))};
#endif
}
template <int T, int N> void ggDot(const void *weight, size_t row, const B **x, float *dst) {
    constexpr int bytes = gg::blockBytes(T);
    Vec total[N]{};
    for (int half = 0; half < 32; half += step) {
        auto p = static_cast<const Byte *>(weight) + row * (Width / 256) * bytes;
        Vec part[N]{};
        for (int i = 0; i < Width; i += 256, p += bytes) {
            float d = gg::halfValue(p + (T == 14 ? 208 : 0));
            float m = (T == 12 || T == 13) ? gg::halfValue(p + 2) : 0;
            for (int g = 0; g < 8; ++g) {
                Vec scale, bias{};
                if constexpr (T == 12 || T == 13) {
                    scale = broadcast(d * gg::kScale(p, g));
                    bias = broadcast(-m * gg::kMin(p, g));
                } else if constexpr (T == 14) {
#ifdef HY4_BW
                    scale = scales(d * int8_t(p[192 + 2 * g]), d * int8_t(p[193 + 2 * g]));
#else
                    scale = broadcast(d * int8_t(p[192 + 2 * g + half / 16]));
#endif
                } else
                    scale = broadcast(d * gg::iqScale(p, g));
                Pair w = ggPair<T>(p, g, half / 16);
                for (int r = 0; r < N; ++r) {
                    auto a = input(x[r] + i + g * 32 + half);
                    part[r] = fmadd(scale, accumulate(a, w, Vec{}), part[r]);
                    if constexpr (T == 12 || T == 13)
                        part[r] = fmadd(bias, add(a.low, a.high), part[r]);
                }
            }
        }
        for (int r = 0; r < N; ++r)
            total[r] = add(total[r], part[r]);
    }
    for (int r = 0; r < N; ++r)
        dst[r] = reduce(total[r]);
}
