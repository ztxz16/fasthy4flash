#include "ssd.h"
#include "quant_blocks.h"
#include <fastllm_runtime/host.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace hy {
namespace {
inline float f32(B a) {
    uint32_t bits = uint32_t(a) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
inline B bf(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    return B((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}
inline void relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}
// Decode one projection row into thread-local scratch. Specializing the
// block loop removes the per-scalar format switch and integer divisions.
inline void decodeRow(const void *data, size_t row, int type, float *w) {
    gg::visit(type, [&](auto tag) {
        constexpr int T = decltype(tag)::value;
        constexpr auto a = gg::layout(T);
        auto p = static_cast<const Byte *>(data) + row * (Width / a.count) * a.bytes;
        if constexpr (a.count == 1 || T == 12 || T == 13 || T == 14 || T == 23) {
            for (int i = 0; i < Width; i += a.count, p += a.bytes)
                for (int j = 0; j < a.count; ++j)
                    w[i + j] = gg::weight(p, tag, j);
        } else {
            constexpr int step = gg::span(T);
            for (int i = 0; i < Width; i += a.count, p += a.bytes)
                for (int k = 0; k < a.count; k += step) {
                    auto scale = gg::split(p, tag, k);
                    for (int j = k; j < k + step; ++j)
                        w[i + j] = scale.scale * gg::split(p, tag, j).value + scale.bias;
                }
        }
    });
}
#ifdef __AVX512BF16__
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
        dst[k] = f32(bf(_mm512_reduce_add_ps(sum[k])));
}
#endif
#ifdef __AVX512BW__
inline __m512 input16(const B *x) {
    auto raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
}
// Expand one sub-block at a time. The original GGML blocks are shared by
// all routed inputs. Scales, minima and accumulators remain FP32.
template <int Type, int N, bool Pair = false>
void ggDot(const void *weight, size_t row, const B **x, float *result, float *up = nullptr) {
    constexpr int bytes = gg::blockBytes(Type);
    const auto *p = static_cast<const Byte *>(weight) + row * (Width / 256) * bytes;
#ifdef __AVX512BF16__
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
#endif
    // The Q4_K gate and up matrices share the same activation and
    // sum of BF16 pairs. Preserve separate FP32 accumulator chains.
    static_assert(!Pair || Type == 12);
    __m512 sums[N]{}, second[N]{};
    [[maybe_unused]] auto load = [](const Byte *src) {
        return _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src)));
    };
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
#ifdef __AVX512BF16__
            auto get32 = [](const Byte *src) {
                return _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src)));
            };
            auto shift = [](__m512i x, int n) { return _mm512_srl_epi16(x, _mm_cvtsi32_si128(n)); };
            __m512i val;
            if constexpr (Type == 14) {
                int r = g % 4, h = g / 4;
                auto lo = shift(get32(p + 64 * h + 32 * (r % 2)), 4 * (r / 2)) & _mm512_set1_epi16(15);
                auto hi = shift(get32(p + 128 + 32 * h), 2 * r) & _mm512_set1_epi16(3);
                val = _mm512_permutex2var_epi16(digits, lo | _mm512_slli_epi16(hi, 4),
                                                _mm512_load_si512(table.data() + 32));
            } else if constexpr (Type == 23) {
                auto q =
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 8 + g * 16)));
                auto idx = _mm512_inserti64x4(_mm512_castsi256_si512(q), _mm256_srli_epi16(q, 4), 1);
                val = _mm512_permutexvar_epi16(idx, digits);
            } else {
                auto q = shift(get32(p + (Type == 13 ? 48 : 16) + 32 * (g / 2)), 4 * (g % 2));
                if constexpr (Type == 13)
                    q = (q & _mm512_set1_epi16(15)) | _mm512_slli_epi16(shift(get32(p + 16), g), 4);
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
#else
            for (int k = 0; k < 2; ++k) {
                auto shr = [](__m512i v, int i) { return _mm512_srl_epi32(v, _mm_cvtsi32_si128(i)); };
                __m512i q;
                if constexpr (Type == 14) {
                    int r = g % 4, h = g / 4;
                    scale = d * int8_t(p[192 + g * 2 + k]);
                    auto low =
                        shr(load(p + h * 64 + 32 * (r % 2) + 16 * k), 4 * (r / 2)) & _mm512_set1_epi32(15);
                    auto high = shr(load(p + 128 + 32 * h + 16 * k), 2 * r) & _mm512_set1_epi32(3);
                    q = (low | _mm512_slli_epi32(high, 4)) - _mm512_set1_epi32(32);
                } else if constexpr (Type == 23) {
                    const auto levels = _mm512_setr_epi32(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25,
                                                          38, 53, 69, 89, 113);
                    q = _mm512_permutexvar_epi32(shr(load(p + 8 + g * 16), 4 * k), levels);
                } else {
                    q = shr(load(p + (Type == 13 ? 48 : 16) + 32 * (g / 2) + 16 * k), 4 * (g % 2)) &
                        _mm512_set1_epi32(15);
                    if constexpr (Type == 13)
                        q = q | _mm512_slli_epi32(shr(load(p + 16 + 16 * k), g) & _mm512_set1_epi32(1), 4);
                }
                auto v = _mm512_fmsub_ps(_mm512_cvtepi32_ps(q), _mm512_set1_ps(scale), _mm512_set1_ps(minimum));
                for (int r = 0; r < N; ++r)
                    sums[r] = _mm512_fmadd_ps(v, input16(x[r] + b + g * 32 + 16 * k), sums[r]);
            }
#endif
        }
    }
    for (int r = 0; r < N; ++r)
        result[r] = _mm512_reduce_add_ps(sums[r]);
    if constexpr (Pair)
        for (int r = 0; r < N; ++r)
            up[r] = _mm512_reduce_add_ps(second[r]);
}
template <int N> inline void ggBatch(const void *weight, size_t row, int type, const B **x, float *result) {
    switch (type) {
    case 12:
        return ggDot<12, N>(weight, row, x, result);
    case 13:
        return ggDot<13, N>(weight, row, x, result);
    case 14:
        return ggDot<14, N>(weight, row, x, result);
    case 23:
        return ggDot<23, N>(weight, row, x, result);
    default:
        // Reuse each decoded codebook value across the routed rows.
        alignas(64) float w[Width];
        decodeRow(weight, row, type, w);
        __m512 sums[N]{};
        for (int i = 0; i < Width; i += 16) {
            auto a = _mm512_load_ps(w + i);
            for (int r = 0; r < N; ++r) {
                auto src = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[r] + i));
                auto v = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(src), 16));
                sums[r] = _mm512_fmadd_ps(a, v, sums[r]);
            }
        }
        for (int r = 0; r < N; ++r)
            result[r] = _mm512_reduce_add_ps(sums[r]);
    }
}
#endif
inline constexpr auto nvValues = [] {
    std::array<float, 16> lut{};
    for (int i = 0; i < 16; ++i)
        lut[i] = 0.5f * gg::e2m1x2(i);
    return lut;
}();
#ifdef __AVX512BF16__
// The product of E4M3 and E2M1 fits exactly in BF16. Fuse the
// two lookups in a small table, independent of the checkpoint.
alignas(64) inline const auto nvTable = [] {
    std::array<std::array<B, 16>, 256> lut{};
    for (int s = 0; s < 256; ++s)
        for (int v = 0; v < 16; ++v)
            lut[s][v] = bf(gg::e4m3(s) * nvValues[v]);
    return lut;
}();
#else
inline const auto nvScales = [] {
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i)
        lut[i] = gg::e4m3(i);
    return lut;
}();
#endif
// Accumulate BF16 activations against the exact E2M1 values. Each
// microblock shares an E4M3 scale; apply the FP32 matrix scale once.
template <int N, int Rows = 1> inline void nvDot(const void *weight, size_t row, const B **x, float *result) {
    const auto *p = static_cast<const Byte *>(weight) + (row / Width) * NvMatrix;
    const auto *w = p + (row % Width) * (Width / 2);
    const auto *s = p + Matrix / 2 + (row % Width) * (Width / 16);
    float global;
    std::memcpy(&global, p + Matrix / 2 + Matrix / 16, sizeof(global));
#ifdef __AVX512BF16__
    // Reuse the same BF16 activation load across consecutive output
    // rows. Each accumulator keeps the single-row reduction order.
    __m512 sum[Rows][N]{};
    for (int i = 0; i < Width; i += 32) {
        auto load = [](Byte code) {
            return _mm256_load_si256(reinterpret_cast<const __m256i *>(nvTable[code].data()));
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
#elif defined(__AVX512BW__)
    auto table = _mm512_loadu_ps(nvValues.data());
    __m512 sum[N]{};
    for (int i = 0; i < Width; i += 16) {
        auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(w + i / 2));
        auto codes = _mm_unpacklo_epi8(bytes, _mm_srli_epi16(bytes, 4));
        auto weights = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(codes), table);
        auto w16 = _mm512_mul_ps(weights, _mm512_set1_ps(nvScales[s[i / 16]]));
        for (int r = 0; r < N; ++r)
            sum[r] = _mm512_fmadd_ps(w16, input16(x[r] + i), sum[r]);
    }
    for (int r = 0; r < N; ++r)
        result[r] = _mm512_reduce_add_ps(sum[r]) * global;
#else
    static_assert(N == 1);
    float sum = 0;
    for (int i = 0; i < Width; i += 16) {
        float v = 0;
        for (int k = 0; k < 16; ++k)
            v += nvValues[(w[(i + k) / 2] >> (4 * (k & 1))) & 15] * f32(x[0][i + k]);
        sum += v * nvScales[s[i / 16]];
    }
    result[0] = sum * global;
#endif
}
// INT4 rows have a BF16 scale per 128 consecutive inputs. Keep the original
// order and expand the two nibbles in registers, without a second weight copy.
template <bool Packed, bool NV = false, bool GG = false>
inline float dot(const void *weight, const B *scales, size_t row, const B *x, int type = 0) {
    if constexpr (GG) {
#ifdef __AVX512BW__
        float v;
        ggBatch<1>(weight, row, type, &x, &v);
        return v;
#else
        alignas(64) float w[Width];
        decodeRow(weight, row, type, w);
        float result = 0;
        for (int k = 0; k < Width; ++k)
            result += w[k] * f32(x[k]);
        return result;
#endif
    }
    if constexpr (NV) {
        float v;
        nvDot<1>(weight, row, &x, &v);
        return v;
    }
#ifdef __AVX512BF16__
    float v;
    dotBatch<1, Packed>(weight, scales, row, &x, &v);
    return v;
#elif defined(__AVX2__)
    auto load = [](const B *p) {
        auto words = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(words), 16));
    };
    __m256 sum = _mm256_setzero_ps();
    if constexpr (Packed) {
        auto bytes = static_cast<const Byte *>(weight) + row * (Width / 2);
        auto shift = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
        for (int g = 0; g < Groups; ++g) {
            __m256 a = _mm256_setzero_ps();
            for (int j = 0; j < 128; j += 8) {
                int i = g * 128 + j;
                int word;
                std::memcpy(&word, bytes + i / 2, 4);
                auto nibbles = _mm256_srlv_epi32(_mm256_set1_epi32(word), shift);
                auto q =
                    _mm256_sub_epi32(_mm256_and_si256(nibbles, _mm256_set1_epi32(15)), _mm256_set1_epi32(8));
                a = _mm256_add_ps(a, _mm256_mul_ps(load(x + i), _mm256_cvtepi32_ps(q)));
            }
            sum = _mm256_add_ps(sum, _mm256_mul_ps(a, _mm256_set1_ps(f32(scales[row * Groups + g]))));
        }
    } else {
        auto w = static_cast<const B *>(weight) + row * Width;
        for (int i = 0; i < Width; i += 8)
            sum = _mm256_add_ps(sum, _mm256_mul_ps(load(w + i), load(x + i)));
    }
    auto h = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    h = _mm_hadd_ps(h, h);
    return _mm_cvtss_f32(_mm_hadd_ps(h, h));
#else
    float sum = 0;
    if constexpr (Packed) {
        auto p = static_cast<const Byte *>(weight) + row * (Width / 2);
        for (int g = 0; g < Groups; ++g) {
            float v = 0;
            for (int i = g * 128; i < (g + 1) * 128; ++i)
                v += f32(x[i]) * (int((p[i / 2] >> (4 * (i % 2))) & 15) - 8);
            sum += v * f32(scales[row * Groups + g]);
        }
    } else {
        auto p = static_cast<const B *>(weight) + row * Width;
        for (int i = 0; i < Width; ++i)
            sum += f32(p[i]) * f32(x[i]);
    }
    return sum;
#endif
}
struct alignas(64) Signal {
    std::atomic<unsigned> value{0};
};
} // namespace

struct HostTeam::State {
    const int threads;
    const bool packed, nv, gguf;
    std::vector<std::thread> team;
    std::unique_ptr<Signal[]> done;
    Signal epoch;
    std::condition_variable cv;
    std::mutex mutex;
    std::atomic<int> sleepers{0};
    // Whole cache lines per output tile. The gate workers first-touch
    // their intermediate rows, which the same team reads for down.
    struct alignas(64) Intermediate {
        B data[Width];
    };
    std::unique_ptr<Intermediate[]> mid;
    std::vector<int> jobs, ordered;
    struct Batch {
        int first, n;
    };
    std::vector<Batch> batches;
    Expert source;
    std::unique_ptr<SsdCache> cache;
    enum Phase { Populate, Gate, Down, Lookup };
    Phase mode = Populate;
    std::atomic<int> next{0};
    void *context = nullptr;
    void (*work)(void *, int) = nullptr;
    std::exception_ptr failure;
    void distribute() {
        try {
            for (;;) {
                int i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count)
                    break;
                work(context, i);
            }
        } catch (...) {
            next.store(count, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(mutex);
            if (!failure)
                failure = std::current_exception();
        }
    }
    SsdCache::View resolve(int id) const {
        return cache ? cache->resolved[id] : SsdCache::View{source, size_t(id - skip) * Width};
    }
    const Task *tasks = nullptr;
    B *out = nullptr;
    int skip = 0, count = 0;
    State(int workers, int chunk, Format type, size_t cacheBytes)
        : threads(workers), packed(type == Format::Int4), nv(type == Format::NVFP4), gguf(type == Format::GGUF),
          done(new Signal[threads]), mid(new Intermediate[size_t(chunk) * Routes]), jobs(chunk * Routes),
          ordered(chunk * Routes) {
        if (cacheBytes)
            cache = std::make_unique<SsdCache>(cacheBytes, type);
        batches.reserve(chunk * Routes);
        try {
            for (int i = 0; i < threads; ++i)
                team.emplace_back([this, i] { loop(i); });
        } catch (...) {
            stop();
            throw;
        }
    }
    void stop() {
        publish(~0u);
        for (auto &t : team)
            t.join();
    }
    ~State() { stop(); }
    void publish(unsigned id) {
        epoch.value.store(id, std::memory_order_seq_cst);
        if (sleepers.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lock(mutex);
            cv.notify_all();
        }
    }
#ifdef __AVX512BF16__
    template <int N, bool Packed, bool NV = false, bool GG = false>
    void grouped(bool first, const int *ids, int col) {
        const B *x[N];
        B *y[N];
        for (int i = 0; i < N; ++i) {
            x[i] = first ? tasks[ids[i] / Routes].x : mid[ids[i]].data;
            y[i] = first ? mid[ids[i]].data : out + ids[i] * Width;
        }
        auto [e, base] = resolve(tasks[ids[0] / Routes].id[ids[0] % Routes]);
        // Pair output channels for clustered routes so one activation
        // load feeds both dots without changing either accumulation tree.
        constexpr int rows = (Packed || NV) && N >= 4 ? 2 : 1;
        auto project = [&](const void *w, const B *scales, size_t row, float *dst) {
            if constexpr (NV || GG) {
                if constexpr (NV)
                    nvDot<N, rows>(w, row, x, dst);
                else
                    ggBatch<N>(w, row, first ? e.guType : e.downType, x, dst);
                for (int k = 0; k < rows * N; ++k)
                    dst[k] = f32(bf(dst[k]));
            } else
                dotBatch<N, Packed, rows>(w, scales, row, x, dst);
        };
        for (int j = col; j < col + HostTile; j += rows) {
            float a[rows * N], u[rows * N];
            if (first) {
                if (GG && N >= 4 && e.guType == 12) {
                    ggDot<12, N, true>(e.gu, base * 2 + j, x, a, u);
                    for (int k = 0; k < N; ++k) {
                        a[k] = f32(bf(a[k]));
                        u[k] = f32(bf(u[k]));
                    }
                } else {
                    project(e.gu, e.guScale, base * 2 + j, a);
                    project(e.gu, e.guScale, base * 2 + Width + j, u);
                }
                for (int r = 0; r < rows; ++r)
                    for (int i = 0; i < N; ++i) {
                        float v = std::min(10.f, a[r * N + i]);
                        y[i][j + r] =
                            bf(f32(bf(v / (1 + std::exp(-v)))) * std::clamp(u[r * N + i], -10.f, 10.f));
                    }
            } else {
                project(e.down, e.downScale, base + j, a);
                for (int r = 0; r < rows; ++r)
                    for (int i = 0; i < N; ++i)
                        y[i][j + r] = bf(a[r * N + i]);
            }
        }
    }
#endif
    void plan() {
        batches.clear();
#ifdef __AVX512BF16__
        if (count <= Routes)
            return;
        int offsets[Experts + 1] = {};
        auto expert = [&](int slot) { return tasks[slot / Routes].id[slot % Routes]; };
        for (int i = 0; i < count; ++i)
            ++offsets[expert(jobs[i]) + 1];
        for (int i = 1; i <= Experts; ++i)
            offsets[i] += offsets[i - 1];
        for (int i = 0; i < count; ++i)
            ordered[offsets[expert(jobs[i])]++] = jobs[i];
        int offset = 0;
        for (int id = skip; id < Experts; ++id) {
            while (offset < offsets[id]) {
                int left = offsets[id] - offset;
                int n = nv && left >= 8                       ? 8
                        : (packed || gguf || nv) && left >= 6 ? 6
                        : left >= 4                           ? 4
                        : left >= 2                           ? 2
                                                              : 1;
                batches.push_back({offset, n});
                offset += n;
            }
        }
#endif
    }
    template <bool Packed, bool NV = false, bool GG = false> void compute(int tid, bool first) {
        // Each token/expert belongs to a disjoint output slot until the
        // ordered reduction on the host or device.
        constexpr int tile = HostTile;
#ifdef __AVX512BF16__
        if (!batches.empty()) {
            // Consecutive batches usually share an expert. Reuse its
            // weight tile in L2 for several batches at a time.
            int block = (Packed || NV || GG) && count >= 256 * Routes ? 4 : 1;
            int size = int(batches.size());
            int work = (size + block - 1) / block * Width;
            for (int start = tid * tile; start < work; start += threads * tile) {
                int col = start % Width;
                int begin = start / Width * block;
                for (int j = begin; j < std::min(size, begin + block); ++j) {
                    auto b = batches[j];
                    auto ptr = ordered.data() + b.first;
                    if constexpr (NV) {
                        if (b.n == 8) {
                            grouped<8, Packed, NV, GG>(first, ptr, col);
                            continue;
                        }
                    }
                    if constexpr (Packed || NV || GG) {
                        if (b.n == 6) {
                            grouped<6, Packed, NV, GG>(first, ptr, col);
                            continue;
                        }
                    }
                    if (b.n == 4)
                        grouped<4, Packed, NV, GG>(first, ptr, col);
                    else if (b.n == 2)
                        grouped<2, Packed, NV, GG>(first, ptr, col);
                    else
                        grouped<1, Packed, NV, GG>(first, ptr, col);
                }
            }
            return;
        }
#endif
        for (int start = tid * tile; start < count * Width; start += threads * tile) {
            int slot = jobs[start / Width], col = start % Width;
            auto &t = tasks[slot / Routes];
            auto [e, base] = resolve(t.id[slot % Routes]);
            B *h = mid[slot].data;
            if (first) {
                for (int j = col; j < col + tile; ++j) {
                    float a = std::min(
                        10.f, f32(bf(dot<Packed, NV, GG>(e.gu, e.guScale, 2 * base + j, t.x, e.guType))));
                    float b = std::clamp(
                        f32(bf(dot<Packed, NV, GG>(e.gu, e.guScale, 2 * base + Width + j, t.x, e.guType))),
                        -10.f, 10.f);
                    h[j] = bf(f32(bf(a / (1 + std::exp(-a)))) * b);
                }
            } else {
                for (int j = col; j < col + tile; ++j)
                    out[slot * Width + j] =
                        bf(dot<Packed, NV, GG>(e.down, e.downScale, base + j, h, e.downType));
            }
        }
    }
    void loop(int tid) {
        flrt::host::pinTeamWorker(tid, threads);
        bool shortStep = false;
        unsigned prev = 0;
        for (;;) {
            unsigned id;
            // Keep a recently active small expert team responsive across
            // the GPU-only prefix. Large chunks and idle sessions still sleep.
            const int limit = prev && shortStep ? 3200000 : 60000;
            int spins = 0;
            while ((id = epoch.value.load(std::memory_order_acquire)) == prev) {
                if (++spins < limit) {
                    relax();
                    continue;
                }
                std::unique_lock<std::mutex> lock(mutex);
                sleepers.fetch_add(1);
                cv.wait(lock, [&] { return epoch.value.load() != prev; });
                sleepers.fetch_sub(1);
            }
            if (id == ~0u)
                return;
            if (mode == Populate)
                cache->populate(source, tid, threads);
            else if (mode == Lookup)
                distribute();
            else if (gguf)
                compute<false, false, true>(tid, mode == Gate);
            else if (nv)
                compute<false, true>(tid, mode == Gate);
            else if (packed)
                compute<true>(tid, mode == Gate);
            else
                compute<false>(tid, mode == Gate);
            shortStep = mode == Down && count <= 8 * Routes;
            prev = id;
            done[tid].value.store(id, std::memory_order_release);
        }
    }
    void phase(Phase step) {
        mode = step;
        unsigned id = epoch.value.load(std::memory_order_relaxed) + 1;
        publish(id);
        for (int i = 0; i < threads; ++i)
            while (done[i].value.load(std::memory_order_acquire) != id)
                relax();
    }
};
HostTeam::HostTeam(int workers, int chunk, Format type, size_t cacheBytes) {
    require(workers > 0 && workers <= 512 && chunk > 0 && chunk <= 16384,
            "Bad host worker count or chunk size");
    state = std::make_unique<State>(workers, chunk, type, cacheBytes);
}
HostTeam::~HostTeam() = default;
int HostTeam::workers() const {
    return state->threads;
}
int HostTeam::shards() const {
    return flrt::host::topology().shards(workers());
}
uint64_t HostTeam::hits() const {
    return state->cache ? state->cache->hits : 0;
}
uint64_t HostTeam::lookups() const {
    return state->cache ? state->cache->lookups : 0;
}
size_t HostTeam::slots() const {
    return state->cache ? state->cache->capacity() : 0;
}
void HostTeam::parallelFor(int count, void *context, void (*fn)(void *, int)) {
    auto &s = *state;
    s.count = count;
    s.next.store(0, std::memory_order_relaxed);
    s.work = fn;
    s.context = context;
    s.failure = nullptr;
    s.phase(State::Lookup);
    if (s.failure)
        std::rethrow_exception(s.failure);
}
// For entirely host-resident layers only one BF16 vector per token needs
// to cross PCIe. Match combine()'s route order, fused rounding and final cast.
void HostTeam::sumRoutes(int n, const Task *tasks, const B *out, B *sum) {
    auto merge = [&](int r) {
        auto input = out + r * Routes * Width;
        auto dst = sum + r * Width;
        for (int col = 0; col < Width; col += 16) {
#ifdef __AVX512F__
            __m512 acc = _mm512_setzero_ps();
            for (int j = 0; j < Routes; ++j) {
                auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(input + j * Width + col));
                auto x = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(a), 16));
                acc = _mm512_fmadd_ps(_mm512_set1_ps(tasks[r].weight[j]), x, acc);
            }
            auto v = _mm512_castps_si512(acc);
            auto bit = _mm512_and_si512(_mm512_srli_epi32(v, 16), _mm512_set1_epi32(1));
            v = _mm512_add_epi32(v, _mm512_add_epi32(_mm512_set1_epi32(0x7fff), bit));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + col),
                                _mm512_cvtepi32_epi16(_mm512_srli_epi32(v, 16)));
#else
            float acc[16]{};
            for (int j = 0; j < Routes; ++j)
                for (int k = 0; k < 16; ++k)
                    acc[k] = std::fma(tasks[r].weight[j], f32(input[j * Width + col + k]), acc[k]);
            for (int k = 0; k < 16; ++k)
                dst[col + k] = bf(acc[k]);
#endif
        }
    };
    parallelFor(n, &merge, [](void *ctx, int r) { (*static_cast<decltype(merge) *>(ctx))(r); });
}
StageLayout stageLayout(Expert e) {
    auto bytes = [](int t) { return t < 0 ? NvMatrix : Matrix / gg::blockSize(t) * gg::blockBytes(t); };
    return {bytes(e.guType), bytes(e.downType)};
}
// Keep the original blocks and scales, even when W1 and W2 use different encodings. Only the CPU's
// packet is edited. The device keeps the original routing and reduction order.
void HostTeam::stageHot(Expert cold, int resident, int rows, Task *tasks, int count, Byte *buffer) {
    int histogram[Experts] = {}, order[Experts];
    auto map = reinterpret_cast<int *>(buffer);
    for (int i = 0; i < Experts; ++i) {
        map[i] = -1;
        order[i] = i;
    }
    for (int i = 0; i < rows; ++i)
        for (int id : tasks[i].id)
            ++histogram[id];
    std::partial_sort(order + resident, order + resident + count, order + Experts, [&](int a, int b) {
        return histogram[a] > histogram[b] || (histogram[a] == histogram[b] && a < b);
    });
    for (int i = 0; i < count; ++i)
        map[order[resident + i]] = i;
    for (int i = 0; i < rows; ++i)
        for (int &id : tasks[i].id)
            if (map[id] >= 0)
                id = -1;
    // Split each projection into four independent stripes for short chunks.
    auto unit = stageLayout(cold);
    int parts = count * 3 < workers() ? 4 : 1;
    auto copy = [&](int index) {
        int j = index / parts / 3, proj = index / parts % 3;
        int id = order[resident + j] - resident;
        auto size = proj == 2 ? unit.down : unit.gu;
        auto src = static_cast<const Byte *>(proj == 2 ? cold.down : cold.gu) +
                   (proj == 2 ? id : id * 2 + proj) * size;
        auto dst = buffer + Experts * sizeof(int) +
                   (proj == 2 ? count * 2 * unit.gu + j * unit.down : (j * 2 + proj) * unit.gu);
        size_t slice = size / parts;
        size_t offset = (index % parts) * slice;
        std::memcpy(dst + offset, src + offset, slice);
    };
    parallelFor(count * 3 * parts, &copy, [](void *p, int i) { (*static_cast<decltype(copy) *>(p))(i); });
}
void HostTeam::run(Expert experts, int resident, int n, const Task *tasks, B *out, int layer) {
    auto &s = *state;
    s.tasks = tasks;
    s.source = experts;
    s.out = out;
    s.skip = resident;
    s.count = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < Routes; ++j)
            if (tasks[i].id[j] >= resident)
                s.jobs[s.count++] = i * Routes + j;
    if (!s.count)
        return;
    s.plan();
    if (s.cache) {
        s.cache->prepare(layer, experts, resident, tasks, n);
        if (s.cache->pending)
            s.phase(State::Populate);
    }
    s.phase(State::Gate);
    s.phase(State::Down);
}
} // namespace hy
