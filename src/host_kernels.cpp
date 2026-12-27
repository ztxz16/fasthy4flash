#include "host_kernels.h"
#include "quant_blocks.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#if defined(HY4_AVX2) || defined(HY4_BW) || defined(HY4_BF16)
#include <immintrin.h>
#endif

// This file is compiled once per ISA. Keep every helper local to its
// translation unit, including LUT initialization and template instantiations.
namespace hy::host {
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
// The CPU backends share the same packed NVFP4 row and matrix trailer.
struct NvRow {
    const Byte *codes, *scales;
    float global;
    NvRow(const void *weight, size_t row) {
        auto matrix = static_cast<const Byte *>(weight) + (row / Width) * NvMatrix;
        codes = matrix + (row % Width) * (Width / 2);
        scales = matrix + Matrix / 2 + (row % Width) * (Width / 16);
        std::memcpy(&global, matrix + Width * NvRowBytes, sizeof(global));
    }
};
#if defined(HY4_AVX2) || defined(HY4_BW)
constexpr auto nvDigits = [] {
    std::array<int8_t, 16> lut{};
    for (int i = 0; i < 16; ++i)
        lut[i] = int8_t(gg::e2m1x2(i));
    return lut;
}();
#else
constexpr auto nvValues = [] {
    std::array<float, 16> lut{};
    for (int i = 0; i < 16; ++i)
        lut[i] = 0.5f * gg::e2m1x2(i);
    return lut;
}();
#endif
#ifdef HY4_BF16
#include "host_bf16.h"
#else
inline const auto &nvScales() {
    static const auto table = [] {
        std::array<float, 256> lut{};
        for (int i = 0; i < 256; ++i)
            lut[i] = gg::e4m3(i);
        return lut;
    }();
    return table;
}
#if defined(HY4_AVX2) || defined(HY4_BW)
#include "host_fma.h"
#else
// Accumulate BF16 activations against the exact E2M1 values. Each
// microblock shares an E4M3 scale; apply the FP32 matrix scale once.
template <int N> inline void nvDot(const void *weight, size_t row, const B **x, float *result) {
    const auto [w, s, global] = NvRow(weight, row);
    const auto &table = nvScales();
    static_assert(N == 1);
    float sum = 0;
    for (int i = 0; i < Width; i += 16) {
        float v = 0;
        for (int k = 0; k < 16; ++k)
            v += nvValues[(w[(i + k) / 2] >> (4 * (k & 1))) & 15] * f32(x[0][i + k]);
        sum += v * table[s[i / 16]];
    }
    result[0] = sum * global;
}
template <bool Packed> inline float scalarDot(const void *weight, const B *scales, size_t row, const B *x) {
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
}
#endif
#endif

template <int N> inline void ggBatch(const void *weight, size_t row, int type, const B **x, float *result) {
#if defined(HY4_AVX2) || defined(HY4_BW) || defined(HY4_BF16)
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
        break;
    }
#endif
    alignas(64) float w[Width];
    decodeRow(weight, row, type, w);
#if defined(HY4_BW) || defined(HY4_BF16)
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
#elif defined(HY4_AVX2)
    __m256 sums[2][N]{};
    for (int i = 0; i < Width; i += 16) {
        for (int h = 0; h < 2; ++h) {
            int pos = i + 8 * h;
            auto a = _mm256_load_ps(w + pos);
            for (int r = 0; r < N; ++r) {
                auto words = _mm_loadu_si128(reinterpret_cast<const __m128i *>(x[r] + pos));
                auto v = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(words), 16));
                sums[h][r] = fmadd(a, v, sums[h][r]);
            }
        }
    }
    for (int r = 0; r < N; ++r)
        result[r] = reduce(add(sums[0][r], sums[1][r]));
#else
    static_assert(N == 1);
    float sum = 0;
    for (int i = 0; i < Width; ++i)
        sum += w[i] * f32(x[0][i]);
    result[0] = sum;
#endif
}

template <Format F, int N, int Rows, class Input>
inline void project(const void *weight, const B *scales, size_t row, int type, const Input &x, float *dst) {
    if constexpr (F == Format::GGUF) {
        ggBatch<N>(weight, row, type, x, dst);
    } else if constexpr (F == Format::NVFP4) {
#ifdef HY4_BF16
        nvDot<N, Rows>(weight, row, x, dst);
#else
        nvDot<N>(weight, row, x, dst);
#endif
    } else {
#ifdef HY4_BF16
        dotBatch<N, F == Format::Int4, Rows>(weight, scales, row, x, dst);
#elif defined(HY4_AVX2) || defined(HY4_BW)
        if constexpr (F == Format::Int4)
            int4Dot<N>(weight, scales, row, x, dst);
        else
            bf16Dot<N>(weight, row, x, dst);
#else
        static_assert(N == 1);
        dst[0] = scalarDot<(F == Format::Int4)>(weight, scales, row, x[0]);
#endif
    }
}

// Each slot is dedicated to a token/route pair. Grouping changes only
// reuse of weight tiles, never the output order or the rounding points.
template <Format F, int N> inline void tile(const Work &w, bool gate, const int *ids, int col) {
    const B *x[N];
    B *y[N];
    for (int i = 0; i < N; ++i) {
        auto &h = w.mid[ids[i]];
        x[i] = gate ? w.tasks[ids[i] / Routes].x : h.data;
        y[i] = gate ? h.data : w.out + ids[i] * Width;
    }
    auto [e, base] = w.resolve(w.tasks[ids[0] / Routes].id[ids[0] % Routes]);
#ifdef HY4_BF16
    constexpr int rows = (F == Format::Int4 || F == Format::NVFP4) && N >= 4 ? 2 : 1;
#else
    constexpr int rows = 1;
#endif
#ifdef HY4_AVX2
    // Only the native 4-bit projections amortize expansion consistently.
    constexpr bool pack = N >= 4 && (F == Format::Int4 || F == Format::NVFP4);
    std::conditional_t<pack, PackedInput<N>, const B **> act(x);
#else
    auto act = x;
#endif
    for (int j = col; j < col + HostTile; j += rows) {
        float a[rows * N], u[rows * N];
        if (gate) {
#ifdef HY4_BF16
            if (F == Format::GGUF && N >= 4 && e.guType == 12)
                ggDot<12, N, true>(e.gu, 2 * base + j, x, a, u);
            else
#endif
            {
                project<F, N, rows>(e.gu, e.guScale, 2 * base + j, e.guType, act, a);
                project<F, N, rows>(e.gu, e.guScale, 2 * base + Width + j, e.guType, act, u);
            }
            for (int r = 0; r < rows; ++r)
                for (int i = 0; i < N; ++i) {
                    float v = std::min(10.f, f32(bf(a[r * N + i])));
                    float up = std::clamp(f32(bf(u[r * N + i])), -10.f, 10.f);
                    y[i][j + r] = bf(f32(bf(v / (1 + std::exp(-v)))) * up);
                }
        } else {
            project<F, N, rows>(e.down, e.downScale, base + j, e.downType, act, a);
            for (int r = 0; r < rows; ++r)
                for (int i = 0; i < N; ++i)
                    y[i][j + r] = bf(a[r * N + i]);
        }
    }
}

constexpr int batchSize(Format f) {
#ifdef HY4_BF16
    return f == Format::NVFP4 ? 8 : f == Format::BF16 ? 4 : 6;
#elif defined(HY4_AVX2)
    return f == Format::Int4 || f == Format::NVFP4 ? 6 : 4;
#elif defined(HY4_BW)
    return 4;
#else
    return 1;
#endif
}
template <Format F> void computeFormat(const Work &w, int tid, bool gate) {
    if constexpr (batchSize(F) > 1) {
        if (!w.batches.empty()) {
            // Consecutive batches usually share an expert. Keep its tile in L2.
            int block = F != Format::BF16 && w.count >= 256 * Routes ? 4 : 1;
#ifdef HY4_AVX2
            constexpr bool verifyInt4 = F == Format::Int4;
            if constexpr (verifyInt4)
                block = w.count >= 512 * Routes ? 8 : w.count >= 128 * Routes ? 4 : 1;
#else
            constexpr bool verifyInt4 = false;
#endif
            int size = int(w.batches.size());
            int work = (size + block - 1) / block * Width;
            for (int start = tid * HostTile; start < work; start += w.threads * HostTile) {
                int col = start % Width, begin = start / Width * block;
                for (int j = begin; j < std::min(size, begin + block); ++j) {
                    auto b = w.batches[j];
                    auto ptr = w.ordered.data() + b.first;
                    if constexpr (batchSize(F) >= 8 || verifyInt4) {
                        if (b.n == 8) {
                            tile<F, 8>(w, gate, ptr, col);
                            continue;
                        }
                    }
                    if constexpr (batchSize(F) >= 6) {
                        if (b.n == 6) {
                            tile<F, 6>(w, gate, ptr, col);
                            continue;
                        }
                    }
                    if constexpr (verifyInt4) {
                        if (b.n == 7) {
                            tile<F, 7>(w, gate, ptr, col);
                            continue;
                        }
                        if (b.n == 5) {
                            tile<F, 5>(w, gate, ptr, col);
                            continue;
                        }
                        if (b.n == 3) {
                            tile<F, 3>(w, gate, ptr, col);
                            continue;
                        }
                    }
                    if (b.n == 4)
                        tile<F, 4>(w, gate, ptr, col);
                    else if (b.n == 2)
                        tile<F, 2>(w, gate, ptr, col);
                    else
                        tile<F, 1>(w, gate, ptr, col);
                }
            }
            return;
        }
    }
    for (int start = tid * HostTile; start < w.count * Width; start += w.threads * HostTile)
        tile<F, 1>(w, gate, w.jobs.data() + start / Width, start % Width);
}
void compute(const Work &w, int tid, bool gate) {
    switch (w.format) {
    case Format::Int4:
        return computeFormat<Format::Int4>(w, tid, gate);
    case Format::NVFP4:
        return computeFormat<Format::NVFP4>(w, tid, gate);
    case Format::GGUF:
        return computeFormat<Format::GGUF>(w, tid, gate);
    case Format::BF16:
        return computeFormat<Format::BF16>(w, tid, gate);
    }
}

void sum(const Task &task, const B *input, B *dst) {
    for (int col = 0; col < Width; col += 16) {
#if defined(HY4_BF16) || defined(HY4_BW)
        __m512 acc = _mm512_setzero_ps();
        for (int j = 0; j < Routes; ++j) {
            auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(input + j * Width + col));
            auto x = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(a), 16));
            acc = _mm512_fmadd_ps(_mm512_set1_ps(task.weight[j]), x, acc);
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
                acc[k] = std::fma(task.weight[j], f32(input[j * Width + col + k]), acc[k]);
        for (int k = 0; k < 16; ++k)
            dst[col + k] = bf(acc[k]);
#endif
    }
}
} // namespace
#if defined(HY4_BF16)
const Kernels avx512bf16{HostIsa::AVX512BF16, "avx512bf16", batchSize, compute, sum};
#elif defined(HY4_BW)
const Kernels avx512bw{HostIsa::AVX512BW, "avx512bw", batchSize, compute, sum};
#elif defined(HY4_AVX2)
const Kernels avx2{HostIsa::AVX2, "avx2", batchSize, compute, sum};
#else
const Kernels generic{HostIsa::Generic, "generic", batchSize, compute, sum};
#endif
} // namespace hy::host
