#include "ssd.h"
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
// INT4 rows have a BF16 scale per 128 consecutive inputs. Keep the original
// order and expand the two nibbles in registers, without a second weight copy.
template <bool Packed> inline float dot(const void *weight, const B *scales, size_t row, const B *x) {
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
    const bool packed;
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
        : threads(workers), packed(type == Format::Int4), done(new Signal[threads]),
          mid(new Intermediate[size_t(chunk) * Routes]), jobs(chunk * Routes), ordered(chunk * Routes) {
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
    template <int N, bool Packed> void grouped(bool first, const int *ids, int col) {
        const B *x[N];
        B *y[N];
        for (int i = 0; i < N; ++i) {
            x[i] = first ? tasks[ids[i] / Routes].x : mid[ids[i]].data;
            y[i] = first ? mid[ids[i]].data : out + ids[i] * Width;
        }
        auto [e, base] = resolve(tasks[ids[0] / Routes].id[ids[0] % Routes]);
        // Pair output channels for clustered routes so one activation
        // load feeds both dots without changing either accumulation tree.
        constexpr int rows = Packed && N >= 4 ? 2 : 1;
        for (int j = col; j < col + HostTile; j += rows) {
            float a[rows * N], u[rows * N];
            if (first) {
                dotBatch<N, Packed, rows>(e.gu, e.guScale, base * 2 + j, x, a);
                dotBatch<N, Packed, rows>(e.gu, e.guScale, base * 2 + Width + j, x, u);
                for (int r = 0; r < rows; ++r)
                    for (int i = 0; i < N; ++i) {
                        float v = std::min(10.f, a[r * N + i]);
                        y[i][j + r] =
                            bf(f32(bf(v / (1 + std::exp(-v)))) * std::clamp(u[r * N + i], -10.f, 10.f));
                    }
            } else {
                dotBatch<N, Packed, rows>(e.down, e.downScale, base + j, x, a);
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
                int n = packed && left >= 6 ? 6 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
                batches.push_back({offset, n});
                offset += n;
            }
        }
#endif
    }
    template <bool Packed> void compute(int tid, bool first) {
        // Each token/expert belongs to a disjoint output slot until the
        // ordered reduction on the host or device.
        constexpr int tile = HostTile;
#ifdef __AVX512BF16__
        if (!batches.empty()) {
            // Consecutive batches usually share an expert. Reuse its
            // weight tile in L2 for several batches at a time.
            int block = Packed && count >= 256 * Routes ? 4 : 1;
            int size = int(batches.size());
            int work = (size + block - 1) / block * Width;
            for (int start = tid * tile; start < work; start += threads * tile) {
                int col = start % Width;
                int begin = start / Width * block;
                for (int j = begin; j < std::min(size, begin + block); ++j) {
                    auto b = batches[j];
                    auto ptr = ordered.data() + b.first;
                    if constexpr (Packed) {
                        if (b.n == 6) {
                            grouped<6, true>(first, ptr, col);
                            continue;
                        }
                    }
                    if (b.n == 4)
                        grouped<4, Packed>(first, ptr, col);
                    else if (b.n == 2)
                        grouped<2, Packed>(first, ptr, col);
                    else
                        grouped<1, Packed>(first, ptr, col);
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
                    float a = std::min(10.f, f32(bf(dot<Packed>(e.gu, e.guScale, 2 * base + j, t.x))));
                    float b = std::clamp(f32(bf(dot<Packed>(e.gu, e.guScale, 2 * base + Width + j, t.x))),
                                         -10.f, 10.f);
                    h[j] = bf(f32(bf(a / (1 + std::exp(-a)))) * b);
                }
            } else {
                for (int j = col; j < col + tile; ++j)
                    out[slot * Width + j] = bf(dot<Packed>(e.down, e.downScale, base + j, h));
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
