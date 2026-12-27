#pragma once
#include "device.cuh"
#include "quant_blocks.h"
#include <cuda/atomic>
#include <cfloat>

namespace hy {
__device__ inline int warpMin(int x) {
#if __CUDA_ARCH__ >= 800
    return __reduce_min_sync(0xffffffff, x);
#else
#pragma unroll
    for (int delta = 16; delta; delta /= 2)
        x = min(x, __shfl_xor_sync(0xffffffff, x, delta));
    return x;
#endif
}

// Shared gate and up are independent projections of the same normalized input.
__device__ inline void sharedGateUp(MatrixView gate, MatrixView up, const B *input, B *out, int row) {
    float g = dotRow<false>(gate, input, row), u = dotRow<false>(up, input, row);
    if (threadIdx.x % 32 == 0)
        out[row] = silu(roundB(g), roundB(u), false);
}
__global__ void sharedFFN(MatrixView gate, MatrixView up, const B *input, B *out) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    sharedGateUp(gate, up, input + blockIdx.y * Hidden, out + blockIdx.y * gate.n, row);
}
__global__ void activatePair(const B *pair, B *out) {
    int col = blockIdx.x * 256 + threadIdx.x;
    auto gate = pair + blockIdx.y * Width * 2;
    out[blockIdx.y * Width + col] = silu(f(gate[col]), f(gate[Width + col]), false);
}
__global__ void activate(const B *gate, const B *up, B *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = silu(f(gate[i]), f(up[i]), false);
}
// Candidate routes are logical expert IDs. Count the anchor and each
// accepted input exactly once, using the same prefix rule as speculate().
struct RouteCounters {
    int *layer[Layers]{};
};
__global__ void commitRoutes(RouteCounters counters, const int *routes, const int *tokens, const int *pred) {
    int *counts = counters.layer[blockIdx.x];
    if (!counts)
        return;
    for (int t = 0; t < int(threadIdx.x) / Routes; ++t)
        if (pred[t] != tokens[t + 1])
            return;
    atomicAdd(counts + routes[blockIdx.x * blockDim.x + threadIdx.x], 1);
}
__device__ inline void selectRoutes(const float *scores, const float *bias, Task &task, const int *map,
                                    int *counts, bool logits, int *deferred = nullptr) {
    __shared__ int ids[8], picked[Routes];
    __shared__ float maxima[8], probability[Experts];
    int i = threadIdx.x, lane = i % 32, group = i / 32;
    float a = scores[i], b1 = scores[i + 256];
    probability[i] = logits ? sig(a) : a;
    probability[i + 256] = logits ? sig(b1) : b1;
    a = probability[i] + bias[i];
    b1 = probability[i + 256] + bias[i + 256];
    // Preserve a valid, distinct top-k even for non-finite logits.
    a = fmaxf(a, -FLT_MAX);
    b1 = fmaxf(b1, -FLT_MAX);
    for (int r = 0; r < Routes; ++r) {
        float m = warp<true>(fmaxf(a, b1));
        int id = a == m ? i : b1 == m ? i + 256 : Experts;
        int best = warpMin(id);
        if (!lane) {
            ids[group] = best;
            maxima[group] = m;
        }
        __syncthreads();
        if (!group) {
            float s = lane < 8 ? maxima[lane] : -CUDART_INF_F;
            float high = warp<true>(s);
            int selected = warpMin(s == high && lane < 8 ? ids[lane] : Experts);
            if (!lane)
                picked[r] = selected;
        }
        __syncthreads();
        if (i == picked[r])
            a = -CUDART_INF_F;
        if (i + 256 == picked[r])
            b1 = -CUDART_INF_F;
    }
    if (i < Routes) {
        float sum = 0;
#pragma unroll
        for (int r = 0; r < Routes; ++r)
            sum += probability[picked[r]];
        int id = picked[i];
        task.weight[i] = probability[id] * (3.998f / (sum + 1e-20f));
        if (deferred)
            deferred[i] = id;
        else if (map)
            atomicAdd(counts + id, 1);
        task.id[i] = map ? map[id] : id;
    }
}
__global__ void topRoutes(const float *scores, const float *bias, Task *tasks, const int *map = nullptr,
                          int *counts = nullptr, bool logits = false, int *deferred = nullptr) {
    selectRoutes(scores + blockIdx.x * Experts, bias, tasks[blockIdx.x], map, counts, logits,
                 deferred ? deferred + blockIdx.x * Routes : nullptr);
}
// The router retains its FP32 logits. Latent projection and router share
// the input, launch and dispatch packet, including for CPU-owned layers.
__global__ void routerIn(MatrixView router, MatrixView in, const B *x, float *scores, Task *task,
                         MatrixView gate, MatrixView up, B *hidden, int *counter, const float *bias,
                         const int *map, int *counts, int *deferred = nullptr) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    x += blockIdx.y * Hidden;
    if (row < Experts) {
        float v = dotRow<false>(router, x, row);
        if (!(threadIdx.x % 32))
            scores[blockIdx.y * Experts + row] = sig(v);
        // The final router CTA selects the biased top-k while the shared
        // expert is running. No grid barrier or polling is required.
        __shared__ int last;
        __syncthreads();
        if (!threadIdx.x) {
            cuda::atomic_ref<int, cuda::thread_scope_device> done(counter[blockIdx.y]);
            last = done.fetch_add(1, cuda::memory_order_acq_rel) == Experts / 8 - 1;
            if (last)
                done.store(0, cuda::memory_order_relaxed);
        }
        __syncthreads();
        if (last)
            selectRoutes(scores + blockIdx.y * Experts, bias, task[blockIdx.y], map, counts, false,
                         deferred ? deferred + blockIdx.y * Routes : nullptr);
    } else if (row >= Experts + Width) {
        sharedGateUp(gate, up, x, hidden + blockIdx.y * Width, row - Experts - Width);
    } else {
        row -= Experts;
        float v = dotRow<false>(in, x, row);
        if (!(threadIdx.x % 32))
            task[blockIdx.y].x[row] = b(v);
    }
}
__device__ inline float nvDotGPU(NvWeights weight, const B *x) {
    auto w = weight.w;
    auto s = weight.sc;
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Width / 16; j += 32) {
        int group = j + int(threadIdx.x % 32);
        auto codes = *reinterpret_cast<const uint2 *>(w + group * 8);
        float mult = gg::e4m3(s[group]);
        float dot = 0;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            Vec inputs = vec(x + group * 16 + h * 8);
            unsigned word = h ? codes.y : codes.x;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ == 1200
                // Convert the small E2M1 digits exactly. Keep the scale
                // outside the original chain of FP32 FMAs.
                unsigned v;
                asm("{ .reg .b8 lo, hi; mov.b16 {lo,hi}, %1; cvt.rn.f16x2.e2m1x2 %0, lo; }"
                    : "=r"(v)
                    : "h"(static_cast<unsigned short>(word >> (8 * i))));
                dot = fmaf(__half2float(__ushort_as_half(v)), f(inputs.x[2 * i]), dot);
                dot = fmaf(__half2float(__ushort_as_half(v >> 16)), f(inputs.x[2 * i + 1]), dot);
#else
                unsigned v = quant::fp4pair(word >> (8 * i));
                dot = fmaf(f(B(v)), f(inputs.x[2 * i]), dot);
                dot = fmaf(f(B(v >> 16)), f(inputs.x[2 * i + 1]), dot);
#endif
            }
        }
        sum = fmaf(dot, mult, sum);
    }
    return warp(sum) * weight.global;
}
// A warp consumes one 256-value block in eight consecutive reductions.
// Each lane reuses four packed bytes. The block header is warp-uniform.
__device__ inline float q4Dot(const Byte *p, const B *x) {
    const int lane = threadIdx.x % 32;
    float sum = 0;
#pragma unroll 1
    for (int j = 0; j < Width; j += 256, p += gg::blockBytes(12)) {
        uint4 h = *reinterpret_cast<const uint4 *>(p);
        float d = gg::halfBits(h.x), m = gg::halfBits(h.x >> 16);
        unsigned sc = (h.y & 0x3f3f3f3fu), mn = (h.z & 0x3f3f3f3fu);
        unsigned sc1 = (h.w & 0x0f0f0f0fu) | ((h.y >> 2) & 0x30303030u);
        unsigned mn1 = ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z >> 2) & 0x30303030u);
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            unsigned q = p[16 + 32 * pair + lane];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int g = pair * 2 + r;
                int shift = 8 * (g % 4);
                unsigned a = ((g < 4 ? sc : sc1) >> shift) & 255;
                unsigned b = ((g < 4 ? mn : mn1) >> shift) & 255;
                float w = d * float(a * ((q >> (4 * r)) & 15)) - m * float(b);
                sum = fmaf(w, f(x[j + g * 32 + lane]), sum);
            }
        }
    }
    return warp(sum);
}
// The block type is uniform across the matrix. Specializing before
// the loop folds nibble offsets and scale selection into each lane.
template <int Type> __device__ inline float ggDotGPU(const void *data, const B *x, size_t row) {
    constexpr auto a = gg::layout(Type);
    int lane = threadIdx.x % 32;
    auto p = static_cast<const Byte *>(data) + row * (Width / a.count) * a.bytes;
    if constexpr (Type == 12)
        return q4Dot(p, x);
    float sum = 0;
    constexpr int step = Type == 13 || Type == 14 || Type == 23 ? 256 : 32;
#pragma unroll 1
    for (int j = 0; j < Width; j += step) {
#pragma unroll
        for (int g = 0; g < step; g += 32) {
            int k = j + g + lane;
            sum = fmaf(gg::weight(p + k / a.count * a.bytes, std::integral_constant<int, Type>{}, k % a.count),
                       f(x[k]), sum);
        }
    }
    return warp(sum);
}
template <Format F>
__device__ inline float expertDot(const Expert &e, const B *x, int slot, int plane, int row, int width) {
    const void *data = plane == 2 ? e.down : e.gu;
    size_t index = (plane == 2 ? slot : slot * 2 + plane) * width + row;
    if constexpr (F == Format::NVFP4) {
        return nvDotGPU({data, slot, plane, row, width, e.nv}, x);
    } else if constexpr (F == Format::GGUF) {
        int type = plane == 2 ? e.downType : e.guType;
        float dot = 0;
        gg::visit(type, [&](auto tag) { dot = ggDotGPU<decltype(tag)::value>(data, x, index); });
        return dot;
    } else if constexpr (F == Format::BF16) {
        MatrixView matrix{data, nullptr, 0, Width};
        return dotRow<false>(matrix, x, int(index));
    } else {
        auto w = static_cast<const Byte *>(data) + index * (Width / 2);
        const B *s = (plane == 2 ? e.downScale : e.guScale) + index * Groups;
        float sum = 0;
#pragma unroll
        for (int i = 0; i < Width; i += 256) {
            int col = i + 8 * (threadIdx.x % 32);
            unsigned q = *reinterpret_cast<const unsigned *>(w + col / 2);
            Vec a = vec(x + col);
            float v = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
                // Add the nibble to 2^23 as mantissa bits, then remove
                // the exponent bias and the signed INT4 zero point.
                float code = __uint_as_float(0x4b000000u | ((q >> (4 * j)) & 15)) - 8388616.f;
#else
                float code = float(int((q >> (4 * j)) & 15) - 8);
#endif
                v = fmaf(code, f(a.x[j]), v);
            }
            sum = fmaf(v, f(s[col / 128]), sum);
        }
        return warp(sum);
    }
}
template <Format F, bool Split = false>
__global__ void expertGate(Expert expert, int keep, const Task *tasks, B *mid, MatrixView shared = {},
                           const B *hidden = nullptr, B *out = nullptr, Partition part = {}) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (blockIdx.y >= Routes) {
        row += (blockIdx.y - Routes) * Width;
        float v = dotRow<false>(shared, hidden + blockIdx.z * Width, row);
        if (!(threadIdx.x % 32))
            out[blockIdx.z * Hidden + row] = b(v);
        return;
    }
    const Task &t = tasks[blockIdx.z];
    int id = t.id[blockIdx.y];
    if (id >= keep)
        return;
    if (Split && id < part.begin)
        return;
    int width = Split ? part.width : Width;
    int slot = id - (Split ? part.begin : 0);
    float a = expertDot<F>(expert, t.x, slot, 0, row, width);
    float u = expertDot<F>(expert, t.x, slot, 1, row, width);
    if (!(threadIdx.x % 32))
        mid[(blockIdx.z * Routes + blockIdx.y) * Width + row + (Split ? part.col : 0)] =
            silu(roundB(a), roundB(u), true);
}
template <Format F, bool Split = false>
__global__ void expertDown(Expert expert, int keep, const Task *tasks, const B *mid, B *out,
                           Partition part = {}) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int id = tasks[blockIdx.z].id[blockIdx.y];
    if (id >= keep)
        return;
    int pos = (blockIdx.z * Routes + blockIdx.y) * Width;
    if (Split && id < part.begin)
        return;
    int slot = id - (Split ? part.begin : 0), width = Split ? part.width : Width;
    float v = expertDot<F>(expert, mid + pos, slot, 2, row, width);
    if (!(threadIdx.x % 32))
        out[pos + row + (Split ? part.col : 0)] = b(v);
}
__global__ void combine(const B *gpu, const B *cpu, const Task *tasks, int keep, B *out,
                        const int *map = nullptr) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    const Task &t = tasks[blockIdx.y];
    float v = 0;
#pragma unroll
    for (int j = 0; j < Routes; ++j) {
        const B *matrix = (t.id[j] < keep || (map && map[t.id[j]] != -1)) ? gpu : cpu;
        v = fmaf(t.weight[j], f(matrix[(blockIdx.y * Routes + j) * Width + col]), v);
    }
    out[blockIdx.y * Width + col] = b(v);
}
// Resident W2 has finished. Read replacements from the immutable GPU
// staging area. Write each victim to its physical host slot in direct
// mode, or into the pinned return packet for the packing callback.
__device__ inline void exchangeInt4(Expert resident, Partition part, Expert in, Expert out, const Promotions *plan,
                                    int j, bool direct, Expert peer, int cut) {
    int hot = plan->hot[j];
    if (hot < part.begin || hot >= part.end)
        return;
    int slot = hot - part.begin;
    int source = cut ? plan->cold[j] : j;
    if (cut && source >= cut) {
        source -= cut;
        in = peer;
    }
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int victim = direct ? plan->cold[j] : source;
    auto move = [&](const void *gpu, const void *stage, const void *host, int rowBytes, int copies) {
        int stripe = part.width * rowBytes / sizeof(uint4);
        int width = Width * rowBytes / sizeof(uint4);
        int offset = part.col * rowBytes / sizeof(uint4);
        auto dst = static_cast<uint4 *>(const_cast<void *>(gpu)) + slot * copies * stripe;
        auto src = static_cast<const uint4 *>(stage) + source * copies * width + offset;
        auto backup = static_cast<uint4 *>(const_cast<void *>(host)) + victim * copies * width + offset;
        for (int plane = 0; plane < copies; ++plane) {
#pragma unroll 4
            for (int i = index; i < stripe; i += gridDim.x * blockDim.x) {
                uint4 v = dst[i];
                dst[i] = src[i];
                backup[i] = v;
            }
            dst += stripe;
            src += width;
            backup += width;
        }
    };
    move(resident.gu, in.gu, out.gu, Width / 2, 2);
    move(resident.down, in.down, out.down, Width / 2, 1);
    move(resident.guScale, in.guScale, out.guScale, Groups * sizeof(B), 2);
    move(resident.downScale, in.downScale, out.downScale, Groups * sizeof(B), 1);
}
__global__ void promoteInt4(Expert resident, Partition part, Expert in, Expert out, const Promotions *plan,
                            bool direct = false, Expert peer = {}, int cut = 0, int count = 0) {
    // A few persistent blocks saturate the link without occupying the
    // remaining SMs, which can run the temporary expert projections.
    if (cut) {
        for (int j = 0; j < count; ++j)
            exchangeInt4(resident, part, in, out, plan, j, direct, peer, cut);
    } else
        exchangeInt4(resident, part, in, out, plan, blockIdx.y, direct, peer, cut);
}
struct Dispatch {
    HostTeam *team;
    Expert cold;
    int keep, rows;
    Task *tasks;
    B *out;
    int layer;
    B *sum;
    Byte *stage = nullptr;
    StageLayout layout{};
    size_t spare = 0;
    int stageLimit = 0;
    Store *store = nullptr;
    Promotions *plan = nullptr;
    bool direct = false;
    bool peerStage = false;
    int peerCount(int n) const {
        if (!peerStage || n < 2048)
            return 0;
        size_t capacity = size_t(n) * Routes * Width * sizeof(B);
        int slots = int((capacity - StageLayout::Header) / (layout.bytes(1) - StageLayout::Header));
        return std::min(slots, Experts - keep - staged(n));
    }
    int windowSwaps() const {
        // The whole cold partition is staged, so an admission only needs
        // to write back the previous occupant.
        return plan ? std::min({128, keep, Experts - keep}) : 0;
    }
    int swaps(int n) const {
        if (!plan || n < 512)
            return 0;
        // At most one swap per 64 input rows. Do not turn short
        // extension requests or speculative verification into bulk DMA.
        return std::min(staged(n), std::min(64, n / 64));
    }
    int staged(int n) const {
        // Short, fully host-resident chunks benefit more from compact
        // route sums and running the next chunk's GPU prefix concurrently.
        if (!stageLimit || (!keep && n < 2048))
            return 0;
        if (direct && n >= 2048) {
            size_t capacity = size_t(n) * Routes * Width * sizeof(B) + spare;
            int slots = int((capacity - StageLayout::Header) / (layout.bytes(1) - StageLayout::Header));
            return std::min(slots, stageLimit);
        }
        int k = layout.slots(n, spare);
        return k < stageLimit ? k : stageLimit;
    }
    static void CUDART_CB pack(void *ctx) {
        auto &d = *static_cast<Dispatch *>(ctx);
        d.team->stageHot(d.cold, d.keep, d.rows, d.tasks, d.staged(d.rows), d.stage,
                         d.peerCount(d.rows), d.direct);
        if (int limit = d.swaps(d.rows))
            d.store->promote(d.layer, d.rows, reinterpret_cast<const int *>(d.stage), limit, *d.plan);
    }
    static void CUDART_CB restore(void *ctx) {
        auto &d = *static_cast<Dispatch *>(ctx);
        d.team->restoreCold(d.cold, d.staged(d.rows), d.stage, d.swaps(d.rows), *d.plan);
    }
    bool compact(int n) const { return sum && n >= 128 && !staged(n); }
    static void CUDART_CB run(void *ctx) {
        auto &x = *static_cast<Dispatch *>(ctx);
        x.team->run(x.cold, x.keep, x.rows, x.tasks, x.out, x.layer);
        if (x.compact(x.rows))
            x.team->sumRoutes(x.rows, x.tasks, x.out, x.sum);
    }
};
} // namespace hy
