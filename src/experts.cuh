#pragma once
#include "device.cuh"
#include "quant_blocks.h"
#include <cuda/atomic>
#include <cooperative_groups.h>
#include <cfloat>

namespace hy {
struct Route {
    float score;
    int id;
    __device__ Route pick(Route other, bool best) const {
        bool first = score > other.score || (score == other.score && id < other.id);
        return first == best ? *this : other;
    }
    __device__ Route exchange(int offset, bool descending) const {
        Route other{__shfl_xor_sync(0xffffffff, score, offset), __shfl_xor_sync(0xffffffff, id, offset)};
        return pick(other, ((threadIdx.x & offset) == 0) == descending);
    }
};
// Merge two oppositely ordered runs. A discarded expert cannot re-enter
// the global top 16. All comparisons retain the full FP32 bias and ID.
__device__ inline Route mergeRoutes(Route item) {
#pragma unroll
    for (int d = 16; d; d /= 2)
        item = item.exchange(d, true);
    return item;
}
__device__ inline void rankRoutes(Route left, Route right, int *picked) {
    static_assert(Experts == 512 && Routes == 16);
    int lane = threadIdx.x % 32, group = threadIdx.x / 32;
    __shared__ Route winners[8][16];
#pragma unroll
    for (int size = 2; size <= 32; size *= 2) {
#pragma unroll
        for (int d = size / 2; d; d /= 2) {
            left = left.exchange(d, !(lane & size));
            right = right.exchange(d, lane & size);
        }
    }
    Route top = mergeRoutes(left.pick(right, true));
    if (lane < 16)
        winners[group][lane] = top;
#pragma unroll
    for (int stride = 1; stride < 8; stride *= 2) {
        __syncthreads();
        if (group % (2 * stride) == 0) {
            Route item = lane < 16 ? winners[group][lane] : winners[group + stride][31 - lane];
            top = mergeRoutes(item);
            if (lane < 16)
                winners[group][lane] = top;
        }
    }
    if (threadIdx.x < Routes)
        picked[lane] = top.id;
    __syncthreads();
}

// Shared gate and up are independent projections of the same normalized input.
__device__ inline void sharedGateUp(MatrixView gate, MatrixView up, const B *input, B *out, int row) {
    float g = dotRow<false>(gate, input, row), u = dotRow<false>(up, input, row);
    if (threadIdx.x % 32 == 0)
        out[row] = silu(roundB(g), roundB(u), false);
}
__global__ void sharedFFN(MatrixView gate, MatrixView up, const B *input, B *out, int stride = 0) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    sharedGateUp(gate, up, input + blockIdx.y * Hidden, out + blockIdx.y * (stride ? stride : gate.n), row);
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
    __shared__ int picked[Routes];
    __shared__ float probability[Experts];
    int i = threadIdx.x;
    float a = scores[i], b1 = scores[i + 256];
    probability[i] = logits ? sig(a) : a;
    probability[i + 256] = logits ? sig(b1) : b1;
    a = probability[i] + bias[i];
    b1 = probability[i + 256] + bias[i + 256];
    // Preserve a valid, distinct top-k even for non-finite logits.
    a = fmaxf(a, -FLT_MAX);
    b1 = fmaxf(b1, -FLT_MAX);
    rankRoutes({a, i}, {b1, i + 256}, picked);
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
                          int *counts = nullptr, bool logits = false, int *deferred = nullptr, Task *relay = nullptr) {
    selectRoutes(scores + blockIdx.x * Experts, bias, tasks[blockIdx.x], map, counts, logits,
                 deferred ? deferred + blockIdx.x * Routes : nullptr);
    if (relay) {
        // Publish x and the final route IDs as contiguous PCIe sectors.
        __syncthreads();
        static_assert(sizeof(Task) <= 256 * sizeof(Vec));
        if (threadIdx.x < sizeof(Task) / sizeof(Vec))
            reinterpret_cast<Vec *>(relay + blockIdx.x)[threadIdx.x] =
                reinterpret_cast<const Vec *>(tasks + blockIdx.x)[threadIdx.x];
    }
}
// The router retains its FP32 logits. Latent projection and router share
// the input, launch and dispatch packet, including for CPU-owned layers.
struct PeerTasks {
    Task *packets[3]{};
};
__global__ void routerIn(MatrixView router, MatrixView in, const B *x, float *scores, Task *task,
                         MatrixView gate, MatrixView up, B *hidden, int *counter, const float *bias,
                         const int *map, int *counts, int *deferred = nullptr, PeerTasks peers = {},
                         const __grid_constant__ StripeLink link = {}, unsigned ticket = 0) {
    link.release(ticket);
    // Issue all TP router tiles first so that the last warp reductions
    // and route publication overlap the larger latent projection.
    int token = blockIdx.y, tile = blockIdx.x;
    if (ticket && peers.packets[2] && gridDim.y > 1) {
        int i = blockIdx.y * gridDim.x + blockIdx.x;
        int boundary = Experts / 8 * gridDim.y;
        tile = i < boundary ? i % (Experts / 8) : Experts / 8 + (i - boundary) % (Width / 8);
        token = i < boundary ? i / (Experts / 8) : (i - boundary) / (Width / 8);
    }
    int row = (tile * blockDim.x + threadIdx.x) / 32;
    x += token * Hidden;
    if (row < Experts) {
        float v = dotRow<false, Hidden>(router, x, row);
        if (!(threadIdx.x % 32))
            scores[token * Experts + row] = sig(v);
        // The final router CTA selects the biased top-k while the shared
        // expert is running. No grid barrier or polling is required.
        __shared__ int last;
        __syncthreads();
        if (!threadIdx.x) {
            cuda::atomic_ref<int, cuda::thread_scope_device> done(counter[token]);
            last = done.fetch_add(1, cuda::memory_order_acq_rel) == Experts / 8 - 1;
            if (last)
                done.store(0, cuda::memory_order_relaxed);
        }
        __syncthreads();
        if (last) {
            selectRoutes(scores + token * Experts, bias, task[token], map, counts, false,
                         deferred ? deferred + token * Routes : nullptr);
            if (peers.packets[0] && threadIdx.x < Routes) {
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    if (!peers.packets[i])
                        continue;
                    auto &packet = peers.packets[i][token];
                    packet.id[threadIdx.x] = task[token].id[threadIdx.x];
                    packet.weight[threadIdx.x] = task[token].weight[threadIdx.x];
                }
            }
        }
    } else if (row >= Experts + Width) {
        sharedGateUp(gate, up, x, hidden + token * Width, row - Experts - Width);
    } else {
        row -= Experts;
        float v = dotRow<false, Hidden>(in, x, row);
        if (!(threadIdx.x % 32))
            task[token].x[row] = b(v);
        if (peers.packets[0]) {
            __shared__ Vec packetTile;
            if (!(threadIdx.x % 32))
                packetTile.x[threadIdx.x / 32] = b(v);
            __syncthreads();
            if (!threadIdx.x)
                for (int i = 0; i < 3; ++i)
                    if (peers.packets[i])
                        *reinterpret_cast<Vec *>(peers.packets[i][token].x + row) = packetTile;
        }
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
// Put routes using the same expert next to each other so concurrent
// CTAs can share weight cache lines. Keep the original output slots.
constexpr int LocalWays = 8;
constexpr int RouteRows = 128;
__global__ void compactLocalRoutes(const Task *tasks, Partition p, int n, int *slots) {
    static_assert(RouteRows == 128);
    __shared__ int keys[RouteRows], sorted[RouteRows], start[Experts];
    __shared__ unsigned masks[RouteRows / 32];
    int i = threadIdx.x, lane = i % 32, warpId = i / 32;
    int id = i < n * Routes ? tasks[i / Routes].id[i % Routes] : -1;
    bool local = id >= p.begin && id < p.end;
    int key = local ? id * RouteRows + i : Experts * RouteRows;
    keys[i] = key;
    int count = __syncthreads_count(local);
    if (local) {
        int pos = 0;
#pragma unroll 8
        for (int j = 0; j < RouteRows; ++j)
            pos += keys[j] < key;
        sorted[pos] = key;
    }
    __syncthreads();
    // Pack adjacent routes to the same local expert. The original route
    // indices are retained so the weighted reduction order never changes.
    int entry = i < count ? sorted[i] : Experts * RouteRows;
    int expert = entry / RouteRows;
    if (i < count && (!i || sorted[i - 1] / RouteRows != expert))
        start[expert] = i;
    __syncthreads();
    bool first = i < count && !((i - start[expert]) & 1);
    unsigned mask = __ballot_sync(0xffffffff, first);
    if (!lane)
        masks[warpId] = mask;
    int pairs = __syncthreads_count(first);
    if (!i)
        slots[0] = pairs;
    if (!first)
        return;
    int index = __popc(mask & ((1u << lane) - 1));
#pragma unroll
    for (int j = 0; j < RouteRows / 32; ++j)
        if (j < warpId)
            index += __popc(masks[j]);
    int other = i + 1 < count && sorted[i + 1] / RouteRows == expert ? sorted[i + 1] % RouteRows + 1 : 0;
    slots[index + 1] = (entry % RouteRows) | (other << 8);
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
template <class TaskT = Task>
__global__ void combine(const B *gpu, const B *cpu, const TaskT *tasks, int keep, B *out,
                        const int *map = nullptr, int start = 0) {
    int col = start + blockIdx.x * blockDim.x + threadIdx.x;
    const TaskT &t = tasks[blockIdx.y];
    float v = 0;
#pragma unroll
    for (int j = 0; j < Routes; ++j) {
        const B *matrix = (t.id[j] < keep || (map && map[t.id[j]] != -1)) ? gpu : cpu;
        v = fmaf(t.weight[j], f(matrix[(blockIdx.y * Routes + j) * Width + col]), v);
    }
    out[blockIdx.y * Width + col] = b(v);
}
// One additional route holds the shared expert. Its gate uses the
// unclipped SwiGLU and its output is added only after the routed projection.
__device__ inline void publishActivation(B *mid, PeerRows peers, int index, float gate, float up, bool clip) {
    __shared__ Vec tile;
    if (threadIdx.x % 32 == 0)
        tile.x[threadIdx.x / 32] = silu(roundB(gate), roundB(up), clip);
    __syncthreads();
    if (!threadIdx.x) {
        reinterpret_cast<Vec *>(mid)[index / 8] = tile;
        peers.store(index / 8, tile);
    }
}
__global__ void tensorShared(MatrixView gate, MatrixView up, const B *x, int start, B *mid,
                             PeerRows peers = {}, const __grid_constant__ StripeLink link = {}, int rank = 0, unsigned ticket = 0,
                             bool routed = false) {
    // Fetch both BF16 panels while the compute CTAs wait for the root
    // to publish normalized hidden rows. Hints never touch the inbox.
    if (blockIdx.x >= gate.n / 8) {
        prefetchTile(gate.w, gate.n / 8);
        prefetchTile(up.w, gate.n / 8);
        return;
    }
    if (gridDim.y == 1)
        link.direct<false>(rank, ticket);
    else
        link.acquire(rank, ticket);
    x += blockIdx.y * Hidden;
    start += blockIdx.y * (Routes + 1) * Width;
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    auto a = static_cast<const B *>(gate.w) + row * Hidden;
    auto z = static_cast<const B *>(up.w) + row * Hidden;
    float g = 0, u = 0;
#pragma unroll 4
    for (int i = 0; i < Hidden; i += 256) {
        int col = i + (threadIdx.x % 32) * 8;
        Vec v = vec(x + col);
        g = dot8(vec(a + col), v, g);
        u = dot8(vec(z + col), v, u);
    }
    publishActivation(mid, peers, Routes * Width + start + row, warp(g), warp(u), false);
    // W1 needs the route packet, not the other shared stripes. One lane
    // holds the stream until the coordinator has published the packet.
    if (ticket && routed && !threadIdx.x && blockIdx.x + 1 == gate.n / 8 && blockIdx.y + 1 == gridDim.y)
        link.inbox[rank]->wait(0, ticket + 1);
}
__device__ __forceinline__ float int4Dot8(unsigned bits, Vec x) {
    float2 code[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        code[i] = unpackSignedPair(bits >> (4 * i));
    float v = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        v = fmaf(i < 4 ? code[i].x : code[i - 4].y, f(x.x[i]), v);
    return v;
}
// Share each weight and scale across one or two tokens, preserving the
// per-token FP32 dot order and the original 128-element scale groups.
template <bool Gate, int Tokens, bool Export = false>
__device__ __forceinline__ void expertRow(Expert e, Partition p, const Task *tasks, int pair, int row,
                                          B *mid, B *out) {
    int lane = threadIdx.x % 32;
    int index[2]{pair & 255, (pair >> 8) - 1};
    int slot = tasks[index[0] / Routes].id[index[0] % Routes] - p.begin;
    int base = slot * (Gate ? 2 : 1) * Width + row;
    auto w = static_cast<const unsigned *>(Gate ? e.gu : e.down) + size_t(base) * (Width / 8);
    auto scales = (Gate ? e.guScale : e.downScale) + base * Groups;
    constexpr int step = Gate ? Width : 1;
    float a[Tokens]{}, z[Tokens]{};
#pragma unroll
    for (int k = lane * 8; k < Width; k += 256) {
        unsigned g = w[k / 8], u = w[step * (Width / 8) + k / 8];
        float sg = f(scales[k / 128]), su = f(scales[step * Groups + k / 128]);
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            auto x = Gate ? tasks[index[t] / Routes].x : mid + index[t] * Width;
            Vec v = vec(x + k);
            a[t] = fmaf(int4Dot8(g, v), sg, a[t]);
            z[t] = fmaf(int4Dot8(u, v), su, z[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        float g = warp(a[t]), u = warp(z[t]);
        if (!lane) {
            int dest = Export ? t * 16 + threadIdx.x / 32 * 2 : index[t] * Width + row;
            if constexpr (Gate)
                mid[dest] = silu(roundB(g), roundB(u), true);
            else
                *reinterpret_cast<unsigned *>(out + dest) = bits(b(g), b(u));
        }
    }
}
template <bool Gate>
__global__ void localExpertRows(Expert e, Partition p, const Task *tasks, const int *slots, B *mid, B *out) {
    int row = (blockIdx.x / LocalWays * 4 + threadIdx.x / 32) * (Gate ? 1 : 2);
    int first = blockIdx.y * LocalWays + blockIdx.x % LocalWays;
    for (int j = first; j < slots[0]; j += gridDim.y * LocalWays) {
        int pair = slots[j + 1];
        if (pair >> 8)
            expertRow<Gate, 2>(e, p, tasks, pair, row, mid, out);
        else
            expertRow<Gate, 1>(e, p, tasks, pair, row, mid, out);
    }
}
// A down-projection CTA owns 16 contiguous BF16 values per token.
// Publish complete sectors to pinned relay memory while other CTAs
// still compute. Never issue a four-byte PCIe store from each warp.
constexpr int ExportWays = 4;
__global__ void exportExpertRows(Expert e, Partition p, const Task *tasks, const int *slots, B *mid, B *host) {
    __shared__ Vec tile[4];
    int first = blockIdx.y * ExportWays + blockIdx.x % ExportWays;
    int base = blockIdx.x / ExportWays * 16;
    int row = base + threadIdx.x / 32 * 2;
    for (int j = first; j < slots[0]; j += gridDim.y * ExportWays) {
        int pair = slots[j + 1];
        auto dst = reinterpret_cast<B *>(tile);
        if (pair >> 8)
            expertRow<false, 2, true>(e, p, tasks, pair, row, mid, dst);
        else
            expertRow<false, 1, true>(e, p, tasks, pair, row, mid, dst);
        __syncthreads();
        if (threadIdx.x < 2) {
            int col = base + threadIdx.x * 8;
            *reinterpret_cast<Vec *>(host + (pair & 255) * Width + col) = tile[threadIdx.x];
            if (pair >> 8)
                *reinterpret_cast<Vec *>(host + ((pair >> 8) - 1) * Width + col) = tile[2 + threadIdx.x];
        }
        if (j + gridDim.y * ExportWays < slots[0])
            __syncthreads();
    }
}
template <int cols>
__device__ __forceinline__ void gateTile(Shard shard, const B *xptr, int id, int route, int offset,
                                         B *mid, PeerRows peers) {
    auto p = shard.part;
    int row = offset + threadIdx.x / 32 * 2;
    int index = id * 2 * p.width + row;
    auto w = static_cast<const unsigned *>(shard.weights.gu) + size_t(index) * (Width / 8);
    auto s = shard.weights.guScale + index * Groups;
    float g[2]{}, u[2]{};
#pragma unroll
    for (int i = 0; i < Width; i += 256) {
        int k = i + threadIdx.x % 32 * 8;
        Vec x = vec(xptr + k);
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            int up = p.width + c;
            g[c] = fmaf(int4Dot8(w[c * (Width / 8) + k / 8], x), f(s[c * Groups + k / 128]), g[c]);
            u[c] = fmaf(int4Dot8(w[up * (Width / 8) + k / 8], x), f(s[up * Groups + k / 128]), u[c]);
        }
    }
    // The first warp publishes contiguous BF16 values per peer.
    __shared__ B tile[cols];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        float a = warp(g[c]), z = warp(u[c]);
        if (!(threadIdx.x % 32))
            tile[threadIdx.x / 32 * 2 + c] = silu(roundB(a), roundB(z), true);
    }
    __syncthreads();
    if (threadIdx.x < cols) {
        int col = route * Width + p.col + offset + threadIdx.x;
        B val = tile[threadIdx.x];
        mid[col] = val;
        peers.publish(col, val);
    }
}
template <bool Wide = false>
__global__ void tensorGate(Shard shard, const Task *task, B *mid, PeerRows peers = {},
                           const __grid_constant__ StripeLink link = {}, unsigned ticket = 0) {
    link.release(ticket);
    task += blockIdx.z;
    auto p = shard.part;
    int id = task->id[blockIdx.y];
    if (id >= p.end)
        return;
    int route = blockIdx.z * (Routes + 1) + blockIdx.y;
    if constexpr (Wide) {
        gateTile<16>(shard, task->x, id, route, blockIdx.x * 16, mid, peers);
    } else {
        int row = blockIdx.x * 8 + threadIdx.x / 32;
        float g = expertDot<Format::Int4>(shard.weights, task->x, id, 0, row, p.width);
        float u = expertDot<Format::Int4>(shard.weights, task->x, id, 1, row, p.width);
        publishActivation(mid, peers, route * Width + p.col + row, g, u, true);
    }
}
// A warp owns one route. Reuse each activation vector across adjacent
// output columns without changing either dot or router reduction order.
template <bool Mixed, int Cols>
__device__ __forceinline__ void downTile(Shard shard, MatrixView down, const Task *task, const B *mid,
                                         B *routed, B *shared, int sharedOffset, PeerRows peers, int token, int block) {
    task += token;
    mid += token * (Routes + 1) * Width;
    shared += token * Hidden + sharedOffset;
    auto p = shard.part;
    int row = block - down.n / Routes;
    int warpId = threadIdx.x / 32;
    if (row < 0) {
        int first = block * Routes;
        float v = dotRow<false, Width>(down, mid + Routes * Width, first + warpId);
        __shared__ B tile[Routes];
        if (!(threadIdx.x % 32))
            tile[warpId] = b(v);
        __syncthreads();
        if (threadIdx.x < Routes)
            shared[first + threadIdx.x] = tile[threadIdx.x];
        return;
    }
    if constexpr (Mixed) {
        // Do not reduce the GPU subset first. Preserve route order after
        // the CPU reply, including for asymmetric or empty expert shards.
        int route = row % Routes, id = task->id[route];
        if (id >= p.end)
            return;
        int col = row / Routes * Routes;
        float v = expertDot<Format::Int4>(shard.weights, mid + route * Width, id, 2,
                                          col + warpId, p.width);
        __shared__ B tile[Routes];
        if (!(threadIdx.x % 32))
            tile[warpId] = b(v);
        __syncthreads();
        if (threadIdx.x < Routes)
            routed[route * Width + p.col + col + threadIdx.x] = tile[threadIdx.x];
        return;
    } else {
        __shared__ float values[Cols][Routes];
        int id = task->id[warpId], first = row * Cols;
        auto x = mid + warpId * Width;
        if constexpr (Cols == 1) {
            float v = expertDot<Format::Int4>(shard.weights, x, id, 2, first, p.width);
            if (!(threadIdx.x % 32))
                values[0][warpId] = roundB(v);
        } else {
            int index = id * p.width + first;
            auto w = static_cast<const unsigned *>(shard.weights.down) + size_t(index) * (Width / 8);
            auto s = shard.weights.downScale + index * Groups;
            float acc[Cols]{};
#pragma unroll 2
            for (int i = 0; i < Width; i += 256) {
                int k = i + threadIdx.x % 32 * 8;
                Vec a = vec(x + k);
#pragma unroll
                for (int j = 0; j < Cols; ++j) {
                    float dot = int4Dot8(w[j * (Width / 8) + k / 8], a);
                    acc[j] = fmaf(dot, f(s[j * Groups + k / 128]), acc[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < Cols; ++j) {
                float v = warp(acc[j]);
                if (!(threadIdx.x % 32))
                    values[j][warpId] = roundB(v);
            }
        }
        __syncthreads();
        if (threadIdx.x < Cols) {
            float sum = 0;
#pragma unroll
            for (int j = 0; j < Routes; ++j)
                sum = fmaf(task->weight[j], values[threadIdx.x][j], sum);
            int col = token * Width + p.col + first + threadIdx.x;
            routed[col] = b(sum);
            peers.publish(col, b(sum));
        }
    }
}
template <bool Mixed = false, int Cols = 1>
__global__ void
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__launch_bounds__(Routes * 32, 3)
#endif
tensorDown(Shard shard, MatrixView down, const Task *task, const B *mid,
           B *routed, B *shared, int sharedOffset, PeerRows peers = {},
           const __grid_constant__ StripeBarrier ready = {}) {
    static_assert(Cols == 1 || (!Mixed && (Cols == 2 || Cols == 4)));
    // Single-row W2 dedicates the first CTAs to prefetch. They read
    // weights only, leaving the first compute CTA free to exchange tickets.
    // For multiple rows the larger grid can issue the hints in place.
    int block = blockIdx.x;
    if constexpr (Cols > 1) {
        if (blockIdx.x < ready.blocks) {
            prefetchTile(down.w, 0);
            if constexpr (Cols == 2)
                return;
        }
        if constexpr (Cols == 2)
            block -= ready.blocks;
        ready.join();
    }
    downTile<Mixed, Cols>(shard, down, task, mid, routed, shared, sharedOffset, peers, blockIdx.y, block);
}
struct MoeGrid {
    Shard shard;
    MatrixView down;
    const Task *packet;
    B *rootMid;
    const B *localMid;
    B *routed;
    B *shared;
    PeerRows mids, outputs;
    StripeBarrier ready;
    int n;
};
// Each resident block produces 32 adjacent gate/up activations per
// iteration. All of the rank's peer stores precede the grid barrier.
// Only then may the rank release its W1 ticket and acquire the other
// ranks' stripes. Keep the same 16-way W2 reduction as tensorDown.
__global__ void __launch_bounds__(512, 2) expertGrid(const __grid_constant__ MoeGrid a) {
    auto grid = cooperative_groups::this_grid();
    auto p = a.shard.part;
    if (!a.ready.rank && a.ready.ticket)
        a.ready.link.release(a.ready.ticket - 1);
    constexpr int lanes = 32, Cols = 4;
    int parts = p.width / lanes;
    for (int idx = blockIdx.x; idx < a.n * Routes * parts; idx += gridDim.x) {
        int t = idx / (Routes * parts), expert = idx / parts % Routes;
        const Task &task = a.packet[t];
        gateTile<lanes>(a.shard, task.x, task.id[expert], (Routes + 1) * t + expert,
                        idx % parts * lanes, a.rootMid, a.mids);
        if (idx + gridDim.x < a.n * Routes * parts)
            __syncthreads();
    }
    grid.sync();
    if (blockIdx.x < a.ready.blocks)
        prefetchTile(a.down.w, 0);
    a.ready.join();
    int tiles = p.width / Cols + a.down.n / Routes;
    for (int idx = blockIdx.x; idx < a.n * tiles; idx += gridDim.x) {
        downTile<false, Cols>(a.shard, a.down, a.packet, a.localMid, a.routed, a.shared, a.ready.rank * a.down.n,
                              a.outputs, idx / tiles, idx % tiles);
        if (idx + gridDim.x < a.n * tiles)
            __syncthreads();
    }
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
