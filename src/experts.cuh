#pragma once
#include "device.cuh"
#include "quant_blocks.h"
#include <cuda/atomic>
#include <cfloat>

namespace hy {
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
__device__ inline void selectRoutes(const float *scores, const float *bias, Task &task, const int *map,
                                    int *counts, bool logits) {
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
        int best = __reduce_min_sync(0xffffffff, id);
        if (!lane) {
            ids[group] = best;
            maxima[group] = m;
        }
        __syncthreads();
        if (!group) {
            float s = lane < 8 ? maxima[lane] : -CUDART_INF_F;
            float high = warp<true>(s);
            int selected = __reduce_min_sync(0xffffffff, s == high && lane < 8 ? ids[lane] : Experts);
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
        if (map)
            atomicAdd(counts + id, 1);
        task.id[i] = map ? map[id] : id;
    }
}
__global__ void topRoutes(const float *scores, const float *bias, Task *tasks, const int *map = nullptr,
                          int *counts = nullptr, bool logits = false) {
    selectRoutes(scores + blockIdx.x * Experts, bias, tasks[blockIdx.x], map, counts, logits);
}
// The router retains its FP32 logits. Latent projection and router share
// the input, launch and dispatch packet, including for CPU-owned layers.
__global__ void routerIn(MatrixView router, MatrixView in, const B *x, float *scores, Task *task,
                         MatrixView gate, MatrixView up, B *hidden, int *counter, const float *bias,
                         const int *map, int *counts) {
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
            selectRoutes(scores + blockIdx.y * Experts, bias, task[blockIdx.y], map, counts, false);
    } else if (row >= Experts + Width) {
        sharedGateUp(gate, up, x, hidden + blockIdx.y * Width, row - Experts - Width);
    } else {
        row -= Experts;
        float v = dotRow<false>(in, x, row);
        if (!(threadIdx.x % 32))
            task[blockIdx.y].x[row] = b(v);
    }
}
__device__ inline float nvDotGPU(const void *data, const B *x, size_t row) {
    auto p = static_cast<const Byte *>(data) + (row / Width) * NvMatrix;
    auto w = p + (row % Width) * (Width / 2);
    auto s = p + Matrix / 2 + (row % Width) * (Width / 16);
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
    return warp(sum) * *reinterpret_cast<const float *>(p + Matrix / 2 + Matrix / 16);
}
// The block type is uniform across the matrix. Specializing before
// the loop folds nibble offsets and scale selection into each lane.
template <int Type> __device__ inline float ggDotGPU(const void *data, const B *x, size_t row) {
    constexpr auto a = gg::layout(Type);
    int lane = threadIdx.x % 32;
    auto p = static_cast<const Byte *>(data) + row * (Width / a.count) * a.bytes;
    float sum = 0;
    constexpr int step = Type == 12 || Type == 13 || Type == 14 || Type == 23 ? 256 : 32;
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
template <bool Packed, bool NV = false, bool GG = false>
__device__ inline float expertDot(const void *data, const B *scales, const B *x, size_t row, int type = 0) {
    if constexpr (GG) {
        float dot = 0;
        gg::visit(type, [&](auto tag) { dot = ggDotGPU<decltype(tag)::value>(data, x, row); });
        return dot;
    }
    if constexpr (NV)
        return nvDotGPU(data, x, row);
    if constexpr (!Packed) {
        MatrixView matrix{data, nullptr, 0, Width};
        return dotRow<false>(matrix, x, int(row));
    } else {
        auto w = static_cast<const Byte *>(data) + row * (Width / 2);
        const B *s = scales + row * Groups;
        float sum = 0;
#pragma unroll
        for (int i = 0; i < Width; i += 256) {
            int col = i + 8 * (threadIdx.x % 32);
            unsigned q = *reinterpret_cast<const unsigned *>(w + col / 2);
            Vec a = vec(x + col);
            float v = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                v = fmaf(float(int((q >> (4 * j)) & 15) - 8), f(a.x[j]), v);
            sum = fmaf(v, f(s[col / 128]), sum);
        }
        return warp(sum);
    }
}
template <bool Packed, bool Split = false, bool NV = false, bool GG = false>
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
    int offset = (id - (Split ? part.begin : 0)) * 2 * width + row;
    float a = expertDot<Packed, NV, GG>(expert.gu, expert.guScale, t.x, offset, expert.guType);
    float u = expertDot<Packed, NV, GG>(expert.gu, expert.guScale, t.x, offset + width, expert.guType);
    if (!(threadIdx.x % 32))
        mid[(blockIdx.z * Routes + blockIdx.y) * Width + row + (Split ? part.col : 0)] =
            silu(roundB(a), roundB(u), true);
}
template <bool Packed, bool Split = false, bool NV = false, bool GG = false>
__global__ void expertDown(Expert expert, int keep, const Task *tasks, const B *mid, B *out,
                           Partition part = {}) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int id = tasks[blockIdx.z].id[blockIdx.y];
    if (id >= keep)
        return;
    int pos = (blockIdx.z * Routes + blockIdx.y) * Width;
    if (Split && id < part.begin)
        return;
    int wrow = (id - (Split ? part.begin : 0)) * (Split ? part.width : Width) + row;
    float v = expertDot<Packed, NV, GG>(expert.down, expert.downScale, mid + pos, wrow, expert.downType);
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
        const B *matrix = (t.id[j] < keep || (map && map[t.id[j]] >= 0)) ? gpu : cpu;
        v = fmaf(t.weight[j], f(matrix[(blockIdx.y * Routes + j) * Width + col]), v);
    }
    out[blockIdx.y * Width + col] = b(v);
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
    size_t spare = 0;
    int staged(int n) const {
        int k = stage ? stageLayout(cold).slots(n, spare) : 0;
        return k < Experts - keep ? k : Experts - keep;
    }
    static void CUDART_CB pack(void *ctx) {
        auto &d = *static_cast<Dispatch *>(ctx);
        d.team->stageHot(d.cold, d.keep, d.rows, d.tasks, d.staged(d.rows), d.stage);
    }
    bool compact(int n) const { return sum && n >= 128; }
    static void CUDART_CB run(void *ctx) {
        auto &x = *static_cast<Dispatch *>(ctx);
        x.team->run(x.cold, x.keep, x.rows, x.tasks, x.out, x.layer);
        if (x.compact(x.rows))
            x.team->sumRoutes(x.rows, x.tasks, x.out, x.sum);
    }
};
} // namespace hy
