#pragma once
#include "attention_launch.cuh"
#include "attention_mma.cuh"
#include "kv.cuh"

namespace hy {
// One CTA reuses a 32-token tile for both K and V across all 32 heads.
// The XOR on eight adjacent 16-byte vectors keeps ldmatrix bank-friendly.
template <int Stages> struct MlaTile {
    alignas(16) B kv[Stages][32][576];
    float dot[32][40], scale[32], sum[32], maximum[32];
    alignas(16) B prob[32][40];
    int groups[512];
};
__device__ inline uint2 mlaK(unsigned addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
    return {matrixPair(addr, 0), matrixPair(addr, 1)};
#else
    uint2 x;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(x.x), "=r"(x.y) : "r"(addr));
    return x;
#endif
}
__device__ inline uint4 mlaV(unsigned addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
    return {matrixPair<true>(addr, 0), matrixPair<true>(addr, 1), matrixPair<true>(addr, 2),
            matrixPair<true>(addr, 3)};
#else
    uint4 x;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                 : "r"(addr));
    return x;
#endif
}
// REDUX supports integer maxima on SM80+. Reversing the magnitude
// bits of negative floats gives a signed, order-preserving key.
__device__ inline float mlaMax(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return warp<true>(x);
#else
    auto flip = [](int i) { return i ^ ((i >> 31) & 0x7fffffff); };
    int key = flip(__float_as_int(fmaxf(x, -CUDART_INF_F)));
    return __int_as_float(flip(__reduce_max_sync(0xffffffff, key)));
#endif
}
// Small batches use several independent ranges per row. Their unnormalized
// FP32 numerators and softmax statistics are merged before BF16 conversion.
// The normalized latent has a smaller peak than the absorbed queries.
// Use an extra exponent for small values. Scales cancel before softmax
// and at the final normalization, never modifying the stored KV.
constexpr float KeyShift = 2048.f;
// Pack the 512 data and 64 rotary channels together. Outliers in
// queries affect a single position, those in keys can affect all rows.
template <bool Query> static __global__ void packMla(const B *src, const B *pe, B *dst, int rows, int *wide) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int r = i / 72, v = i % 72;
    if (r >= rows)
        return;
    const B *p = v < 64 ? src + r * 512 + v * 8 : pe + (r + 1) * (Query ? 256 : 64) - 64 + (v - 64) * 8;
    bool bad = false;
    reinterpret_cast<Vec *>(dst)[i] = shiftedAttention(vec(p), bad, Query ? AttentionShift : KeyShift);
    if (bad)
        atomicExch(wide + (Query ? 1 + r / 32 : 0), 1);
}

template <bool Compact, bool Packed = false, bool FP8 = false>
__global__ void __launch_bounds__(256) mlaMma(Cache c, const int *base, const int *chosen, const B *absorbed,
                                              const B *q, B *out, float *lse, float *partials,
                                              const int *wide) {
    if (wide && bool(wide[0] | wide[1 + blockIdx.y]) == Packed)
        return;
    int r = blockIdx.y, pos = c.bind(base, r, 32);
    int count = visibleKeys(pos);
    int span = 2048 / gridDim.x, begin = blockIdx.x * span, stop = min(count, begin + span);
    if (begin >= stop)
        return;
    extern __shared__ __align__(16) unsigned char dynamic[];
    // With synchronous copies one buffer suffices. It also keeps
    // the static and dynamic allocation below Turing's 64 KiB limit.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr int stages = 1;
#else
    constexpr int stages = 2;
#endif
    auto &s = *reinterpret_cast<MlaTile<stages> *>(dynamic);
    int t = threadIdx.x, w = t / 32, lane = t % 32, h = w / 4 * 16, part = (lane % 4) * 2;
    int row = h + lane / 4;
    // Balance Q registers against shared memory to avoid spilling PV.
    // SM90 can move four more fragments into shared memory than SM8x.
#if __CUDA_ARCH__ >= 1000
    constexpr int keep = 36;
#elif __CUDA_ARCH__ >= 900
    constexpr int keep = Compact ? 20 : 16;
#else
    constexpr int keep = 20;
#endif
    // nvcc eliminates this array when all fragments stay in registers.
    __shared__ __align__(16) B tail[32][keep == 36 ? 1 : (36 - keep) * 16];
    // Stage the query in the second KV buffer. Once each warp has its
    // query fragments in registers, prefetch the next tile during QK/PV.
    for (int i = t; i < 32 * 72; i += 256) {
        int head = i / 72, v = i % 72, idx = r * 32 + head;
        const B *p = Packed ? absorbed + idx * 576 + v * 8
                            : v < 64 ? absorbed + idx * 512 + v * 8 : q + idx * 256 + 192 + (v - 64) * 8;
        copyAsync16(v < keep * 2 ? matrixAddr(s.kv[stages - 1], head, v) : matrixAddr(tail, head, v - keep * 2),
                    p);
    }
    commitCopies();
    // Load the selection once per row. Each four-token group would
    // otherwise introduce a dependent global read before every KV tile.
    // Decode partitions touch only their own contiguous slice of the list.
    if (pos >= 2048) {
        for (int i = begin / 4 + t; i < (stop + 3) / 4; i += 256)
            s.groups[i] = chosen[r * 512 + i];
        __syncthreads();
    }
    auto load = [&](int start, int stage) {
        int j = t / 8, v = t % 8;
        int k = min(start + j, stop - 1);
        int index = pos >= 2048 ? s.groups[k / 4] * 4 + k % 4 : k;
        auto key = Packed ? q + index * 576 : c.read(index, 32, c.rows ? c.rows[r].high : base[-1]);
#pragma unroll
        for (int i = 0; i < 64; i += 8) {
            unsigned dst = matrixAddr(s.kv[stage], j, i + v);
            if constexpr (FP8)
                *static_cast<Vec *>(__cvta_shared_to_generic(dst)) = quantLoad(key, LatentFP8, i + v);
            else
                copyAsync16(dst, key + (i + v) * 8);
        }
        copyAsync16(matrixAddr(s.kv[stage], j, 64 + v), (Packed ? key + 512 : c.pe + index * 64) + v * 8);
        commitCopies();
    };
    // Wait for just the query. The first key tile can still be in flight.
    if constexpr (stages == 2)
        load(begin, 0);
    waitCopies<1>();
    __syncthreads();
    uint4 qs[keep];
#pragma unroll
    for (int i = 0; i < keep; i++)
        qs[i] = loadMatrix4(matrixAddr(s.kv[stages - 1], h + lane % 16, i * 2 + lane / 16));
    Acc acc[16]{};
    // Each warp owns four heads for the whole sequence. XOR reductions
    // give all lanes the same statistics. Publish only PV rescaling
    // factors between tiles, then the final normalizers at the end.
    float maximum[4] = {-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F};
    float sums[4]{};
    for (int start = begin; start < stop; start += 32) {
        int stage = (start - begin) / 32 % stages;
        if constexpr (stages == 1) {
            __syncthreads();
            load(start, 0);
        }
        waitCopies();
        __syncthreads();
        if (stages == 2 && start + 32 < stop)
            load(start + 32, 1 - stage);
        Acc dot{};
#pragma unroll
        for (int i = 0; i < 72; i += 2) {
            uint4 a = i < keep * 2 ? qs[i / 2]
                                   : loadMatrix4(matrixAddr(tail, h + lane % 16, i - keep * 2 + lane / 16));
            uint2 k2 = mlaK(matrixAddr(s.kv[stage], w % 4 * 8 + lane % 8, i + (lane / 8) % 2));
            attentionMma<Packed>(dot, a.x, a.y, a.z, a.w, k2.x, k2.y);
        }
        int col = w % 4 * 8 + part;
        s.dot[row][col] = dot.x;
        s.dot[row][col + 1] = dot.y;
        s.dot[row + 8][col] = dot.z;
        s.dot[row + 8][col + 1] = dot.w;
        __syncthreads();
#pragma unroll
        for (int head = w; head < 32; head += 8) {
            float score = start + lane < stop ? s.dot[head][lane] *
                                (Packed ? .0625f / (AttentionShift * KeyShift) : .0625f) : -CUDART_INF_F;
            float prev = maximum[head / 8];
            float mx = fmaxf(prev, mlaMax(score));
            float factor = __expf(prev - mx);
            float prob = __expf(score - mx);
            float sum = warp(prob);
            s.prob[head][lane] = attentionProb<Packed>(prob);
            sums[head / 8] = sums[head / 8] * factor + sum;
            maximum[head / 8] = mx;
            if (!lane)
                s.scale[head] = factor;
        }
        __syncthreads();
        float x = s.scale[row], y = s.scale[row + 8];
#pragma unroll
        for (auto &a : acc) {
            a.x *= x;
            a.y *= x;
            a.z *= y;
            a.w *= y;
        }
#pragma unroll(keep == 36 ? 2 : 1)
        for (int i = 0; i < 32; i += 16) {
            const B *p0 = s.prob[row] + i + part, *p1 = s.prob[row + 8] + i + part;
            unsigned a0 = pairB(p0), a1 = pairB(p1), a2 = pairB(p0 + 8), a3 = pairB(p1 + 8);
#pragma unroll
            for (int f = 0; f < 16; f += 2) {
                uint4 v4 = mlaV(matrixAddr(s.kv[stage], i + lane % 16, w % 4 * 16 + f + lane / 16));
                attentionMma<Packed>(acc[f], a0, a1, a2, a3, v4.x, v4.y);
                attentionMma<Packed>(acc[f + 1], a0, a1, a2, a3, v4.z, v4.w);
            }
        }
    }
    if (!lane) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s.sum[w + i * 8] = sums[i];
            s.maximum[w + i * 8] = maximum[i];
        }
    }
    __syncthreads();
    int offset = (r * gridDim.x + blockIdx.x) * 32;
    if (t < 32) {
        if (gridDim.x == 1)
            lse[r * 32 + t] = s.maximum[t] + __logf(s.sum[t]);
        else {
            partials[(offset + t) * 514 + 512] = s.maximum[t];
            partials[(offset + t) * 514 + 513] = s.sum[t];
        }
    }
    auto write = [&](int head, int col, float a, float b1) {
        if (gridDim.x == 1) {
            float inv = (Packed ? 1.f / (ProbabilityShift * KeyShift) : 1.f) / s.sum[head];
            *reinterpret_cast<unsigned *>(out + (r * 32 + head) * 512 + col) = bits(b(a * inv), b(b1 * inv));
        } else
            *reinterpret_cast<float2 *>(partials + (offset + head) * 514 + col) = make_float2(a, b1);
    };
#pragma unroll
    for (int i = 0; i < 16; i++) {
        int col = w % 4 * 128 + i * 8 + part;
        write(row, col, acc[i].x, acc[i].y);
        write(row + 8, col, acc[i].z, acc[i].w);
    }
}
// Each split covers 32 keys. For a single query distribute the heads
// over four blocks to keep more SMs busy even with a short history.
template <bool FP8 = false, int Heads = 4>
__global__ void mlaVerify(Cache c, const int *base, const int *chosen, const B *absorbed, const B *q,
                          float *partials) {
    constexpr int Threads = 256, Panel = Heads * (Threads / 32);
    static_assert(MlaDecodeSplits == 64);
    __shared__ __align__(16) B tile[32][584];
    __shared__ float prob[Panel][32];
    int r = blockIdx.y, pos = c.bind(base, r, 32);
    int begin = blockIdx.x * 32, valid = min(32, visibleKeys(pos) - begin);
    if (valid <= 0)
        return;
    int t = threadIdx.x, lane = t % 32, h = t / 32 * Heads, first = blockIdx.z * Panel;
    int offset = (r * gridDim.x + blockIdx.x) * 32 + first;
    for (int i = t; i < 32 * 72; i += Threads) {
        int row = i / 72, v = i % 72;
        int k = begin + min(row, valid - 1);
        int index = pos < 2048 ? k : chosen[r * 512 + k / 4] * 4 + k % 4;
        Vec &dst = *reinterpret_cast<Vec *>(tile[row] + v * 8);
        if (v < 64) {
            const B *p = c.read(index, 32, c.rows ? c.rows[r].high : base[-1]);
            dst = FP8 ? quantLoad(p, LatentFP8, v) : vec(p + v * 8);
        } else
            dst = vec(c.pe + index * 64 + (v - 64) * 8);
    }
    __syncthreads();
    float dot[Heads]{};
#pragma unroll (Heads == 1 ? 36 : 4)
    for (int i = 0; i < 72; ++i) {
        Vec k = vec(tile[lane] + i * 8);
#pragma unroll
        for (int j = 0; j < Heads; ++j) {
            int idx = r * 32 + first + h + j;
            Vec a = vec(i < 64 ? absorbed + idx * 512 + i * 8 : q + idx * 256 + 192 + (i - 64) * 8);
#pragma unroll
            for (int u = 0; u < 8; ++u)
                dot[j] = fmaf(f(k.x[u]), f(a.x[u]), dot[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < Heads; ++j) {
        float score = lane < valid ? dot[j] * .0625f : -CUDART_INF_F;
        float maximum = mlaMax(score);
        float p = __expf(score - maximum);
        float sum = warp(p);
        prob[h + j][lane] = roundB(p);
        if (!lane)
            *reinterpret_cast<float2 *>(partials + (offset + h + j) * 514 + 512) = make_float2(maximum, sum);
    }
    __syncthreads();
    float acc[Heads][16]{};
#pragma unroll (Heads == 1 ? 8 : 2)
    for (int i = 0; i < 32; ++i) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            unsigned bits = pairB(tile[i] + 64 * v + lane * 2);
            float x = f(B(bits)), y = f(B(bits >> 16));
#pragma unroll
            for (int j = 0; j < Heads; ++j) {
                float p = prob[h + j][i];
                acc[j][2 * v] = fmaf(p, x, acc[j][2 * v]);
                acc[j][2 * v + 1] = fmaf(p, y, acc[j][2 * v + 1]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < Heads; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v)
            *reinterpret_cast<float2 *>(partials + (offset + h + j) * 514 + 64 * v + lane * 2) =
                make_float2(acc[j][2 * v], acc[j][2 * v + 1]);
}
__global__ void mlaMerge(const int *base, const Placement *rows, int splits, const float *partials, B *out,
                         float *lse, PeerRows owners = {}, const float *sink = nullptr) {
    int r = blockIdx.y, head = blockIdx.x, tid = threadIdx.x;
    int localHeads = owners.dst[1] ? 8 : 16;
    int count = visibleKeys(rows ? rows[r].position : *base + r);
    int n = (count - 1) / (2048 / splits) + 1;
    const float *p = partials + (r * splits * 32 + head) * 514;
    constexpr int stride = 32 * 514;
    __shared__ float factor[64], inv;
    if (tid < 32) {
        float mx = tid < n ? p[tid * stride + 512] : -CUDART_INF_F;
        if (tid + 32 < n)
            mx = fmaxf(mx, p[(tid + 32) * stride + 512]);
        mx = warp<true>(mx);
        float sum = 0;
        for (int j = tid; j < n; j += 32) {
            float scale = __expf(p[j * stride + 512] - mx);
            factor[j] = scale;
            sum += scale * p[j * stride + 513];
        }
        sum = warp(sum);
        if (!tid) {
            float logSum = mx + __logf(sum);
            if (sink) {
                // Place the FP32 factors just after the owner's latent rows.
                auto dst = head < localHeads ? lse :
                    reinterpret_cast<float *>(owners.dst[head / localHeads - 1] + gridDim.y * localHeads * 512);
                dst[r * localHeads + head % localHeads] = sig(logSum - sink[head]);
            } else
                lse[r * 32 + head] = logSum;
            inv = 1.f / sum;
        }
    }
    __syncthreads();
    float x = 0, y = 0;
    for (int j = 0; j < n; j++) {
        float2 v = *reinterpret_cast<const float2 *>(p + j * stride + tid * 2);
        x += factor[j] * v.x;
        y += factor[j] * v.y;
    }
    int pitch = 32;
    if (owners.dst[0] && head >= localHeads) {
        out = owners.dst[head / localHeads - 1];
        head %= localHeads;
        pitch = localHeads;
    }
    *reinterpret_cast<unsigned *>(out + (r * pitch + head) * 512 + tid * 2) = bits(b(x * inv), b(y * inv));
}
inline NativeMla prepareMla(int device, bool fp8 = false) {
    int major, limit;
    GPU(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    GPU(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    int bytes = major < 8 ? sizeof(MlaTile<1>) : sizeof(MlaTile<2>);
    // Hopper PTX can be JIT-compiled for GPUs with less shared memory.
    // Keep four more query fragments in registers only when the tile won't fit.
    cudaFuncAttributes attr{};
    auto kernel = fp8 ? mlaMma<false, false, true> : mlaMma<false>;
    GPU(cudaFuncGetAttributes(&attr, kernel));
    if (attr.sharedSizeBytes + bytes > size_t(limit))
        kernel = fp8 ? mlaMma<true, false, true> : mlaMma<true>;
    GPU(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    NativeMla plan{kernel, bytes};
    if (turingAttention(device)) {
        plan.packed = mlaMma<false, true>;
        GPU(cudaFuncSetAttribute(plan.packed, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    }
    return plan;
}
inline int mlaSplits(int n) {
    int count = 1;
    while (count < 64 && n * count <= 64)
        count *= 2;
    return count;
}
} // namespace hy
