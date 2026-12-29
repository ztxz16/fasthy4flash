#pragma once
#include "grouped.h"
#include "experts.cuh"
#include "attention.cuh"
#include "attention_launch.cuh"
#include "workspace.cuh"
#include "matmul.h"
#include <algorithm>
#include <climits>
#include <cstdio>
namespace hy {
struct SlidingInput {
    const int *base = nullptr;
    const float *sink = nullptr;
    const B *kva = nullptr;
    int heads = 0;
    const Placement *slots = nullptr;
    bool compactPe = false;
    bool earlyGate = false;
};
static_assert(sizeof(SlidingState) <= sizeof(Task));
struct Broadcast {
    const B *x;
    int width;
    const B *q = nullptr, *k = nullptr;
    SlidingInput window{};
    const Task *task = nullptr;
    int pitch = 0;
    enum Source { Root, Mid, Out } source = Root;
};
// A projection reads each input thousands of times. Import it once per
// worker and write disjoint output stripes to the selected destination.
__global__ void importInputs(B *dst, Broadcast a, int n, int size, Task *local, int rank, int skip = 0) {
    int i = (blockDim.x * blockIdx.x + threadIdx.x) * 8;
    if (a.task && i < sizeof(Task) / sizeof(B))
        reinterpret_cast<Vec *>(local)[i / 8] = reinterpret_cast<const Vec *>(a.task)[i / 8];
    if (a.window.base && i < a.window.heads * 8) {
        auto &state = *reinterpret_cast<SlidingState *>(local);
        int t = i / 8;
        if (t < 3)
            state.control[t] = a.window.base[t - 2];
        if (a.window.slots && t < n)
            state.slots[t] = a.window.slots[t];
        state.sink[t] = a.window.sink[rank * a.window.heads + t];
    }
    i += skip;
    if (i >= size)
        return;
    const B *src;
    if (a.pitch)
        src = a.x + (i / a.width) * a.pitch + rank * a.width + i % a.width;
    else if (!a.q || i < n * Hidden)
        src = a.x + i;
    else if (i < n * (Hidden + 1024))
        src = a.q + (i - n * Hidden);
    else if (i < n * (Hidden + 1024 + 512))
        src = a.k + (i - n * (Hidden + 1024));
    else
        src = a.window.kva + (i - n * (Hidden + 1024 + 512));
    *reinterpret_cast<Vec *>(dst + i) = vec(src);
}
__global__ void copyHalf(const B *src, B *dst, B *peer) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto v = vec(src + 8 * i);
    reinterpret_cast<Vec *>(dst)[i] = v;
    reinterpret_cast<Vec *>(peer)[i] = v;
}
__global__ void copyVecPair(const Vec *src, Vec *dst, Vec *peer, size_t nVec) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nVec)
        return;
    Vec v = src[i];
    dst[i] = v;
    if (peer)
        peer[i] = v;
}
__global__ void importWindowState(SlidingInput w, int n, Task *local, int rank) {
    int t = threadIdx.x;
    auto &state = *reinterpret_cast<SlidingState *>(local);
    if (t < 3)
        state.control[t] = w.base[t - 2];
    if (w.slots && t < n)
        state.slots[t] = w.slots[t];
    if (t < w.heads)
        state.sink[t] = w.sink[rank * w.heads + t];
}
// Tile MMA emits scalar pairs in fragment order. Stage those writes in
// local memory and send consecutive 128-byte segments across PCIe.
__global__ void sendHeads(B *dst, const B *src, PeerRows peers = {}) {
    int i = blockIdx.y * (64 * 256 / 8) + blockIdx.x * 256 + threadIdx.x;
    auto v = reinterpret_cast<const Vec *>(src)[i];
    if (dst)
        reinterpret_cast<Vec *>(dst)[i] = v;
    peers.store(i, v);
}
// Each rank computes complete output rows. In TP the intermediate rows
// are gathered before W2, keeping the same dot product on every device.
// In EP each selected expert is evaluated on just one rank.
template <class TaskT = Task>
__global__ void gatherPart(Partition p, const TaskT *tasks, const B *local, B *root) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = i / (p.width / 8), col = i % (p.width / 8);
    int expert = tasks[row / Routes].id[row % Routes];
    if (expert >= p.begin && expert < p.end) {
        int j = row * (Width / 8) + p.col / 8 + col;
        reinterpret_cast<Vec *>(root)[j] = reinterpret_cast<const Vec *>(local)[j];
    }
}
// Exchange W1 INT8-g64 (midQ + midS) column stripes across direct P2P peers for TP experts.
// Filters routes to [p.begin, p.end) so partially resident layers skip cold slots.
__global__ void exchangeMidImma(Partition p, const CompactTask *__restrict__ tasks,
                                const Byte *__restrict__ localMid, PeerRows peers, size_t midQBytes, int n) {
    const int vecsPerSlot = p.width / 16;
    const int total = n * Routes * vecsPerSlot;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const int sl = i / vecsPerSlot;
    const int v = i % vecsPerSlot;
    const int expert = tasks[sl / Routes].id[sl % Routes];
    if (expert < p.begin || expert >= p.end)
        return;
    const size_t qIdx = size_t(sl) * (Width / 16) + (p.col / 16) + v;
    const uint4 qv = reinterpret_cast<const uint4 *>(localMid)[qIdx];
    const bool doScale = (v & 3) == 0;
    const size_t sIdx = size_t(sl) * (Width / 64) + (p.col / 64) + (v >> 2);
    const B sv = doScale ? reinterpret_cast<const B *>(localMid + midQBytes)[sIdx] : B(0);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (!peers.dst[k])
            break;
        Byte *dst = reinterpret_cast<Byte *>(peers.dst[k]);
        reinterpret_cast<uint4 *>(dst)[qIdx] = qv;
        if (doScale)
            reinterpret_cast<B *>(dst + midQBytes)[sIdx] = sv;
    }
}
__global__ void gatherMidImma(Partition p, const CompactTask *__restrict__ tasks,
                              const Byte *__restrict__ srcMid, Byte *__restrict__ dstMid, size_t midQBytes,
                              int n) {
    const int vecsPerSlot = p.width / 16;
    const int total = n * Routes * vecsPerSlot;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const int sl = i / vecsPerSlot;
    const int v = i % vecsPerSlot;
    const int expert = tasks[sl / Routes].id[sl % Routes];
    if (expert < p.begin || expert >= p.end)
        return;
    const size_t qIdx = size_t(sl) * (Width / 16) + (p.col / 16) + v;
    reinterpret_cast<uint4 *>(dstMid)[qIdx] = reinterpret_cast<const uint4 *>(srcMid)[qIdx];
    if ((v & 3) == 0) {
        const size_t sIdx = size_t(sl) * (Width / 64) + (p.col / 64) + (v >> 2);
        reinterpret_cast<B *>(dstMid + midQBytes)[sIdx] = reinterpret_cast<const B *>(srcMid + midQBytes)[sIdx];
    }
}
// Collapse only this owner's routes. Missing rows in the expert scratch are
// uninitialized and must never be read, even with a zero route weight.
__global__ void sumRoutes(Partition p, const Task *tasks, const B *rows, float *partial) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const Task &t = tasks[blockIdx.y];
    float v = 0;
#pragma unroll
    for (int j = 0; j < Routes; ++j)
        if (t.id[j] >= p.begin && t.id[j] < p.end)
            v = fmaf(t.weight[j], f(rows[(blockIdx.y * Routes + j) * Width + i]), v);
    partial[blockIdx.y * Width + i] = v;
}
// 128-bit vectorized deterministic fixed-route-order reduction (works for Task and CompactTask).
template <class TaskT>
__global__ void sumRoutesFast(Partition p, const TaskT *__restrict__ tasks, const B *__restrict__ rows,
                              float *__restrict__ partial) {
    int row = blockIdx.x;
    int vecIdx = threadIdx.x;
    const TaskT &t = tasks[row];
    float v[8]{};
#pragma unroll
    for (int j = 0; j < Routes; ++j) {
        int id = t.id[j];
        if (id >= p.begin && id < p.end) {
            float wt = t.weight[j];
            Vec a = reinterpret_cast<const Vec *>(rows)[(size_t(row) * Routes + j) * (Width / 8) + vecIdx];
#pragma unroll
            for (int c = 0; c < 8; ++c)
                v[c] = fmaf(wt, f(a.x[c]), v[c]);
        }
    }
    float *dst = partial + size_t(row) * Width + vecIdx * 8;
    *reinterpret_cast<float4 *>(dst) = {v[0], v[1], v[2], v[3]};
    *reinterpret_cast<float4 *>(dst + 4) = {v[4], v[5], v[6], v[7]};
}
__global__ void pairSum(const float *a, const float *z, float *dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = a[i] + z[i];
}
__global__ void finishSum(const float *a, const float *z, const float *remote, B *dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = b((a[i] + z[i]) + remote[i]);
}
__global__ void preSumFloat(float *dst, const float *peer, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count / 4)
        return;
    float4 a = reinterpret_cast<const float4 *>(dst)[i];
    float4 p = reinterpret_cast<const float4 *>(peer)[i];
    reinterpret_cast<float4 *>(dst)[i] = {a.x + p.x, a.y + p.y, a.z + p.z, a.w + p.w};
}
__global__ void finishAddBF16(const float *localSum, const B *remote, B *dst, int nVec) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nVec)
        return;
    float4 a0 = reinterpret_cast<const float4 *>(localSum)[2 * i];
    float4 a1 = reinterpret_cast<const float4 *>(localSum)[2 * i + 1];
    Vec r = reinterpret_cast<const Vec *>(remote)[i];
    Vec out;
    out.x[0] = b(a0.x + f(r.x[0]));
    out.x[1] = b(a0.y + f(r.x[1]));
    out.x[2] = b(a0.z + f(r.x[2]));
    out.x[3] = b(a0.w + f(r.x[3]));
    out.x[4] = b(a1.x + f(r.x[4]));
    out.x[5] = b(a1.y + f(r.x[5]));
    out.x[6] = b(a1.z + f(r.x[6]));
    out.x[7] = b(a1.w + f(r.x[7]));
    reinterpret_cast<Vec *>(dst)[i] = out;
}
__global__ void finishAddInt8G128(const float *localSum, const int8_t *remQ, const B *remS, B *dst,
                                  int nGroups) {
    int g = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    int hLane = threadIdx.x & 15;
    if (g >= nGroups)
        return;
    size_t off = size_t(g) * 128 + hLane * 8;
    float sc = f(remS[g]);
    uint2 rq = *reinterpret_cast<const uint2 *>(remQ + off);
    float4 a0 = *reinterpret_cast<const float4 *>(localSum + off);
    float4 a1 = *reinterpret_cast<const float4 *>(localSum + off + 4);
    Vec out;
    out.x[0] = b(a0.x + float(int8_t(rq.x & 0xffu)) * sc);
    out.x[1] = b(a0.y + float(int8_t((rq.x >> 8) & 0xffu)) * sc);
    out.x[2] = b(a0.z + float(int8_t((rq.x >> 16) & 0xffu)) * sc);
    out.x[3] = b(a0.w + float(int8_t((rq.x >> 24) & 0xffu)) * sc);
    out.x[4] = b(a1.x + float(int8_t(rq.y & 0xffu)) * sc);
    out.x[5] = b(a1.y + float(int8_t((rq.y >> 8) & 0xffu)) * sc);
    out.x[6] = b(a1.z + float(int8_t((rq.y >> 16) & 0xffu)) * sc);
    out.x[7] = b(a1.w + float(int8_t((rq.y >> 24) & 0xffu)) * sc);
    *reinterpret_cast<Vec *>(dst + off) = out;
}
// Scatter GPU 1's local 16 global MLA heads (0..7 -> 8..15, 8..15 -> 24..31)
// into GPU 0's 32-head att buffer using 128-bit coalesced NVLink writes.
__global__ void scatterGlobalAtt(const B *src16, B *dst32, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int totalVecs = n * 16 * 32;
    if (i >= totalVecs)
        return;
    int vecInTok = i % (16 * 32);
    int tok = i / (16 * 32);
    int half = vecInTok / (8 * 32);
    int inHalf = vecInTok % (8 * 32);
    int dstVec = tok * (32 * 32) + (half * 16 + 8) * 32 + inHalf;
    reinterpret_cast<Vec *>(dst32)[dstVec] = reinterpret_cast<const Vec *>(src16)[i];
}
// Coalesced 128-bit BF16 pair reduction for prefill cross-PCIe transfer via DMA.
__global__ void pairSumBF16(const float *a, const float *z, B *dst, int nVec) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nVec)
        return;
    float4 a0 = reinterpret_cast<const float4 *>(a)[2 * i];
    float4 a1 = reinterpret_cast<const float4 *>(a)[2 * i + 1];
    float4 z0 = reinterpret_cast<const float4 *>(z)[2 * i];
    float4 z1 = reinterpret_cast<const float4 *>(z)[2 * i + 1];
    Vec out;
    out.x[0] = b(a0.x + z0.x);
    out.x[1] = b(a0.y + z0.y);
    out.x[2] = b(a0.z + z0.z);
    out.x[3] = b(a0.w + z0.w);
    out.x[4] = b(a1.x + z1.x);
    out.x[5] = b(a1.y + z1.y);
    out.x[6] = b(a1.z + z1.z);
    out.x[7] = b(a1.w + z1.w);
    reinterpret_cast<Vec *>(dst)[i] = out;
}
// Group-128 symmetric INT8 cross-pair communication for IMMA prefill.
// Each 128-element block carries 128 signed bytes and a BF16 scale.
__device__ __forceinline__ unsigned packS8x4Comm(float a0, float a1, float a2, float a3, float invS) {
    int i0 = max(-127, min(127, __float2int_rn(a0 * invS)));
    int i1 = max(-127, min(127, __float2int_rn(a1 * invS)));
    int i2 = max(-127, min(127, __float2int_rn(a2 * invS)));
    int i3 = max(-127, min(127, __float2int_rn(a3 * invS)));
    return (unsigned(i0) & 0xffu) | ((unsigned(i1) & 0xffu) << 8) | ((unsigned(i2) & 0xffu) << 16) |
           ((unsigned(i3) & 0xffu) << 24);
}
__device__ __forceinline__ float groupPeak128(float peak) {
    // One half warp owns a group. The final group can occupy half a warp.
    unsigned lanes = 0xffffu << (threadIdx.x & 16);
#pragma unroll
    for (int delta = 1; delta < 16; delta *= 2)
        peak = fmaxf(peak, __shfl_xor_sync(lanes, peak, delta, 16));
    return peak;
}
__global__ void pairSumInt8G128(const float *a, const float *z, int8_t *dstQ, B *dstS, int nGroups) {
    int g = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    int hLane = threadIdx.x & 15;
    if (g >= nGroups)
        return;
    size_t off = size_t(g) * 128 + hLane * 8;
    float4 a0 = *reinterpret_cast<const float4 *>(a + off);
    float4 a1 = *reinterpret_cast<const float4 *>(a + off + 4);
    float4 z0 = *reinterpret_cast<const float4 *>(z + off);
    float4 z1 = *reinterpret_cast<const float4 *>(z + off + 4);
    float v[8] = {a0.x + z0.x, a0.y + z0.y, a0.z + z0.z, a0.w + z0.w,
                  a1.x + z1.x, a1.y + z1.y, a1.z + z1.z, a1.w + z1.w};
    float peak = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        peak = fmaxf(peak, fabsf(v[i]));
    peak = groupPeak128(peak);
    float invS = peak > 0.f ? (127.f / peak) : 0.f;
    uint2 q{packS8x4Comm(v[0], v[1], v[2], v[3], invS), packS8x4Comm(v[4], v[5], v[6], v[7], invS)};
    *reinterpret_cast<uint2 *>(dstQ + off) = q;
    if (!hLane)
        dstS[g] = b(peak * (1.f / 127.f));
}
__global__ void quantizeBfInt8G128(const B *src, int8_t *dstQ, B *dstS, int nGroups) {
    int g = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    int hLane = threadIdx.x & 15;
    if (g >= nGroups)
        return;
    size_t off = size_t(g) * 128 + hLane * 8;
    Vec a = vec(src + off);
    float v[8], peak = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = f(a.x[i]);
        peak = fmaxf(peak, fabsf(v[i]));
    }
    peak = groupPeak128(peak);
    float invS = peak > 0.f ? (127.f / peak) : 0.f;
    uint2 q{packS8x4Comm(v[0], v[1], v[2], v[3], invS), packS8x4Comm(v[4], v[5], v[6], v[7], invS)};
    *reinterpret_cast<uint2 *>(dstQ + off) = q;
    if (!hLane)
        dstS[g] = b(peak * (1.f / 127.f));
}
__global__ void deqBfInt8G128(const int8_t *srcQ, const B *srcS, B *dst, int nGroups, B *peer = nullptr) {
    int g = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    int hLane = threadIdx.x & 15;
    if (g >= nGroups)
        return;
    size_t off = size_t(g) * 128 + hLane * 8;
    float sc = f(srcS[g]);
    uint2 rq = *reinterpret_cast<const uint2 *>(srcQ + off);
    Vec out;
    out.x[0] = b(float(int8_t(rq.x & 0xffu)) * sc);
    out.x[1] = b(float(int8_t((rq.x >> 8) & 0xffu)) * sc);
    out.x[2] = b(float(int8_t((rq.x >> 16) & 0xffu)) * sc);
    out.x[3] = b(float(int8_t((rq.x >> 24) & 0xffu)) * sc);
    out.x[4] = b(float(int8_t(rq.y & 0xffu)) * sc);
    out.x[5] = b(float(int8_t((rq.y >> 8) & 0xffu)) * sc);
    out.x[6] = b(float(int8_t((rq.y >> 16) & 0xffu)) * sc);
    out.x[7] = b(float(int8_t((rq.y >> 24) & 0xffu)) * sc);
    *reinterpret_cast<Vec *>(dst + off) = out;
    if (peer)
        *reinterpret_cast<Vec *>(peer + off) = out;
}
// Pack Task[n] -> CompactTask[n] with nibble-interleaved INT8 xQ and BF16 xS (~53% of Task bytes).
// W1 consumes the compact layout directly on every rank.
__global__ void packCompactTasks(const Task *tasks, CompactTask *dst, int n) {
    int g = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    int hLane = threadIdx.x & 15;
    if (g >= n * Groups)
        return;
    int row = g / Groups, grp = g % Groups;
    if (grp == 0 && hLane < 8)
        reinterpret_cast<uint4 *>(&dst[row])[hLane] = reinterpret_cast<const uint4 *>(&tasks[row])[hLane];
    Vec a = vec(tasks[row].x + grp * 128 + hLane * 8);
    float v[8], peak = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = f(a.x[i]);
        peak = fmaxf(peak, fabsf(v[i]));
    }
    peak = groupPeak128(peak);
    float invS = peak > 0.f ? (127.f / peak) : 0.f;
    uint2 q{packS8x4Comm(v[0], v[2], v[4], v[6], invS), packS8x4Comm(v[1], v[3], v[5], v[7], invS)};
    *reinterpret_cast<uint2 *>(dst[row].xQ + grp * 128 + hLane * 8) = q;
    if (!hLane)
        dst[row].xS[grp] = b(peak * (1.f / 127.f));
}
// Quantize 16 local Global MLA heads directly into G128 (xq, xs) on BOTH local and peer GPU.
// Rank 0 reads heads 0..7, 16..23 from 32-head att; Rank 1 reads heads 0..15 from 16-head att1
// and maps them to global heads 8..15, 24..31. Stripe mode takes only the
// first eight heads. Rank 2 represents either remote sender: it returns a
// compact panel of 16 G128 groups with the same FP32 scales as the local path.
template <int Rank, bool Stripe = false>
__global__ void quantizeGlobalAttHalf(const B *__restrict__ src, int n,
                                      int8_t *__restrict__ dstQ0, float *__restrict__ dstS0,
                                      int8_t *__restrict__ dstQ1, float *__restrict__ dstS1) {
    static_assert(Rank < 2 || (Rank == 2 && Stripe));
    constexpr int groups = Stripe ? 16 : 32;
    const int halfWarp = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    const int hLane = threadIdx.x & 15;
    if (halfWarp >= n * groups)
        return;
    const int row = halfWarp / groups;
    const int lg = halfWarp % groups;
    const int half = lg >> 4;
    const int inHalf = lg & 15;
    const int g = (half * 2 + Rank) * 16 + inHalf;
    size_t srcOff = (Rank == 0) ? (size_t(row) * 8192 + size_t(g) * 128 + hLane * 8)
                                : (size_t(row) * 4096 + size_t(lg) * 128 + hLane * 8);
    if constexpr (Rank == 2)
        srcOff = size_t(halfWarp) * 128 + hLane * 8;
    Vec a = vec(src + srcOff);
    float v[8], peak = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = f(a.x[i]);
        peak = fmaxf(peak, fabsf(v[i]));
    }
    peak = groupPeak128(peak);
    float invS = peak > 0.f ? (127.f / peak) : 0.f;
    float outS = peak > 0.f ? (peak * (1.f / 127.f)) : 0.f;
    uint2 q{packS8x4Comm(v[0], v[1], v[2], v[3], invS), packS8x4Comm(v[4], v[5], v[6], v[7], invS)};
    if constexpr (Rank == 2) {
        *reinterpret_cast<uint2 *>(dstQ0 + srcOff) = q;
        if (!hLane)
            dstS0[size_t(lg) * n + row] = outS;
        return;
    }
    size_t dstOff = size_t(row) * 8192 + size_t(g) * 128 + hLane * 8;
    *reinterpret_cast<uint2 *>(dstQ0 + dstOff) = q;
    *reinterpret_cast<uint2 *>(dstQ1 + dstOff) = q;
    if (!hLane) {
        dstS0[size_t(g) * n + row] = outS;
        dstS1[size_t(g) * n + row] = outS;
    }
}
__global__ void mergeMlaHeads(const int8_t *buf, int n, int part, int8_t *q0, float *s0,
                              int8_t *q1, float *s1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * 128) {
        int dest = (i >> 7) * 512 + part * 128 + (i & 127);
        uint4 v = reinterpret_cast<const uint4 *>(buf)[i];
        reinterpret_cast<uint4 *>(q0)[dest] = v;
        reinterpret_cast<uint4 *>(q1)[dest] = v;
    } else if (i < n * 132) {
        int off = i - n * 128;
        uint4 v = reinterpret_cast<const uint4 *>(buf + n * 2048)[off];
        reinterpret_cast<uint4 *>(s0)[part * n * 4 + off] = v;
        reinterpret_cast<uint4 *>(s1)[part * n * 4 + off] = v;
    }
}

void partialOutput(Matmul mm, MatrixView w, const B *input, int pitch, int rows, float *result);
__global__ void windowDot(MatrixView w, const B *input, float *result) {
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    input += blockIdx.y * (64 * 256);
    float dot = w.scale ? dotRow<true>(w, input, row) : dotRow<false>(w, input, row);
    if (!(threadIdx.x % 32))
        result[blockIdx.y * Hidden + row] = dot;
}
__global__ void localDownDot(MatrixView w, const B *input, float *result) {
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    input += blockIdx.y * w.k;
    float dot = dotRow<false>(w, input, row);
    if (!(threadIdx.x % 32))
        result[blockIdx.y * Hidden + row] = dot;
}
__global__ void activatePanel(const B *gate, const B *up, B *dst, int pitch, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i / width * pitch + i % width] = silu(f(gate[i]), f(up[i]), false);
}
// Only the last 64 of the 256 query channels participate in RoPE.
// The first 192 are consumed by the local MLA key projection.
__global__ void copyRotary(const B *src, int pitch, B *dst, int heads) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = i / (heads * 8), h = (i / 8) % heads, col = 192 + 8 * (i % 8);
    *reinterpret_cast<Vec *>(dst + (row * 32 + h) * 256 + col) = vec(src + (row * pitch + h) * 256 + col);
}
// For long chunks, send each rank's own rows once to each other rank.
// A root gather followed by three full broadcasts saturates one PCIe link.
__global__ void exchangeRows(Partition p, const B *local, PeerRows peers) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = i / (p.width / 8), col = i % (p.width / 8);
    int j = row * (Width / 8) + p.col / 8 + col;
    peers.store(j, reinterpret_cast<const Vec *>(local)[j]);
}
struct Rank {
    int device;
    cudaStream_t stream{}, upload{};
    cudaEvent_t ready{}, uploaded{};
    void enableImport() {
        GPU(cudaStreamCreateWithFlags(&upload, cudaStreamNonBlocking));
        GPU(cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming));
    }
    Task *packets{};
    NvScale *nv = nullptr;
    Placement *slots = nullptr;
    int *pos = nullptr;
    B *mid{}, *out{};
    size_t outBytes = 0;
    Grouped group{};
    Matmul mm{};
    bool pair = false, direct = false;
    Workspace memory;
    void init(int id, size_t n, int mb, int parts) {
        device = id;
        GPU(cudaSetDevice(id));
        direct = tryPeerAccess(id, 0);
        if (!direct) {
            int mapped = 0, uva = 0;
            GPU(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, id));
            GPU(cudaDeviceGetAttribute(&uva, cudaDevAttrUnifiedAddressing, id));
            require(mapped && uva, "TP/EP needs peer access or mapped host memory with UVA");
        }
        GPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        GPU(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        memory.init(id, mb);
        packets = alloc<Task>(n);
        constexpr int slidingInputs = Hidden + 1024 + 512 + 576;
        size_t rows = Routes * Width;
        if (parts)
            rows = std::max(rows, size_t(slidingInputs + (64 / parts) * (512 + 448) + 64));
        size_t verify = std::min(n, size_t(MaxVerifyRows)) * (Routes + (parts != 0)) * Width;
        mid = alloc<B>(std::max(n * rows, verify));
        // Outside expert phases, mid holds projection inputs. The packed
        // sliding output uses a 64-head stride and can overlap the GEMM
        // scratch after unpacking. Only TP2 needs more than one panel.
        size_t panel = n * Routes * Width;
        size_t stage = parts == 2 ? n * 2 * 64 * 256 : 0;
        size_t outElems = std::max(stage, panel + (parts ? Matmul::ScratchElements / parts : 0));
        out = alloc<B>(outElems);
        outBytes = outElems * sizeof(B);
        if (parts) {
            mm.stream = stream;
            mm.scratch = out + panel;
            GPU(cublasCreate(&mm.handle));
            GPU(cublasSetMathMode(mm.handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
            GPU(cublasSetStream(mm.handle, stream));
            mm.workspace = alloc<Byte>(Matmul::BlasBytes);
            GPU(cublasSetWorkspace(mm.handle, mm.workspace, Matmul::BlasBytes));
            mm.configure(id, false, false);
            pair = initSliding(id, 64 / parts);
        }
        group = {alloc<int>(n * Experts), alloc<Tile>(Experts + n * Routes / 8), alloc<int>(Grouped::Counts)};
        GPU(cudaSetDevice(0));
    }
    Rank() = default;
    Rank(const Rank &) = delete;
    ~Rank() {
        cudaSetDevice(device);
        if (stream)
            cudaStreamSynchronize(stream);
        if (mm.handle)
            cublasDestroy(mm.handle);
        if (upload) {
            cudaStreamSynchronize(upload);
            cudaStreamDestroy(upload);
        }
        if (uploaded)
            cudaEventDestroy(uploaded);
        if (ready)
            cudaEventDestroy(ready);
        if (stream)
            cudaStreamDestroy(stream);
        cudaSetDevice(0);
    }
    template <class T> T *alloc(size_t n) { return memory.allocate<T>(n); }
};

// Each incoming flag has exactly one remote writer. No peer atomic
// read-modify-write is required. Only the receiver polls its own memory.
template <bool Send = true, bool Wait = true, bool RootOnly = false>
__global__ void rendezvous(const __grid_constant__ StripeLink link, int rank, unsigned ticket,
                           const void *weight = nullptr) {
    if (blockIdx.x) {
        prefetchTile(weight, 1);
        return;
    }
    int peer = threadIdx.x;
    if (RootOnly && peer)
        return;
    if (peer >= 4 || peer == rank || !link.inbox[peer])
        return;
    if constexpr (Send)
        link.arrive(rank, peer, ticket);
    if constexpr (!Wait)
        return;
    link.inbox[rank]->wait(peer, ticket);
}
struct NextProjection {
    const Layer *layer = nullptr;
    MatrixView TensorShard::*field = nullptr;
};
struct SlidingPlan {
    bool publish = false;
    bool localOutput = false;
    bool projectRing = false;
    bool compactPe = false;
    bool overlapInput = false;
    bool earlyGate = false;
    unsigned inputTicket = 0;
};
// In a partial topology the source snapshot precedes remote work, and only
// missing stripes are copied back after ready. Keep the two directions
// separate: workers may still be reading while others publish results.
// Both buffers have stable addresses for the lifetime of captured graphs.
struct HostRelay {
    B *input = nullptr, *output = nullptr;
    int first = 0, last = 0;
    ImageSpan *image = nullptr;
    size_t inputBytes = 0, outputBytes = 0;
    template <class Pool> void init(Pool &pool, size_t rows, int expandedHeads) {
        inputBytes = rows * Routes * Width * sizeof(B);
        // Expert packets and the optional NVFP4 scale table share a snapshot.
        static_assert(sizeof(Task) + Experts * sizeof(NvScale) <= Routes * Width * sizeof(B));
        // Distributed sliding attention returns only gated outputs. The
        // largest unpartitioned Q/gate/KV result then has 32 global heads.
        outputBytes = expandedHeads ? std::max(rows * expandedHeads * (256 + 256 + 448) * sizeof(B),
                                               size_t(MaxVerifyRows) * Vocab * sizeof(float)) : inputBytes;
        input = pool.template allocate<B>((inputBytes + outputBytes) / sizeof(B), true);
        output = input + inputBytes / sizeof(B);
    }
    template <class T> const T *stage(cudaStream_t s, const T *src, size_t count, size_t &offset) const {
        size_t bytes = count * sizeof(T);
        offset = (offset + 15) & ~size_t(15);
        require(offset + bytes <= inputBytes, "TP relay input exceeds workspace");
        auto dst = reinterpret_cast<T *>(reinterpret_cast<Byte *>(input) + offset);
        GPU(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, s));
        offset += bytes;
        return dst;
    }
    Broadcast snapshot(cudaStream_t s, Broadcast a, int n, bool hiddenReady = false) const {
        if (!input)
            return a;
        require(a.source == Broadcast::Root && !a.task, "TP relay needs a root broadcast");
        size_t offset = 0;
        if (hiddenReady) {
            offset = size_t(n) * Hidden * sizeof(B);
            a.x = input;
        } else if (a.pitch && n >= 32) {
            // MLA imports only the heads owned by the indirect workers.
            // Preserve the original pitch for importInputs.
            int col = first * a.width, width = (last - first + 1) * a.width;
            size_t stride = a.pitch * sizeof(B);
            offset = n * stride;
            require(col + width <= a.pitch && offset <= inputBytes, "TP relay stripe exceeds workspace");
            GPU(cudaMemcpy2DAsync(input + col, stride, a.x + col, stride, width * sizeof(B), n,
                                  cudaMemcpyDeviceToHost, s));
            a.x = input;
        } else
            a.x = stage(s, a.x, size_t(n) * (a.pitch ? a.pitch : a.width), offset);
        if (a.q)
            a.q = stage(s, a.q, n * 1024, offset);
        if (a.k)
            a.k = stage(s, a.k, n * 512, offset);
        if (a.window.base) {
            a.window.kva = stage(s, a.window.kva, n * (a.window.compactPe ? 64 : 576), offset);
            a.window.base = stage(s, a.window.base - 2, 3, offset) + 2;
            a.window.sink = stage(s, a.window.sink, 64, offset);
            if (a.window.slots)
                a.window.slots = stage(s, a.window.slots, n, offset);
        }
        return a;
    }
    template <class T> void collect(cudaStream_t s, T *dst, int n, int pitch, int col, int width,
                                    size_t offset = 0) const {
        if (!width)
            return;
        size_t stride = pitch * sizeof(T);
        require(col >= 0 && col + width <= pitch && offset * sizeof(T) + n * stride <= outputBytes,
                "TP relay output exceeds workspace");
        GPU(cudaMemcpy2DAsync(dst + col, stride, reinterpret_cast<T *>(output) + offset + col, stride,
                              width * sizeof(T), n, cudaMemcpyHostToDevice, s));
    }
};
struct Stripes {
    StripeLink link;
    unsigned ticket = 0;
    std::vector<std::unique_ptr<Rank>> ranks;
    cudaEvent_t signal{};
    cudaStream_t upload{};
    cudaEvent_t stagedReady{};
    bool duplex = false, pair = false, mesh = false;
    // Optional bidirectional pairs. Never assume an ordering of CUDA devices.
    int mate[4]{-1, -1, -1, -1};
    bool mappedResults = false;
    HostRelay relay;
    bool relaying() const { return relay.input != nullptr; }
    bool twoPairs() const {
        return mate[0] == 1 && mate[2] == 3 && !ranks[1]->direct && !ranks[2]->direct;
    }
    bool localSum(const Layer &l, int n) const {
        return l.localExperts && l.resident == Experts && n >= 32 && twoPairs();
    }
    bool exchangeWindow(int n, bool fast) const {
        return fast && n >= 32 && (mesh || relaying());
    }
    template <class T> T *target(T *dst, int rank, size_t offset = 0) const {
        return rank && !ranks[rank - 1]->direct ? reinterpret_cast<T *>(relay.output) + offset : dst;
    }
    template <class T> void collect(cudaStream_t s, T *dst, int n, int pitch, size_t offset = 0) const {
        if (!relay.output)
            return;
        int width = pitch / int(ranks.size() + 1);
        for (auto &r : ranks)
            if (!r->direct)
                relay.collect(s, dst, n, pitch, r->device * width, width, offset);
    }
    B *localQuery(int rank, int n) const {
        return ranks[rank - 1]->mid + n * (Hidden + 1024);
    }
    void rotary(cudaStream_t stream, int n, int rank, B *q) const {
        int heads = 32 / int(ranks.size() + 1);
        auto transfer = [&](const B *src, int pitch, B *dst) {
            copyRotary<<<n * heads / 8, 64, 0, stream>>>(src, pitch, dst, heads);
        };
        if (rank)
            transfer(localQuery(rank, n), heads, target(q, rank) + rank * heads * 256);
        else
            for (auto &r : ranks)
                if (!r->direct) {
                    int off = r->device * heads * 256;
                    transfer(relay.output + off, 32, q + off);
                }
    }
    int expertBlocks = 0;
    bool imma = false;
    bool coldPrefetched = false;
    B *hiddenStage = nullptr;
    bool hiddenPerRow = false;
    bool overlapQkImma = false;
    static constexpr size_t MaxPrefetch = 8 << 20;
    size_t prefetchBudget = MaxPrefetch;
    // Only captured TP handshakes have slack to hide independent reads.
    // Stay within the local shard's payload (excluding scales and tails)
    // and reserve at least half the smallest L2 for live activations.
    int prefetchBlocks(MatrixView w, int threads, int rows = 1, size_t limit = MaxPrefetch) const {
        if (!ticket || !w.w)
            return 0;
        size_t elements = size_t(w.n) * w.k;
        // The compact BF16 payload stores 12 bits per element.
        size_t bytes = w.scale ? elements : w.tails ? elements * 3 / 2 : elements * sizeof(B);
        return int(std::min({bytes, limit, prefetchBudget}) / (threads * WeightLine * rows));
    }
    bool enableMesh(int size) {
        for (int i = 0; i < size; ++i)
            for (int j = 1; j < size; ++j) {
                if (i == j)
                    continue;
                GPU(cudaSetDevice(i));
                bool ok = tryPeerAccess(i, j);
                GPU(cudaSetDevice(0));
                if (!ok)
                    return false;
            }
        return true;
    }
    void findPairs(int size) {
        for (int a = 0; a < size; ++a) {
            if (mate[a] >= 0)
                continue;
            for (int b = a + 1; b < size; ++b) {
                if (mate[b] >= 0)
                    continue;
                GPU(cudaSetDevice(a));
                bool ok = tryPeerAccess(a, b);
                GPU(cudaSetDevice(b));
                ok = ok && tryPeerAccess(b, a);
                GPU(cudaSetDevice(0));
                if (ok) {
                    mate[a] = b;
                    mate[b] = a;
                    break;
                }
            }
        }
    }
    PeerRows peers(int rank, B *root) const {
        PeerRows rows;
        int i = 0;
        if (rank)
            rows.dst[i++] = root;
        for (auto &r : ranks)
            if (r->device != rank)
                rows.dst[i++] = r->mid;
        return rows;
    }
    PeerRows workerRows(B *Rank::*buffer, int offset = 0) const {
        PeerRows rows;
        if (mesh)
            for (size_t i = 0; i < ranks.size(); ++i)
                rows.dst[i] = (ranks[i].get()->*buffer) + offset;
        return rows;
    }
    PeerRows outputs(int offset = 0) const { return workerRows(&Rank::out, offset); }
    PeerTasks routePeers() const {
        PeerTasks p;
        for (size_t i = 0; i < ranks.size(); ++i)
            p.packets[i] = ranks[i]->packets;
        return p;
    }
    AttentionPeers attentionPeers(const B *x) const {
        AttentionPeers p;
        p.hidden = x;
        p.rows = workerRows(&Rank::mid);
        for (size_t i = 0; i < ranks.size(); ++i)
            p.state[i] = reinterpret_cast<SlidingState *>(ranks[i]->packets);
        return p;
    }
    template <class Pool> void init(int size, int n, int mb, bool tensor, Pool &pool, bool split = false) {
        for (int id = 1; id < size; ++id)
            ranks.emplace_back(std::make_unique<Rank>())->init(id, n, mb, tensor ? size : 0);
        GPU(cudaEventCreateWithFlags(&signal, cudaEventDisableTiming));
        unsigned indirect = 0;
        for (auto &r : ranks)
            if (!r->direct) {
                if (!indirect)
                    relay.first = r->device;
                relay.last = r->device;
                indirect |= 1u << r->device;
            }
        if (indirect) {
            relay.init(pool, n, tensor ? (split ? 32 : 64) : 0);
            GPU(cudaStreamCreateWithFlags(&upload, cudaStreamNonBlocking));
            GPU(cudaEventCreateWithFlags(&stagedReady, cudaEventDisableTiming));
            fprintf(stderr, "TP host_relay_mask=0x%x pinned_mib=%.2f\n", indirect,
                    (relay.inputBytes + relay.outputBytes) / 1048576.);
        }
        duplex = size == 2 && !relaying() && tryPeerAccess(0, 1);
        if (tensor) {
            if (relaying() && split && size <= 4)
                findPairs(size);
            if (twoPairs()) {
                for (auto &r : ranks) {
                    GPU(cudaSetDevice(r->device));
                    r->enableImport();
                }
                GPU(cudaSetDevice(0));
            }
            pair = initSliding(0, 64 / size);
            mesh = size == 2 ? duplex : !relaying() && enableMesh(size);
            mappedResults = true;
            // Bound a cooperative launch by the least capacious rank.
            // A single unsupported GPU keeps the ordinary two launches.
            if (mesh && size == 4)
                expertBlocks = INT_MAX;
            for (int id = 0; id < size; ++id) {
                if (expertBlocks) {
                    int coop = 0, sm = 0, blocks = 0;
                    GPU(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, id));
                    if (coop) {
                        GPU(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, id));
                        GPU(cudaSetDevice(id));
                        GPU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, expertGrid, 512, 0));
                        GPU(cudaSetDevice(0));
                    }
                    expertBlocks = std::min(expertBlocks, blocks * sm);
                }
                int mapped = 0;
                GPU(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, id));
                mappedResults &= mapped != 0;
                int l2 = 0;
                GPU(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, id));
                prefetchBudget = std::min(prefetchBudget, size_t(l2) / 2);
            }
        }
    }
    void graphStorage(Workspace &root) {
        link.inbox[0] = root.allocate<StripeFlags>(1);
        for (auto &r : ranks) {
            GPU(cudaSetDevice(r->device));
            link.inbox[r->device] = r->alloc<StripeFlags>(1);
        }
        GPU(cudaSetDevice(0));
    }
    void join(cudaStream_t stream) {
        for (auto &r : ranks) {
            GPU(cudaSetDevice(r->device));
            if (ticket)
                rendezvous<true, false><<<1, 32, 0, r->stream>>>(link, r->device, ticket);
            GPU(cudaEventRecord(r->ready, r->stream));
        }
        GPU(cudaSetDevice(0));
        for (auto &r : ranks)
            GPU(cudaStreamWaitEvent(stream, r->ready));
    }
    // Called with one FP32 panel per rank, before the worker streams
    // re-use mid. Each GPU in the remote pair sends half of their sum.
    // Stage BF16 results locally for a single device-to-host transfer.
    void finishPairs(cudaStream_t stream, float *root, B *out, int rows, int columns,
                     float *const *rankPartials = nullptr, void *stage0 = nullptr) {
        const int count = rows * columns;
        auto partial = [&](int i) -> float * {
            if (rankPartials)
                return rankPartials[i];
            return i ? reinterpret_cast<float *>(ranks[i - 1]->mid) : root;
        };
        int half = count / 2;
        bool compact = count >= 32 * Width;
        if (imma && rows >= 256 && (half % 256 == 0)) {
            int nGroups = half / 128;
            int g0 = nGroups / 2, g1 = nGroups - g0;
            int e0 = g0 * 128, e1 = g1 * 128;
            size_t sub0Bytes = size_t(e0) + size_t(g0) * sizeof(B);
            size_t sub1Bytes = size_t(e1) + size_t(g1) * sizeof(B);
            size_t sub0Stride = (sub0Bytes + 255) & ~size_t(255);
            size_t pktBytes = sub0Stride + ((sub1Bytes + 255) & ~size_t(255));
            auto *hostBase = reinterpret_cast<Byte *>(relay.output);
            // Capture original compute-done events before either remote rank overwrites ready.
            for (int id : {2, 3}) {
                auto &r = *ranks[id - 1];
                GPU(cudaSetDevice(id));
                GPU(cudaStreamWaitEvent(r.stream, ranks[mate[id] - 1]->ready));
            }
            // 2-stage pipeline on remote pair: overlap sub-packet 0 D2H with sub-packet 1 pairSum.
            for (int id : {2, 3}) {
                auto &r = *ranks[id - 1];
                GPU(cudaSetDevice(id));
                int off = (id - 2) * half;
                auto *locBase = reinterpret_cast<Byte *>(r.out);
                Byte *hPkt = hostBase + (id - 2) * pktBytes;
                pairSumInt8G128<<<(g0 + 15) / 16, 256, 0, r.stream>>>(
                    partial(id) + off, partial(mate[id]) + off,
                    reinterpret_cast<int8_t *>(locBase), reinterpret_cast<B *>(locBase + e0), g0);
                GPU(cudaEventRecord(r.ready, r.stream));
                GPU(cudaStreamWaitEvent(r.upload, r.ready));
                GPU(cudaMemcpyAsync(hPkt, locBase, sub0Bytes, cudaMemcpyDeviceToHost, r.upload));
                GPU(cudaEventRecord(r.uploaded, r.upload));
                pairSumInt8G128<<<(g1 + 15) / 16, 256, 0, r.stream>>>(
                    partial(id) + off + e0, partial(mate[id]) + off + e0,
                    reinterpret_cast<int8_t *>(locBase + sub0Stride),
                    reinterpret_cast<B *>(locBase + sub0Stride + e1), g1);
                GPU(cudaMemcpyAsync(hPkt + sub0Stride, locBase + sub0Stride, sub1Bytes,
                                    cudaMemcpyDeviceToHost, r.stream));
                GPU(cudaEventRecord(r.ready, r.stream));
            }
            // Near pair pre-sums partial(0) + partial(1) on disjoint halves immediately
            // while remote pair is still running compute/pairSum/D2H.
            GPU(cudaSetDevice(0));
            auto &peer = *ranks.front();
            GPU(cudaEventRecord(signal, stream));
            GPU(cudaStreamWaitEvent(stream, peer.ready));
            preSumFloat<<<(half / 4 + 255) / 256, 256, 0, stream>>>(partial(0), partial(1), half);
            GPU(cudaSetDevice(1));
            GPU(cudaStreamWaitEvent(peer.stream, signal));
            preSumFloat<<<(half / 4 + 255) / 256, 256, 0, peer.stream>>>(partial(1) + half, partial(0) + half, half);
            // Pipeline receive + local finishAdd for sub-packet 0 & sub-packet 1 on GPU 0 and GPU 1.
            GPU(cudaSetDevice(0));
            auto recv0 = [&](cudaEvent_t ev, size_t hOff, int elemOff, int gCnt, int eCnt) {
                GPU(cudaStreamWaitEvent(stream, ev));
                size_t bytes = size_t(eCnt) + size_t(gCnt) * sizeof(B);
                const Byte *src = hostBase + hOff;
                if (stage0) {
                    Byte *dstLoc = static_cast<Byte *>(stage0) + hOff;
                    GPU(cudaMemcpyAsync(dstLoc, src, bytes, cudaMemcpyHostToDevice, stream));
                    src = dstLoc;
                }
                finishAddInt8G128<<<(gCnt + 15) / 16, 256, 0, stream>>>(
                    partial(0) + elemOff, reinterpret_cast<const int8_t *>(src),
                    reinterpret_cast<const B *>(src + eCnt), out + elemOff, gCnt);
            };
            recv0(ranks[1]->uploaded, 0, 0, g0, e0);
            recv0(ranks[1]->ready, sub0Stride, e0, g1, e1);
            GPU(cudaSetDevice(1));
            auto recv1 = [&](cudaEvent_t ev, size_t hOff, int elemOff, int gCnt, int eCnt) {
                GPU(cudaStreamWaitEvent(peer.stream, ev));
                size_t bytes = size_t(eCnt) + size_t(gCnt) * sizeof(B);
                Byte *dstLoc = reinterpret_cast<Byte *>(peer.out) + hOff;
                GPU(cudaMemcpyAsync(dstLoc, hostBase + pktBytes + hOff, bytes, cudaMemcpyHostToDevice, peer.stream));
                finishAddInt8G128<<<(gCnt + 15) / 16, 256, 0, peer.stream>>>(
                    partial(1) + half + elemOff, reinterpret_cast<const int8_t *>(dstLoc),
                    reinterpret_cast<const B *>(dstLoc + eCnt), out + half + elemOff, gCnt);
            };
            recv1(ranks[2]->uploaded, 0, 0, g0, e0);
            recv1(ranks[2]->ready, sub0Stride, e0, g1, e1);
            GPU(cudaEventRecord(peer.ready, peer.stream));
            GPU(cudaSetDevice(0));
            GPU(cudaStreamWaitEvent(stream, peer.ready));
            return;
        }
        if (compact) {
            int nVec = half / 8;
            int v0 = nVec / 2, v1 = nVec - v0;
            int e0 = v0 * 8, e1 = v1 * 8;
            for (int id : {2, 3}) {
                auto &r = *ranks[id - 1];
                GPU(cudaSetDevice(id));
                GPU(cudaStreamWaitEvent(r.stream, ranks[mate[id] - 1]->ready));
            }
            for (int id : {2, 3}) {
                auto &r = *ranks[id - 1];
                GPU(cudaSetDevice(id));
                int off = (id - 2) * half;
                pairSumBF16<<<(v0 + 255) / 256, 256, 0, r.stream>>>(
                    partial(id) + off, partial(mate[id]) + off, r.out, v0);
                GPU(cudaEventRecord(r.ready, r.stream));
                GPU(cudaStreamWaitEvent(r.upload, r.ready));
                GPU(cudaMemcpyAsync(relay.output + off, r.out, size_t(e0) * sizeof(B),
                                    cudaMemcpyDeviceToHost, r.upload));
                GPU(cudaEventRecord(r.uploaded, r.upload));
                pairSumBF16<<<(v1 + 255) / 256, 256, 0, r.stream>>>(
                    partial(id) + off + e0, partial(mate[id]) + off + e0, r.out + e0, v1);
                GPU(cudaMemcpyAsync(relay.output + off + e0, r.out + e0, size_t(e1) * sizeof(B),
                                    cudaMemcpyDeviceToHost, r.stream));
                GPU(cudaEventRecord(r.ready, r.stream));
            }
            GPU(cudaSetDevice(0));
            auto &peer = *ranks.front();
            GPU(cudaEventRecord(signal, stream));
            GPU(cudaStreamWaitEvent(stream, peer.ready));
            preSumFloat<<<(half / 4 + 255) / 256, 256, 0, stream>>>(partial(0), partial(1), half);
            GPU(cudaSetDevice(1));
            GPU(cudaStreamWaitEvent(peer.stream, signal));
            preSumFloat<<<(half / 4 + 255) / 256, 256, 0, peer.stream>>>(partial(1) + half, partial(0) + half, half);
            GPU(cudaSetDevice(0));
            auto recvB0 = [&](cudaEvent_t ev, int elemOff, int vCnt, int eCnt) {
                GPU(cudaStreamWaitEvent(stream, ev));
                const B *rem = relay.output + elemOff;
                if (stage0) {
                    B *dstLoc = static_cast<B *>(stage0) + elemOff;
                    GPU(cudaMemcpyAsync(dstLoc, rem, size_t(eCnt) * sizeof(B), cudaMemcpyHostToDevice, stream));
                    rem = dstLoc;
                }
                finishAddBF16<<<(vCnt + 255) / 256, 256, 0, stream>>>(
                    partial(0) + elemOff, rem, out + elemOff, vCnt);
            };
            recvB0(ranks[1]->uploaded, 0, v0, e0);
            recvB0(ranks[1]->ready, e0, v1, e1);
            GPU(cudaSetDevice(1));
            auto recvB1 = [&](cudaEvent_t ev, int elemOff, int vCnt, int eCnt) {
                GPU(cudaStreamWaitEvent(peer.stream, ev));
                B *dstLoc = peer.out + elemOff;
                GPU(cudaMemcpyAsync(dstLoc, relay.output + half + elemOff, size_t(eCnt) * sizeof(B),
                                    cudaMemcpyHostToDevice, peer.stream));
                finishAddBF16<<<(vCnt + 255) / 256, 256, 0, peer.stream>>>(
                    partial(1) + half + elemOff, dstLoc, out + half + elemOff, vCnt);
            };
            recvB1(ranks[2]->uploaded, 0, v0, e0);
            recvB1(ranks[2]->ready, e0, v1, e1);
            GPU(cudaEventRecord(peer.ready, peer.stream));
            GPU(cudaSetDevice(0));
            GPU(cudaStreamWaitEvent(stream, peer.ready));
            return;
        }
        auto remote = reinterpret_cast<float *>(relay.output);
        for (int id : {2, 3}) {
            auto &r = *ranks[id - 1];
            GPU(cudaSetDevice(id));
            GPU(cudaStreamWaitEvent(r.stream, ranks[mate[id] - 1]->ready));
            int off = (id - 2) * half;
            pairSum<<<half / 256, 256, 0, r.stream>>>(partial(id) + off, partial(mate[id]) + off,
                                                      remote + off);
        }
        for (int id : {2, 3}) {
            GPU(cudaSetDevice(id));
            GPU(cudaEventRecord(ranks[id - 1]->ready, ranks[id - 1]->stream));
        }
        GPU(cudaSetDevice(0));
        for (auto &r : ranks)
            GPU(cudaStreamWaitEvent(stream, r->ready));
        finishSum<<<count / 256, 256, 0, stream>>>(partial(0), partial(1), remote, out);
    }
    void beginGraph(cudaStream_t stream) {
        GPU(cudaEventRecord(signal, stream));
        GPU(cudaMemsetAsync(link.inbox[0], 0, sizeof(StripeFlags), stream));
        for (auto &r : ranks) {
            GPU(cudaSetDevice(r->device));
            GPU(cudaStreamWaitEvent(r->stream, signal));
            GPU(cudaMemsetAsync(link.inbox[r->device], 0, sizeof(StripeFlags), r->stream));
        }
        join(stream);
        GPU(cudaEventRecord(signal, stream));
        for (auto &r : ranks) {
            GPU(cudaSetDevice(r->device));
            GPU(cudaStreamWaitEvent(r->stream, signal));
        }
        GPU(cudaSetDevice(0));
        ticket = 1;
    }
    ~Stripes() {
        if (upload)
            cudaStreamDestroy(upload);
        if (stagedReady)
            cudaEventDestroy(stagedReady);
        if (signal)
            cudaEventDestroy(signal);
    }
    // Copy the hidden rows while Q and KV are still being projected.
    // Near pair (0,1) exports halves concurrently over two PCIe links;
    // remote pair (2,3) imports halves concurrently and forwards over NVLink.
    void publishHidden(cudaStream_t stream, const B *x, int n, B *stage0 = nullptr, bool perRowDirect = false) {
        hiddenStage = stage0;
        hiddenPerRow = false;
        size_t half = size_t(n) * (Hidden / 2);
        GPU(cudaEventRecord(signal, stream));
        GPU(cudaStreamWaitEvent(upload, signal));
        auto &near = *ranks.front();
        if (perRowDirect && imma && near.upload && stage0 && n >= 256 && (n % 2 == 0)) {
            // Sliding PerRow INT8 direct-to-r.out: GPU 0 quantizes x ONCE into (xq, xs),
            // GPU 0+1 split D2H, GPU 2+3 split H2D+P2P directly into r.out, and GPU 1 keeps
            // the full (xq, xs) in near.out so GPU 1/2/3 all launch w.gate with reuseAct=true.
            hiddenPerRow = true;
            size_t xqBytes = (size_t(n) * Hidden + 255) & ~size_t(255);
            int halfRows = n / 2, remRows = n - halfRows;
            size_t halfQ = size_t(halfRows) * Hidden, remQ = size_t(remRows) * Hidden;
            size_t halfS = size_t(halfRows) * sizeof(float), remS = size_t(remRows) * sizeof(float);
            auto *loc0 = reinterpret_cast<Byte *>(stage0);
            auto *hostQ = reinterpret_cast<Byte *>(relay.input);
            auto *hostS = hostQ + xqBytes;
            Matmul{upload}.quantizePerRow(x, n, Hidden, loc0);
            GPU(cudaEventRecord(signal, upload));
            GPU(cudaMemcpyAsync(hostQ, loc0, halfQ, cudaMemcpyDeviceToHost, upload));
            GPU(cudaMemcpyAsync(hostS, loc0 + xqBytes, halfS, cudaMemcpyDeviceToHost, upload));
            GPU(cudaEventRecord(stagedReady, upload));

            GPU(cudaSetDevice(near.device));
            GPU(cudaStreamWaitEvent(near.upload, signal));
            auto *nOut = reinterpret_cast<Byte *>(near.out);
            GPU(cudaMemcpyAsync(nOut + halfQ, loc0 + halfQ, remQ, cudaMemcpyDeviceToDevice, near.upload));
            GPU(cudaMemcpyAsync(nOut + xqBytes + halfS, loc0 + xqBytes + halfS, remS,
                                cudaMemcpyDeviceToDevice, near.upload));
            GPU(cudaMemcpyAsync(hostQ + halfQ, nOut + halfQ, remQ, cudaMemcpyDeviceToHost, near.upload));
            GPU(cudaMemcpyAsync(hostS + halfS, nOut + xqBytes + halfS, remS, cudaMemcpyDeviceToHost, near.upload));
            GPU(cudaEventRecord(near.uploaded, near.upload));

            for (int id : {2, 3}) {
                auto &r = *ranks[id - 1];
                auto &m = *ranks[mate[id] - 1];
                GPU(cudaSetDevice(id));
                GPU(cudaStreamWaitEvent(r.stream, (id == 3) ? near.uploaded : stagedReady));
                size_t qOff = (id == 2) ? 0 : halfQ, qCnt = (id == 2) ? halfQ : remQ;
                size_t sOff = (id == 2) ? 0 : halfS, sCnt = (id == 2) ? halfS : remS;
                auto *rOut = reinterpret_cast<Byte *>(r.out);
                auto *mOut = reinterpret_cast<Byte *>(m.out);
                GPU(cudaMemcpyAsync(rOut + qOff, hostQ + qOff, qCnt, cudaMemcpyHostToDevice, r.stream));
                GPU(cudaMemcpyAsync(rOut + xqBytes + sOff, hostS + sOff, sCnt, cudaMemcpyHostToDevice, r.stream));
                GPU(cudaMemcpyAsync(mOut + qOff, rOut + qOff, qCnt, cudaMemcpyDeviceToDevice, r.stream));
                GPU(cudaMemcpyAsync(mOut + xqBytes + sOff, rOut + xqBytes + sOff, sCnt,
                                    cudaMemcpyDeviceToDevice, r.stream));
                GPU(cudaEventRecord(r.ready, r.stream));
            }
            for (int id : {2, 3}) {
                GPU(cudaSetDevice(id));
                GPU(cudaStreamWaitEvent(ranks[id - 1]->stream, ranks[mate[id] - 1]->ready));
            }
            // GPU 3 already captured near.uploaded above; finish GPU 1's first half P2P now.
            GPU(cudaSetDevice(near.device));
            GPU(cudaMemcpyAsync(nOut, loc0, halfQ, cudaMemcpyDeviceToDevice, near.upload));
            GPU(cudaMemcpyAsync(nOut + xqBytes, loc0 + xqBytes, halfS, cudaMemcpyDeviceToDevice, near.upload));
            GPU(cudaEventRecord(near.uploaded, near.upload));
            GPU(cudaStreamWaitEvent(near.stream, near.uploaded));
            GPU(cudaSetDevice(0));
            return;
        }
        if (imma && n >= 256 && near.upload && (half % 128 == 0)) {
            int nGroups = int(half / 128);
            size_t qBytes = half;
            size_t sBytes = size_t(nGroups) * sizeof(B);
            size_t pktBytes = (qBytes + sBytes + 255) & ~size_t(255);
            auto *hostBase = reinterpret_cast<Byte *>(relay.input);
            if (stage0) {
                auto *loc0 = reinterpret_cast<Byte *>(stage0);
                auto *loc1 = loc0 + pktBytes;
                // Quantize both halves on the root so the peer can copy its
                // packed input without reading the full activation tensor.
                quantizeBfInt8G128<<<(nGroups + 15) / 16, 256, 0, upload>>>(
                    x, reinterpret_cast<int8_t *>(loc0), reinterpret_cast<B *>(loc0 + qBytes), nGroups);
                quantizeBfInt8G128<<<(nGroups + 15) / 16, 256, 0, upload>>>(
                    x + half, reinterpret_cast<int8_t *>(loc1), reinterpret_cast<B *>(loc1 + qBytes), nGroups);
                GPU(cudaEventRecord(signal, upload));
                GPU(cudaMemcpyAsync(hostBase, loc0, qBytes + sBytes, cudaMemcpyDeviceToHost, upload));
                GPU(cudaEventRecord(stagedReady, upload));
                GPU(cudaSetDevice(near.device));
                GPU(cudaStreamWaitEvent(near.upload, signal));
                GPU(cudaMemcpyAsync(near.out, loc1, qBytes + sBytes, cudaMemcpyDeviceToDevice, near.upload));
                GPU(cudaMemcpyAsync(hostBase + pktBytes, near.out, qBytes + sBytes, cudaMemcpyDeviceToHost, near.upload));
            } else {
                quantizeBfInt8G128<<<(nGroups + 15) / 16, 256, 0, upload>>>(
                    x, reinterpret_cast<int8_t *>(hostBase), reinterpret_cast<B *>(hostBase + qBytes), nGroups);
                GPU(cudaEventRecord(stagedReady, upload));
                GPU(cudaSetDevice(near.device));
                GPU(cudaStreamWaitEvent(near.upload, signal));
                auto *locQ = reinterpret_cast<int8_t *>(near.out);
                auto *locS = reinterpret_cast<B *>(reinterpret_cast<Byte *>(near.out) + qBytes);
                quantizeBfInt8G128<<<(nGroups + 15) / 16, 256, 0, near.upload>>>(x + half, locQ, locS, nGroups);
                GPU(cudaMemcpyAsync(hostBase + pktBytes, near.out, qBytes + sBytes, cudaMemcpyDeviceToHost, near.upload));
            }
            GPU(cudaEventRecord(near.uploaded, near.upload));
            GPU(cudaStreamWaitEvent(near.stream, near.uploaded));
            for (int id : {2, 3}) {
                auto &r = *ranks[id - 1];
                GPU(cudaSetDevice(id));
                GPU(cudaStreamWaitEvent(r.stream, (id == 3) ? near.uploaded : stagedReady));
                size_t off = size_t(id - 2) * half;
                const Byte *pkt = hostBase + (id - 2) * pktBytes;
                GPU(cudaMemcpyAsync(r.out, pkt, qBytes + sBytes, cudaMemcpyHostToDevice, r.stream));
                const Byte *locPkt = reinterpret_cast<const Byte *>(r.out);
                deqBfInt8G128<<<(nGroups + 15) / 16, 256, 0, r.stream>>>(
                    reinterpret_cast<const int8_t *>(locPkt), reinterpret_cast<const B *>(locPkt + qBytes),
                    r.mid + off, nGroups, ranks[mate[id] - 1]->mid + off);
                GPU(cudaEventRecord(r.ready, r.stream));
            }
            for (int id : {2, 3}) {
                GPU(cudaSetDevice(id));
                GPU(cudaStreamWaitEvent(ranks[id - 1]->stream, ranks[mate[id] - 1]->ready));
            }
            GPU(cudaSetDevice(0));
            return;
        }
        if (near.upload) {
            GPU(cudaMemcpyAsync(relay.input, x, half * sizeof(B), cudaMemcpyDeviceToHost, upload));
            GPU(cudaEventRecord(stagedReady, upload));
            GPU(cudaSetDevice(near.device));
            GPU(cudaStreamWaitEvent(near.upload, signal));
            GPU(cudaMemcpyAsync(near.out, x + half, half * sizeof(B), cudaMemcpyDeviceToDevice, near.upload));
            GPU(cudaMemcpyAsync(relay.input + half, near.out, half * sizeof(B), cudaMemcpyDeviceToHost, near.upload));
            GPU(cudaEventRecord(near.uploaded, near.upload));
            GPU(cudaStreamWaitEvent(near.stream, near.uploaded));
        } else {
            GPU(cudaMemcpyAsync(relay.input, x, 2 * half * sizeof(B), cudaMemcpyDeviceToHost, upload));
            GPU(cudaEventRecord(stagedReady, upload));
        }
        for (int id : {2, 3}) {
            auto &r = *ranks[id - 1];
            GPU(cudaSetDevice(id));
            GPU(cudaStreamWaitEvent(r.stream, (id == 3 && near.upload) ? near.uploaded : stagedReady));
            size_t off = size_t(id - 2) * half;
            copyHalf<<<int(half / (64 * 8)), 64, 0, r.stream>>>(relay.input + off, r.mid + off,
                                                                ranks[mate[id] - 1]->mid + off);
            GPU(cudaEventRecord(r.ready, r.stream));
        }
        for (int id : {2, 3}) {
            GPU(cudaSetDevice(id));
            GPU(cudaStreamWaitEvent(ranks[id - 1]->stream, ranks[mate[id] - 1]->ready));
        }
        GPU(cudaSetDevice(0));
    }
    // Gate reads only the normalized hidden rows. Issue their relay
    // before the root's QA/KVA projection and keep the remote gate live
    // while the remaining sliding-window inputs cross the host bridge.
    void startWindowGate(Matmul root, const Layer &layer, int n) {
        GPU(cudaEventRecord(signal, root.stream));
        size_t bytes = size_t(n) * Hidden * sizeof(B);
        for (int id : {2, 3}) {
            auto &r = *ranks[id - 1];
            GPU(cudaSetDevice(id));
            GPU(cudaStreamWaitEvent(r.stream, signal));
            GPU(cudaMemcpyAsync(r.mid, relay.input, bytes, cudaMemcpyHostToDevice, r.stream));
            auto local = r.mm;
            local.verify = root.verify;
            local.imma = root.imma;
            local.partitions = root.partitions;
            B *gate = r.mid + n * (Hidden + 1024 + 512 + 576 + 16 * 256);
            local.run(n, {layer.tensors[id].gate, r.mid, gate});
        }
        GPU(cudaSetDevice(0));
    }
    // In a captured TP decode, each rank has one ordered stream. A
    // single handshake both finishes the preceding phase and starts the
    // next. Set chain only when another handshake or ProjectionReady
    // precedes the first consumer. Other paths join with CUDA events.
    // With Fused, the operation handles its own handshake on each rank.
    enum class Phase { All, Fused, PairReduce };
    template <class Fn>
    void parallel(Matmul root, int n, Broadcast a, Fn fn, bool chain = false, Phase phase = Phase::All,
                  NextProjection next = {}) {
        root.partitions = int(ranks.size()) + 1;
        // The source is read-only through the join. Direct peers and the
        // root can start their projections while the host copy is in flight.
        bool shortWindow = root.imma && root.verify && twoPairs() && n <= MaxVerifyRows &&
                           phase == Phase::PairReduce && a.window.base;
        bool overlap = relaying() && (n >= 32 || shortWindow) && a.source == Broadcast::Root;
        if (overlap) {
            GPU(cudaEventRecord(signal, root.stream));
            GPU(cudaStreamWaitEvent(upload, signal));
        }
        bool hiddenReady = phase == Phase::PairReduce && (n >= 256 || a.window.earlyGate);
        bool overlapWindow = hiddenReady && a.window.base && a.window.compactPe && twoPairs() && !ticket;
        bool useHiddenPerRow = overlapWindow && hiddenPerRow;
        bool qkImma = overlapWindow && imma && hiddenStage && n >= 256;
        overlapQkImma = qkImma;
        Broadcast staged = a;
        if (useHiddenPerRow) {
            // The peer can start the gate projection from near.out while
            // near.upload transfers the query, key and position inputs.
            auto &near = *ranks.front();
            GPU(cudaSetDevice(near.device));
            GPU(cudaStreamWaitEvent(near.upload, signal));
            importWindowState<<<1, 64, 0, near.upload>>>(a.window, n, near.packets, near.device);
            GPU(cudaMemcpyAsync(near.mid + size_t(n) * Hidden, a.q, size_t(n) * 1024 * sizeof(B),
                                cudaMemcpyDeviceToDevice, near.upload));
            GPU(cudaMemcpyAsync(near.mid + size_t(n) * (Hidden + 1024), a.k, size_t(n) * 512 * sizeof(B),
                                cudaMemcpyDeviceToDevice, near.upload));
            GPU(cudaMemcpyAsync(near.mid + size_t(n) * (Hidden + 1024 + 512), a.window.kva,
                                size_t(n) * 64 * sizeof(B), cudaMemcpyDeviceToDevice, near.upload));
            GPU(cudaEventRecord(near.uploaded, near.upload));
            GPU(cudaSetDevice(0));
        }
        if (qkImma) {
            // Pack normalized queries and keys in groups of 128 for transfer.
            // Keep the positional component in BF16.
            size_t xHalf = size_t(n) * (Hidden / 2);
            size_t xPktBytes = (xHalf + (xHalf / 128) * sizeof(B) + 255) & ~size_t(255);
            Byte *locQK = reinterpret_cast<Byte *>(hiddenStage) + 2 * xPktBytes;
            size_t qaQ = size_t(n) * 1024, qaS = size_t(n) * 8 * sizeof(B);
            size_t qaPkt = (qaQ + qaS + 255) & ~size_t(255);
            size_t kQ = size_t(n) * 512, kS = size_t(n) * 4 * sizeof(B);
            size_t kPkt = (kQ + kS + 255) & ~size_t(255);
            size_t qkPkt = qaPkt + kPkt;
            quantizeBfInt8G128<<<(n * 8 + 15) / 16, 256, 0, upload>>>(
                a.q, reinterpret_cast<int8_t *>(locQK), reinterpret_cast<B *>(locQK + qaQ), n * 8);
            quantizeBfInt8G128<<<(n * 4 + 15) / 16, 256, 0, upload>>>(
                a.k, reinterpret_cast<int8_t *>(locQK + qaPkt), reinterpret_cast<B *>(locQK + qaPkt + kQ), n * 4);
            size_t offset = size_t(n) * Hidden * sizeof(B);
            Byte *hQK = reinterpret_cast<Byte *>(relay.input) + offset;
            GPU(cudaMemcpyAsync(hQK, locQK, qkPkt, cudaMemcpyDeviceToHost, upload));
            offset += qkPkt;
            staged.x = relay.input;
            staged.q = reinterpret_cast<const B *>(hQK);
            staged.window.kva = relay.stage(upload, a.window.kva, size_t(n) * 64, offset);
            staged.window.base = relay.stage(upload, a.window.base - 2, 3, offset) + 2;
            staged.window.sink = relay.stage(upload, a.window.sink, 64, offset);
            if (a.window.slots)
                staged.window.slots = relay.stage(upload, a.window.slots, n, offset);
            GPU(cudaEventRecord(stagedReady, upload));

            size_t kvOff = size_t(n) * (Hidden + 1024 + 512 + 576 + 16 * 512);
            size_t peOff = size_t(n) * (Hidden + 1024 + 512);
            size_t h0 = (qkPkt / 32) * 16, h1 = qkPkt - h0;
            size_t peBytes = size_t(n) * 64 * sizeof(B);
            for (int id : {2, 3}) {
                auto &r = *ranks[id - 1];
                auto &m = *ranks[mate[id] - 1];
                size_t off = (id == 2) ? 0 : h0;
                size_t cnt = (id == 2) ? h0 : h1;
                Byte *dstLocal = reinterpret_cast<Byte *>(r.mid + kvOff) + off;
                Byte *dstMate = reinterpret_cast<Byte *>(m.mid + kvOff) + off;
                GPU(cudaSetDevice(id));
                GPU(cudaStreamWaitEvent(r.upload, stagedReady));
                importWindowState<<<1, 64, 0, r.upload>>>(staged.window, n, r.packets, id);
                GPU(cudaMemcpyAsync(dstLocal, hQK + off, cnt, cudaMemcpyHostToDevice, r.upload));
                GPU(cudaMemcpyAsync(dstMate, dstLocal, cnt, cudaMemcpyDeviceToDevice, r.upload));
                if (id == 2) {
                    GPU(cudaMemcpyAsync(r.mid + peOff, staged.window.kva, peBytes, cudaMemcpyHostToDevice, r.upload));
                    GPU(cudaMemcpyAsync(m.mid + peOff, r.mid + peOff, peBytes, cudaMemcpyDeviceToDevice, r.upload));
                }
                GPU(cudaEventRecord(r.uploaded, r.upload));
            }
            GPU(cudaSetDevice(0));
        } else {
            staged = a.source == Broadcast::Root ? relay.snapshot(overlap ? upload : root.stream, a, n, hiddenReady) : a;
            if (overlap)
                GPU(cudaEventRecord(stagedReady, upload));
            else if (!ticket)
                GPU(cudaEventRecord(signal, root.stream));
            if (overlapWindow) {
                // Each remote rank imports half over PCIe and exchanges it
                // with its peer while the gate projection runs.
                size_t totalElems = size_t(n) * (1024 + 512 + 64);
                size_t e0 = (totalElems / 16) * 8;
                size_t e1 = totalElems - e0;
                const B *srcBase = staged.q; // q, k, pe are staged contiguously (16-byte aligned).
                for (int id : {2, 3}) {
                    auto &r = *ranks[id - 1];
                    auto &m = *ranks[mate[id] - 1];
                    size_t off = (id == 2) ? 0 : e0;
                    size_t cnt = (id == 2) ? e0 : e1;
                    B *dstLocal = r.mid + size_t(n) * Hidden + off;
                    B *dstMate = m.mid + size_t(n) * Hidden + off;
                    GPU(cudaSetDevice(id));
                    GPU(cudaStreamWaitEvent(r.upload, stagedReady));
                    importWindowState<<<1, 64, 0, r.upload>>>(staged.window, n, r.packets, id);
                    GPU(cudaMemcpyAsync(dstLocal, srcBase + off, cnt * sizeof(B), cudaMemcpyHostToDevice, r.upload));
                    GPU(cudaMemcpyAsync(dstMate, dstLocal, cnt * sizeof(B), cudaMemcpyDeviceToDevice, r.upload));
                    GPU(cudaEventRecord(r.uploaded, r.upload));
                }
                GPU(cudaSetDevice(0));
            }
        }
        for (auto &r : ranks) {
            GPU(cudaSetDevice(r->device));
            bool asyncRank = overlapWindow && (!r->direct || useHiddenPerRow);
            if (ticket) {
                if (phase == Phase::All)
                    sync(r->device, r->stream, next);
            } else if (!asyncRank)
                GPU(cudaStreamWaitEvent(r->stream, overlap && !r->direct ? stagedReady : signal));
            auto local = r->mm;
            local.verify = root.verify;
            local.imma = root.imma;
            local.partitions = root.partitions;
            local.transient = root.transient ? r->out : nullptr;
            B *input = a.source == Broadcast::Out ? r->out : r->mid;
            if (a.task) {
                static_assert(sizeof(Task) <= 256 * sizeof(Vec));
                importInputs<<<1, 256, 0, r->stream>>>(nullptr, a, 1, 0, r->packets, r->device);
            } else if (asyncRank) {
                // x is already resident (r->out for PerRow, r->mid otherwise); qa+k+pe arrive on r->upload.
            } else if (a.source == Broadcast::Root && (a.q || a.pitch || ticket || n == 1)) {
                int peWidth = a.window.kva ? (a.window.compactPe ? 64 : 576) : 0;
                int size = n * (a.width + (a.q ? 1024 : 0) + (a.k ? 512 : 0) + peWidth);
                int skip = hiddenReady && !r->direct ? n * Hidden : 0;
                importInputs<<<(size - skip + 2047) / 2048, 256, 0, r->stream>>>(
                    input, r->direct ? a : staged, n, size, r->packets, r->device, skip);
            } else if (a.source == Broadcast::Root) {
                if (!(hiddenReady && !r->direct))
                    GPU(cudaMemcpyAsync(r->mid, r->direct ? a.x : staged.x, size_t(n) * a.width * sizeof(B),
                                        r->direct ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, r->stream));
            }
            fn(local, r->device, input);
            GPU(cudaGetLastError());
            if (!ticket)
                GPU(cudaEventRecord(r->ready, r->stream));
        }
        GPU(cudaSetDevice(0));
        if (ticket) {
            if (phase == Phase::All)
                sync(0, root.stream, next);
            ++ticket;
        }
        fn(root, 0, a.x);
        hiddenPerRow = false;
        if (ticket) {
            // Workers acknowledge this stage at the start of their next
            // one. A coordinator-only consumer needs just the wait half.
            if (!chain)
                rendezvous<false><<<1, 32, 0, root.stream>>>(link, 0, ticket);
            return;
        }
        if (phase == Phase::PairReduce)
            return;
        for (auto &r : ranks)
            GPU(cudaStreamWaitEvent(root.stream, r->ready));
    }
    void sync(int rank, cudaStream_t stream, NextProjection next) const {
        // Rank zero already starts the attention gate in latentNormalize.
        MatrixView w;
        if (next.layer && (rank || next.field != &TensorShard::gate))
            w = next.layer->tensors[rank].*next.field;
        int extra = prefetchBlocks(w, 256);
        rendezvous<<<1 + extra, extra ? 256 : 32, 0, stream>>>(link, rank, ticket, w.w);
    }
    Op stripe(MatrixView w, int rank, const B *x, B *y) const {
        return {w, x, y + rank * w.n, int(ranks.size() + 1) * w.n};
    }
    template <class Fn> void nearPanels(Matmul mm, int n, Broadcast input, Fn fn) {
        auto &r = *ranks.front();
        auto peer = r.mm;
        peer.verify = mm.verify;
        peer.imma = mm.imma;
        peer.transient = mm.transient ? r.out : nullptr;
        peer.partitions = mm.partitions = 4;
        GPU(cudaEventRecord(signal, mm.stream));
        GPU(cudaSetDevice(1));
        GPU(cudaStreamWaitEvent(r.stream, signal));
        GPU(cudaMemcpyAsync(r.mid, input.x, size_t(n) * input.width * sizeof(B), cudaMemcpyDeviceToDevice, r.stream));
        if (input.q)
            GPU(cudaMemcpyAsync(r.mid + n * input.width, input.q, n * 1024 * sizeof(B), cudaMemcpyDeviceToDevice,
                                r.stream));
        fn(peer, 1, r.mid);
        fn(peer, 3, r.mid);
        GPU(cudaEventRecord(r.ready, r.stream));
        GPU(cudaSetDevice(0));
        fn(mm, 0, input.x);
        fn(mm, 2, input.x);
        GPU(cudaStreamWaitEvent(mm.stream, r.ready));
    }
    ProjectionReady project(Matmul mm, int n, const Layer &l, MatrixView TensorShard::*field,
                            const B *x, B *y, bool published = false) {
        if (l.pairedFFN && field == &TensorShard::routed) {
            mm.partitions = 1;
            mm.run(n, {l.out, x, y});
            return {};
        }
        Broadcast input{x, (l.tensors.front().*field).k};
        if (published && (mesh || (relaying() && n >= 32 && field == &TensorShard::out)))
            input.source = n <= MaxVerifyRows || field == &TensorShard::routed ? Broadcast::Out : Broadcast::Mid;
        bool fuseWait = ticket && field != &TensorShard::downProj;
        // All ranks already hold the input. Fold the all-peer barrier
        // into the projection only for the corresponding GEMV layouts.
        bool fp8 = field == &TensorShard::out && n >= 2 && l.tensors.front().out.scale &&
                   (ranks.size() == 3 || n == 2) && !mm.legacy;
        bool routed = field == &TensorShard::routed && !l.tensors.front().routed.scale;
        unsigned inputTicket = published && (fp8 || routed) && n <= MaxVerifyRows ? ticket : 0;
        parallel(mm, n, input, [&](Matmul &local, int rank, const B *src) {
            Op o = stripe(l.tensors[rank].*field, rank, src, target(y, rank));
            if (inputTicket) {
                int blocks = fp8 ? 0 : prefetchBlocks(o.mat, 256);
                projectPeer(local.stream, n, o, {link, rank, inputTicket, blocks});
            } else
                local.run(n, o);
        }, fuseWait, inputTicket ? Phase::Fused : Phase::All, {&l, field});
        collect(mm.stream, y, n, Hidden);
        return fuseWait ? ProjectionReady{link.inbox[0], ticket, unsigned(ranks.size())} : ProjectionReady{};
    }
    void windowOutput(Matmul local, MatrixView w, int n, int rank, B *att, B *root) {
        constexpr int pitch = 64 * 256;
        auto result = reinterpret_cast<float *>(rank ? ranks[rank - 1]->mid : root);
        if (rank)
            att = ranks[rank - 1]->out + (n >= 32 ? n * 16 * 512 : 0);
        if (n > 1 && n <= MaxVerifyRows && local.legacy && w.scale)
            return projectWindowRows(local.stream, w, att, result, n);
        if (n <= MaxVerifyRows)
            return windowDot<<<dim3(Hidden / 8, n), 256, 0, local.stream>>>(w, att, result);
        // Copy the strided local heads out of the packHalf work area.
        // In IMMA mode, quantizeActG128 handles strided pitch directly when workspace fits before att.
        size_t immaNeed = size_t(n) * w.k + size_t(w.k / 128) * n * sizeof(float) +
                          size_t(w.n) * w.k + size_t(w.k / 128) * w.n * sizeof(float) + 2048;
        bool skipCopy = rank && local.imma && local.transient && n >= 256 &&
                        size_t(n) * 16 * 512 * sizeof(B) >= immaNeed;
        bool packedAtt = rank && local.transient && n >= 256 && !skipCopy;
        if (packedAtt) {
            auto x = ranks[rank - 1]->mid + 2 * n * Hidden;
            GPU(cudaMemcpy2DAsync(x, w.k * sizeof(B), att, pitch * sizeof(B), w.k * sizeof(B), n,
                                  cudaMemcpyDeviceToDevice, local.stream));
            att = x;
        }
        local.partitions = 1;
        partialOutput(local, w, att, packedAtt ? w.k : pitch, n, result);
    }
    // The worker's output is still in local staging. Exchange each
    // contiguous stripe once, instead of serializing a full broadcast
    // from rank zero after gathering the sliding attention results.
    void exchangeHeads(Matmul mm, int n, B *att) {
        int heads = 64 / int(ranks.size() + 1);
        Broadcast local{att, 0};
        local.source = Broadcast::Mid;
        if (relaying()) {
            // O is split on output rows. Assemble its input on every rank
            // without a root gather. Each rank exports just its own heads.
            // A pair imports disjoint halves of the remote stripes and
            // forwards them over its local link, retaining exact BF16 values.
            auto panel = [&](int r) { return r ? ranks[r - 1]->mid : att; };
            auto send = [&](Matmul &part, const B *src, int owner, B *dst, B *peer) {
                int col = owner * heads * 256;
                PeerRows link;
                if (peer)
                    link.dst[0] = peer + col;
                sendHeads<<<dim3(heads / 8, n), 256, 0, part.stream>>>(
                    dst + col, src, link);
            };
            parallel(mm, n, local, [&](Matmul &part, int rank, const B *) {
                int col = rank * heads * 256;
                auto src = rank ? ranks[rank - 1]->out + n * heads * 512 : att;
                PeerRows link;
                link.dst[0] = relay.output + col;
                if (mate[rank] >= 0)
                    link.dst[1] = panel(mate[rank]) + col;
                sendHeads<<<dim3(heads / 8, n), 256, 0, part.stream>>>(
                    rank ? panel(rank) + col : nullptr, src, link);
            });
            parallel(mm, n, local, [&](Matmul &part, int rank, const B *) {
                int peer = mate[rank], remote = 0;
                for (int owner = 0; owner < part.partitions; ++owner) {
                    if (owner == rank || owner == peer)
                        continue;
                    if (peer >= 0 && (remote++ % 2) != (rank > peer))
                        continue;
                    send(part, relay.output + owner * heads * 256, owner, panel(rank),
                         peer >= 0 ? panel(peer) : nullptr);
                }
            });
            return;
        }
        parallel(mm, n, local, [&](Matmul &part, int rank, const B *) {
            int offset = rank * heads * 256;
            auto src = rank ? ranks[rank - 1]->out + n * heads * 512 : att;
            sendHeads<<<dim3(heads / 8, n), 256, 0, part.stream>>>(
                rank ? att + offset : nullptr, src, workerRows(&Rank::mid, offset));
        });
    }
    // Keep all shared panels on the direct neighbour as contiguous matrices.
    void sharedPeer(Matmul mm, const Layer &l, int n, const B *x, B *out, bool separate = false) {
        auto &r = *ranks.front();
        // During small EP verification mid/out hold the routed experts.
        // The unused GEMM scratch beyond out can hold all shared FFN rows.
        auto lane = separate ? r.upload : r.stream;
        auto src = separate ? r.mm.scratch : r.mid;
        GPU(cudaEventRecord(signal, mm.stream));
        GPU(cudaSetDevice(r.device));
        GPU(cudaStreamWaitEvent(lane, signal));
        auto local = r.mm;
        local.stream = lane;
        local.verify = mm.verify;
        local.imma = mm.imma;
        local.transient = (mm.transient || (mm.imma && n >= 256)) ? r.out : nullptr;
        local.partitions = 1;
        GPU(cudaMemcpyAsync(src, x, size_t(n) * Hidden * sizeof(B), cudaMemcpyDeviceToDevice, lane));
        B *gate = src + n * Hidden, *value = gate + n * Width;
        bool fused = n == 1 || (n <= 3 && !mm.verify);
        if (fused)
            sharedFFN<<<dim3(l.gate.n / 8, n), 256, 0, lane>>>(l.gate, l.up, src, gate, Width);
        else {
            local.run(n, {l.gate, src, gate}, {l.up, src, value});
            activate<<<n * Width / 256, 256, 0, lane>>>(gate, value, gate, n * Width);
        }
        local.run(n, {l.down, gate, out});
        if (separate)
            GPU(cudaEventRecord(r.uploaded, lane));
        else if (!l.localExperts)
            GPU(cudaEventRecord(r.ready, lane));
        GPU(cudaSetDevice(0));
        if (!l.localExperts)
            GPU(cudaStreamWaitEvent(mm.stream, r.ready));
    }
    void dense(Matmul mm, const Layer &l, int n, const B *x, B *gu, B *up, B *out, float *partial0 = nullptr) {
        if (l.pairedFFN)
            return sharedPeer(mm, l, n, x, out);
        bool fused = n == 1 || (n <= 3 && !mm.verify);
        if (l.localDown) {
            if (n >= 256 && twoPairs())
                publishHidden(mm.stream, x, n, out);
            Broadcast in{x, Hidden};
            parallel(mm, n, in, [&](Matmul &local, int rank, const B *src) {
                const auto &w = l.tensors[rank];
                int stripeWidth = w.gateProj.n;
                B *gbuf = rank ? ranks[rank - 1]->mid + 2 * n * Hidden : gu;
                B *ubuf = rank ? gbuf + n * stripeWidth : up;
                float *part = rank ? reinterpret_cast<float *>(ranks[rank - 1]->mid) : partial0;
                local.partitions = 1;
                if (fused) {
                    sharedFFN<<<dim3(stripeWidth / 8, n), 256, 0, local.stream>>>(
                        w.gateProj, w.upProj, src, gbuf, stripeWidth);
                    localDownDot<<<dim3(Hidden / 8, n), 256, 0, local.stream>>>(w.downProj, gbuf, part);
                } else {
                    local.run(n, {w.gateProj, src, gbuf}, {w.upProj, src, ubuf});
                    int count = n * stripeWidth;
                    activate<<<(count + 255) / 256, 256, 0, local.stream>>>(gbuf, ubuf, gbuf, count);
                    if (n <= MaxVerifyRows)
                        localDownDot<<<dim3(Hidden / 8, n), 256, 0, local.stream>>>(w.downProj, gbuf, part);
                    else
                        partialOutput(local, w.downProj, gbuf, stripeWidth, n, part);
                }
            }, false, Phase::PairReduce);
            finishPairs(mm.stream, partial0, out, n, Hidden, nullptr, gu);
            return;
        }
        int width = l.down.k;
        bool activateLocal = relaying() && mm.legacy && n >= 32 && width == Width && !l.tensors[0].gateProj.n;
        parallel(mm, n, {x, Hidden}, [&](Matmul &local, int rank, const B *src) {
            const auto &w = l.tensors[rank];
            if (!w.gateProj.n)
                return;
            int panel = width / local.partitions;
            int offset = l.gateOffset(rank);
            B *g = target(gu, rank), *u = target(up, rank, size_t(n) * width);
            if (activateLocal) {
                // Only the activated panel is needed on the coordinator.
                // The worker input occupies the first n * Hidden elements.
                int count = w.gateProj.n;
                auto gate = ranks[rank - 1]->mid + n * Hidden;
                auto value = gate + n * count;
                local.partitions = width / count;
                local.run(n, {w.gateProj, src, gate}, {w.upProj, src, value});
                activatePanel<<<n * count / 128, 128, 0, local.stream>>>(gate, value, g + offset, width, count);
                return;
            }
            Op gate{w.gateProj, src, g + offset, width};
            if (fused)
                sharedFFN<<<dim3(gate.mat.n / 8, n), 256, 0, local.stream>>>(gate.mat, w.upProj, src,
                                                                             gate.y, width);
            else if (local.legacy || local.verify || n <= 3 || w.gateProj.n == panel) {
                local.partitions = width / w.gateProj.n;
                local.run(n, gate, {w.upProj, src, u + offset, width});
            } else {
                // Retain the original cuBLAS reduction tree on both stripes.
                auto block = [&](MatrixView mat, B *dst, int row) {
                    mat.w = static_cast<const B *>(mat.w) + row * Hidden;
                    mat.n = panel;
                    return Op{mat, src, dst + offset + row, width};
                };
                for (int row : {0, panel})
                    local.run(n, block(w.gateProj, g, row), block(w.upProj, u, row));
            }
        }, fused);
        if (relay.output)
            for (auto &r : ranks) {
                if (r->direct)
                    continue;
                int col = l.gateOffset(r->device), count = l.tensors[r->device].gateProj.n;
                relay.collect(mm.stream, gu, n, width, col, count);
                if (!fused && !activateLocal)
                    relay.collect(mm.stream, up, n, width, col, count, size_t(n) * width);
            }
        if (!fused && !activateLocal)
            activate<<<(n * width + 255) / 256, 256, 0, mm.stream>>>(gu, up, gu, n * width);
        project(mm, n, l, &TensorShard::downProj, gu, out);
    }
    void vocabulary(Matmul mm, const Model &m, const B *x, int n, float *scores) {
        parallel(mm, n, {x, Hidden}, [&](Matmul &local, int rank, const B *src) {
            auto w = m.vocab[rank];
            auto dst = target(scores, rank) + rank * w.n;
            // An indirect rank would otherwise send eight-float stores
            // across PCIe for every vocabulary tile. Stage in the idle
            // expert buffer and let the copy engine drain its stripe.
            size_t pitch = size_t(Vocab) * sizeof(float);
            if (rank && !ranks[rank - 1]->direct && local.imma && n <= MaxVerifyRows &&
                n * pitch <= ranks[rank - 1]->outBytes) {
                auto tmp = reinterpret_cast<float *>(ranks[rank - 1]->out);
                projectHead(local.stream, w, src, n, tmp);
                GPU(cudaMemcpy2DAsync(dst, pitch, tmp, pitch, w.n * sizeof(float), n,
                                      cudaMemcpyDeviceToHost, local.stream));
            } else
                projectHead(local.stream, w, src, n, dst);
        });
        collect(mm.stream, scores, n, Vocab);
    }
    int windowSlots = 1;
    void slidingCache(Cache &c, int slots) {
        windowSlots = slots;
        for (auto &r : ranks) {
            GPU(cudaSetDevice(r->device));
            int heads = 64 / int(ranks.size() + 1);
            c.peer[r->device - 1] = r->memory.persistent<B>(size_t(c.capacity) * (heads * 448 + 64) * slots);
        }
        GPU(cudaSetDevice(0));
    }
    // Complete attention heads stay on their owner from Q/K/V expansion
    // through gating. Only the final BF16 vector crosses the peer link.
    template <int H>
    void sliding(Matmul &mm, int rank, int n, Attn w, Cache c, const int *base, const B *x, const B *qa,
                 const B *k, const B *kva, B *scratch, B *att, int rewind, bool pack, bool fast, int slot,
                 SlidingPlan plan) {
        bool paired = pair;
        auto sink = w.sink;
        B *stage = nullptr;
        if (rank) {
            auto &r = *ranks[rank - 1];
            auto state = reinterpret_cast<SlidingState *>(r.packets);
            base = state->control + 2;
            sink = state->sink;
            kva = k + n * 512;
            c.kv = c.peer[rank - 1];
            if (!r.direct)
                c.image = relay.image;
            c.pe = c.kv + size_t(c.capacity) * H * 448 * windowSlots;
            if (c.rows)
                c.rows = state->slots;
            else if (slot)
                c = c.slot(slot, H);
            scratch = r.mid + n * (Hidden + 1024 + 512 + 576);
            paired = r.pair;
            if (fast && n >= 32)
                stage = r.out + n * H * 512;
        }
        B *q = scratch, *gate = q + n * H * 256, *kv = gate + n * H * 256;
        B *keys = kv + n * H * 448;
        if (!plan.localOutput)
            att += rank * H * 256;
        auto s = mm.stream;
        if (n == 1 && !c.rows) {
            // latentNormalize has already stored the coordinator's position.
            int blocks = H * (512 + 448) / 8 + (rank != 0);
            const B *pos = rank ? kva : nullptr;
            if (w.qb.scale) {
                // The previous projection still needs each worker's ACK.
                // Keep its gate prefetch off the single-row compute path.
                if (rank && plan.inputTicket)
                    rendezvous<true, true, true><<<1 + prefetchBlocks(w.gate, 256), 256, 0, s>>>(
                        link, rank, plan.inputTicket, w.gate.w);
                expandQKV<true, true><<<blocks, 256, 0, s>>>(base, c, w, H, qa, k, x, q, gate, nullptr,
                                                           nullptr, 0, pos, link, rank ? 0 : plan.inputTicket);
            } else
                expandQKV<false, true><<<blocks, 256, 0, s>>>(base, c, w, H, qa, k, x, q, gate, nullptr,
                                                         nullptr, 0, pos);
        } else if (plan.projectRing) {
            StripeBarrier ready{};
            if (plan.inputTicket)
                ready = {link, rank, plan.inputTicket, rank ? prefetchBlocks(w.gate, 256) : 0};
            projectWindow(s, n, c, base, kva, {w.qb, qa, q}, {w.gate, x, gate}, w.kvb, k, ready);
        } else {
            if (plan.localOutput && n >= 256)
                mm.partitions = 1;
            if (plan.overlapInput && (rank >= 2 || (rank == 1 && hiddenPerRow))) {
                // x is already resident (in r->out if hiddenPerRow, r->mid otherwise); run gate GEMM
                // immediately while qa, k and pe arrive over r->upload (and NVLink peer exchange).
                if (hiddenPerRow && mm.transient) {
                    int mode = 0;
                    if (!mm.gemm({w.gate, x, gate}, n, true, &mode))
                        mm.run(n, {w.gate, x, gate});
                } else
                    mm.run(n, {w.gate, x, gate});
                if (rank == 1)
                    GPU(cudaStreamWaitEvent(s, ranks[0]->uploaded));
                else {
                    GPU(cudaStreamWaitEvent(s, ranks[rank - 1]->uploaded));
                    GPU(cudaStreamWaitEvent(s, ranks[mate[rank] - 1]->uploaded));
                    if (overlapQkImma) {
                        const Byte *locQK = reinterpret_cast<const Byte *>(kv);
                        size_t qaQ = size_t(n) * 1024, qaS = size_t(n) * 8 * sizeof(B);
                        size_t qaPkt = (qaQ + qaS + 255) & ~size_t(255);
                        size_t kQ = size_t(n) * 512;
                        deqBfInt8G128<<<(n * 8 + 15) / 16, 256, 0, s>>>(
                            reinterpret_cast<const int8_t *>(locQK), reinterpret_cast<const B *>(locQK + qaQ),
                            const_cast<B *>(qa), n * 8);
                        deqBfInt8G128<<<(n * 4 + 15) / 16, 256, 0, s>>>(
                            reinterpret_cast<const int8_t *>(locQK + qaPkt),
                            reinterpret_cast<const B *>(locQK + qaPkt + kQ), const_cast<B *>(k), n * 4);
                    }
                }
                mm.run(n, {w.qb, qa, q}, {w.kvb, k, kv});
            } else if (plan.earlyGate && rank >= 2) {
                mm.run(n, {w.qb, qa, q}, {w.kvb, k, kv});
            } else {
                mm.run(n, {w.qb, qa, q}, {w.gate, x, gate}, {w.kvb, k, kv});
            }
            if (n > rewind || (fast && n >= 32)) {
                if (n > rewind)
                    launchSliding(s, c, base, n, q, kva, kv, keys, gate, sink, stage ? stage : att, paired,
                                  pack ? mm.transient : nullptr, H, plan.compactPe);
                else {
                    packKV<<<dim3(H, n), 64, 0, s>>>(c, kv, kva, q, base, H, 0, true);
                    launchTiled(s, c, base, H, true, n, q, gate, sink, stage ? stage : att, nullptr, true);
                }
                if (stage && !exchangeWindow(n, fast))
                    sendHeads<<<dim3(H / 8, n), 256, 0, s>>>(att, stage);
                return;
            }
            packKV<<<dim3(H, n), 64, 0, s>>>(c, kv, kva, q, base, H, 0, true);
        }
        PeerRows dest = plan.publish ? outputs(rank * H * 256) : PeerRows{};
        if (n >= 2 && n <= MaxVerifyRows && mm.legacy && !c.rows)
            attendWindow<<<dim3((n + 1) / 2, H), 512, 0, s>>>(base, c, n, q, gate, sink, att);
        else if (n <= 2)
            attend<H, false, false, 32, false, true><<<dim3(H, n), 1024, 0, s>>>(
                base, c, q, gate, sink, nullptr, att, dest);
        else
            attend<H, false, false, 8, false, true><<<dim3(H, n), 256, 0, s>>>(base, c, q, gate, sink, nullptr, att, dest);
    }
    template <class Post>
    void decode(Matmul mm, const Layer &l, int n, const B *x, Task *task, B *mid, B *routed, B *shared,
                float *scores, int *counter, Post post) {
        auto packet = [&](int rank) { return rank ? ranks[rank - 1]->packets : task; };
        auto destinations = workerRows(&Rank::mid);
        Broadcast input{x, Hidden};
        if (mesh)
            input.source = Broadcast::Out;
        // The attention residual already acquired every worker's output.
        // Only the coordinator has to release the normalized hidden rows.
        unsigned normalized = ticket;
        parallel(mm, n, input, [&](Matmul &local, int rank, const B *src) {
            if (!rank) {
                routerIn<<<dim3((Experts + Width) / 8, n), 256, 0, mm.stream>>>(
                    l.router, l.in, x, scores, task, {}, {}, nullptr, counter, l.bias, l.map, l.counts,
                    nullptr, mesh ? routePeers() : PeerTasks{}, link, normalized);
                post();
                return;
            }
            const auto &w = l.tensors[rank];
            int tiles = w.gateProj.n / 8;
            int extra = ranks.size() == 3
                            ? std::min(tiles, prefetchBlocks(w.gateProj, 256, n, prefetchBudget / 2)) : 0;
            tensorShared<<<dim3(tiles + extra, n), 256, 0, local.stream>>>(
                w.gateProj, w.upProj, src, l.gateOffset(rank), mid, destinations,
                link, rank, normalized, l.resident != 0);
        }, true, Phase::Fused);
        Broadcast hidden{x, 0};
        if (mesh)
            hidden.source = Broadcast::Out;
        else
            hidden.task = task;
        // Shared W1 consumes out, routed W1 writes mid. Only the
        // coordinator's route packet is a dependency between them.
        unsigned routedReady = ticket;
        // Only fully resident stripes can reduce all 16 routes locally.
        // Placement may still leave an individual rank without a stripe.
        const bool wide = ticket && l.resident == Experts && !mm.legacy;
        if (wide && expertBlocks) {
            parallel(mm, n, hidden, [&](Matmul &local, int rank, const B *) {
                auto &shard = l.ranks[rank];
                auto down = l.tensors[rank].downProj;
                StripeBarrier ready{link, rank, routedReady + 1, prefetchBlocks(down, 512)};
                MoeGrid grid{shard, down, packet(rank), mid, rank ? ranks[rank - 1]->mid : mid, routed,
                             shared, destinations, outputs(), ready, n};
                void *args[] = {&grid};
                GPU(cudaLaunchCooperativeKernel(expertGrid, expertBlocks, 512, args, 0, local.stream));
            }, true, Phase::Fused);
            ++ticket; // The grid also consumed the W2 phase.
            return;
        }
        if (l.resident)
            parallel(mm, n, hidden, [&](Matmul &local, int rank, const B *) {
                auto &shard = l.ranks[rank];
                if (wide && n >= 2 && shard.part.end)
                    tensorGate<true><<<dim3(shard.part.width / 16, Routes, n), 256, 0, local.stream>>>(
                        shard, packet(rank), mid, destinations, link, rank ? 0 : routedReady);
                else if (shard.part.end)
                    tensorGate<<<dim3(shard.part.width / 8, Routes, n), 256, 0, local.stream>>>(
                        shard, packet(rank), mid, destinations, link, rank ? 0 : routedReady);
                else if (!rank && routedReady)
                    rendezvous<true, false><<<1, 32, 0, local.stream>>>(link, 0, routedReady);
            }, true, Phase::Fused);
        Broadcast activated{mid, (Routes + 1) * Width};
        if (mesh)
            activated.source = Broadcast::Mid;
        unsigned gateTicket = wide && ranks.size() == 3 ? ticket : 0;
        parallel(mm, n, activated, [&](Matmul &local, int rank, const B *src) {
            auto down = l.tensors[rank].downProj;
            auto &shard = l.ranks[rank];
            int blocks = (shard.part.end ? shard.part.width : 0) + down.n / Routes;
            StripeBarrier ready{};
            if (gateTicket)
                ready = {link, rank, gateTicket, prefetchBlocks(down, Routes * 32, n)};
            if (wide && n >= 2) {
                int tiles = shard.part.width / 4 + down.n / Routes;
                tensorDown<false, 4><<<dim3(tiles, n), Routes * 32, 0, local.stream>>>(
                    shard, down, packet(rank), src, routed, shared, rank * down.n, outputs(), ready);
            } else if (wide) {
                int tiles = shard.part.width / 2 + down.n / Routes;
                tensorDown<false, 2><<<dim3(tiles + ready.blocks, n), Routes * 32, 0, local.stream>>>(
                    shard, down, packet(rank), src, routed, shared, rank * down.n, outputs(), ready);
            } else if (l.resident == Experts)
                tensorDown<<<dim3(blocks, n), Routes * 32, 0, local.stream>>>(
                    shard, down, packet(rank), src, routed, shared, rank * down.n, outputs());
            else
                tensorDown<true><<<blocks, Routes * 32, 0, local.stream>>>(
                    shard, down, packet(rank), src, routed, shared, rank * down.n);
        }, l.resident == Experts, gateTicket ? Phase::Fused : Phase::All, {&l, &TensorShard::downProj});
    }
    template <bool Gate, Format F>
    void work(cudaStream_t stream, const Shard &shard, Grouped group, Task *tasks, B *mid, B *out, int n,
              bool grouped, PeerRows send, float *partial = nullptr) {
        auto p = shard.part;
        if (p.begin >= p.end)
            return;
        if (grouped) {
            if constexpr (F == Format::NVFP4 || F == Format::GGUF)
                group.quantizedPhase(stream, n, p, shard.weights, tasks, mid, out, Gate);
            else
                group.shard(stream, n, shard, tasks, mid, out, Gate, F == Format::Int4, &send, partial);
        } else {
            if constexpr (F == Format::Int4) {
                if (imma && n * Routes <= RouteRows && p.width == Width && p.end - p.begin < Experts) {
                    if constexpr (Gate)
                        compactLocalRoutes<<<1, RouteRows, 0, stream>>>(tasks, p, n, group.slots);
                    // Size the graph grid for a uniform router. Loop over excess
                    // entries on skewed layers, including all-local batches.
                    int blocks = std::min(n * Routes, (n * Routes * (p.end - p.begin) + Experts - 1) / Experts + 1);
                    dim3 grid(Width / (Gate ? 4 : 8) * LocalWays, (blocks + LocalWays - 1) / LocalWays);
                    localExpertRows<Gate><<<grid, 128, 0, stream>>>(
                        shard.weights, p, tasks, group.slots, mid, out);
                    return;
                }
            }
            dim3 grid(p.width / 8, Routes, n);
            if constexpr (Gate)
                expertGate<F, true>
                    <<<grid, 256, 0, stream>>>(shard.weights, p.end, tasks, mid, {}, nullptr, nullptr, p);
            else
                expertDown<F, true><<<grid, 256, 0, stream>>>(shard.weights, p.end, tasks, mid, out, p);
        }
    }
    static Expert makeColdExpert(Byte *base, int count) {
        auto gu = base;
        auto down = gu + size_t(count) * Matrix;
        auto guScale = reinterpret_cast<const B *>(down + size_t(count) * (Matrix / 2));
        auto downScale = guScale + size_t(count) * 2 * Width * Groups;
        return {gu, down, guScale, downScale};
    }
    static void dmaColdExperts(const Layer &l, cudaStream_t us, Byte *dst, int b0, int count) {
        auto e = makeColdExpert(dst, count);
        int off = b0 - l.resident;
        GPU(cudaMemcpyAsync(const_cast<void *>(e.gu),
                            static_cast<const Byte *>(l.cold.gu) + size_t(off) * Matrix,
                            size_t(count) * Matrix, cudaMemcpyHostToDevice, us));
        GPU(cudaMemcpyAsync(const_cast<void *>(e.down),
                            static_cast<const Byte *>(l.cold.down) + size_t(off) * (Matrix / 2),
                            size_t(count) * (Matrix / 2), cudaMemcpyHostToDevice, us));
        GPU(cudaMemcpyAsync(const_cast<B *>(e.guScale),
                            l.cold.guScale + size_t(off) * 2 * Width * Groups,
                            size_t(count) * 2 * Width * Groups * sizeof(B), cudaMemcpyHostToDevice, us));
        GPU(cudaMemcpyAsync(const_cast<B *>(e.downScale),
                            l.cold.downScale + size_t(off) * Width * Groups,
                            size_t(count) * Width * Groups * sizeof(B), cudaMemcpyHostToDevice, us));
    }
    void planColdSplit(const Layer &l, const size_t prefCap[4], int coldBegin[4], int coldEnd[4],
                       int prefCount[4]) const {
        const size_t expStride = expertBytes(Format::Int4);
        int rem = Experts - l.resident;
        int counts[4]{}, maxPref[4]{};
        for (int id = 0; id < 4; ++id)
            maxPref[id] = int(prefCap[id] / expStride);
        // Cap the prefetch credit to avoid assigning the root more experts
        // than it can transfer during attention.
        int assigned = 0;
        for (int id : {2, 3, 0, 1}) {
            int hideMax = int(((id == 0 ? 115ul : 108ul) << 20) / expStride);
            int cap = std::min(maxPref[id], hideMax);
            counts[id] = std::min(rem - assigned, cap);
            assigned += counts[id];
        }
        int left = rem - assigned;
        const int order[4] = {0, 2, 3, 1};
        for (int i = 0; i < 4 && left > 0; ++i) {
            int add = (left + (3 - i)) / (4 - i);
            counts[order[i]] += add;
            left -= add;
        }
        int cur = l.resident;
        for (int id = 0; id < 4; ++id) {
            prefCount[id] = std::min(counts[id], maxPref[id]);
            coldBegin[id] = cur;
            cur += counts[id];
            coldEnd[id] = cur;
        }
    }
    // Prefetch first wave of Layer 41 cold experts during Layer 41 Global MLA attention.
    // GPU 2 & 3 use full r.out; in IMMA mode GPU 0 (cpuOut+33M) & GPU 1 (r.out+33M) also prefetch.
    void prefetchColdPair(const Layer &l, int n, cudaStream_t stream, cudaStream_t rootUpload,
                          cudaEvent_t rootUploaded, B *coldBuf0, size_t coldCap0) {
        if (!twoPairs() || !l.pairedFFN || !l.localExperts || l.resident >= Experts)
            return;
        const size_t guard = 33ul << 20;
        const bool nearPref = imma && n >= 256 && coldCap0 > guard &&
                              ranks[0]->outBytes > size_t(n) * Width * sizeof(float) + guard;
        size_t prefCap[4]{nearPref ? coldCap0 - guard : 0, 0, 0, 0};
        for (int id = 1; id < 4; ++id) {
            size_t avail = ranks[id - 1]->outBytes - size_t(n) * Width * sizeof(float);
            prefCap[id] = (id == 1) ? (nearPref ? avail - guard : 0) : avail;
        }
        int coldBegin[4]{}, coldEnd[4]{}, prefCount[4]{};
        planColdSplit(l, prefCap, coldBegin, coldEnd, prefCount);
        if (prefCount[0] > 0) {
            GPU(cudaEventRecord(signal, stream));
            GPU(cudaStreamWaitEvent(rootUpload, signal));
            dmaColdExperts(l, rootUpload, reinterpret_cast<Byte *>(coldBuf0) + guard, coldBegin[0], prefCount[0]);
            GPU(cudaEventRecord(rootUploaded, rootUpload));
        }
        for (int id : {1, 2, 3}) {
            if (prefCount[id] <= 0)
                continue;
            auto &r = *ranks[id - 1];
            GPU(cudaSetDevice(id));
            GPU(cudaStreamWaitEvent(r.upload, r.ready));
            Byte *dst = reinterpret_cast<Byte *>(r.out) + (id == 1 ? guard : 0);
            dmaColdExperts(l, r.upload, dst, coldBegin[id], prefCount[id]);
            if (id == 1)
                GPU(cudaEventRecord(r.uploaded, r.upload));
        }
        GPU(cudaSetDevice(0));
        coldPrefetched = true;
    }
    // Broadcast routes to both pairs and overlap expert computation with
    // transfers of pinned weights for partially resident layers.
    void runLocalInt4Pairs(cudaStream_t stream, cudaStream_t rootUpload, cudaEvent_t rootUploaded,
                           const Layer &l, Grouped group, Task *tasks, B *mid, B *gpuOut, B *coldBuf0,
                           size_t coldCap0, B *routed, int n, bool streamCold) {
        const size_t taskBytes = size_t(n) * sizeof(Task);
        const size_t taskVecs = taskBytes / sizeof(Vec);
        const size_t halfVecs = taskVecs / 2;
        const bool useImma = imma && n >= 256;
        const size_t compactBytes = size_t(n) * sizeof(CompactTask);
        const size_t partBytes = (size_t(n) * Width * sizeof(float) + 255) & ~size_t(255);
        const size_t compactStride = (compactBytes + 255) & ~size_t(255);
        const size_t panelBytes = size_t(n) * Routes * Width * sizeof(B);
        // Prefer fixed-order W2 reduction when all ranks have space for the
        // per-route output panels and no cold weights need staging.
        bool detW2 = !streamCold && (coldCap0 >= partBytes + compactStride + size_t(n) * Width * sizeof(B));
        for (int id = 1; id < 4 && detW2; ++id)
            detW2 &= (ranks[id - 1]->outBytes >= panelBytes + size_t(n) * Width * sizeof(float));
        auto *locCompact = reinterpret_cast<CompactTask *>(
            reinterpret_cast<Byte *>(detW2 ? coldBuf0 : gpuOut) + partBytes);
        const bool hadPrefetch = coldPrefetched;
        coldPrefetched = false;
        float *partials[4];
        partials[0] = reinterpret_cast<float *>(detW2 ? coldBuf0 : gpuOut);
        for (int id = 1; id < 4; ++id) {
            auto &r = *ranks[id - 1];
            partials[id] = reinterpret_cast<float *>(
                reinterpret_cast<Byte *>(r.out) + r.outBytes - size_t(n) * Width * sizeof(float));
        }
        if (useImma)
            packCompactTasks<<<(n * Groups + 15) / 16, 256, 0, stream>>>(tasks, locCompact, n);
        GPU(cudaEventRecord(signal, stream));
        // Stage tasks on async upload stream so GPU 0 and GPU 1 start immediately.
        GPU(cudaStreamWaitEvent(upload, signal));
        if (useImma) {
            // The remote pair consumes the compact task layout directly.
            GPU(cudaMemcpyAsync(relay.input, locCompact, compactBytes, cudaMemcpyDeviceToHost, upload));
            GPU(cudaEventRecord(stagedReady, upload));
            auto *hostPkt = reinterpret_cast<const CompactTask *>(relay.input);
            int halfRows = n / 2;
            for (int id : {2, 3}) {
                auto &r = *ranks[id - 1];
                auto &m = *ranks[mate[id] - 1];
                int r0 = (id == 2) ? 0 : halfRows;
                int rc = (id == 2) ? halfRows : (n - halfRows);
                auto *dstLocal = reinterpret_cast<CompactTask *>(r.packets) + r0;
                auto *dstMate = reinterpret_cast<CompactTask *>(m.packets) + r0;
                GPU(cudaSetDevice(id));
                GPU(cudaStreamWaitEvent(r.upload, stagedReady));
                GPU(cudaMemcpyAsync(dstLocal, hostPkt + r0, size_t(rc) * sizeof(CompactTask),
                                    cudaMemcpyHostToDevice, r.upload));
                GPU(cudaMemcpyAsync(dstMate, dstLocal, size_t(rc) * sizeof(CompactTask),
                                    cudaMemcpyDeviceToDevice, r.upload));
                GPU(cudaEventRecord(r.uploaded, r.upload));
            }
        } else {
            GPU(cudaMemcpyAsync(relay.input, tasks, taskBytes, cudaMemcpyDeviceToHost, upload));
            GPU(cudaEventRecord(stagedReady, upload));
            // Launch split-half H2D + NVLink exchange for GPU 2 and GPU 3 on their upload streams.
            if (n >= 256) {
                for (int id : {2, 3}) {
                    auto &r = *ranks[id - 1];
                    auto &m = *ranks[mate[id] - 1];
                    GPU(cudaSetDevice(id));
                    GPU(cudaStreamWaitEvent(r.upload, stagedReady));
                    size_t off = size_t(id - 2) * halfVecs;
                    copyVecPair<<<(halfVecs + 255) / 256, 256, 0, r.upload>>>(
                        reinterpret_cast<const Vec *>(relay.input) + off,
                        reinterpret_cast<Vec *>(r.packets) + off,
                        reinterpret_cast<Vec *>(m.packets) + off, halfVecs);
                    GPU(cudaEventRecord(r.uploaded, r.upload));
                }
            }
        }
        // Divide cold experts across the 4 GPUs if streaming tail layer.
        int coldBegin[4]{}, coldEnd[4]{}, prefCount[4]{};
        size_t coldCap[4]{coldCap0, 0, 0, 0};
        const size_t guard = 33ul << 20;
        const bool nearPref = hadPrefetch && useImma && coldCap0 > guard &&
                              ranks[0]->outBytes > size_t(n) * Width * sizeof(float) + guard;
        size_t prefCap[4]{nearPref ? coldCap0 - guard : 0, 0, 0, 0};
        size_t prefOff[4]{nearPref ? guard : 0, nearPref ? guard : 0, 0, 0};
        Byte *coldBuf[4]{reinterpret_cast<Byte *>(coldBuf0), nullptr, nullptr, nullptr};
        for (int id = 1; id < 4; ++id) {
            coldBuf[id] = reinterpret_cast<Byte *>(ranks[id - 1]->out);
            coldCap[id] = ranks[id - 1]->outBytes - size_t(n) * Width * sizeof(float);
            prefCap[id] = (id == 1) ? (nearPref ? coldCap[id] - guard : 0) : coldCap[id];
        }
        const size_t expStride = expertBytes(Format::Int4);
        if (streamCold && l.resident < Experts)
            planColdSplit(l, prefCap, coldBegin, coldEnd, prefCount);
        auto runShard = [&](cudaStream_t cs, Grouped grp, const Shard &sh, const void *pkts, B *localMid,
                            B *w2Out, float *part) {
            if (useImma) {
                auto *cp = static_cast<const CompactTask *>(pkts);
                grp.shardImma(cs, n, sh, cp, localMid, nullptr, true);
                if (w2Out) {
                    grp.shardImma(cs, n, sh, cp, localMid, w2Out, false, nullptr);
                    sumRoutesFast<<<n, Width / 8, 0, cs>>>(sh.part, cp, w2Out, part);
                } else
                    grp.shardImma(cs, n, sh, cp, localMid, nullptr, false, part);
            } else {
                auto *tp = static_cast<const Task *>(pkts);
                grp.shard(cs, n, sh, tp, localMid, nullptr, true, true);
                if (w2Out) {
                    grp.shard(cs, n, sh, tp, localMid, w2Out, false, true, nullptr, nullptr);
                    sumRoutesFast<<<n, Width / 8, 0, cs>>>(sh.part, tp, w2Out, part);
                } else
                    grp.shard(cs, n, sh, tp, localMid, nullptr, false, true, nullptr, part);
            }
        };
        auto runRank = [&](int id, cudaStream_t cs, cudaStream_t us, cudaEvent_t uev, Grouped grp,
                           const void *pkts, B *localMid) {
            if (!detW2)
                GPU(cudaMemsetAsync(partials[id], 0, size_t(n) * Width * sizeof(float), cs));
            int cCount = coldEnd[id] - coldBegin[id];
            int maxWave = cCount ? int(coldCap[id] / expStride) : 0;
            bool preloaded = hadPrefetch && prefCount[id] > 0;
            int firstWave = preloaded ? prefCount[id] : (cCount ? std::min(cCount, maxWave) : 0);
            if (firstWave && !preloaded) {
                GPU(cudaEventRecord(id ? ranks[id - 1]->ready : signal, cs));
                GPU(cudaStreamWaitEvent(us, id ? ranks[id - 1]->ready : signal));
                dmaColdExperts(l, us, coldBuf[id], coldBegin[id], firstWave);
                GPU(cudaEventRecord(uev, us));
            }
            const auto &resShard = l.ranks[id];
            B *w2Out = detW2 ? (id ? ranks[id - 1]->out : gpuOut) : nullptr;
            if (resShard.part.begin < resShard.part.end)
                runShard(cs, grp, resShard, pkts, localMid, w2Out, partials[id]);
            else if (detW2)
                GPU(cudaMemsetAsync(partials[id], 0, size_t(n) * Width * sizeof(float), cs));
            int pos = coldBegin[id];
            for (int w = 0; pos < coldEnd[id]; ++w) {
                int cnt = (w == 0) ? firstWave : std::min(coldEnd[id] - pos, maxWave);
                Byte *waveBuf = (w == 0 && preloaded) ? (coldBuf[id] + prefOff[id]) : coldBuf[id];
                if (w > 0) {
                    GPU(cudaEventRecord(id ? ranks[id - 1]->ready : signal, cs));
                    GPU(cudaStreamWaitEvent(us, id ? ranks[id - 1]->ready : signal));
                    dmaColdExperts(l, us, waveBuf, pos, cnt);
                    GPU(cudaEventRecord(uev, us));
                }
                if (w > 0 || !preloaded || id < 2)
                    GPU(cudaStreamWaitEvent(cs, uev));
                Shard coldShard{{pos, pos + cnt, 0, Width}, makeColdExpert(waveBuf, cnt)};
                runShard(cs, grp, coldShard, pkts, localMid, nullptr, partials[id]);
                pos += cnt;
            }
        };
        // Ensure remote pair streams capture the tasks-uploaded events before
        // runRank reuses r->upload / r->uploaded for cold expert DMA waves.
        for (auto &r : ranks) {
            int id = r->device;
            GPU(cudaSetDevice(id));
            if (r->direct) {
                GPU(cudaStreamWaitEvent(r->stream, signal));
                GPU(cudaMemcpyAsync(r->packets,
                                    useImma ? static_cast<const void *>(locCompact) : static_cast<const void *>(tasks),
                                    useImma ? compactBytes : taskBytes, cudaMemcpyDeviceToDevice, r->stream));
            } else if (n >= 256) {
                GPU(cudaStreamWaitEvent(r->stream, r->uploaded));
                GPU(cudaStreamWaitEvent(r->stream, ranks[mate[id] - 1]->uploaded));
            } else {
                GPU(cudaStreamWaitEvent(r->stream, stagedReady));
                GPU(cudaMemcpyAsync(r->packets, relay.input, taskBytes, cudaMemcpyHostToDevice, r->stream));
            }
        }
        for (auto &r : ranks) {
            int id = r->device;
            GPU(cudaSetDevice(id));
            runRank(id, r->stream, r->upload, r->uploaded, r->group, r->packets, r->mid);
            GPU(cudaEventRecord(r->ready, r->stream));
            GPU(cudaGetLastError());
        }
        GPU(cudaSetDevice(0));
        runRank(0, stream, rootUpload, rootUploaded, group,
                useImma ? static_cast<const void *>(locCompact) : static_cast<const void *>(tasks), mid);
        void *finishStage0 = detW2 ? static_cast<void *>(reinterpret_cast<Byte *>(coldBuf0) + partBytes + compactStride)
                                   : static_cast<void *>(coldBuf0);
        finishPairs(stream, partials[0], routed, n, Width, partials, finishStage0);
    }
    struct Reduction {
        B *dst = nullptr;
        const B *host = nullptr;
        cudaEvent_t ready = nullptr;
    };
    template <bool Gate, Format F>
    void phase(cudaStream_t stream, const Layer &l, Grouped group, Task *tasks, B *mid, B *out, int n,
               bool grouped, bool ep, bool directOut, Reduction sum, const Task *published = nullptr) {
        const Task *packets = tasks;
        const B *activated = mid;
        const NvScale *scales = l.experts.nv;
        bool early = Gate && !published && F == Format::Int4 && imma && n <= MaxVerifyRows &&
                     ep && l.localExperts && l.resident == Experts && twoPairs();
        if (early) {
            GPU(cudaEventRecord(signal, stream));
            GPU(cudaStreamWaitEvent(upload, signal));
        }
        if (relay.input) {
            size_t offset = 0;
            if constexpr (Gate) {
                packets = published ? published : relay.stage(early ? upload : stream, tasks, n, offset);
                if constexpr (F == Format::NVFP4)
                    scales = relay.stage(stream, scales, l.resident, offset);
            } else if (!ep)
                activated = relay.stage(stream, mid, size_t(n) * Routes * Width, offset);
        }
        auto reduce = [&](cudaStream_t s, Partition p, const B *gpu, const Task *routes, B *dst) {
            // Only access cold rows after the host callback completes.
            // A route's output never needs a full broadcast across PCIe.
            if (sum.ready)
                GPU(cudaStreamWaitEvent(s, sum.ready));
            combine<<<dim3(p.width / 64, n), 64, 0, s>>>(
                gpu, sum.host, routes, l.resident, dst, nullptr, p.col);
        };
        // With two-way P2P, send each W1 stripe directly to the opposite
        // rank while it sends its own. The writes target disjoint columns.
        bool exchange = duplex && !ep;
        // One direct peer can drain a full CTA stripe while W1 runs.
        // Fan-out to three peers stalls the MMA loop on long chunks.
        bool fused = Gate && F == Format::Int4 && grouped && mesh && duplex && l.resident == Experts;
        if (early)
            GPU(cudaEventRecord(stagedReady, upload));
        else if (Gate || !ep)
            GPU(cudaEventRecord(signal, stream));
        for (auto &r : ranks) {
            auto shard = l.ranks[r->device];
            auto p = shard.part;
            GPU(cudaSetDevice(r->device));
            auto sub = r->stream;
            if (Gate || !ep)
                GPU(cudaStreamWaitEvent(sub, early && !r->direct ? stagedReady : signal));
            auto kind = r->direct ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
            if constexpr (Gate)
                GPU(cudaMemcpyAsync(r->packets, r->direct ? tasks : packets, n * sizeof(Task), kind, sub));
            else if (!ep && !exchange && !mesh)
                GPU(cudaMemcpyAsync(r->mid, r->direct ? mid : activated, n * Routes * Width * sizeof(B),
                                    kind, sub));
            if constexpr (F == Format::NVFP4) {
                // Reuse a single scratch table across all layers, including
                // graph replay after a placement change.
                if constexpr (Gate)
                    if (p.begin < p.end)
                        GPU(cudaMemcpyAsync(r->nv, r->direct ? shard.weights.nv : scales + p.begin,
                                            (p.end - p.begin) * sizeof(NvScale), kind, sub));
                shard.weights.nv = r->nv;
            }
            // Grouped W2 writes only its assigned routes and columns.
            // Writing them directly leaves r->out available during W1/W2.
            if constexpr (!Gate && F == Format::Int4) {
                // Same compact route list as W1. Indirect ranks own disjoint
                // whole experts, so their writes never share a route slot.
                if (imma && !r->direct && !grouped && !directOut && !sum.dst && ep && l.localExperts &&
                    l.resident == Experts && twoPairs() && n <= MaxVerifyRows && p.width == Width &&
                    p.begin < p.end && p.end - p.begin < Experts) {
                    int blocks = (n * Routes * (p.end - p.begin) + Experts - 1) / Experts + 1;
                    dim3 grid(Width / 16 * ExportWays, (blocks + ExportWays - 1) / ExportWays);
                    exportExpertRows<<<grid, 256, 0, sub>>>(shard.weights, p, r->packets, r->group.slots,
                                                             r->mid, relay.output);
                    GPU(cudaGetLastError());
                    GPU(cudaEventRecord(r->ready, sub));
                    continue;
                }
            }
            work<Gate, F>(sub, shard, r->group, r->packets, r->mid, directOut ? out : r->out, n, grouped,
                          fused ? peers(r->device, mid) : PeerRows{});
            if (!Gate || !ep) {
                int blocks = n * Routes * (p.width / 8) / 128;
                // W2 owns complete output columns for every route. Sum on
                // the owner before crossing PCIe, preserving the route order.
                if (l.localExperts && sum.dst)
                    sumRoutes<<<dim3(Width / 256, n), 256, 0, sub>>>(
                        p, r->packets, r->out, reinterpret_cast<float *>(r->mid));
                else if (sum.dst && p.width)
                    reduce(sub, p, r->out, r->packets, target(sum.dst, r->device));
                else if (Gate && mesh && blocks && !fused)
                    exchangeRows<<<blocks, 128, 0, sub>>>(p, r->mid, peers(r->device, mid));
                else if (blocks && !fused && (Gate || !directOut))
                    gatherPart<<<blocks, 128, 0, sub>>>(p, r->packets, Gate ? r->mid : r->out,
                                                        target(Gate ? mid : out, r->device));
                GPU(cudaEventRecord(r->ready, sub));
            }
            GPU(cudaGetLastError());
        }
        GPU(cudaSetDevice(0));
        work<Gate, F>(stream, l.ranks.front(), group, tasks, mid, out, n, grouped,
                      fused ? peers(0, mid) : PeerRows{});
        if (l.localExperts && sum.dst) {
            auto partial = reinterpret_cast<float *>(mid);
            sumRoutes<<<dim3(Width / 256, n), 256, 0, stream>>>(l.ranks.front().part, tasks, out, partial);
            return finishPairs(stream, partial, sum.dst, n, Width);
        }
        if (sum.dst && l.ranks.front().part.width)
            reduce(stream, l.ranks.front().part, out, tasks, sum.dst);
        if constexpr (Gate) {
            if (mesh) {
                auto p = l.ranks.front().part;
                int blocks = n * Routes * (p.width / 8) / 128;
                if (blocks && !fused)
                    exchangeRows<<<blocks, 128, 0, stream>>>(p, mid, peers(0, mid));
            } else if (exchange) {
                auto p = l.ranks.front().part;
                int blocks = n * Routes * (p.width / 8) / 128;
                if (blocks && l.ranks[1].part.width)
                    gatherPart<<<blocks, 128, 0, stream>>>(p, tasks, mid, ranks.front()->mid);
            }
        }
        // Both indirect ranks own adjacent whole experts. Fetch their
        // results in one pass over the original, disjoint route slots.
        if (!Gate && F == Format::Int4 && imma && n <= MaxVerifyRows && twoPairs() && ep &&
            l.localExperts && l.resident == Experts && !directOut && !sum.dst) {
            auto p = l.ranks[2].part, q = l.ranks[3].part;
            if (p.end == q.begin && p.width == Width && q.width == Width) {
                p.end = q.end;
                for (int r : {2, 3})
                    GPU(cudaStreamWaitEvent(stream, ranks[r - 1]->ready));
                gatherPart<<<n * Routes * (Width / 8) / 128, 128, 0, stream>>>(p, tasks, relay.output, out);
                GPU(cudaStreamWaitEvent(stream, ranks.front()->ready));
                return;
            }
        }
        // Each indirect worker exports disjoint routes. When possible a
        // direct peer helps the coordinator fetch alternate partitions.
        // The final weighted reduction still runs in original route order.
        int helper = !Gate && l.localExperts && grouped && relay.first != relay.last ? mate[0] : -1;
        bool assisted = false;
        if (!Gate || !ep)
            for (auto &r : ranks) {
                if (r->direct) {
                    if (r->device != helper)
                        GPU(cudaStreamWaitEvent(stream, r->ready));
                    continue;
                }
                auto p = l.ranks[r->device].part;
                if (helper > 0 && !assisted && p.width && p.begin < p.end) {
                    auto &peer = *ranks[helper - 1];
                    GPU(cudaSetDevice(helper));
                    GPU(cudaStreamWaitEvent(peer.stream, r->ready));
                    gatherPart<<<n * Routes * (Width / 8) / 128, 128, 0, peer.stream>>>(
                        p, peer.packets, relay.output, out);
                    GPU(cudaEventRecord(peer.ready, peer.stream));
                    GPU(cudaSetDevice(0));
                    assisted = true;
                    continue;
                }
                GPU(cudaStreamWaitEvent(stream, r->ready));
                if (sum.dst)
                    relay.collect(stream, sum.dst, n, Width, p.col, p.width);
                else if (p.width && p.begin < p.end) {
                    // EP selects rows by route. Never copy the holes belonging
                    // to a different rank or to host experts.
                    int blocks = n * Routes * (p.width / 8) / 128;
                    gatherPart<<<blocks, 128, 0, stream>>>(p, tasks, relay.output, Gate ? mid : out);
                }
            }
        if (helper > 0)
            GPU(cudaStreamWaitEvent(stream, ranks[helper - 1]->ready));
    }
    template <Format F>
    void run(cudaStream_t s, const Layer &l, Grouped group, Task *tasks, B *mid, B *out, int n, bool grouped,
             bool ep, bool directOut, Reduction sum, const Task *published = nullptr) {
        phase<true, F>(s, l, group, tasks, mid, out, n, grouped, ep, directOut, {}, published);
        phase<false, F>(s, l, group, tasks, mid, out, n, grouped, ep, directOut, sum);
    }
    // General multi-GPU W4A8 INT4 MoE path covering EP whole experts and TP column shards
    // across arbitrary TP2/TP4 (NVLink mesh, duplex, or PCIe relay) topologies.
    void runImma(cudaStream_t stream, const Layer &l, Grouped group, const Task *tasks,
                 CompactTask *locCompact, B *mid, B *out, int n, bool ep, bool directOut, Reduction sum,
                 bool alreadyPacked = false) {
        const size_t compactBytes = size_t(n) * sizeof(CompactTask);
        const size_t midQBytes = immaMidQBytes(n);
        const size_t midUsedBytes = immaMidUsedBytes(n);
        if (!alreadyPacked)
            packCompactTasks<<<(n * Groups + 15) / 16, 256, 0, stream>>>(tasks, locCompact, n);
        const CompactTask *hostPkt = locCompact;
        if (relay.input) {
            size_t offset = 0;
            hostPkt = relay.stage(stream, locCompact, n, offset);
        }
        bool exchange = duplex && !ep;
        GPU(cudaEventRecord(signal, stream));
        // Phase 1: W1 (Gate + Up + SwiGLU -> INT8-g64 midQ/midS)
        for (auto &r : ranks) {
            auto shard = l.ranks[r->device];
            auto p = shard.part;
            GPU(cudaSetDevice(r->device));
            auto sub = r->stream;
            GPU(cudaStreamWaitEvent(sub, signal));
            auto kind = r->direct ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
            auto *rCompact = reinterpret_cast<CompactTask *>(r->packets);
            GPU(cudaMemcpyAsync(rCompact, r->direct ? locCompact : hostPkt, compactBytes, kind, sub));
            r->group.shardImma(sub, n, shard, rCompact, r->mid, nullptr, true);
            if (!ep) {
                int totalVecs = n * Routes * (p.width / 16);
                if (totalVecs && p.begin < p.end) {
                    int blocks = (totalVecs + 255) / 256;
                    if (mesh)
                        exchangeMidImma<<<blocks, 256, 0, sub>>>(
                            p, rCompact, reinterpret_cast<const Byte *>(r->mid), peers(r->device, mid),
                            midQBytes, n);
                    else
                        gatherMidImma<<<blocks, 256, 0, sub>>>(
                            p, rCompact, reinterpret_cast<const Byte *>(r->mid),
                            reinterpret_cast<Byte *>(target(mid, r->device)), midQBytes, n);
                }
                GPU(cudaEventRecord(r->ready, sub));
            }
            GPU(cudaGetLastError());
        }
        GPU(cudaSetDevice(0));
        group.shardImma(stream, n, l.ranks.front(), locCompact, mid, nullptr, true);
        if (!ep) {
            auto p0 = l.ranks.front().part;
            int totalVecs = n * Routes * (p0.width / 16);
            if (totalVecs && p0.begin < p0.end) {
                int blocks = (totalVecs + 255) / 256;
                if (mesh)
                    exchangeMidImma<<<blocks, 256, 0, stream>>>(
                        p0, locCompact, reinterpret_cast<const Byte *>(mid), peers(0, mid), midQBytes, n);
                else if (exchange && l.ranks[1].part.width)
                    gatherMidImma<<<blocks, 256, 0, stream>>>(
                        p0, locCompact, reinterpret_cast<const Byte *>(mid),
                        reinterpret_cast<Byte *>(ranks.front()->mid), midQBytes, n);
            }
            for (auto &r : ranks) {
                GPU(cudaStreamWaitEvent(stream, r->ready));
                if (!r->direct) {
                    auto p = l.ranks[r->device].part;
                    int rv = n * Routes * (p.width / 16);
                    if (rv && p.begin < p.end)
                        gatherMidImma<<<(rv + 255) / 256, 256, 0, stream>>>(
                            p, locCompact, reinterpret_cast<const Byte *>(relay.output),
                            reinterpret_cast<Byte *>(mid), midQBytes, n);
                }
            }
        }
        // Phase 2: W2 (Down projection)
        const Byte *stagedMid = reinterpret_cast<const Byte *>(mid);
        if (!ep && relay.input && !exchange && !mesh) {
            size_t offset = 0;
            stagedMid = relay.stage(stream, reinterpret_cast<const Byte *>(mid), midUsedBytes, offset);
        }
        auto reduce = [&](cudaStream_t s, Partition p, const B *gpu, const CompactTask *routes, B *dst) {
            if (sum.ready)
                GPU(cudaStreamWaitEvent(s, sum.ready));
            combine<CompactTask><<<dim3(p.width / 64, n), 64, 0, s>>>(
                gpu, sum.host, routes, l.resident, dst, nullptr, p.col);
        };
        if (!ep)
            GPU(cudaEventRecord(signal, stream));
        for (auto &r : ranks) {
            auto shard = l.ranks[r->device];
            auto p = shard.part;
            GPU(cudaSetDevice(r->device));
            auto sub = r->stream;
            if (!ep)
                GPU(cudaStreamWaitEvent(sub, signal));
            if (!ep && !exchange && !mesh) {
                auto kind = r->direct ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
                GPU(cudaMemcpyAsync(r->mid, r->direct ? reinterpret_cast<const Byte *>(mid) : stagedMid,
                                    midUsedBytes, kind, sub));
            }
            auto *rCompact = reinterpret_cast<const CompactTask *>(r->packets);
            r->group.shardImma(sub, n, shard, rCompact, r->mid, directOut ? out : r->out, false);
            int blocks = n * Routes * (p.width / 8) / 128;
            if (l.localExperts && sum.dst)
                sumRoutesFast<CompactTask><<<n, Width / 8, 0, sub>>>(
                    p, rCompact, r->out, reinterpret_cast<float *>(r->mid));
            else if (sum.dst && p.width)
                reduce(sub, p, r->out, rCompact, target(sum.dst, r->device));
            else if (blocks && !directOut)
                gatherPart<CompactTask><<<blocks, 128, 0, sub>>>(p, rCompact, r->out, target(out, r->device));
            GPU(cudaEventRecord(r->ready, sub));
            GPU(cudaGetLastError());
        }
        GPU(cudaSetDevice(0));
        group.shardImma(stream, n, l.ranks.front(), locCompact, mid, out, false);
        if (l.localExperts && sum.dst) {
            auto partial = reinterpret_cast<float *>(mid);
            sumRoutesFast<CompactTask><<<n, Width / 8, 0, stream>>>(l.ranks.front().part, locCompact, out, partial);
            return finishPairs(stream, partial, sum.dst, n, Width);
        }
        if (sum.dst && l.ranks.front().part.width)
            reduce(stream, l.ranks.front().part, out, locCompact, sum.dst);
        int helper = l.localExperts && relay.first != relay.last ? mate[0] : -1;
        bool assisted = false;
        for (auto &r : ranks) {
            if (r->direct) {
                if (r->device != helper)
                    GPU(cudaStreamWaitEvent(stream, r->ready));
                continue;
            }
            auto p = l.ranks[r->device].part;
            if (helper > 0 && !assisted && p.width && p.begin < p.end) {
                auto &peer = *ranks[helper - 1];
                GPU(cudaSetDevice(helper));
                GPU(cudaStreamWaitEvent(peer.stream, r->ready));
                gatherPart<CompactTask><<<n * Routes * (Width / 8) / 128, 128, 0, peer.stream>>>(
                    p, reinterpret_cast<const CompactTask *>(peer.packets), relay.output, out);
                GPU(cudaEventRecord(peer.ready, peer.stream));
                GPU(cudaSetDevice(0));
                assisted = true;
                continue;
            }
            GPU(cudaStreamWaitEvent(stream, r->ready));
            if (sum.dst)
                relay.collect(stream, sum.dst, n, Width, p.col, p.width);
            else if (p.width && p.begin < p.end) {
                int blocks = n * Routes * (p.width / 8) / 128;
                gatherPart<CompactTask><<<blocks, 128, 0, stream>>>(p, locCompact, relay.output, out);
            }
        }
        if (helper > 0)
            GPU(cudaStreamWaitEvent(stream, ranks[helper - 1]->ready));
    }
};
} // namespace hy
