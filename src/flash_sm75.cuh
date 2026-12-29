#pragma once
#include "cache.cuh"
#include "attention_mma.cuh"
#include <cuda_fp16.h>

namespace hy {
namespace fa75 {

// Bank-conflict-free 16-byte vector swizzle for [row][vec] layout (8-vector period = 32 banks).
__device__ __forceinline__ unsigned smemAddr(const void *base, int row, int vecIdx, int rowVecs) {
    int swz = vecIdx ^ (row & 7);
    return static_cast<unsigned>(__cvta_generic_to_shared(base)) + (row * rowVecs + swz) * 16u;
}

__device__ __forceinline__ uint4 ldmX4(unsigned addr) {
    uint4 r;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "r"(addr));
    return r;
}

__device__ __forceinline__ uint2 ldmX2(unsigned addr) {
    uint2 r;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y)
                 : "r"(addr));
    return r;
}

__device__ __forceinline__ uint4 ldmX4Trans(unsigned addr) {
    uint4 r;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "r"(addr));
    return r;
}

__device__ __forceinline__ void mma1688(Acc &d, unsigned a0, unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                 : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void mma16816(Acc &d, const uint4 &a, const uint2 &b) {
    mma1688(d, a.x, a.y, b.x);
    mma1688(d, a.z, a.w, b.y);
}

// Branchless BF16 -> FP16 * 64.f conversion for 8 BF16 elements.
// Sets overflow if any |x| >= 1024.0 (0x4480 in BF16), which triggers dynamic tile rescaling.
__device__ __forceinline__ Vec packBfToHalfX64(const Vec &src, bool &overflow) {
    Vec dst;
    const unsigned *sp = reinterpret_cast<const unsigned *>(src.x);
    half2 *dp = reinterpret_cast<half2 *>(dst.x);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned pair = sp[i];
        unsigned u0 = pair & 0xffffu, u1 = pair >> 16;
        overflow |= ((u0 & 0x7fffu) >= 0x4480u) | ((u1 & 0x7fffu) >= 0x4480u);
        dp[i] = __floats2half2_rn(__uint_as_float(u0 << 16) * 64.f, __uint_as_float(u1 << 16) * 64.f);
    }
    return dst;
}

__device__ __forceinline__ float vecMaxAbs(const Vec &src) {
    float m = 0.f;
#pragma unroll
    for (int c = 0; c < 8; ++c)
        m = fmaxf(m, fabsf(f(src.x[c])));
    return m;
}

__device__ __forceinline__ Vec scaleBfToHalf(const Vec &src, float shift) {
    Vec dst;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        half2 h = __floats2half2_rn(f(src.x[2 * i]) * shift, f(src.x[2 * i + 1]) * shift);
        *reinterpret_cast<half2 *>(&dst.x[2 * i]) = h;
    }
    return dst;
}

// Per-block sparse group union + 32-query bitmask builder for Global MLA (Br=32, L <= 8192).
constexpr int MaxSparseGroups = 2048;

__global__ void buildSparseBlocks(const int *base, const int *chosen, int n, int maxGroups,
                                  int *blockCount, uint16_t *blockGroups, uint32_t *blockMask) {
    const int b = blockIdx.x;
    const int first = b * 32;
    const int valid = min(32, n - first);
    const int tid = threadIdx.x, lane = tid % 32, warpId = tid / 32;
    const int startPos = *base;

    __shared__ unsigned smMask[MaxSparseGroups];
    __shared__ int warpTotals[8];
    __shared__ int outBase;

    for (int i = tid; i < maxGroups; i += 256)
        smMask[i] = 0u;
    if (!tid)
        outBase = 0;
    __syncthreads();

    for (int idx = tid; idx < valid * 512; idx += 256) {
        int r = idx / 512, k = idx % 512;
        int pos = startPos + first + r;
        if (pos >= 2048) {
            int g = chosen[(first + r) * 512 + k];
            if (g >= 0 && g < maxGroups)
                atomicOr(&smMask[g], 1u << r);
        } else if (k <= pos / 4 && k < maxGroups) {
            atomicOr(&smMask[k], 1u << r);
        }
    }
    __syncthreads();

    uint16_t *dstG = blockGroups + size_t(b) * maxGroups;
    uint32_t *dstM = blockMask + size_t(b) * maxGroups;
    for (int gBase = 0; gBase < maxGroups; gBase += 256) {
        int g = gBase + tid;
        unsigned m = (g < maxGroups) ? smMask[g] : 0u;
        bool active = (m != 0u);
        unsigned ballot = __ballot_sync(0xffffffff, active);
        int localOff = __popc(ballot & ((1u << lane) - 1));
        if (lane == 31)
            warpTotals[warpId] = localOff + int(active);
        __syncthreads();
        int prefix = outBase;
        for (int w = 0; w < warpId; ++w)
            prefix += warpTotals[w];
        if (active) {
            int dstIdx = prefix + localOff;
            dstG[dstIdx] = static_cast<uint16_t>(g);
            dstM[dstIdx] = static_cast<uint32_t>(m);
        }
        __syncthreads();
        if (!tid) {
            int chunkSum = 0;
            for (int w = 0; w < 8; ++w)
                chunkSum += warpTotals[w];
            outBase += chunkSum;
        }
        __syncthreads();
    }
    if (!tid)
        blockCount[b] = outBase;
}

// Long-context Global MLA: collect sorted unique active 4-token groups across all n queries,
// gather only active compacted latent+PE rows, and build per-Br=32 sparse lists per segment.
__global__ void markActiveGroups(const int *base, const int *chosen, int n, int maxGroups, int *groupFlag) {
    const int startPos = *base;
    const size_t total = size_t(n) * 512;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int r = int(idx / 512), k = int(idx % 512);
        int pos = startPos + r;
        int g = -1;
        if (pos >= 2048) {
            g = chosen[idx];
        } else if (k <= pos / 4) {
            g = k;
        }
        if (g >= 0 && g < maxGroups)
            groupFlag[g] = 1;
    }
}

__global__ void compactActiveGroups(int maxGroups, int *groupToCompact, int *activeGroups, int *numActiveOut) {
    const int tid = threadIdx.x, lane = tid % 32, warpId = tid / 32;
    __shared__ int warpTotals[8];
    __shared__ int outBase;
    if (!tid)
        outBase = 0;
    __syncthreads();

    for (int gBase = 0; gBase < maxGroups; gBase += 256) {
        int g = gBase + tid;
        bool active = (g < maxGroups) && (groupToCompact[g] != 0);
        unsigned ballot = __ballot_sync(0xffffffff, active);
        int localOff = __popc(ballot & ((1u << lane) - 1));
        if (lane == 31)
            warpTotals[warpId] = localOff + int(active);
        __syncthreads();
        int prefix = outBase;
        for (int w = 0; w < warpId; ++w)
            prefix += warpTotals[w];
        if (g < maxGroups) {
            if (active) {
                int dst = prefix + localOff;
                activeGroups[dst] = g;
                groupToCompact[g] = dst;
            } else {
                groupToCompact[g] = -1;
            }
        }
        __syncthreads();
        if (!tid) {
            int chunkSum = 0;
            for (int w = 0; w < 8; ++w)
                chunkSum += warpTotals[w];
            outBase += chunkSum;
        }
        __syncthreads();
    }
    if (!tid)
        *numActiveOut = outBase;
}

__global__ void gatherCompactKvPe(const int *segOrigGroups, int segCnt, int length,
                                  Cache cache, int high, B *compactLatent, B *compactPe) {
    // Share SMs with the projection on the compute stream. A grid covering
    // every cold page at once otherwise queues the GEMM behind PCIe reads.
    for (int gIdx = blockIdx.x; gIdx < segCnt; gIdx += gridDim.x) {
        const int origG = segOrigGroups[gIdx];
        const int tid = threadIdx.x;
        // 256 threads copy 4 tokens x 512 BF16 (64 Vec each) = 256 Vec of latent in 1 coalesced step.
        const int tokOff = tid / 64;
        const int vecIdx = tid & 63;
        const int origPos = min(origG * 4 + tokOff, length - 1);
        const int dstTok = gIdx * 4 + tokOff;
        *reinterpret_cast<Vec *>(compactLatent + size_t(dstTok) * 512 + vecIdx * 8) =
            vec(cache.read(origPos, 32, high) + vecIdx * 8);
        // First 32 threads copy 4 tokens x 64 BF16 (8 Vec each) = 32 Vec of PE.
        if (tid < 32) {
            const int peTokOff = tid / 8;
            const int peVec = tid & 7;
            const int peOrigPos = min(origG * 4 + peTokOff, length - 1);
            const int peDstTok = gIdx * 4 + peTokOff;
            *reinterpret_cast<Vec *>(compactPe + size_t(peDstTok) * 64 + peVec * 8) =
                vec(cache.pe + size_t(peOrigPos) * 64 + peVec * 8);
        }
    }
}

__global__ void buildSparseBlocksSeg(const int *base, const int *chosen, int n, int maxGroups,
                                     const int *groupToCompact, int segStart, int segCnt,
                                     int *blockCount, uint16_t *blockGroups, uint32_t *blockMask) {
    const int b = blockIdx.x;
    const int first = b * 32;
    const int valid = min(32, n - first);
    const int tid = threadIdx.x, lane = tid % 32, warpId = tid / 32;
    const int startPos = *base;

    __shared__ unsigned smMask[MaxSparseGroups];
    __shared__ int warpTotals[8];
    __shared__ int outBase;

    for (int i = tid; i < segCnt; i += 256)
        smMask[i] = 0u;
    if (!tid)
        outBase = 0;
    __syncthreads();

    for (int idx = tid; idx < valid * 512; idx += 256) {
        int r = idx / 512, k = idx % 512;
        int pos = startPos + first + r;
        int g = -1;
        if (pos >= 2048) {
            g = chosen[(first + r) * 512 + k];
        } else if (k <= pos / 4) {
            g = k;
        }
        if (g >= 0 && g < maxGroups) {
            int cIdx = groupToCompact[g];
            int localG = cIdx - segStart;
            if (localG >= 0 && localG < segCnt)
                atomicOr(&smMask[localG], 1u << r);
        }
    }
    __syncthreads();

    uint16_t *dstG = blockGroups + size_t(b) * segCnt;
    uint32_t *dstM = blockMask + size_t(b) * segCnt;
    for (int gBase = 0; gBase < segCnt; gBase += 256) {
        int g = gBase + tid;
        unsigned m = (g < segCnt) ? smMask[g] : 0u;
        bool active = (m != 0u);
        unsigned ballot = __ballot_sync(0xffffffff, active);
        int localOff = __popc(ballot & ((1u << lane) - 1));
        if (lane == 31)
            warpTotals[warpId] = localOff + int(active);
        __syncthreads();
        int prefix = outBase;
        for (int w = 0; w < warpId; ++w)
            prefix += warpTotals[w];
        if (active) {
            int dstIdx = prefix + localOff;
            dstG[dstIdx] = static_cast<uint16_t>(g);
            dstM[dstIdx] = static_cast<uint32_t>(m);
        }
        __syncthreads();
        if (!tid) {
            int chunkSum = 0;
            for (int w = 0; w < 8; ++w)
                chunkSum += warpTotals[w];
            outBase += chunkSum;
        }
        __syncthreads();
    }
    if (!tid)
        blockCount[b] = outBase;
}

// Dynamic shared memory layout for Br=64 (58.5 KiB <= 64 KiB SM75 opt-in).
struct alignas(16) FaSmem {
    B sQ[64][256];
    union {
        B k[64][128];
        B v[32][256];
    } sKV;
    B sP[64][64];
    float sQInv[64];
    float smMax[64][4];
    float smSum[64][4];
    int sKeyPos[64];
    float sTileMax[16];
    float sScale;
};
constexpr int FaSmemBytes = sizeof(FaSmem);
static_assert(FaSmemBytes <= 64 * 1024, "SM75 FA2 exceeds 64 KiB shared memory");

// The 32-row sparse MLA tile fits two 29.5 KiB blocks in 64 KiB of shared memory.
struct alignas(16) FaSmem32 {
    B sQ[32][256];
    union {
        B k[64][64];
        B v[16][256];
    } sKV;
    B sP[32][64];
    float sQInv[32];
    float smMax[32][4];
    float smSum[32][4];
    int sKeyPos[64];
    int sKeyOrig[64];
    uint32_t sKeyMask[16];
    float sTileMax[8];
    float sScale;
};
constexpr int FaSmem32Bytes = sizeof(FaSmem32);
static_assert(FaSmem32Bytes <= 32 * 1024, "SM75 FA2 Br=32 must fit 2 CTAs/SM in 64 KiB");

// SM75 tiled attention with online softmax, 16 warps per 64 x 64 tile and 256 channels.
template <int Mode, int Heads, int QHeads = Heads, int OutHeads = Heads, int GateHeads = QHeads,
          bool DirectHalfKV = false>
__global__ void __launch_bounds__(512, 1)
flashAttentionSm75(const int *base, Cache cache, const B *q, const B *gate, const float *sinks, int n,
                   B *output, const B *kvChunk, const B *peChunk, int kvHeads, int headOffset,
                   bool interleave8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int Br = 64, Bc = 64;
    constexpr float KVBaseShift = DirectHalfKV ? 1.f : 64.f;
    constexpr float ProbBaseShift = 512.f;
    constexpr float LOG2E = 1.4426950408889634f;

    const int qBlock = (Mode == 1) ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x;
    const int localHead = blockIdx.y;
    const int first = qBlock * Br;
    const int validQ = min(Br, n - first);
    if (validQ <= 0)
        return;
    const int qHead = interleave8 ? ((localHead & 7) + ((localHead >> 3) * 16) + headOffset)
                                  : (localHead + headOffset);
    const int tid = threadIdx.x, warpId = tid / 32, lane = tid % 32;
    const int wm = warpId / 4, wn = warpId % 4;
    const int g = lane / 4, p = (lane % 4) * 2;
    const int r0 = wm * 16 + g, r1 = wm * 16 + g + 8;
    const int position = *base;

    extern __shared__ __align__(16) unsigned char rawSmem[];
    auto &sm = *reinterpret_cast<FaSmem *>(rawSmem);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = warpId * 4 + i;
        int qRow = min(first + r, n - 1);
        Vec v = vec(q + (size_t(qRow) * QHeads + qHead) * 256 + lane * 8);
        float peak = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k)
            peak = fmaxf(peak, fabsf(f(v.x[k])));
        peak = warp<true>(peak);
        int e = __float_as_uint(peak) >> 23;
        int power = min(32, max(-32, 135 - e));
        float qShift = __uint_as_float((127 + power) << 23);
        float qInv = __uint_as_float((127 - power) << 23);
        *reinterpret_cast<Vec *>(sm.sQ[r] + (lane ^ (r & 7)) * 8) = scaleBfToHalf(v, qShift);
        if (!lane)
            sm.sQInv[r] = qInv * 0.0625f * LOG2E;
    }
    __syncthreads();
    const float qScale0 = sm.sQInv[r0] * (1.f / KVBaseShift);
    const float qScale1 = sm.sQInv[r1] * (1.f / KVBaseShift);

    const float sinkVal = sinks[qHead] * LOG2E;
    float prevMax0 = sinkVal, prevMax1 = sinkVal;
    float prevSum0 = 1.f, prevSum1 = 1.f;
    Acc acc[8]{};

    const int tileStart = (Mode == 0) ? max(0, position + first - 511) : 0;
    const int tileEnd = position + first + validQ;

    auto kvRowPtr = [&](int kPos) -> const B * {
        if constexpr (Mode == 0) {
            if (kPos >= position)
                return kvChunk + (size_t(kPos - position) * kvHeads + localHead) * 448;
            int slot = kPos % cache.capacity;
            return cache.kv + (size_t(slot) * kvHeads + localHead) * 448;
        } else {
            return kvChunk + (size_t(kPos) * kvHeads + localHead) * 448;
        }
    };
    auto peRowPtr = [&](int kPos) -> const B * {
        if constexpr (Mode == 0) {
            if (kPos >= position)
                return peChunk + size_t(kPos - position) * 64;
            int slot = kPos % cache.capacity;
            return cache.pe + size_t(slot) * 64;
        } else {
            return peChunk + size_t(kPos) * 64;
        }
    };

    const int maxValidKeyPos = position + first + validQ - 1;
    const int kRow0 = tid / 16, kVec = tid % 16;
    const int vRow0 = tid / 32, vVec = tid % 32;

    for (int tBase = tileStart; tBase < tileEnd; tBase += Bc) {
        const int tileValid = min(Bc, tileEnd - tBase);
        if (tid < Bc)
            sm.sKeyPos[tid] = min(tBase + tid, tileEnd - 1);
        __syncthreads();

        Acc s[2]{};
        {
            // Pass 0: K_nope[0..127]
            int kp0 = min(sm.sKeyPos[kRow0], maxValidKeyPos);
            int kp1 = min(sm.sKeyPos[kRow0 + 32], maxValidKeyPos);
            Vec raw0 = vec(kvRowPtr(kp0) + kVec * 8);
            Vec raw1 = vec(kvRowPtr(kp1) + kVec * 8);
            if constexpr (DirectHalfKV) {
                if constexpr (Mode == 0) {
                    if (kp0 < position)
                        raw0 = scaleBfToHalf(raw0, 1.f);
                    if (kp1 < position)
                        raw1 = scaleBfToHalf(raw1, 1.f);
                }
                *reinterpret_cast<Vec *>(sm.sKV.k[kRow0] + (kVec ^ (kRow0 & 7)) * 8) = raw0;
                *reinterpret_cast<Vec *>(sm.sKV.k[kRow0 + 32] + (kVec ^ ((kRow0 + 32) & 7)) * 8) = raw1;
                __syncthreads();
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint4 qa = ldmX4(smemAddr(sm.sQ, wm * 16 + lane % 16, k * 2 + lane / 16, 32));
                    uint2 kb0 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + lane % 8, k * 2 + (lane / 8) % 2, 16));
                    uint2 kb1 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + 8 + lane % 8, k * 2 + (lane / 8) % 2, 16));
                    mma16816(s[0], qa, kb0);
                    mma16816(s[1], qa, kb1);
                }
            } else {
                bool kOver0 = false;
                *reinterpret_cast<Vec *>(sm.sKV.k[kRow0] + (kVec ^ (kRow0 & 7)) * 8) = packBfToHalfX64(raw0, kOver0);
                *reinterpret_cast<Vec *>(sm.sKV.k[kRow0 + 32] + (kVec ^ ((kRow0 + 32) & 7)) * 8) =
                    packBfToHalfX64(raw1, kOver0);
                if (__syncthreads_or(kOver0)) {
                    float wPeak = warp<true>(fmaxf(vecMaxAbs(raw0), vecMaxAbs(raw1)));
                    if (!lane)
                        sm.sTileMax[warpId] = wPeak;
                    __syncthreads();
                    if (!tid) {
                        float tp = 0.f;
                        for (int w = 0; w < 16; ++w)
                            tp = fmaxf(tp, sm.sTileMax[w]);
                        int e = __float_as_uint(tp) >> 23;
                        sm.sScale = __uint_as_float((127 + min(6, max(-16, 142 - e))) << 23);
                    }
                    __syncthreads();
                    float kShift0 = sm.sScale, kMul0 = KVBaseShift / kShift0;
                    *reinterpret_cast<Vec *>(sm.sKV.k[kRow0] + (kVec ^ (kRow0 & 7)) * 8) = scaleBfToHalf(raw0, kShift0);
                    *reinterpret_cast<Vec *>(sm.sKV.k[kRow0 + 32] + (kVec ^ ((kRow0 + 32) & 7)) * 8) =
                        scaleBfToHalf(raw1, kShift0);
                    __syncthreads();
                    Acc s0[2]{};
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        uint4 qa = ldmX4(smemAddr(sm.sQ, wm * 16 + lane % 16, k * 2 + lane / 16, 32));
                        uint2 kb0 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + lane % 8, k * 2 + (lane / 8) % 2, 16));
                        uint2 kb1 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + 8 + lane % 8, k * 2 + (lane / 8) % 2, 16));
                        mma16816(s0[0], qa, kb0);
                        mma16816(s0[1], qa, kb1);
                    }
                    for (int j = 0; j < 2; ++j) {
                        s[j].x = s0[j].x * kMul0;
                        s[j].y = s0[j].y * kMul0;
                        s[j].z = s0[j].z * kMul0;
                        s[j].w = s0[j].w * kMul0;
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        uint4 qa = ldmX4(smemAddr(sm.sQ, wm * 16 + lane % 16, k * 2 + lane / 16, 32));
                        uint2 kb0 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + lane % 8, k * 2 + (lane / 8) % 2, 16));
                        uint2 kb1 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + 8 + lane % 8, k * 2 + (lane / 8) % 2, 16));
                        mma16816(s[0], qa, kb0);
                        mma16816(s[1], qa, kb1);
                    }
                }
            }
            __syncthreads();

            // Pass 1: K_nope[128..191] (kVec 0..7) + K_pe[0..63] (kVec 8..15)
            kp0 = min(sm.sKeyPos[kRow0], maxValidKeyPos);
            kp1 = min(sm.sKeyPos[kRow0 + 32], maxValidKeyPos);
            raw0 = (kVec < 8) ? vec(kvRowPtr(kp0) + 128 + kVec * 8) : vec(peRowPtr(kp0) + (kVec - 8) * 8);
            raw1 = (kVec < 8) ? vec(kvRowPtr(kp1) + 128 + kVec * 8) : vec(peRowPtr(kp1) + (kVec - 8) * 8);
            if constexpr (DirectHalfKV) {
                if (kVec >= 8 || (Mode == 0 && kp0 < position))
                    raw0 = scaleBfToHalf(raw0, 1.f);
                if (kVec >= 8 || (Mode == 0 && kp1 < position))
                    raw1 = scaleBfToHalf(raw1, 1.f);
                *reinterpret_cast<Vec *>(sm.sKV.k[kRow0] + (kVec ^ (kRow0 & 7)) * 8) = raw0;
                *reinterpret_cast<Vec *>(sm.sKV.k[kRow0 + 32] + (kVec ^ ((kRow0 + 32) & 7)) * 8) = raw1;
                __syncthreads();
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint4 qa = ldmX4(smemAddr(sm.sQ, wm * 16 + lane % 16, (8 + k) * 2 + lane / 16, 32));
                    uint2 kb0 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + lane % 8, k * 2 + (lane / 8) % 2, 16));
                    uint2 kb1 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + 8 + lane % 8, k * 2 + (lane / 8) % 2, 16));
                    mma16816(s[0], qa, kb0);
                    mma16816(s[1], qa, kb1);
                }
            } else {
                bool kOver1 = false;
                *reinterpret_cast<Vec *>(sm.sKV.k[kRow0] + (kVec ^ (kRow0 & 7)) * 8) = packBfToHalfX64(raw0, kOver1);
                *reinterpret_cast<Vec *>(sm.sKV.k[kRow0 + 32] + (kVec ^ ((kRow0 + 32) & 7)) * 8) =
                    packBfToHalfX64(raw1, kOver1);
                if (__syncthreads_or(kOver1)) {
                    float wPeak = warp<true>(fmaxf(vecMaxAbs(raw0), vecMaxAbs(raw1)));
                    if (!lane)
                        sm.sTileMax[warpId] = wPeak;
                    __syncthreads();
                    if (!tid) {
                        float tp = 0.f;
                        for (int w = 0; w < 16; ++w)
                            tp = fmaxf(tp, sm.sTileMax[w]);
                        int e = __float_as_uint(tp) >> 23;
                        sm.sScale = __uint_as_float((127 + min(6, max(-16, 142 - e))) << 23);
                    }
                    __syncthreads();
                    float kShift1 = sm.sScale, kMul1 = KVBaseShift / kShift1;
                    *reinterpret_cast<Vec *>(sm.sKV.k[kRow0] + (kVec ^ (kRow0 & 7)) * 8) = scaleBfToHalf(raw0, kShift1);
                    *reinterpret_cast<Vec *>(sm.sKV.k[kRow0 + 32] + (kVec ^ ((kRow0 + 32) & 7)) * 8) =
                        scaleBfToHalf(raw1, kShift1);
                    __syncthreads();
                    Acc s1[2]{};
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        uint4 qa = ldmX4(smemAddr(sm.sQ, wm * 16 + lane % 16, (8 + k) * 2 + lane / 16, 32));
                        uint2 kb0 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + lane % 8, k * 2 + (lane / 8) % 2, 16));
                        uint2 kb1 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + 8 + lane % 8, k * 2 + (lane / 8) % 2, 16));
                        mma16816(s1[0], qa, kb0);
                        mma16816(s1[1], qa, kb1);
                    }
                    for (int j = 0; j < 2; ++j) {
                        s[j].x = fmaf(s1[j].x, kMul1, s[j].x);
                        s[j].y = fmaf(s1[j].y, kMul1, s[j].y);
                        s[j].z = fmaf(s1[j].z, kMul1, s[j].z);
                        s[j].w = fmaf(s1[j].w, kMul1, s[j].w);
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        uint4 qa = ldmX4(smemAddr(sm.sQ, wm * 16 + lane % 16, (8 + k) * 2 + lane / 16, 32));
                        uint2 kb0 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + lane % 8, k * 2 + (lane / 8) % 2, 16));
                        uint2 kb1 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + 8 + lane % 8, k * 2 + (lane / 8) % 2, 16));
                        mma16816(s[0], qa, kb0);
                        mma16816(s[1], qa, kb1);
                    }
                }
            }
        }

        const int qPos0 = position + first + r0;
        const int qPos1 = position + first + r1;
        float mx0 = -CUDART_INF_F, mx1 = -CUDART_INF_F;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int c0 = wn * 16 + j * 8 + p, c1 = c0 + 1;
            int kp0 = sm.sKeyPos[c0], kp1 = sm.sKeyPos[c1];
            bool ok00, ok01, ok10, ok11;
            if constexpr (Mode == 0) {
                int d00 = qPos0 - kp0, d01 = qPos0 - kp1;
                int d10 = qPos1 - kp0, d11 = qPos1 - kp1;
                ok00 = (c0 < tileValid) && (d00 >= 0) && (d00 < 512);
                ok01 = (c1 < tileValid) && (d01 >= 0) && (d01 < 512);
                ok10 = (c0 < tileValid) && (d10 >= 0) && (d10 < 512);
                ok11 = (c1 < tileValid) && (d11 >= 0) && (d11 < 512);
            } else {
                ok00 = (c0 < tileValid) && (kp0 <= qPos0);
                ok01 = (c1 < tileValid) && (kp1 <= qPos0);
                ok10 = (c0 < tileValid) && (kp0 <= qPos1);
                ok11 = (c1 < tileValid) && (kp1 <= qPos1);
            }
            s[j].x = ok00 ? s[j].x * qScale0 : -CUDART_INF_F;
            s[j].y = ok01 ? s[j].y * qScale0 : -CUDART_INF_F;
            s[j].z = ok10 ? s[j].z * qScale1 : -CUDART_INF_F;
            s[j].w = ok11 ? s[j].w * qScale1 : -CUDART_INF_F;
            mx0 = fmaxf(mx0, fmaxf(s[j].x, s[j].y));
            mx1 = fmaxf(mx1, fmaxf(s[j].z, s[j].w));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        if ((lane & 3) == 0) {
            sm.smMax[r0][wn] = mx0;
            sm.smMax[r1][wn] = mx1;
        }
        __syncthreads();

        float newMax0 = fmaxf(prevMax0, fmaxf(fmaxf(sm.smMax[r0][0], sm.smMax[r0][1]),
                                              fmaxf(sm.smMax[r0][2], sm.smMax[r0][3])));
        float newMax1 = fmaxf(prevMax1, fmaxf(fmaxf(sm.smMax[r1][0], sm.smMax[r1][1]),
                                              fmaxf(sm.smMax[r1][2], sm.smMax[r1][3])));
        float alpha0 = exp2f(prevMax0 - newMax0);
        float alpha1 = exp2f(prevMax1 - newMax1);
        float tSum0 = 0.f, tSum1 = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float e00 = exp2f(s[j].x - newMax0);
            float e01 = exp2f(s[j].y - newMax0);
            float e10 = exp2f(s[j].z - newMax1);
            float e11 = exp2f(s[j].w - newMax1);
            tSum0 += e00 + e01;
            tSum1 += e10 + e11;
            int vecCol = wn * 2 + j;
            *reinterpret_cast<half2 *>(sm.sP[r0] + (vecCol ^ (r0 & 7)) * 8 + p) =
                __floats2half2_rn(e00 * ProbBaseShift, e01 * ProbBaseShift);
            *reinterpret_cast<half2 *>(sm.sP[r1] + (vecCol ^ (r1 & 7)) * 8 + p) =
                __floats2half2_rn(e10 * ProbBaseShift, e11 * ProbBaseShift);
        }
        tSum0 += __shfl_xor_sync(0xffffffff, tSum0, 1);
        tSum0 += __shfl_xor_sync(0xffffffff, tSum0, 2);
        tSum1 += __shfl_xor_sync(0xffffffff, tSum1, 1);
        tSum1 += __shfl_xor_sync(0xffffffff, tSum1, 2);
        if ((lane & 3) == 0) {
            sm.smSum[r0][wn] = tSum0;
            sm.smSum[r1][wn] = tSum1;
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            acc[m].x *= alpha0;
            acc[m].y *= alpha0;
            acc[m].z *= alpha1;
            acc[m].w *= alpha1;
        }
        __syncthreads();

        prevSum0 = prevSum0 * alpha0 + (sm.smSum[r0][0] + sm.smSum[r0][1] + sm.smSum[r0][2] + sm.smSum[r0][3]);
        prevSum1 = prevSum1 * alpha1 + (sm.smSum[r1][0] + sm.smSum[r1][1] + sm.smSum[r1][2] + sm.smSum[r1][3]);
        prevMax0 = newMax0;
        prevMax1 = newMax1;

        for (int vh = 0; vh < 2; ++vh) {
            int kBase = vh * 32;
            if (kBase >= tileValid)
                break;
            int kp0 = min(sm.sKeyPos[kBase + vRow0], maxValidKeyPos);
            int kp1 = min(sm.sKeyPos[kBase + vRow0 + 16], maxValidKeyPos);
            Vec rv0 = vec(kvRowPtr(kp0) + 192 + vVec * 8);
            Vec rv1 = vec(kvRowPtr(kp1) + 192 + vVec * 8);
            if constexpr (DirectHalfKV) {
                if constexpr (Mode == 0) {
                    if (kp0 < position)
                        rv0 = scaleBfToHalf(rv0, 1.f);
                    if (kp1 < position)
                        rv1 = scaleBfToHalf(rv1, 1.f);
                }
                *reinterpret_cast<Vec *>(sm.sKV.v[vRow0] + (vVec ^ (vRow0 & 7)) * 8) = rv0;
                *reinterpret_cast<Vec *>(sm.sKV.v[vRow0 + 16] + (vVec ^ ((vRow0 + 16) & 7)) * 8) = rv1;
                __syncthreads();
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    uint4 pa = ldmX4(smemAddr(sm.sP, wm * 16 + lane % 16, (vh * 2 + k) * 2 + lane / 16, 8));
#pragma unroll
                    for (int m = 0; m < 8; m += 2) {
                        uint4 vb = ldmX4Trans(smemAddr(sm.sKV.v, k * 16 + lane % 16, wn * 8 + m + lane / 16, 32));
                        mma16816(acc[m], pa, {vb.x, vb.y});
                        mma16816(acc[m + 1], pa, {vb.z, vb.w});
                    }
                }
            } else {
                bool vOver = false;
                *reinterpret_cast<Vec *>(sm.sKV.v[vRow0] + (vVec ^ (vRow0 & 7)) * 8) = packBfToHalfX64(rv0, vOver);
                *reinterpret_cast<Vec *>(sm.sKV.v[vRow0 + 16] + (vVec ^ ((vRow0 + 16) & 7)) * 8) =
                    packBfToHalfX64(rv1, vOver);
                if (__syncthreads_or(vOver)) {
                    float wPeak = warp<true>(fmaxf(vecMaxAbs(rv0), vecMaxAbs(rv1)));
                    if (!lane)
                        sm.sTileMax[warpId] = wPeak;
                    __syncthreads();
                    if (!tid) {
                        float tp = 0.f;
                        for (int w = 0; w < 16; ++w)
                            tp = fmaxf(tp, sm.sTileMax[w]);
                        int e = __float_as_uint(tp) >> 23;
                        sm.sScale = __uint_as_float((127 + min(6, max(-16, 142 - e))) << 23);
                    }
                    __syncthreads();
                    float vShiftCur = sm.sScale, vMul = KVBaseShift / vShiftCur;
                    *reinterpret_cast<Vec *>(sm.sKV.v[vRow0] + (vVec ^ (vRow0 & 7)) * 8) = scaleBfToHalf(rv0, vShiftCur);
                    *reinterpret_cast<Vec *>(sm.sKV.v[vRow0 + 16] + (vVec ^ ((vRow0 + 16) & 7)) * 8) =
                        scaleBfToHalf(rv1, vShiftCur);
                    __syncthreads();
                    Acc tmp[8]{};
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        uint4 pa = ldmX4(smemAddr(sm.sP, wm * 16 + lane % 16, (vh * 2 + k) * 2 + lane / 16, 8));
#pragma unroll
                        for (int m = 0; m < 8; m += 2) {
                            uint4 vb = ldmX4Trans(smemAddr(sm.sKV.v, k * 16 + lane % 16, wn * 8 + m + lane / 16, 32));
                            mma16816(tmp[m], pa, {vb.x, vb.y});
                            mma16816(tmp[m + 1], pa, {vb.z, vb.w});
                        }
                    }
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        acc[m].x = fmaf(tmp[m].x, vMul, acc[m].x);
                        acc[m].y = fmaf(tmp[m].y, vMul, acc[m].y);
                        acc[m].z = fmaf(tmp[m].z, vMul, acc[m].z);
                        acc[m].w = fmaf(tmp[m].w, vMul, acc[m].w);
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        uint4 pa = ldmX4(smemAddr(sm.sP, wm * 16 + lane % 16, (vh * 2 + k) * 2 + lane / 16, 8));
#pragma unroll
                        for (int m = 0; m < 8; m += 2) {
                            uint4 vb = ldmX4Trans(smemAddr(sm.sKV.v, k * 16 + lane % 16, wn * 8 + m + lane / 16, 32));
                            mma16816(acc[m], pa, {vb.x, vb.y});
                            mma16816(acc[m + 1], pa, {vb.z, vb.w});
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    const float inv0 = (1.f / (ProbBaseShift * KVBaseShift)) / prevSum0;
    const float inv1 = (1.f / (ProbBaseShift * KVBaseShift)) / prevSum1;
    const bool valid0 = (first + r0 < n);
    const bool valid1 = (first + r1 < n);
    const int gateHead = (GateHeads == Heads) ? localHead : qHead;
    const int outHead = (OutHeads == Heads) ? localHead : qHead;
    const size_t gateBase0 = (size_t(first + r0) * GateHeads + gateHead) * 256;
    const size_t gateBase1 = (size_t(first + r1) * GateHeads + gateHead) * 256;
    const size_t outBase0 = (size_t(first + r0) * OutHeads + outHead) * 256;
    const size_t outBase1 = (size_t(first + r1) * OutHeads + outHead) * 256;

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        int col = wn * 64 + m * 8 + p;
        if (valid0) {
            unsigned gu = *reinterpret_cast<const unsigned *>(gate + gateBase0 + col);
            B o0 = b(roundB(acc[m].x * inv0) * roundB(sig(f(B(gu)))));
            B o1 = b(roundB(acc[m].y * inv0) * roundB(sig(f(B(gu >> 16)))));
            *reinterpret_cast<unsigned *>(output + outBase0 + col) = bits(o0, o1);
        }
        if (valid1) {
            unsigned gu = *reinterpret_cast<const unsigned *>(gate + gateBase1 + col);
            B o0 = b(roundB(acc[m].z * inv1) * roundB(sig(f(B(gu)))));
            B o1 = b(roundB(acc[m].w * inv1) * roundB(sig(f(B(gu >> 16)))));
            *reinterpret_cast<unsigned *>(output + outBase1 + col) = bits(o0, o1);
        }
    }
#endif
}

// Eight warps share the KV tiles selected by 32 queries. Smaller query blocks
// reduce the union of sparse groups and expose more independent blocks.
template <int Heads, int QHeads, int OutHeads, int GateHeads, bool DirectHalfKV>
__global__ void __launch_bounds__(256, 2)
flashSparseBr32(const int *base, const B *q, const B *gate, const float *sinks, int n,
                B *output, const B *kvChunk, const B *peChunk, int kvHeads, int headOffset,
                bool interleave8, const int *blockCount, const uint16_t *blockGroups,
                const uint32_t *blockMask, int maxGroups) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int Br = 32, Bc = 64;
    constexpr float KVBaseShift = DirectHalfKV ? 1.f : 64.f;
    constexpr float ProbBaseShift = 512.f;
    constexpr float LOG2E = 1.4426950408889634f;

    const int qBlock = blockIdx.x, localHead = blockIdx.y;
    const int first = qBlock * Br, validQ = min(Br, n - first);
    if (validQ <= 0)
        return;
    const int qHead = interleave8 ? ((localHead & 7) + ((localHead >> 3) * 16) + headOffset)
                                  : (localHead + headOffset);
    const int tid = threadIdx.x, warpId = tid / 32, lane = tid % 32;
    const int wm = warpId / 4, wn = warpId % 4;
    const int g = lane / 4, p = (lane % 4) * 2;
    const int r0 = wm * 16 + g, r1 = wm * 16 + g + 8;
    const int position = *base;

    extern __shared__ __align__(16) unsigned char rawSmem[];
    auto &sm = *reinterpret_cast<FaSmem32 *>(rawSmem);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = warpId * 4 + i, qRow = min(first + r, n - 1);
        Vec v = vec(q + (size_t(qRow) * QHeads + qHead) * 256 + lane * 8);
        float peak = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k)
            peak = fmaxf(peak, fabsf(f(v.x[k])));
        peak = warp<true>(peak);
        int e = __float_as_uint(peak) >> 23;
        int power = min(32, max(-32, 135 - e));
        float qShift = __uint_as_float((127 + power) << 23);
        float qInv = __uint_as_float((127 - power) << 23);
        *reinterpret_cast<Vec *>(sm.sQ[r] + (lane ^ (r & 7)) * 8) = scaleBfToHalf(v, qShift);
        if (!lane)
            sm.sQInv[r] = qInv * 0.0625f * LOG2E;
    }
    __syncthreads();
    const float qScale0 = sm.sQInv[r0] * (1.f / KVBaseShift);
    const float qScale1 = sm.sQInv[r1] * (1.f / KVBaseShift);
    const float sinkVal = sinks[qHead] * LOG2E;
    float prevMax0 = sinkVal, prevMax1 = sinkVal, prevSum0 = 1.f, prevSum1 = 1.f;
    Acc acc[8]{};

    const int numActiveGroups = blockCount[qBlock];
    const uint16_t *bGroups = blockGroups + size_t(qBlock) * maxGroups;
    const uint32_t *bMasks = blockMask + size_t(qBlock) * maxGroups;
    const int tileEnd = numActiveGroups * 4;
    const int maxValidKeyPos = position + first + validQ - 1;
    const int kRow0 = tid / 8, kVec = tid & 7;
    const int vRow0 = tid / 32, vVec = tid & 31;

    for (int tBase = 0; tBase < tileEnd; tBase += Bc) {
        const int tileValid = min(Bc, tileEnd - tBase);
        if (tid < Bc) {
            int gIdx = tBase / 4 + tid / 4;
            if (gIdx < numActiveGroups) {
                sm.sKeyPos[tid] = bGroups[gIdx] * 4 + (tid & 3);
                if ((tid & 3) == 0)
                    sm.sKeyMask[tid / 4] = bMasks[gIdx];
            } else {
                sm.sKeyPos[tid] = maxValidKeyPos + 1;
                if ((tid & 3) == 0)
                    sm.sKeyMask[tid / 4] = 0u;
            }
        }
        __syncthreads();

        Acc s[2]{};
#pragma unroll
        for (int dp = 0; dp < 4; ++dp) {
            int kp0 = min(sm.sKeyPos[kRow0], maxValidKeyPos);
            int kp1 = min(sm.sKeyPos[kRow0 + 32], maxValidKeyPos);
            Vec raw0 = (dp < 3) ? vec(kvChunk + (size_t(kp0) * kvHeads + localHead) * 448 + dp * 64 + kVec * 8)
                                : vec(peChunk + size_t(kp0) * 64 + kVec * 8);
            Vec raw1 = (dp < 3) ? vec(kvChunk + (size_t(kp1) * kvHeads + localHead) * 448 + dp * 64 + kVec * 8)
                                : vec(peChunk + size_t(kp1) * 64 + kVec * 8);
            if constexpr (DirectHalfKV) {
                if (dp < 3) {
                    *reinterpret_cast<Vec *>(sm.sKV.k[kRow0] + (kVec ^ (kRow0 & 7)) * 8) = raw0;
                    *reinterpret_cast<Vec *>(sm.sKV.k[kRow0 + 32] + (kVec ^ ((kRow0 + 32) & 7)) * 8) = raw1;
                } else {
                    *reinterpret_cast<Vec *>(sm.sKV.k[kRow0] + (kVec ^ (kRow0 & 7)) * 8) = scaleBfToHalf(raw0, 1.f);
                    *reinterpret_cast<Vec *>(sm.sKV.k[kRow0 + 32] + (kVec ^ ((kRow0 + 32) & 7)) * 8) =
                        scaleBfToHalf(raw1, 1.f);
                }
                __syncthreads();
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint4 qa = ldmX4(smemAddr(sm.sQ, wm * 16 + lane % 16, (dp * 4 + k) * 2 + lane / 16, 32));
                    uint2 kb0 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + lane % 8, k * 2 + (lane / 8) % 2, 8));
                    uint2 kb1 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + 8 + lane % 8, k * 2 + (lane / 8) % 2, 8));
                    mma16816(s[0], qa, kb0);
                    mma16816(s[1], qa, kb1);
                }
            } else {
                bool kOver = false;
                *reinterpret_cast<Vec *>(sm.sKV.k[kRow0] + (kVec ^ (kRow0 & 7)) * 8) = packBfToHalfX64(raw0, kOver);
                *reinterpret_cast<Vec *>(sm.sKV.k[kRow0 + 32] + (kVec ^ ((kRow0 + 32) & 7)) * 8) =
                    packBfToHalfX64(raw1, kOver);
                if (__syncthreads_or(kOver)) {
                    float wPeak = warp<true>(fmaxf(vecMaxAbs(raw0), vecMaxAbs(raw1)));
                    if (!lane)
                        sm.sTileMax[warpId] = wPeak;
                    __syncthreads();
                    if (!tid) {
                        float tp = 0.f;
                        for (int w = 0; w < 8; ++w)
                            tp = fmaxf(tp, sm.sTileMax[w]);
                        int e = __float_as_uint(tp) >> 23;
                        sm.sScale = __uint_as_float((127 + min(6, max(-16, 142 - e))) << 23);
                    }
                    __syncthreads();
                    float sh = sm.sScale, mul = KVBaseShift / sh;
                    *reinterpret_cast<Vec *>(sm.sKV.k[kRow0] + (kVec ^ (kRow0 & 7)) * 8) = scaleBfToHalf(raw0, sh);
                    *reinterpret_cast<Vec *>(sm.sKV.k[kRow0 + 32] + (kVec ^ ((kRow0 + 32) & 7)) * 8) =
                        scaleBfToHalf(raw1, sh);
                    __syncthreads();
                    Acc sp[2]{};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        uint4 qa = ldmX4(smemAddr(sm.sQ, wm * 16 + lane % 16, (dp * 4 + k) * 2 + lane / 16, 32));
                        uint2 kb0 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + lane % 8, k * 2 + (lane / 8) % 2, 8));
                        uint2 kb1 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + 8 + lane % 8, k * 2 + (lane / 8) % 2, 8));
                        mma16816(sp[0], qa, kb0);
                        mma16816(sp[1], qa, kb1);
                    }
                    for (int j = 0; j < 2; ++j) {
                        s[j].x = fmaf(sp[j].x, mul, s[j].x);
                        s[j].y = fmaf(sp[j].y, mul, s[j].y);
                        s[j].z = fmaf(sp[j].z, mul, s[j].z);
                        s[j].w = fmaf(sp[j].w, mul, s[j].w);
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        uint4 qa = ldmX4(smemAddr(sm.sQ, wm * 16 + lane % 16, (dp * 4 + k) * 2 + lane / 16, 32));
                        uint2 kb0 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + lane % 8, k * 2 + (lane / 8) % 2, 8));
                        uint2 kb1 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + 8 + lane % 8, k * 2 + (lane / 8) % 2, 8));
                        mma16816(s[0], qa, kb0);
                        mma16816(s[1], qa, kb1);
                    }
                }
            }
            if (dp < 3)
                __syncthreads();
        }

        const int qPos0 = position + first + r0, qPos1 = position + first + r1;
        float mx0 = -CUDART_INF_F, mx1 = -CUDART_INF_F;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int c0 = wn * 16 + j * 8 + p, c1 = c0 + 1;
            int kp0 = sm.sKeyPos[c0], kp1 = sm.sKeyPos[c1];
            uint32_t m0 = sm.sKeyMask[c0 / 4], m1 = sm.sKeyMask[c1 / 4];
            s[j].x = ((c0 < tileValid) && (kp0 <= qPos0) && ((m0 >> r0) & 1u)) ? s[j].x * qScale0 : -CUDART_INF_F;
            s[j].y = ((c1 < tileValid) && (kp1 <= qPos0) && ((m1 >> r0) & 1u)) ? s[j].y * qScale0 : -CUDART_INF_F;
            s[j].z = ((c0 < tileValid) && (kp0 <= qPos1) && ((m0 >> r1) & 1u)) ? s[j].z * qScale1 : -CUDART_INF_F;
            s[j].w = ((c1 < tileValid) && (kp1 <= qPos1) && ((m1 >> r1) & 1u)) ? s[j].w * qScale1 : -CUDART_INF_F;
            mx0 = fmaxf(mx0, fmaxf(s[j].x, s[j].y));
            mx1 = fmaxf(mx1, fmaxf(s[j].z, s[j].w));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        if ((lane & 3) == 0) {
            sm.smMax[r0][wn] = mx0;
            sm.smMax[r1][wn] = mx1;
        }
        __syncthreads();

        float newMax0 = fmaxf(prevMax0, fmaxf(fmaxf(sm.smMax[r0][0], sm.smMax[r0][1]),
                                              fmaxf(sm.smMax[r0][2], sm.smMax[r0][3])));
        float newMax1 = fmaxf(prevMax1, fmaxf(fmaxf(sm.smMax[r1][0], sm.smMax[r1][1]),
                                              fmaxf(sm.smMax[r1][2], sm.smMax[r1][3])));
        float alpha0 = exp2f(prevMax0 - newMax0), alpha1 = exp2f(prevMax1 - newMax1);
        float tSum0 = 0.f, tSum1 = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float e00 = exp2f(s[j].x - newMax0), e01 = exp2f(s[j].y - newMax0);
            float e10 = exp2f(s[j].z - newMax1), e11 = exp2f(s[j].w - newMax1);
            tSum0 += e00 + e01;
            tSum1 += e10 + e11;
            int vecCol = wn * 2 + j;
            *reinterpret_cast<half2 *>(sm.sP[r0] + (vecCol ^ (r0 & 7)) * 8 + p) =
                __floats2half2_rn(e00 * ProbBaseShift, e01 * ProbBaseShift);
            *reinterpret_cast<half2 *>(sm.sP[r1] + (vecCol ^ (r1 & 7)) * 8 + p) =
                __floats2half2_rn(e10 * ProbBaseShift, e11 * ProbBaseShift);
        }
        tSum0 += __shfl_xor_sync(0xffffffff, tSum0, 1);
        tSum0 += __shfl_xor_sync(0xffffffff, tSum0, 2);
        tSum1 += __shfl_xor_sync(0xffffffff, tSum1, 1);
        tSum1 += __shfl_xor_sync(0xffffffff, tSum1, 2);
        if ((lane & 3) == 0) {
            sm.smSum[r0][wn] = tSum0;
            sm.smSum[r1][wn] = tSum1;
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            acc[m].x *= alpha0;
            acc[m].y *= alpha0;
            acc[m].z *= alpha1;
            acc[m].w *= alpha1;
        }
        __syncthreads();
        prevSum0 = prevSum0 * alpha0 + (sm.smSum[r0][0] + sm.smSum[r0][1] + sm.smSum[r0][2] + sm.smSum[r0][3]);
        prevSum1 = prevSum1 * alpha1 + (sm.smSum[r1][0] + sm.smSum[r1][1] + sm.smSum[r1][2] + sm.smSum[r1][3]);
        prevMax0 = newMax0;
        prevMax1 = newMax1;

        for (int vh = 0; vh < 4; ++vh) {
            int kBase = vh * 16;
            if (kBase >= tileValid)
                break;
            Vec rv0 = vec(kvChunk + (size_t(min(sm.sKeyPos[kBase + vRow0], maxValidKeyPos)) * kvHeads + localHead) * 448 +
                          192 + vVec * 8);
            Vec rv1 = vec(kvChunk + (size_t(min(sm.sKeyPos[kBase + vRow0 + 8], maxValidKeyPos)) * kvHeads + localHead) * 448 +
                          192 + vVec * 8);
            if constexpr (DirectHalfKV) {
                *reinterpret_cast<Vec *>(sm.sKV.v[vRow0] + (vVec ^ (vRow0 & 7)) * 8) = rv0;
                *reinterpret_cast<Vec *>(sm.sKV.v[vRow0 + 8] + (vVec ^ ((vRow0 + 8) & 7)) * 8) = rv1;
                __syncthreads();
                uint4 pa = ldmX4(smemAddr(sm.sP, wm * 16 + lane % 16, vh * 2 + lane / 16, 8));
#pragma unroll
                for (int m = 0; m < 8; m += 2) {
                    uint4 vb = ldmX4Trans(smemAddr(sm.sKV.v, lane % 16, wn * 8 + m + lane / 16, 32));
                    mma16816(acc[m], pa, {vb.x, vb.y});
                    mma16816(acc[m + 1], pa, {vb.z, vb.w});
                }
            } else {
                bool vOver = false;
                *reinterpret_cast<Vec *>(sm.sKV.v[vRow0] + (vVec ^ (vRow0 & 7)) * 8) = packBfToHalfX64(rv0, vOver);
                *reinterpret_cast<Vec *>(sm.sKV.v[vRow0 + 8] + (vVec ^ ((vRow0 + 8) & 7)) * 8) =
                    packBfToHalfX64(rv1, vOver);
                if (__syncthreads_or(vOver)) {
                    float wPeak = warp<true>(fmaxf(vecMaxAbs(rv0), vecMaxAbs(rv1)));
                    if (!lane)
                        sm.sTileMax[warpId] = wPeak;
                    __syncthreads();
                    if (!tid) {
                        float tp = 0.f;
                        for (int w = 0; w < 8; ++w)
                            tp = fmaxf(tp, sm.sTileMax[w]);
                        int e = __float_as_uint(tp) >> 23;
                        sm.sScale = __uint_as_float((127 + min(6, max(-16, 142 - e))) << 23);
                    }
                    __syncthreads();
                    float sh = sm.sScale, mul = KVBaseShift / sh;
                    *reinterpret_cast<Vec *>(sm.sKV.v[vRow0] + (vVec ^ (vRow0 & 7)) * 8) = scaleBfToHalf(rv0, sh);
                    *reinterpret_cast<Vec *>(sm.sKV.v[vRow0 + 8] + (vVec ^ ((vRow0 + 8) & 7)) * 8) =
                        scaleBfToHalf(rv1, sh);
                    __syncthreads();
                    Acc tmp[8]{};
                    uint4 pa = ldmX4(smemAddr(sm.sP, wm * 16 + lane % 16, vh * 2 + lane / 16, 8));
#pragma unroll
                    for (int m = 0; m < 8; m += 2) {
                        uint4 vb = ldmX4Trans(smemAddr(sm.sKV.v, lane % 16, wn * 8 + m + lane / 16, 32));
                        mma16816(tmp[m], pa, {vb.x, vb.y});
                        mma16816(tmp[m + 1], pa, {vb.z, vb.w});
                    }
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        acc[m].x = fmaf(tmp[m].x, mul, acc[m].x);
                        acc[m].y = fmaf(tmp[m].y, mul, acc[m].y);
                        acc[m].z = fmaf(tmp[m].z, mul, acc[m].z);
                        acc[m].w = fmaf(tmp[m].w, mul, acc[m].w);
                    }
                } else {
                    uint4 pa = ldmX4(smemAddr(sm.sP, wm * 16 + lane % 16, vh * 2 + lane / 16, 8));
#pragma unroll
                    for (int m = 0; m < 8; m += 2) {
                        uint4 vb = ldmX4Trans(smemAddr(sm.sKV.v, lane % 16, wn * 8 + m + lane / 16, 32));
                        mma16816(acc[m], pa, {vb.x, vb.y});
                        mma16816(acc[m + 1], pa, {vb.z, vb.w});
                    }
                }
            }
            __syncthreads();
        }
    }

    const float inv0 = (1.f / (ProbBaseShift * KVBaseShift)) / prevSum0;
    const float inv1 = (1.f / (ProbBaseShift * KVBaseShift)) / prevSum1;
    const int gateHead = (GateHeads == Heads) ? localHead : qHead;
    const int outHead = (OutHeads == Heads) ? localHead : qHead;
    const size_t gateBase0 = (size_t(first + r0) * GateHeads + gateHead) * 256;
    const size_t gateBase1 = (size_t(first + r1) * GateHeads + gateHead) * 256;
    const size_t outBase0 = (size_t(first + r0) * OutHeads + outHead) * 256;
    const size_t outBase1 = (size_t(first + r1) * OutHeads + outHead) * 256;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        int col = wn * 64 + m * 8 + p;
        if (first + r0 < n) {
            unsigned gu = *reinterpret_cast<const unsigned *>(gate + gateBase0 + col);
            B o0 = b(roundB(acc[m].x * inv0) * roundB(sig(f(B(gu)))));
            B o1 = b(roundB(acc[m].y * inv0) * roundB(sig(f(B(gu >> 16)))));
            *reinterpret_cast<unsigned *>(output + outBase0 + col) = bits(o0, o1);
        }
        if (first + r1 < n) {
            unsigned gu = *reinterpret_cast<const unsigned *>(gate + gateBase1 + col);
            B o0 = b(roundB(acc[m].z * inv1) * roundB(sig(f(B(gu)))));
            B o1 = b(roundB(acc[m].w * inv1) * roundB(sig(f(B(gu >> 16)))));
            *reinterpret_cast<unsigned *>(output + outBase1 + col) = bits(o0, o1);
        }
    }
#endif
}

inline size_t sparseWorkBytes(int n, int maxGroups) {
    size_t nb = (n + 31) / 32;
    size_t off1 = (nb * sizeof(int) + 255) & ~size_t(255);
    size_t off2 = off1 + ((nb * size_t(maxGroups) * sizeof(uint16_t) + 255) & ~size_t(255));
    return off2 + nb * size_t(maxGroups) * sizeof(uint32_t);
}

inline void sparseWorkPtrs(void *work, int n, int maxGroups, int *&blockCount, uint16_t *&blockGroups,
                           uint32_t *&blockMask) {
    auto *p = static_cast<unsigned char *>(work);
    size_t nb = (n + 31) / 32;
    size_t off1 = (nb * sizeof(int) + 255) & ~size_t(255);
    size_t off2 = off1 + ((nb * size_t(maxGroups) * sizeof(uint16_t) + 255) & ~size_t(255));
    blockCount = reinterpret_cast<int *>(p);
    blockGroups = reinterpret_cast<uint16_t *>(p + off1);
    blockMask = reinterpret_cast<uint32_t *>(p + off2);
}

template <int Mode, int Heads, int QHeads = Heads, int OutHeads = Heads, int GateHeads = QHeads,
          bool DirectHalfKV = false>
inline void launchFlashSm75(cudaStream_t stream, const int *base, Cache cache, const B *q, const B *gate,
                            const float *sinks, int n, B *output, const B *kvChunk, const B *peChunk,
                            int kvHeads, int headOffset, bool interleave8 = false) {
    constexpr auto k = flashAttentionSm75<Mode, Heads, QHeads, OutHeads, GateHeads, DirectHalfKV>;
    configureKernel<k, cudaFuncAttributeMaxDynamicSharedMemorySize, FaSmemBytes>();
    k<<<dim3((n + 63) / 64, Heads), 512, FaSmemBytes, stream>>>(
        base, cache, q, gate, sinks, n, output, kvChunk, peChunk, kvHeads, headOffset, interleave8);
}

template <int Heads, int QHeads, int OutHeads, int GateHeads, bool DirectHalfKV>
inline void launchFlashSparseBr32(cudaStream_t stream, const int *base, const B *q, const B *gate,
                                  const float *sinks, int n, B *output, const B *kvChunk, const B *peChunk,
                                  int kvHeads, int headOffset, bool interleave8,
                                  const int *blockCount, const uint16_t *blockGroups,
                                  const uint32_t *blockMask, int maxGroups) {
    constexpr auto k = flashSparseBr32<Heads, QHeads, OutHeads, GateHeads, DirectHalfKV>;
    configureKernel<k, cudaFuncAttributePreferredSharedMemoryCarveout, 100>();
    k<<<dim3((n + 31) / 32, Heads), 256, FaSmem32Bytes, stream>>>(
        base, q, gate, sinks, n, output, kvChunk, peChunk, kvHeads, headOffset, interleave8,
        blockCount, blockGroups, blockMask, maxGroups);
}

// Process compacted KV segments with the same 32 x 64 sparse tile.
// Carry the FP32 numerator sum(exp2(s - m) * V) across segment boundaries.
template <int Heads, int QHeads, int OutHeads, int GateHeads, bool DirectHalfKV>
__global__ void __launch_bounds__(256, 2)
flashSparseBr32Seg(const int *base, const B *q, const B *gate, const float *sinks, int n,
                   B *output, const B *kvChunk, const B *peChunk, int kvHeads, int headOffset,
                   bool interleave8, const int *blockCount, const uint16_t *blockGroups,
                   const uint32_t *blockMask, int segCnt, int segTokens, const int *segOrigGroups,
                   float *stateAcc, float2 *stateMS, bool isFirst, bool isLast, bool localQuery) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int Br = 32, Bc = 64;
    constexpr float KVBaseShift = DirectHalfKV ? 1.f : 64.f;
    constexpr float ProbBaseShift = 512.f;
    constexpr float AccScale = ProbBaseShift * KVBaseShift;
    constexpr float InvAccScale = 1.f / AccScale;
    constexpr float LOG2E = 1.4426950408889634f;

    const int qBlock = blockIdx.x, localHead = blockIdx.y;
    const int first = qBlock * Br, validQ = min(Br, n - first);
    if (validQ <= 0)
        return;
    const int numActiveGroups = blockCount[qBlock];
    if (!isFirst && !isLast && numActiveGroups == 0)
        return;

    const int qHead = interleave8 ? ((localHead & 7) + ((localHead >> 3) * 16) + headOffset)
                                  : (localHead + headOffset);
    const int tid = threadIdx.x, warpId = tid / 32, lane = tid % 32;
    const int wm = warpId / 4, wn = warpId % 4;
    const int g = lane / 4, p = (lane % 4) * 2;
    const int r0 = wm * 16 + g, r1 = wm * 16 + g + 8;
    const int position = *base;

    extern __shared__ __align__(16) unsigned char rawSmem[];
    auto &sm = *reinterpret_cast<FaSmem32 *>(rawSmem);

    const float sinkVal = sinks[qHead] * LOG2E;
    float prevMax0 = sinkVal, prevMax1 = sinkVal, prevSum0 = 1.f, prevSum1 = 1.f;
    Acc acc[8]{};
    const size_t stateRow0 = size_t(localHead) * n + first + r0;
    const size_t stateRow1 = size_t(localHead) * n + first + r1;

    if (!isFirst) {
        if (first + r0 < n) {
            float2 ms0 = stateMS[stateRow0];
            prevMax0 = ms0.x;
            prevSum0 = ms0.y;
        }
        if (first + r1 < n) {
            float2 ms1 = stateMS[stateRow1];
            prevMax1 = ms1.x;
            prevSum1 = ms1.y;
        }
        const size_t stateBase0 = stateRow0 * 256;
        const size_t stateBase1 = stateRow1 * 256;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            int col = wn * 64 + m * 8 + p;
            if (first + r0 < n) {
                float2 a0 = *reinterpret_cast<const float2 *>(stateAcc + stateBase0 + col);
                acc[m].x = a0.x * AccScale;
                acc[m].y = a0.y * AccScale;
            }
            if (first + r1 < n) {
                float2 a1 = *reinterpret_cast<const float2 *>(stateAcc + stateBase1 + col);
                acc[m].z = a1.x * AccScale;
                acc[m].w = a1.y * AccScale;
            }
        }
    }

    if (numActiveGroups > 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = warpId * 4 + i, qRow = min(first + r, n - 1);
            size_t rowHead = localQuery ? size_t(qRow) * Heads + localHead : size_t(qRow) * QHeads + qHead;
            Vec v = vec(q + rowHead * 256 + lane * 8);
            float peak = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k)
                peak = fmaxf(peak, fabsf(f(v.x[k])));
            peak = warp<true>(peak);
            int e = __float_as_uint(peak) >> 23;
            int power = min(32, max(-32, 135 - e));
            float qShift = __uint_as_float((127 + power) << 23);
            float qInv = __uint_as_float((127 - power) << 23);
            *reinterpret_cast<Vec *>(sm.sQ[r] + (lane ^ (r & 7)) * 8) = scaleBfToHalf(v, qShift);
            if (!lane)
                sm.sQInv[r] = qInv * 0.0625f * LOG2E;
        }
        __syncthreads();
        const float qScale0 = sm.sQInv[r0] * (1.f / KVBaseShift);
        const float qScale1 = sm.sQInv[r1] * (1.f / KVBaseShift);

        const uint16_t *bGroups = blockGroups + size_t(qBlock) * segCnt;
        const uint32_t *bMasks = blockMask + size_t(qBlock) * segCnt;
        const int tileEnd = numActiveGroups * 4;
        const int kRow0 = tid / 8, kVec = tid & 7;
        const int vRow0 = tid / 32, vVec = tid & 31;

        for (int tBase = 0; tBase < tileEnd; tBase += Bc) {
            const int tileValid = min(Bc, tileEnd - tBase);
            if (tid < Bc) {
                int gIdx = tBase / 4 + tid / 4;
                if (gIdx < numActiveGroups) {
                    int lg = bGroups[gIdx];
                    sm.sKeyPos[tid] = min(lg * 4 + (tid & 3), segTokens - 1);
                    sm.sKeyOrig[tid] = segOrigGroups[lg] * 4 + (tid & 3);
                    if ((tid & 3) == 0)
                        sm.sKeyMask[tid / 4] = bMasks[gIdx];
                } else {
                    sm.sKeyPos[tid] = 0;
                    sm.sKeyOrig[tid] = 0x7fffffff;
                    if ((tid & 3) == 0)
                        sm.sKeyMask[tid / 4] = 0u;
                }
            }
            __syncthreads();

            Acc s[2]{};
#pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
                int kl0 = sm.sKeyPos[kRow0];
                int kl1 = sm.sKeyPos[kRow0 + 32];
                Vec raw0 = (dp < 3) ? vec(kvChunk + (size_t(kl0) * kvHeads + localHead) * 448 + dp * 64 + kVec * 8)
                                    : vec(peChunk + size_t(kl0) * 64 + kVec * 8);
                Vec raw1 = (dp < 3) ? vec(kvChunk + (size_t(kl1) * kvHeads + localHead) * 448 + dp * 64 + kVec * 8)
                                    : vec(peChunk + size_t(kl1) * 64 + kVec * 8);
                if constexpr (DirectHalfKV) {
                    if (dp < 3) {
                        *reinterpret_cast<Vec *>(sm.sKV.k[kRow0] + (kVec ^ (kRow0 & 7)) * 8) = raw0;
                        *reinterpret_cast<Vec *>(sm.sKV.k[kRow0 + 32] + (kVec ^ ((kRow0 + 32) & 7)) * 8) = raw1;
                    } else {
                        *reinterpret_cast<Vec *>(sm.sKV.k[kRow0] + (kVec ^ (kRow0 & 7)) * 8) = scaleBfToHalf(raw0, 1.f);
                        *reinterpret_cast<Vec *>(sm.sKV.k[kRow0 + 32] + (kVec ^ ((kRow0 + 32) & 7)) * 8) =
                            scaleBfToHalf(raw1, 1.f);
                    }
                    __syncthreads();
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        uint4 qa = ldmX4(smemAddr(sm.sQ, wm * 16 + lane % 16, (dp * 4 + k) * 2 + lane / 16, 32));
                        uint2 kb0 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + lane % 8, k * 2 + (lane / 8) % 2, 8));
                        uint2 kb1 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + 8 + lane % 8, k * 2 + (lane / 8) % 2, 8));
                        mma16816(s[0], qa, kb0);
                        mma16816(s[1], qa, kb1);
                    }
                } else {
                    bool kOver = false;
                    *reinterpret_cast<Vec *>(sm.sKV.k[kRow0] + (kVec ^ (kRow0 & 7)) * 8) = packBfToHalfX64(raw0, kOver);
                    *reinterpret_cast<Vec *>(sm.sKV.k[kRow0 + 32] + (kVec ^ ((kRow0 + 32) & 7)) * 8) =
                        packBfToHalfX64(raw1, kOver);
                    if (__syncthreads_or(kOver)) {
                        float wPeak = warp<true>(fmaxf(vecMaxAbs(raw0), vecMaxAbs(raw1)));
                        if (!lane)
                            sm.sTileMax[warpId] = wPeak;
                        __syncthreads();
                        if (!tid) {
                            float tp = 0.f;
                            for (int w = 0; w < 8; ++w)
                                tp = fmaxf(tp, sm.sTileMax[w]);
                            int e = __float_as_uint(tp) >> 23;
                            sm.sScale = __uint_as_float((127 + min(6, max(-16, 142 - e))) << 23);
                        }
                        __syncthreads();
                        float sh = sm.sScale, mul = KVBaseShift / sh;
                        *reinterpret_cast<Vec *>(sm.sKV.k[kRow0] + (kVec ^ (kRow0 & 7)) * 8) = scaleBfToHalf(raw0, sh);
                        *reinterpret_cast<Vec *>(sm.sKV.k[kRow0 + 32] + (kVec ^ ((kRow0 + 32) & 7)) * 8) =
                            scaleBfToHalf(raw1, sh);
                        __syncthreads();
                        Acc sp[2]{};
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            uint4 qa = ldmX4(smemAddr(sm.sQ, wm * 16 + lane % 16, (dp * 4 + k) * 2 + lane / 16, 32));
                            uint2 kb0 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + lane % 8, k * 2 + (lane / 8) % 2, 8));
                            uint2 kb1 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + 8 + lane % 8, k * 2 + (lane / 8) % 2, 8));
                            mma16816(sp[0], qa, kb0);
                            mma16816(sp[1], qa, kb1);
                        }
                        for (int j = 0; j < 2; ++j) {
                            s[j].x = fmaf(sp[j].x, mul, s[j].x);
                            s[j].y = fmaf(sp[j].y, mul, s[j].y);
                            s[j].z = fmaf(sp[j].z, mul, s[j].z);
                            s[j].w = fmaf(sp[j].w, mul, s[j].w);
                        }
                    } else {
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            uint4 qa = ldmX4(smemAddr(sm.sQ, wm * 16 + lane % 16, (dp * 4 + k) * 2 + lane / 16, 32));
                            uint2 kb0 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + lane % 8, k * 2 + (lane / 8) % 2, 8));
                            uint2 kb1 = ldmX2(smemAddr(sm.sKV.k, wn * 16 + 8 + lane % 8, k * 2 + (lane / 8) % 2, 8));
                            mma16816(s[0], qa, kb0);
                            mma16816(s[1], qa, kb1);
                        }
                    }
                }
                if (dp < 3)
                    __syncthreads();
            }

            const int qPos0 = position + first + r0, qPos1 = position + first + r1;
            float mx0 = -CUDART_INF_F, mx1 = -CUDART_INF_F;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int c0 = wn * 16 + j * 8 + p, c1 = c0 + 1;
                int kp0 = sm.sKeyOrig[c0], kp1 = sm.sKeyOrig[c1];
                uint32_t m0 = sm.sKeyMask[c0 / 4], m1 = sm.sKeyMask[c1 / 4];
                s[j].x = ((c0 < tileValid) && (kp0 <= qPos0) && ((m0 >> r0) & 1u)) ? s[j].x * qScale0 : -CUDART_INF_F;
                s[j].y = ((c1 < tileValid) && (kp1 <= qPos0) && ((m1 >> r0) & 1u)) ? s[j].y * qScale0 : -CUDART_INF_F;
                s[j].z = ((c0 < tileValid) && (kp0 <= qPos1) && ((m0 >> r1) & 1u)) ? s[j].z * qScale1 : -CUDART_INF_F;
                s[j].w = ((c1 < tileValid) && (kp1 <= qPos1) && ((m1 >> r1) & 1u)) ? s[j].w * qScale1 : -CUDART_INF_F;
                mx0 = fmaxf(mx0, fmaxf(s[j].x, s[j].y));
                mx1 = fmaxf(mx1, fmaxf(s[j].z, s[j].w));
            }
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
            if ((lane & 3) == 0) {
                sm.smMax[r0][wn] = mx0;
                sm.smMax[r1][wn] = mx1;
            }
            __syncthreads();

            float newMax0 = fmaxf(prevMax0, fmaxf(fmaxf(sm.smMax[r0][0], sm.smMax[r0][1]),
                                                  fmaxf(sm.smMax[r0][2], sm.smMax[r0][3])));
            float newMax1 = fmaxf(prevMax1, fmaxf(fmaxf(sm.smMax[r1][0], sm.smMax[r1][1]),
                                                  fmaxf(sm.smMax[r1][2], sm.smMax[r1][3])));
            auto value = [&](int row) {
                return vec(kvChunk + (size_t(sm.sKeyPos[row]) * kvHeads + localHead) * 448 + 192 + vVec * 8);
            };
            Vec v0 = value(vRow0), v1 = value(vRow0 + 8);
            float alpha0 = exp2f(prevMax0 - newMax0), alpha1 = exp2f(prevMax1 - newMax1);
            float tSum0 = 0.f, tSum1 = 0.f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float e00 = exp2f(s[j].x - newMax0), e01 = exp2f(s[j].y - newMax0);
                float e10 = exp2f(s[j].z - newMax1), e11 = exp2f(s[j].w - newMax1);
                tSum0 += e00 + e01;
                tSum1 += e10 + e11;
                int vecCol = wn * 2 + j;
                *reinterpret_cast<half2 *>(sm.sP[r0] + (vecCol ^ (r0 & 7)) * 8 + p) =
                    __floats2half2_rn(e00 * ProbBaseShift, e01 * ProbBaseShift);
                *reinterpret_cast<half2 *>(sm.sP[r1] + (vecCol ^ (r1 & 7)) * 8 + p) =
                    __floats2half2_rn(e10 * ProbBaseShift, e11 * ProbBaseShift);
            }
            tSum0 += __shfl_xor_sync(0xffffffff, tSum0, 1);
            tSum0 += __shfl_xor_sync(0xffffffff, tSum0, 2);
            tSum1 += __shfl_xor_sync(0xffffffff, tSum1, 1);
            tSum1 += __shfl_xor_sync(0xffffffff, tSum1, 2);
            if ((lane & 3) == 0) {
                sm.smSum[r0][wn] = tSum0;
                sm.smSum[r1][wn] = tSum1;
            }
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                acc[m].x *= alpha0;
                acc[m].y *= alpha0;
                acc[m].z *= alpha1;
                acc[m].w *= alpha1;
            }
            __syncthreads();
            prevSum0 = prevSum0 * alpha0 + (sm.smSum[r0][0] + sm.smSum[r0][1] + sm.smSum[r0][2] + sm.smSum[r0][3]);
            prevSum1 = prevSum1 * alpha1 + (sm.smSum[r1][0] + sm.smSum[r1][1] + sm.smSum[r1][2] + sm.smSum[r1][3]);
            prevMax0 = newMax0;
            prevMax1 = newMax1;

#pragma unroll
            for (int vh = 0; vh < 4; ++vh) {
                int kBase = vh * 16;
                if (kBase >= tileValid)
                    break;
                Vec rv0 = v0, rv1 = v1;
                if (vh < 3) {
                    v0 = value(kBase + 16 + vRow0);
                    v1 = value(kBase + 24 + vRow0);
                }
                if constexpr (DirectHalfKV) {
                    *reinterpret_cast<Vec *>(sm.sKV.v[vRow0] + (vVec ^ (vRow0 & 7)) * 8) = rv0;
                    *reinterpret_cast<Vec *>(sm.sKV.v[vRow0 + 8] + (vVec ^ ((vRow0 + 8) & 7)) * 8) = rv1;
                    __syncthreads();
                    uint4 pa = ldmX4(smemAddr(sm.sP, wm * 16 + lane % 16, vh * 2 + lane / 16, 8));
#pragma unroll
                    for (int m = 0; m < 8; m += 2) {
                        uint4 vb = ldmX4Trans(smemAddr(sm.sKV.v, lane % 16, wn * 8 + m + lane / 16, 32));
                        mma16816(acc[m], pa, {vb.x, vb.y});
                        mma16816(acc[m + 1], pa, {vb.z, vb.w});
                    }
                } else {
                    bool vOver = false;
                    *reinterpret_cast<Vec *>(sm.sKV.v[vRow0] + (vVec ^ (vRow0 & 7)) * 8) = packBfToHalfX64(rv0, vOver);
                    *reinterpret_cast<Vec *>(sm.sKV.v[vRow0 + 8] + (vVec ^ ((vRow0 + 8) & 7)) * 8) =
                        packBfToHalfX64(rv1, vOver);
                    if (__syncthreads_or(vOver)) {
                        float wPeak = warp<true>(fmaxf(vecMaxAbs(rv0), vecMaxAbs(rv1)));
                        if (!lane)
                            sm.sTileMax[warpId] = wPeak;
                        __syncthreads();
                        if (!tid) {
                            float tp = 0.f;
                            for (int w = 0; w < 8; ++w)
                                tp = fmaxf(tp, sm.sTileMax[w]);
                            int e = __float_as_uint(tp) >> 23;
                            sm.sScale = __uint_as_float((127 + min(6, max(-16, 142 - e))) << 23);
                        }
                        __syncthreads();
                        float sh = sm.sScale, mul = KVBaseShift / sh;
                        *reinterpret_cast<Vec *>(sm.sKV.v[vRow0] + (vVec ^ (vRow0 & 7)) * 8) = scaleBfToHalf(rv0, sh);
                        *reinterpret_cast<Vec *>(sm.sKV.v[vRow0 + 8] + (vVec ^ ((vRow0 + 8) & 7)) * 8) =
                            scaleBfToHalf(rv1, sh);
                        __syncthreads();
                        Acc tmp[8]{};
                        uint4 pa = ldmX4(smemAddr(sm.sP, wm * 16 + lane % 16, vh * 2 + lane / 16, 8));
#pragma unroll
                        for (int m = 0; m < 8; m += 2) {
                            uint4 vb = ldmX4Trans(smemAddr(sm.sKV.v, lane % 16, wn * 8 + m + lane / 16, 32));
                            mma16816(tmp[m], pa, {vb.x, vb.y});
                            mma16816(tmp[m + 1], pa, {vb.z, vb.w});
                        }
#pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            acc[m].x = fmaf(tmp[m].x, mul, acc[m].x);
                            acc[m].y = fmaf(tmp[m].y, mul, acc[m].y);
                            acc[m].z = fmaf(tmp[m].z, mul, acc[m].z);
                            acc[m].w = fmaf(tmp[m].w, mul, acc[m].w);
                        }
                    } else {
                        uint4 pa = ldmX4(smemAddr(sm.sP, wm * 16 + lane % 16, vh * 2 + lane / 16, 8));
#pragma unroll
                        for (int m = 0; m < 8; m += 2) {
                            uint4 vb = ldmX4Trans(smemAddr(sm.sKV.v, lane % 16, wn * 8 + m + lane / 16, 32));
                            mma16816(acc[m], pa, {vb.x, vb.y});
                            mma16816(acc[m + 1], pa, {vb.z, vb.w});
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    if (!isLast) {
        const size_t stateBase0 = stateRow0 * 256;
        const size_t stateBase1 = stateRow1 * 256;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            int col = wn * 64 + m * 8 + p;
            if (first + r0 < n)
                *reinterpret_cast<float2 *>(stateAcc + stateBase0 + col) =
                    make_float2(acc[m].x * InvAccScale, acc[m].y * InvAccScale);
            if (first + r1 < n)
                *reinterpret_cast<float2 *>(stateAcc + stateBase1 + col) =
                    make_float2(acc[m].z * InvAccScale, acc[m].w * InvAccScale);
        }
        if (wn == 0 && (lane & 3) == 0) {
            if (first + r0 < n)
                stateMS[stateRow0] = make_float2(prevMax0, prevSum0);
            if (first + r1 < n)
                stateMS[stateRow1] = make_float2(prevMax1, prevSum1);
        }
    } else {
        const float inv0 = InvAccScale / prevSum0;
        const float inv1 = InvAccScale / prevSum1;
        const int gateHead = (GateHeads == Heads) ? localHead : qHead;
        const int outHead = (OutHeads == Heads) ? localHead : qHead;
        const size_t gateBase0 = (size_t(first + r0) * GateHeads + gateHead) * 256;
        const size_t gateBase1 = (size_t(first + r1) * GateHeads + gateHead) * 256;
        const size_t outBase0 = (size_t(first + r0) * OutHeads + outHead) * 256;
        const size_t outBase1 = (size_t(first + r1) * OutHeads + outHead) * 256;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            int col = wn * 64 + m * 8 + p;
            if (first + r0 < n) {
                unsigned gu = *reinterpret_cast<const unsigned *>(gate + gateBase0 + col);
                B o0 = b(roundB(acc[m].x * inv0) * roundB(sig(f(B(gu)))));
                B o1 = b(roundB(acc[m].y * inv0) * roundB(sig(f(B(gu >> 16)))));
                *reinterpret_cast<unsigned *>(output + outBase0 + col) = bits(o0, o1);
            }
            if (first + r1 < n) {
                unsigned gu = *reinterpret_cast<const unsigned *>(gate + gateBase1 + col);
                B o0 = b(roundB(acc[m].z * inv1) * roundB(sig(f(B(gu)))));
                B o1 = b(roundB(acc[m].w * inv1) * roundB(sig(f(B(gu >> 16)))));
                *reinterpret_cast<unsigned *>(output + outBase1 + col) = bits(o0, o1);
            }
        }
    }
#endif
}

template <int Heads, int QHeads, int OutHeads, int GateHeads, bool DirectHalfKV>
inline void launchFlashSparseBr32Seg(cudaStream_t stream, const int *base, const B *q, const B *gate,
                                     const float *sinks, int n, B *output, const B *kvChunk, const B *peChunk,
                                     int kvHeads, int headOffset, bool interleave8,
                                     const int *blockCount, const uint16_t *blockGroups,
                                     const uint32_t *blockMask, int segCnt, int segTokens,
                                     const int *segOrigGroups, float *stateAcc, float2 *stateMS,
                                     bool isFirst, bool isLast, bool localQuery = false) {
    constexpr auto k = flashSparseBr32Seg<Heads, QHeads, OutHeads, GateHeads, DirectHalfKV>;
    configureKernel<k, cudaFuncAttributePreferredSharedMemoryCarveout, 100>();
    k<<<dim3((n + 31) / 32, kvHeads), 256, FaSmem32Bytes, stream>>>(
        base, q, gate, sinks, n, output, kvChunk, peChunk, kvHeads, headOffset, interleave8,
        blockCount, blockGroups, blockMask, segCnt, segTokens, segOrigGroups, stateAcc, stateMS,
        isFirst, isLast, localQuery);
}

} // namespace fa75
} // namespace hy
