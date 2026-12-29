#pragma once
#include "primitives.cuh"
#include "weights.h"
#include <cuda_fp16.h>

namespace hy {
namespace imma75 {

// Bank-conflict-free 16-byte vector swizzle for [row][64B] (4 vectors of 16 bytes per row).
// Every 2 rows span all 32 SMEM banks, so XORing vecIdx with ((row >> 1) & 3) ensures
// all 8 rows loaded by ldmatrix.m8n8.x4 hit completely disjoint banks.
__device__ __forceinline__ unsigned smemAddr64(const void *base, int row, int vecIdx) {
    int swz = vecIdx ^ ((row >> 1) & 3);
    return static_cast<unsigned>(__cvta_generic_to_shared(base)) + (row * 4 + swz) * 16u;
}

__device__ __forceinline__ uint4 ldmX4(unsigned addr) {
    uint4 r;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "r"(addr));
    return r;
}

__device__ __forceinline__ void mma8816(int (&d)[2], unsigned a, unsigned b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a), "r"(b));
}

__device__ __forceinline__ unsigned packInt8x4(float a0, float a1, float a2, float a3, float invS) {
    int i0 = max(-127, min(127, __float2int_rn(a0 * invS)));
    int i1 = max(-127, min(127, __float2int_rn(a1 * invS)));
    int i2 = max(-127, min(127, __float2int_rn(a2 * invS)));
    int i3 = max(-127, min(127, __float2int_rn(a3 * invS)));
    return (unsigned(i0) & 0xffu) | ((unsigned(i1) & 0xffu) << 8) | ((unsigned(i2) & 0xffu) << 16) |
           ((unsigned(i3) & 0xffu) << 24);
}

// Quantize a [M, K] matrix (FP8 block-128x128, 12-bit compressed BF16, or plain BF16)
// into symmetric per-128-K-group INT8 [M, K] and scales [K/128, M].
// 16 lanes (half-warp) handle one 128-element group (8 elems/lane -> 128B coalesced store).
template <int Mode> // 0 = BF16, 1 = FP8 (128x128 scale), 2 = 12-bit compressed BF16
__global__ void quantizeWeightG128(MatrixView w, int8_t *dstQ, float *dstS) {
    const int groups = w.k / 128;
    const int halfWarp = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    const int hLane = threadIdx.x & 15;
    if (halfWarp >= w.n * groups)
        return;
    const int row = halfWarp / groups;
    const int g = halfWarp % groups;
    const size_t elemOff = size_t(row) * w.k + g * 128 + hLane * 8;

    float v0[4], v1[4];
    float blockScale = 1.f;
    if constexpr (Mode == 1) {
        uint2 raw = *reinterpret_cast<const uint2 *>(static_cast<const Byte *>(w.w) + elemOff);
        unpack4(raw.x, v0);
        unpack4(raw.y, v1);
        blockScale = f(w.scale[(row / 128) * groups + g]);
    } else {
        Vec a = (Mode == 2) ? restore(w, elemOff) : vec(static_cast<const B *>(w.w) + elemOff);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v0[i] = f(a.x[i]);
            v1[i] = f(a.x[i + 4]);
        }
    }

    float peak = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        peak = fmaxf(peak, fmaxf(fabsf(v0[i]), fabsf(v1[i])));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 1));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 2));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 4));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 8));

    float invS = peak > 0.f ? (127.f / peak) : 0.f;
    float outS = peak > 0.f ? (peak * (1.f / 127.f) * blockScale) : 0.f;
    uint2 q;
    q.x = packInt8x4(v0[0], v0[1], v0[2], v0[3], invS);
    q.y = packInt8x4(v1[0], v1[1], v1[2], v1[3], invS);
    *reinterpret_cast<uint2 *>(dstQ + elemOff) = q;
    if (!hLane)
        dstS[size_t(g) * w.n + row] = outS;
}

// Quantize BF16 activations [N, K] (row stride ldx) into symmetric per-128-K-group INT8 [N, K]
// and scales [K/128, N].
__global__ void quantizeActG128(const B *x, int n, int k, int ldx, int8_t *dstQ, float *dstS) {
    const int groups = k / 128;
    const int halfWarp = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    const int hLane = threadIdx.x & 15;
    if (halfWarp >= n * groups)
        return;
    const int row = halfWarp / groups;
    const int g = halfWarp % groups;
    Vec a = vec(x + size_t(row) * ldx + g * 128 + hLane * 8);
    float v[8];
    float peak = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = f(a.x[i]);
        peak = fmaxf(peak, fabsf(v[i]));
    }
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 1));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 2));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 4));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 8));

    float invS = peak > 0.f ? (127.f / peak) : 0.f;
    float outS = peak > 0.f ? (peak * (1.f / 127.f)) : 0.f;
    uint2 q;
    q.x = packInt8x4(v[0], v[1], v[2], v[3], invS);
    q.y = packInt8x4(v[4], v[5], v[6], v[7], invS);
    *reinterpret_cast<uint2 *>(dstQ + size_t(row) * k + g * 128 + hLane * 8) = q;
    if (!hLane)
        dstS[size_t(g) * n + row] = outS;
}

// Each thread reads up to two vectors. Wider projections use group scales.
template <int Mode>
__global__ void quantizeWeightPerRow(MatrixView w, int8_t *dstQ, float *dstS) {
    const int row = blockIdx.x, tid = threadIdx.x, groups = w.k / 128;
    float v0[8]{}, v1[8]{};
    float peak = 0.f;
    const int i0 = tid * 8, i1 = i0 + 256 * 8;
    auto load8 = [&](int idx, float (&v)[8]) {
        if constexpr (Mode == 1) {
            float a[4], b1[4];
            uint2 raw = *reinterpret_cast<const uint2 *>(static_cast<const Byte *>(w.w) + size_t(row) * w.k + idx);
            unpack4(raw.x, a);
            unpack4(raw.y, b1);
            float sc = f(w.scale[(row / 128) * groups + idx / 128]);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                v[c] = a[c] * sc;
                v[c + 4] = b1[c] * sc;
                peak = fmaxf(peak, fmaxf(fabsf(v[c]), fabsf(v[c + 4])));
            }
        } else {
            Vec a = (Mode == 2) ? restore(w, size_t(row) * w.k + idx)
                                : vec(static_cast<const B *>(w.w) + size_t(row) * w.k + idx);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                v[c] = f(a.x[c]);
                peak = fmaxf(peak, fabsf(v[c]));
            }
        }
    };
    if (i0 < w.k)
        load8(i0, v0);
    if (i1 < w.k)
        load8(i1, v1);
    peak = reduce<true>(peak);
    float invS = peak > 0.f ? (127.f / peak) : 0.f;
    if (!tid)
        dstS[row] = peak > 0.f ? (peak * (1.f / 127.f)) : 0.f;
    if (i0 < w.k) {
        uint2 q{packInt8x4(v0[0], v0[1], v0[2], v0[3], invS), packInt8x4(v0[4], v0[5], v0[6], v0[7], invS)};
        *reinterpret_cast<uint2 *>(dstQ + size_t(row) * w.k + i0) = q;
    }
    if (i1 < w.k) {
        uint2 q{packInt8x4(v1[0], v1[1], v1[2], v1[3], invS), packInt8x4(v1[4], v1[5], v1[6], v1[7], invS)};
        *reinterpret_cast<uint2 *>(dstQ + size_t(row) * w.k + i1) = q;
    }
}

__global__ void quantizeActPerRow(const B *x, int n, int k, int ldx, int8_t *dstQ, float *dstS) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    float peak = 0.f;
    for (int i = tid * 8; i < k; i += blockDim.x * 8) {
        Vec a = vec(x + size_t(row) * ldx + i);
#pragma unroll
        for (int c = 0; c < 8; ++c)
            peak = fmaxf(peak, fabsf(f(a.x[c])));
    }
    peak = reduce<true>(peak);
    float invS = peak > 0.f ? (127.f / peak) : 0.f;
    if (!tid)
        dstS[row] = peak > 0.f ? (peak * (1.f / 127.f)) : 0.f;
    for (int i = tid * 8; i < k; i += blockDim.x * 8) {
        Vec a = vec(x + size_t(row) * ldx + i);
        uint2 q;
        q.x = packInt8x4(f(a.x[0]), f(a.x[1]), f(a.x[2]), f(a.x[3]), invS);
        q.y = packInt8x4(f(a.x[4]), f(a.x[5]), f(a.x[6]), f(a.x[7]), invS);
        *reinterpret_cast<uint2 *>(dstQ + size_t(row) * k + i) = q;
    }
}

// SM75 W8A8 Per-128-K-Group IMMA GEMM: BM=128, BN=64, BK=64, 8 warps (256 threads), 2 CTAs/SM.
// Computes Y[col * ldy + row] = scale * sum_g (wScale[g, row] * xScale[g, col] * dot(Wq, Xq))
// where Wq is [M, K] int8, Xq is [N, K] int8, Y is [N, M] (stride ldy) of B (BF16) or float.
template <class Out>
__global__ void __launch_bounds__(256, 2)
immaGemmG128(const int8_t *__restrict__ Wq, const float *__restrict__ Ws,
             const int8_t *__restrict__ Xq, const float *__restrict__ Xs,
             Out *__restrict__ Y, int M, int N, int K, int ldy, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // 2D swizzle over N tiles in groups of 4 for L2 weight reuse.
    const int numTileM = (M + 127) / 128;
    const int numTileN = (N + 63) / 64;
    const int linear = blockIdx.x;
    const int groupN = 4;
    const int tilesPerGroup = numTileM * groupN;
    const int grp = linear / tilesPerGroup;
    const int inGrp = linear % tilesPerGroup;
    const int curGroupN = min(groupN, numTileN - grp * groupN);
    const int tileM = inGrp / curGroupN;
    const int tileN = grp * groupN + (inGrp % curGroupN);
    const int blockM = tileM * 128;
    const int blockN = tileN * 64;

    const int tid = threadIdx.x, warpId = tid / 32, lane = tid % 32;
    const int wm = warpId / 2, wn = warpId % 2; // 4 M-warps (32 rows) x 2 N-warps (32 cols)
    const int rowIn8 = lane >> 2, colIn8 = (lane & 3) * 2;

    union SmemUnion {
        struct {
            alignas(16) int8_t a[2][128][64]; // 16 KiB
            alignas(16) int8_t b[2][64][64];  //  8 KiB
            float ws[2][128];                 //  1 KiB (double-buffered scales)
            float xs[2][64];                  // 512 B
        } gemm;
        alignas(16) B outB[64][128];          // 16 KiB for coalesced BF16 store
        alignas(16) float outF[32][128];      // 16 KiB for coalesced FP32 store (2 halves of 32 cols)
    };
    __shared__ SmemUnion sm;

    // Cooperative global->SMEM loader indices:
    // 256 threads load A[128][64] (512 uint4s -> 2/thread) and B[64][64] (256 uint4s -> 1/thread).
    const int aRow0 = tid / 4, aVec = tid & 3;
    const int bRow = tid / 4, bVec = tid & 3;
    const int aSwz0 = aVec ^ ((aRow0 >> 1) & 3);
    const int aSwz1 = aVec ^ (((aRow0 + 64) >> 1) & 3);
    const int bSwz = bVec ^ ((bRow >> 1) & 3);
    const int gRowA0 = min(blockM + aRow0, M - 1);
    const int gRowA1 = min(blockM + aRow0 + 64, M - 1);
    const int gRowB = min(blockN + bRow, N - 1);

    auto loadTileRegs = [&](int kOff, uint4 &rA0, uint4 &rA1, uint4 &rB) {
        rA0 = *reinterpret_cast<const uint4 *>(Wq + size_t(gRowA0) * K + kOff + aVec * 16);
        rA1 = *reinterpret_cast<const uint4 *>(Wq + size_t(gRowA1) * K + kOff + aVec * 16);
        rB = *reinterpret_cast<const uint4 *>(Xq + size_t(gRowB) * K + kOff + bVec * 16);
    };
    auto storeTileSmem = [&](int st, const uint4 &rA0, const uint4 &rA1, const uint4 &rB) {
        *reinterpret_cast<uint4 *>(sm.gemm.a[st][aRow0] + aSwz0 * 16) = rA0;
        *reinterpret_cast<uint4 *>(sm.gemm.a[st][aRow0 + 64] + aSwz1 * 16) = rA1;
        *reinterpret_cast<uint4 *>(sm.gemm.b[st][bRow] + bSwz * 16) = rB;
    };

    float fAcc[4][4][2]{};
    const int groups = K / 128;

    // Prologue: load first BK=64 tile (g=0, sub=0) + scales for g=0.
    uint4 rA0, rA1, rB;
    loadTileRegs(0, rA0, rA1, rB);
    storeTileSmem(0, rA0, rA1, rB);
    if (tid < 128)
        sm.gemm.ws[0][tid] = Ws[min(blockM + tid, M - 1)];
    else if (tid < 192)
        sm.gemm.xs[0][tid - 128] = Xs[min(blockN + (tid - 128), N - 1)];
    __syncthreads();

    auto computeStage = [&](int st, int (&iAcc)[4][4][2]) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint4 aF = ldmX4(smemAddr64(sm.gemm.a[st], wm * 32 + lane, ks));
            uint4 bF = ldmX4(smemAddr64(sm.gemm.b[st], wn * 32 + lane, ks));
            unsigned aR[4] = {aF.x, aF.y, aF.z, aF.w};
            unsigned bR[4] = {bF.x, bF.y, bF.z, bF.w};
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int nj = 0; nj < 4; ++nj)
                    mma8816(iAcc[mi][nj], aR[mi], bR[nj]);
        }
    };

#pragma unroll 1
    for (int g = 0; g < groups; ++g) {
        int sc = g & 1, nxtSc = sc ^ 1;
        int iAcc[4][4][2]{};

        // Sub-tile 0: prefetch sub-tile 1 and next group's scales while computing sub-tile 0.
        loadTileRegs(g * 128 + 64, rA0, rA1, rB);
        float nextScale = 0.f;
        if (g + 1 < groups) {
            if (tid < 128)
                nextScale = Ws[size_t(g + 1) * M + min(blockM + tid, M - 1)];
            else if (tid < 192)
                nextScale = Xs[size_t(g + 1) * N + min(blockN + (tid - 128), N - 1)];
        }
        computeStage(0, iAcc);
        storeTileSmem(1, rA0, rA1, rB);
        if (g + 1 < groups) {
            if (tid < 128)
                sm.gemm.ws[nxtSc][tid] = nextScale;
            else if (tid < 192)
                sm.gemm.xs[nxtSc][tid - 128] = nextScale;
        }
        __syncthreads();

        // Sub-tile 1: prefetch next group's sub-tile 0 while computing sub-tile 1.
        if (g + 1 < groups)
            loadTileRegs((g + 1) * 128, rA0, rA1, rB);
        computeStage(1, iAcc);

        // Apply group-128 scales and accumulate into FP32.
        float wS[4], xS0[4], xS1[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            wS[mi] = sm.gemm.ws[sc][wm * 32 + mi * 8 + rowIn8];
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            xS0[nj] = sm.gemm.xs[sc][wn * 32 + nj * 8 + colIn8];
            xS1[nj] = sm.gemm.xs[sc][wn * 32 + nj * 8 + colIn8 + 1];
        }
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                fAcc[mi][nj][0] = fmaf(float(iAcc[mi][nj][0]), wS[mi] * xS0[nj], fAcc[mi][nj][0]);
                fAcc[mi][nj][1] = fmaf(float(iAcc[mi][nj][1]), wS[mi] * xS1[nj], fAcc[mi][nj][1]);
            }
        }

        if (g + 1 < groups) {
            storeTileSmem(0, rA0, rA1, rB);
            __syncthreads();
        }
    }

    // Coalesced epilogue through SMEM (transpose [row, col] -> [col, row]).
    __syncthreads();
    if constexpr (std::is_same_v<Out, B>) {
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int r = wm * 32 + mi * 8 + rowIn8;
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int c = wn * 32 + nj * 8 + colIn8;
                sm.outB[c][r] = b(fAcc[mi][nj][0] * scale);
                sm.outB[c + 1][r] = b(fAcc[mi][nj][1] * scale);
            }
        }
        __syncthreads();
        // 256 threads write 64 cols x 16 Vecs (1024 Vecs -> 4 Vecs/thread).
        int vecCol = tid & 15; // 16 Vecs = 128 B elems = 256 bytes
        int rBase = blockM + vecCol * 8;
        if (rBase + 8 <= M) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                int c = it * 16 + (tid >> 4);
                if (blockN + c < N)
                    *reinterpret_cast<Vec *>(Y + size_t(blockN + c) * ldy + rBase) =
                        *reinterpret_cast<const Vec *>(sm.outB[c] + vecCol * 8);
            }
        } else {
            for (int it = 0; it < 4; ++it) {
                int c = it * 16 + (tid >> 4);
                if (blockN + c < N) {
                    for (int k = 0; k < 8 && rBase + k < M; ++k)
                        Y[size_t(blockN + c) * ldy + rBase + k] = sm.outB[c][vecCol * 8 + k];
                }
            }
        }
    } else {
        // FP32 output in two 32-col passes (one per N-warp half).
        for (int half = 0; half < 2; ++half) {
            if (wn == half) {
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    int r = wm * 32 + mi * 8 + rowIn8;
#pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        int c = nj * 8 + colIn8;
                        sm.outF[c][r] = fAcc[mi][nj][0] * scale;
                        sm.outF[c + 1][r] = fAcc[mi][nj][1] * scale;
                    }
                }
            }
            __syncthreads();
            // 256 threads write 32 cols x 32 float4s (1024 float4s -> 4 float4s/thread).
            int f4Idx = tid & 31;
            int rBase = blockM + f4Idx * 4;
            if (rBase + 4 <= M) {
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int c = it * 8 + (tid >> 5);
                    int gCol = blockN + half * 32 + c;
                    if (gCol < N)
                        *reinterpret_cast<float4 *>(Y + size_t(gCol) * ldy + rBase) =
                            *reinterpret_cast<const float4 *>(sm.outF[c] + f4Idx * 4);
                }
            } else {
                for (int it = 0; it < 4; ++it) {
                    int c = it * 8 + (tid >> 5);
                    int gCol = blockN + half * 32 + c;
                    if (gCol < N) {
                        for (int k = 0; k < 4 && rBase + k < M; ++k)
                            Y[size_t(gCol) * ldy + rBase + k] = sm.outF[c][f4Idx * 4 + k];
                    }
                }
            }
            __syncthreads();
        }
    }
#endif
}

// SM75 W8A8 Per-Row IMMA GEMM: BM=128, BN=128, BK=64, 8 warps (256 threads), 32 KiB SMEM (2 CTAs/SM).
// Pure INT32 accumulation across all K, single FP32 rescale in epilogue.
template <class Out>
__global__ void __launch_bounds__(256, 2)
immaGemmPerRow(const int8_t *__restrict__ Wq, const float *__restrict__ Ws,
               const int8_t *__restrict__ Xq, const float *__restrict__ Xs,
               Out *__restrict__ Y, int M, int N, int K, int ldy, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int numTileM = (M + 127) / 128;
    const int numTileN = (N + 127) / 128;
    const int linear = blockIdx.x;
    const int groupN = 4;
    const int tilesPerGroup = numTileM * groupN;
    const int grp = linear / tilesPerGroup;
    const int inGrp = linear % tilesPerGroup;
    const int curGroupN = min(groupN, numTileN - grp * groupN);
    const int tileM = inGrp / curGroupN;
    const int tileN = grp * groupN + (inGrp % curGroupN);
    const int blockM = tileM * 128;
    const int blockN = tileN * 128;

    const int tid = threadIdx.x, warpId = tid / 32, lane = tid % 32;
    const int wm = warpId / 2, wn = warpId % 2; // 4 M-warps (32 rows) x 2 N-warps (64 cols)
    const int rowIn8 = lane >> 2, colIn8 = (lane & 3) * 2;

    union SmemUnion {
        struct {
            alignas(16) int8_t a[2][128][64]; // 16 KiB
            alignas(16) int8_t b[2][128][64]; // 16 KiB
        } gemm;
        alignas(16) B outB[128][128];         // 32 KiB
        alignas(16) float outF[64][128];      // 32 KiB (2 halves of 64 cols)
    };
    __shared__ SmemUnion sm;

    const int row0 = tid / 4, vec = tid & 3;
    const int swz0 = vec ^ ((row0 >> 1) & 3);
    const int swz1 = vec ^ (((row0 + 64) >> 1) & 3);
    const int gRowA0 = min(blockM + row0, M - 1);
    const int gRowA1 = min(blockM + row0 + 64, M - 1);
    const int gRowB0 = min(blockN + row0, N - 1);
    const int gRowB1 = min(blockN + row0 + 64, N - 1);

    int iAcc[4][8][2]{};

    uint4 rA0 = *reinterpret_cast<const uint4 *>(Wq + size_t(gRowA0) * K + vec * 16);
    uint4 rA1 = *reinterpret_cast<const uint4 *>(Wq + size_t(gRowA1) * K + vec * 16);
    uint4 rB0 = *reinterpret_cast<const uint4 *>(Xq + size_t(gRowB0) * K + vec * 16);
    uint4 rB1 = *reinterpret_cast<const uint4 *>(Xq + size_t(gRowB1) * K + vec * 16);
    *reinterpret_cast<uint4 *>(sm.gemm.a[0][row0] + swz0 * 16) = rA0;
    *reinterpret_cast<uint4 *>(sm.gemm.a[0][row0 + 64] + swz1 * 16) = rA1;
    *reinterpret_cast<uint4 *>(sm.gemm.b[0][row0] + swz0 * 16) = rB0;
    *reinterpret_cast<uint4 *>(sm.gemm.b[0][row0 + 64] + swz1 * 16) = rB1;
    __syncthreads();

    const int numK = K / 64;
#pragma unroll 1
    for (int kt = 0; kt < numK; ++kt) {
        int cur = kt & 1, nxt = cur ^ 1;
        if (kt + 1 < numK) {
            int kOff = (kt + 1) * 64 + vec * 16;
            rA0 = *reinterpret_cast<const uint4 *>(Wq + size_t(gRowA0) * K + kOff);
            rA1 = *reinterpret_cast<const uint4 *>(Wq + size_t(gRowA1) * K + kOff);
            rB0 = *reinterpret_cast<const uint4 *>(Xq + size_t(gRowB0) * K + kOff);
            rB1 = *reinterpret_cast<const uint4 *>(Xq + size_t(gRowB1) * K + kOff);
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint4 aF = ldmX4(smemAddr64(sm.gemm.a[cur], wm * 32 + lane, ks));
            unsigned aR[4] = {aF.x, aF.y, aF.z, aF.w};
            {
                uint4 bF0 = ldmX4(smemAddr64(sm.gemm.b[cur], wn * 64 + lane, ks));
                unsigned bR[4] = {bF0.x, bF0.y, bF0.z, bF0.w};
#pragma unroll
                for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                    for (int nj = 0; nj < 4; ++nj)
                        mma8816(iAcc[mi][nj], aR[mi], bR[nj]);
            }
            {
                uint4 bF1 = ldmX4(smemAddr64(sm.gemm.b[cur], wn * 64 + 32 + lane, ks));
                unsigned bR[4] = {bF1.x, bF1.y, bF1.z, bF1.w};
#pragma unroll
                for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                    for (int nj = 0; nj < 4; ++nj)
                        mma8816(iAcc[mi][nj + 4], aR[mi], bR[nj]);
            }
        }
        if (kt + 1 < numK) {
            *reinterpret_cast<uint4 *>(sm.gemm.a[nxt][row0] + swz0 * 16) = rA0;
            *reinterpret_cast<uint4 *>(sm.gemm.a[nxt][row0 + 64] + swz1 * 16) = rA1;
            *reinterpret_cast<uint4 *>(sm.gemm.b[nxt][row0] + swz0 * 16) = rB0;
            *reinterpret_cast<uint4 *>(sm.gemm.b[nxt][row0 + 64] + swz1 * 16) = rB1;
            __syncthreads();
        }
    }

    float wS[4], xS0[8], xS1[8];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        wS[mi] = Ws[min(blockM + wm * 32 + mi * 8 + rowIn8, M - 1)] * scale;
#pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
        int c = blockN + wn * 64 + nj * 8 + colIn8;
        xS0[nj] = Xs[min(c, N - 1)];
        xS1[nj] = Xs[min(c + 1, N - 1)];
    }

    __syncthreads();
    if constexpr (std::is_same_v<Out, B> || std::is_same_v<Out, __half>) {
        auto cvtOut = [](float v) -> B {
            if constexpr (std::is_same_v<Out, __half>)
                return __half_as_ushort(__float2half_rn(fmaxf(-65504.f, fminf(65504.f, v))));
            else
                return b(v);
        };
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int r = wm * 32 + mi * 8 + rowIn8;
#pragma unroll
            for (int nj = 0; nj < 8; ++nj) {
                int c = wn * 64 + nj * 8 + colIn8;
                sm.outB[c][r] = cvtOut(float(iAcc[mi][nj][0]) * wS[mi] * xS0[nj]);
                sm.outB[c + 1][r] = cvtOut(float(iAcc[mi][nj][1]) * wS[mi] * xS1[nj]);
            }
        }
        __syncthreads();
        int vecCol = tid & 15;
        int rBase = blockM + vecCol * 8;
        if (rBase + 8 <= M) {
#pragma unroll
            for (int it = 0; it < 8; ++it) {
                int c = it * 16 + (tid >> 4);
                if (blockN + c < N)
                    *reinterpret_cast<Vec *>(Y + size_t(blockN + c) * ldy + rBase) =
                        *reinterpret_cast<const Vec *>(sm.outB[c] + vecCol * 8);
            }
        } else {
            for (int it = 0; it < 8; ++it) {
                int c = it * 16 + (tid >> 4);
                if (blockN + c < N)
                    for (int k = 0; k < 8 && rBase + k < M; ++k)
                        reinterpret_cast<B *>(Y)[size_t(blockN + c) * ldy + rBase + k] = sm.outB[c][vecCol * 8 + k];
            }
        }
    } else {
        for (int half = 0; half < 2; ++half) {
            if (wn == half) {
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    int r = wm * 32 + mi * 8 + rowIn8;
#pragma unroll
                    for (int nj = 0; nj < 8; ++nj) {
                        int c = nj * 8 + colIn8;
                        sm.outF[c][r] = float(iAcc[mi][nj][0]) * wS[mi] * xS0[nj];
                        sm.outF[c + 1][r] = float(iAcc[mi][nj][1]) * wS[mi] * xS1[nj];
                    }
                }
            }
            __syncthreads();
            int f4Idx = tid & 31;
            int rBase = blockM + f4Idx * 4;
            if (rBase + 4 <= M) {
#pragma unroll
                for (int it = 0; it < 8; ++it) {
                    int c = it * 8 + (tid >> 5);
                    int gCol = blockN + half * 64 + c;
                    if (gCol < N)
                        *reinterpret_cast<float4 *>(Y + size_t(gCol) * ldy + rBase) =
                            *reinterpret_cast<const float4 *>(sm.outF[c] + f4Idx * 4);
                }
            } else {
                for (int it = 0; it < 8; ++it) {
                    int c = it * 8 + (tid >> 5);
                    int gCol = blockN + half * 64 + c;
                    if (gCol < N)
                        for (int k = 0; k < 4 && rBase + k < M; ++k)
                            Y[size_t(gCol) * ldy + rBase + k] = sm.outF[c][f4Idx * 4 + k];
                }
            }
            __syncthreads();
        }
    }
#endif
}

// Keep activation storage first so consecutive projections sharing an input
// can reuse its quantized values and scales without retaining another weight.
struct GemmScratch {
    int8_t *xq, *wq;
    float *xs, *ws;

    size_t prepare(void *workspace, size_t capacity, int m, int n, int k, bool grouped) {
        if (k < 128 || (k & 127) || m < 128 || (m & 7) || n < 32 || (!grouped && k > 4096))
            return 0;
        auto align = [](size_t bytes) { return (bytes + 255) & ~size_t(255); };
        const size_t stride = (grouped ? k / 128 : 1) * sizeof(float);
        const size_t xBytes = align(size_t(n) * k);
        const size_t actBytes = xBytes + align(n * stride);
        const size_t wBytes = align(size_t(m) * k);
        if (actBytes + wBytes + align(m * stride) > capacity)
            return 0;
        xq = static_cast<int8_t *>(workspace);
        xs = reinterpret_cast<float *>(xq + xBytes);
        wq = xq + actBytes;
        ws = reinterpret_cast<float *>(wq + wBytes);
        return actBytes;
    }
};

template <class Out>
inline bool runImmaGemmG128(cudaStream_t stream, MatrixView w, const B *x, int n, int ldx, Out *y, int ldy,
                            void *workspace, size_t workBytes, float scale = 1.f, bool reuseAct = false) {
    int M = w.n, K = w.k, groups = K / 128;
    GemmScratch storage;
    if (!storage.prepare(workspace, workBytes, M, n, K, true))
        return false;
    auto [xq, wq, xs, ws] = storage;
    if (!reuseAct) {
        int xBlocks = (n * groups + 15) / 16;
        quantizeActG128<<<xBlocks, 256, 0, stream>>>(x, n, K, ldx, xq, xs);
    }

    int wBlocks = (M * groups + 15) / 16;
    if (w.scale)
        quantizeWeightG128<1><<<wBlocks, 256, 0, stream>>>(w, wq, ws);
    else if (w.tails)
        quantizeWeightG128<2><<<wBlocks, 256, 0, stream>>>(w, wq, ws);
    else
        quantizeWeightG128<0><<<wBlocks, 256, 0, stream>>>(w, wq, ws);

    configureKernel<immaGemmG128<Out>, cudaFuncAttributePreferredSharedMemoryCarveout, 100>();
    int grid = ((M + 127) / 128) * ((n + 63) / 64);
    immaGemmG128<Out><<<grid, 256, 0, stream>>>(wq, ws, xq, xs, y, M, n, K, ldy, scale);
    return true;
}

template <class Out>
inline bool runImmaGemmPerRow(cudaStream_t stream, MatrixView w, const B *x, int n, int ldx, Out *y, int ldy,
                              void *workspace, size_t workBytes, float scale = 1.f, bool reuseAct = false) {
    int M = w.n, K = w.k;
    GemmScratch storage;
    if (!storage.prepare(workspace, workBytes, M, n, K, false))
        return false;
    auto [xq, wq, xs, ws] = storage;
    if (!reuseAct)
        quantizeActPerRow<<<n, 256, 0, stream>>>(x, n, K, ldx, xq, xs);

    if (w.scale)
        quantizeWeightPerRow<1><<<M, 256, 0, stream>>>(w, wq, ws);
    else if (w.tails)
        quantizeWeightPerRow<2><<<M, 256, 0, stream>>>(w, wq, ws);
    else
        quantizeWeightPerRow<0><<<M, 256, 0, stream>>>(w, wq, ws);

    configureKernel<immaGemmPerRow<Out>, cudaFuncAttributePreferredSharedMemoryCarveout, 100>();
    int grid = ((M + 127) / 128) * ((n + 127) / 128);
    immaGemmPerRow<Out><<<grid, 256, 0, stream>>>(wq, ws, xq, xs, y, M, n, K, ldy, scale);
    return true;
}

template <class Out>
inline bool runImmaGemm(cudaStream_t stream, MatrixView w, const B *x, int n, int ldx, Out *y, int ldy,
                        void *workspace, size_t workBytes, bool useG128, bool reuseAct = false, float scale = 1.f) {
    if (useG128)
        return runImmaGemmG128<Out>(stream, w, x, n, ldx, y, ldy, workspace, workBytes, scale, reuseAct);
    return runImmaGemmPerRow<Out>(stream, w, x, n, ldx, y, ldy, workspace, workBytes, scale, reuseAct);
}

} // namespace imma75
} // namespace hy
