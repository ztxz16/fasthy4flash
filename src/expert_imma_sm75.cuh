#pragma once
#include "grouped.h"
#include "primitives.cuh"

namespace hy {
namespace imma75 {

// W1 consumes CompactTask rows and quantizes SwiGLU outputs in groups of 64.
// W2 reads those INT8 groups and adds weighted outputs to the FP32 partial sum.
// Both projections unpack native INT4 weights in registers.

__device__ __forceinline__ unsigned unpack4Signed(unsigned q, int odd) {
    unsigned n = ((q >> (odd * 4)) & 0x0f0f0f0fu);
    return (n + 0x78787878u) ^ 0x80808080u;
}

__device__ __forceinline__ unsigned smemAddr128(const void *base, int row, int vecIdx) {
    int swz = vecIdx ^ (row & 7);
    return static_cast<unsigned>(__cvta_generic_to_shared(base)) + (row * 8 + swz) * 16u;
}

__device__ __forceinline__ uint4 ldmX4MoE(unsigned addr) {
    uint4 r;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "r"(addr));
    return r;
}

__device__ __forceinline__ void mma8816MoE(int (&d)[2], unsigned a, unsigned b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a), "r"(b));
}

__device__ __forceinline__ unsigned packS8x4(float a0, float a1, float a2, float a3, float invS) {
    int i0 = max(-127, min(127, __float2int_rn(a0 * invS)));
    int i1 = max(-127, min(127, __float2int_rn(a1 * invS)));
    int i2 = max(-127, min(127, __float2int_rn(a2 * invS)));
    int i3 = max(-127, min(127, __float2int_rn(a3 * invS)));
    return (unsigned(i0) & 0xffu) | ((unsigned(i1) & 0xffu) << 8) | ((unsigned(i2) & 0xffu) << 16) |
           ((unsigned(i3) & 0xffu) << 24);
}

template <bool Gate, bool Split, int NW = 2>
__global__ void __launch_bounds__(NW * 128, 2)
groupedExpertImmaSm75(Expert expert, const CompactTask *tasks, const int *slots, const Tile *tiles,
                      const int *total, int8_t *midQ, B *midS, B *out, Partition part, float *partial = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int TokPerTile = NW * 32; // 64 for NW=2, 32 for NW=1
    constexpr int Threads = NW * 128;   // 256 for NW=2, 128 for NW=1
    constexpr int MidGroups = Width / 64;
    if (blockIdx.y >= *total)
        return;
    const Tile tile = tiles[blockIdx.y];
    const int tid = threadIdx.x, warpId = tid / 32, lane = tid % 32;
    const int wm = warpId / NW, wn = warpId % NW; // 4 M-warps x NW N-warps
    const int rowIn8 = lane >> 2, t4 = lane & 3, colIn8 = t4 * 2;
    const int first = blockIdx.x * (Gate ? 64 : 128);
    const int channels = Split ? part.width : Width;
    const int step = Gate ? channels : (Split && first + 64 >= channels ? 0 : 64);
    const int origin = (tile.expert - (Split ? part.begin : 0)) * channels * (Gate ? 2 : 1) + first;
    const auto *data = static_cast<const unsigned *>(Gate ? expert.gu : expert.down);
    const B *scales = Gate ? expert.guScale : expert.downScale;
    slots += tile.first;

    // UNION SMEM: 16.5 KiB for NW=2 (2 CTAs/SM), 12.25 KiB for NW=1.
    union SmemUnion {
        struct {
            alignas(16) int8_t sX[TokPerTile][128];
            alignas(16) unsigned sW[128][16];
            float sXScale[Gate ? 1 : 2][TokPerTile];
        } gemm;
        alignas(16) float outBuf[TokPerTile][64];
    };
    __shared__ SmemUnion sm;

    // Keep four 32-bit indices live across the loop to limit register pressure.
    const int halfWarp = tid / 16, hLane = tid & 15;
    int idx4[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int r = halfWarp + j * (Threads / 16);
        int sl = slots[min(r, tile.valid - 1)];
        idx4[j] = Gate ? (sl / Routes) : sl;
    }

    // Weight loader: 128 rows x 4 uint4s (2 passes for NW=2, 4 passes for NW=1).
    constexpr int wRowsPerPass = Threads / 4;
    constexpr int wPasses = 128 / wRowsPerPass;
    const int wRow0 = tid / 4, wVec = tid & 3;
    int wOff[wPasses];
#pragma unroll
    for (int p = 0; p < wPasses; ++p) {
        int r = wRow0 + p * wRowsPerPass;
        wOff[p] = (r < 64) ? (origin + r) : (origin + (r - 64) + step);
    }

    // Prologue: prefetch g=0 weights into registers.
    uint4 prefW[wPasses];
#pragma unroll
    for (int p = 0; p < wPasses; ++p)
        prefW[p] = *reinterpret_cast<const uint4 *>(data + size_t(wOff[p]) * (Width / 8) + wVec * 4);

    float fAcc[2][2][4][2]{};
    const int odd = t4 & 1;
    const int wordOff = t4 >> 1;
    const int rowSwz = (rowIn8 >> 1) & 3;

#pragma unroll 1
    for (int g = 0; g < Groups; ++g) {
        // 1. Store prefetched weights into sW and load pre-quantized INT8 activations into sX.
#pragma unroll
        for (int p = 0; p < wPasses; ++p) {
            int r = wRow0 + p * wRowsPerPass;
            int wSwz = wVec ^ ((r >> 1) & 3);
            *reinterpret_cast<uint4 *>(sm.gemm.sW[r] + wSwz * 4) = prefW[p];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int r = halfWarp + j * (Threads / 16);
            int id = idx4[j];
            uint2 q;
            if constexpr (Gate) {
                q = *reinterpret_cast<const uint2 *>(tasks[id].xQ + g * 128 + hLane * 8);
                if (!hLane)
                    sm.gemm.sXScale[0][r] = f(tasks[id].xS[g]);
            } else {
                q = *reinterpret_cast<const uint2 *>(midQ + size_t(id) * Width + g * 128 + hLane * 8);
                if (hLane < 2)
                    sm.gemm.sXScale[hLane][r] = f(midS[size_t(id) * MidGroups + 2 * g + hLane]);
            }
            int swzVec = (hLane >> 1) ^ (r & 7);
            *reinterpret_cast<uint2 *>(sm.gemm.sX[r] + swzVec * 16 + (hLane & 1) * 8) = q;
        }
        __syncthreads();

        // 2. Prefetch the next group's weights before issuing the current IMMA operations.
        if (g + 1 < Groups) {
#pragma unroll
            for (int p = 0; p < wPasses; ++p)
                prefW[p] = *reinterpret_cast<const uint4 *>(data + size_t(wOff[p]) * (Width / 8) +
                                                            (g + 1) * 16 + wVec * 4);
        }

        // 3. Compute IMMA steps and dequantize into FP32 accumulators.
        float wS0[2], wS1[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int ch0 = origin + wm * 16 + rowIn8 + h * step;
            wS0[h] = f(scales[size_t(ch0) * Groups + g]);
            wS1[h] = f(scales[size_t(ch0 + 8) * Groups + g]);
        }

        if constexpr (Gate) {
            int iAcc[2][2][4][2]{};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint4 bF = ldmX4MoE(smemAddr128(sm.gemm.sX, wn * 32 + lane, ks));
                unsigned bR[4] = {bF.x, bF.y, bF.z, bF.w};
                const int wIdx = ks * 2 + wordOff;
                const int swzIdx = (((wIdx >> 2) ^ rowSwz) << 2) | (wIdx & 3);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    int baseR = h * 64 + wm * 16 + rowIn8;
                    unsigned a0 = unpack4Signed(sm.gemm.sW[baseR][swzIdx], odd);
                    unsigned a1 = unpack4Signed(sm.gemm.sW[baseR + 8][swzIdx], odd);
#pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        mma8816MoE(iAcc[h][0][nj], a0, bR[nj]);
                        mma8816MoE(iAcc[h][1][nj], a1, bR[nj]);
                    }
                }
            }
            float xS0[4], xS1[4];
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int c = wn * 32 + nj * 8 + colIn8;
                xS0[nj] = sm.gemm.sXScale[0][c];
                xS1[nj] = sm.gemm.sXScale[0][c + 1];
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    fAcc[h][0][nj][0] = fmaf(float(iAcc[h][0][nj][0]), wS0[h] * xS0[nj], fAcc[h][0][nj][0]);
                    fAcc[h][0][nj][1] = fmaf(float(iAcc[h][0][nj][1]), wS0[h] * xS1[nj], fAcc[h][0][nj][1]);
                    fAcc[h][1][nj][0] = fmaf(float(iAcc[h][1][nj][0]), wS1[h] * xS0[nj], fAcc[h][1][nj][0]);
                    fAcc[h][1][nj][1] = fmaf(float(iAcc[h][1][nj][1]), wS1[h] * xS1[nj], fAcc[h][1][nj][1]);
                }
            }
        } else {
            // W2: two 64-element sub-groups per 128-element weight scale group.
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int iAcc[2][2][4][2]{};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int kIdx = sub * 4 + ks;
                    uint4 bF = ldmX4MoE(smemAddr128(sm.gemm.sX, wn * 32 + lane, kIdx));
                    unsigned bR[4] = {bF.x, bF.y, bF.z, bF.w};
                    const int wIdx = kIdx * 2 + wordOff;
                    const int swzIdx = (((wIdx >> 2) ^ rowSwz) << 2) | (wIdx & 3);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        int baseR = h * 64 + wm * 16 + rowIn8;
                        unsigned a0 = unpack4Signed(sm.gemm.sW[baseR][swzIdx], odd);
                        unsigned a1 = unpack4Signed(sm.gemm.sW[baseR + 8][swzIdx], odd);
#pragma unroll
                        for (int nj = 0; nj < 4; ++nj) {
                            mma8816MoE(iAcc[h][0][nj], a0, bR[nj]);
                            mma8816MoE(iAcc[h][1][nj], a1, bR[nj]);
                        }
                    }
                }
                float xS0[4], xS1[4];
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    int c = wn * 32 + nj * 8 + colIn8;
                    xS0[nj] = sm.gemm.sXScale[sub][c];
                    xS1[nj] = sm.gemm.sXScale[sub][c + 1];
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        fAcc[h][0][nj][0] = fmaf(float(iAcc[h][0][nj][0]), wS0[h] * xS0[nj], fAcc[h][0][nj][0]);
                        fAcc[h][0][nj][1] = fmaf(float(iAcc[h][0][nj][1]), wS0[h] * xS1[nj], fAcc[h][0][nj][1]);
                        fAcc[h][1][nj][0] = fmaf(float(iAcc[h][1][nj][0]), wS1[h] * xS0[nj], fAcc[h][1][nj][0]);
                        fAcc[h][1][nj][1] = fmaf(float(iAcc[h][1][nj][1]), wS1[h] * xS1[nj], fAcc[h][1][nj][1]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (Gate) {
        // Reuse the tile storage to quantize SwiGLU outputs in groups of 64 for W2.
        auto putSwiglu = [&](int tok, int rOff, float v0, float v1) {
            if (tok >= tile.valid)
                return;
            float gV = fminf(roundB(v0), 10.f);
            float uV = fmaxf(-10.f, fminf(roundB(v1), 10.f));
            sm.outBuf[tok][wm * 16 + rOff] = roundB(gV * sig(gV)) * uV;
        };
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            int tok = wn * 32 + nj * 8 + colIn8;
            putSwiglu(tok, rowIn8, fAcc[0][0][nj][0], fAcc[1][0][nj][0]);
            putSwiglu(tok + 1, rowIn8, fAcc[0][0][nj][1], fAcc[1][0][nj][1]);
            putSwiglu(tok, rowIn8 + 8, fAcc[0][1][nj][0], fAcc[1][1][nj][0]);
            putSwiglu(tok + 1, rowIn8 + 8, fAcc[0][1][nj][1], fAcc[1][1][nj][1]);
        }
        __syncthreads();

        // 8 lanes per token -> Threads/8 tokens per pass (2 passes cover all TokPerTile tokens).
        constexpr int ToksPerPass = Threads / 8;
        const int t0 = tid / 8, lane8 = tid & 7;
        const int g64 = (first + (Split ? part.col : 0)) / 64;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int tok = t0 + pass * ToksPerPass;
            if (tok < tile.valid) {
                float v[8], peak = 0.f;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    v[c] = sm.outBuf[tok][lane8 * 8 + c];
                    peak = fmaxf(peak, fabsf(v[c]));
                }
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 1, 8));
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 2, 8));
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 4, 8));
                float invS = peak > 0.f ? (127.f / peak) : 0.f;
                uint2 q;
                q.x = packS8x4(v[0], v[2], v[4], v[6], invS);
                q.y = packS8x4(v[1], v[3], v[5], v[7], invS);
                int sl = slots[tok];
                *reinterpret_cast<uint2 *>(midQ + size_t(sl) * Width + g64 * 64 + lane8 * 8) = q;
                if (!lane8)
                    midS[size_t(sl) * MidGroups + g64] = b(peak * (1.f / 127.f));
            }
        }
    } else {
        // W2 epilogue: fused weighted FP32 atomicAdd into partial (or BF16 store).
        auto save = [&](int tok, int rOff, float v0, float v1) {
            if (tok >= tile.valid)
                return;
            int sl = slots[tok];
            int chan = first + wm * 16 + rOff + (Split ? part.col : 0);
            if (partial) {
                int row = sl / Routes;
                float wt = tasks[row].weight[sl % Routes];
                float *dst = partial + size_t(row) * Width + chan;
                atomicAdd(dst, wt * roundB(v0));
                if (step)
                    atomicAdd(dst + 64, wt * roundB(v1));
                return;
            }
            B *ptr = out + size_t(sl) * Width + chan;
            *ptr = b(v0);
            if (step)
                ptr[64] = b(v1);
        };
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            int tok = wn * 32 + nj * 8 + colIn8;
            save(tok, rowIn8, fAcc[0][0][nj][0], fAcc[1][0][nj][0]);
            save(tok + 1, rowIn8, fAcc[0][0][nj][1], fAcc[1][0][nj][1]);
            save(tok, rowIn8 + 8, fAcc[0][1][nj][0], fAcc[1][1][nj][0]);
            save(tok + 1, rowIn8 + 8, fAcc[0][1][nj][1], fAcc[1][1][nj][1]);
        }
    }
#endif
}

template <bool Gate, bool Split>
inline void launchExpertImma(cudaStream_t stream, int n, const Shard &shard, const Grouped &grp,
                             const CompactTask *tasks, B *mid, B *out, float *partial) {
    configureKernel<groupedExpertImmaSm75<Gate, Split, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100>();
    configureKernel<groupedExpertImmaSm75<Gate, Split, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100>();
    auto p = shard.part;
    int keep = p.end - p.begin;
    int limit = keep + (n * Routes + 63) / 64;
    int width = Split ? p.width : Width;
    int bx = (width + (Gate ? 63 : 127)) / (Gate ? 64 : 128);
    int8_t *midQ = reinterpret_cast<int8_t *>(mid);
    size_t midQBytes = (size_t(n) * Routes * Width + 255) & ~size_t(255);
    B *midS = reinterpret_cast<B *>(reinterpret_cast<Byte *>(mid) + midQBytes);
    groupedExpertImmaSm75<Gate, Split, 2><<<dim3(bx, limit), 256, 0, stream>>>(
        shard.weights, tasks, grp.slots, grp.tiles, grp.total, midQ, midS, out, p, partial);
    auto t = grp.tails(n);
    groupedExpertImmaSm75<Gate, Split, 1><<<dim3(bx, keep), 128, 0, stream>>>(
        shard.weights, tasks, t.slots, t.tiles, t.total, midQ, midS, out, p, partial);
}

} // namespace imma75
} // namespace hy
