#pragma once
#include "matmul.h"
#include "stripe_sync.cuh"

namespace hy {
__global__ void embed(MatrixView tokens, const int *input, B *streams, const ImageSpan *span = nullptr,
                      const B *pixels = nullptr) {
    int i = blockIdx.x * 256 + threadIdx.x;
    B v = static_cast<const B *>(tokens.w)[input[blockIdx.y] * Hidden + i];
    int pos = input[-1] + blockIdx.y;
    int pixel = span ? span->pixel(pos) : -1;
    if (pixel >= 0)
        v = pixels[pixel * Hidden + i];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        streams[(blockIdx.y * 4 + j) * Hidden + i] = v;
}
// Compute each iHC projection and a segment of the RMS denominator in parallel.
__global__ void hyperDot(HC hc, const B *h, float *tmp, int rows) {
    int base = blockIdx.y * Hidden * 4, group = blockIdx.x % 24, row = blockIdx.x / 24;
    float v = 0, sq = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = group * 512 + threadIdx.x + j * 128;
        float a = f(h[base + i]);
        v = fmaf(a, hc.fn[row * (Hidden * 4) + i], v);
        if (row == 0)
            sq = fmaf(a, a, sq);
    }
    v = reduce(v);
    if (threadIdx.x == 0)
        tmp[blockIdx.y * 216 + blockIdx.x] = v;
    if (!row) {
        sq = reduce(sq);
        if (!threadIdx.x)
            tmp[blockIdx.y * 216 + rows * 24 + group] = sq;
    }
}
// One CTA reads 512 elements of eight residual streams and evaluates all
// eight iHC projections. Reuse each FP32 coefficient across tokens while
// preserving hyperDot's four-term FMA chains and two-stage XOR reduction.
__global__ void hyperDotTile(HC hc, const B *h, float *tmp, int n) {
    constexpr int stride = 4 * Hidden;
    int t = threadIdx.x, group = blockIdx.x, first = blockIdx.y * 8;
    float x[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        auto p = h + min(first + r, n - 1) * stride + group * 512 + t;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            x[r][j] = f(p[j * 128]);
    }
    __shared__ float parts[8][9][4];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        float weight[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (i < 8)
                weight[j] = hc.fn[i * stride + group * 512 + j * 128 + t];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float v = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                v = fmaf(x[r][j], i == 8 ? x[r][j] : weight[j], v);
            v = warp(v);
            if (t % 32 == 0)
                parts[r][i][t / 32] = v;
        }
    }
    __syncthreads();
    int token = first + t / 9;
    if (t < 72 && token < n) {
        auto p = parts[t / 9][t % 9];
        tmp[token * 216 + (t % 9) * 24 + group] = (p[0] + p[2]) + (p[1] + p[3]);
    }
}
__device__ inline void mixRow(HC hc, const B *h, const float *tmp, B *out, float *post, int rows,
                              PeerRows peers, int token) {
    __shared__ float gates[4];
    int t = threadIdx.x, lane = t % 32, j = t / 32;
    // Fetch the four residual streams and gamma while the gates reduce.
    float inputs[4][4], gamma[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        gamma[i] = f(hc.gamma[t + i * 768]);
#pragma unroll
        for (int k = 0; k < 4; ++k)
            inputs[i][k] = f(h[k * Hidden + t + i * 768]);
    }
    if (j < rows) {
        float sq = warp(lane < 24 ? tmp[rows * 24 + lane] : 0.f);
        float dot = warp(lane < 24 ? tmp[j * 24 + lane] : 0.f);
        float a = sig(dot * rsqrtf(sq / (Hidden * 4) + 1e-5f) * hc.scale[j / 4] + hc.base[j]);
        if (lane == 0) {
            if (j < 4)
                gates[j] = a + 1e-6f;
            else
                post[j - 4] = 2 * a + 1e-6f;
        }
    }
    __syncthreads();
    float vals[4], sq = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float acc = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            acc = fmaf(gates[k], inputs[i][k], acc);
        vals[i] = roundB(acc);
        sq = fmaf(vals[i], vals[i], sq);
    }
    float r = rsqrtf(reduce(sq) / Hidden + 1e-5f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int col = t + i * 768;
        B v = b(roundB(vals[i] * r) * gamma[i]);
        out[token * Hidden + col] = v;
        peers.publish(token * Hidden + col, v);
    }
}
__global__ void hyperMixNorm(HC hc, const B *h, const float *tmp, B *out, float *post, int rows,
                             PeerRows peers = {}, const void *next = nullptr, int tokens = 0) {
    if (next && blockIdx.x >= tokens) {
        prefetchTile(next, tokens);
        return;
    }
    int token = blockIdx.x;
    mixRow(hc, h + token * Hidden * 4, tmp + token * 216, out, post + token * 4, rows, peers, token);
}
__global__ void residualNorm(HC hc, B *streams, const B *y, const B *shared, const float *post,
                             ProjectionReady ready = {}) {
    int t = threadIdx.x;
    ready.wait();
    int tok = blockIdx.x;
    uint2 yv = reinterpret_cast<const uint2 *>(y + tok * Hidden)[t];
    uint2 sv = shared ? reinterpret_cast<const uint2 *>(shared + tok * Hidden)[t] : uint2{};
    float val[4], sum = 0;
    const B *yp = reinterpret_cast<const B *>(&yv), *sp = reinterpret_cast<const B *>(&sv);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        val[i] = shared ? roundB(f(yp[i]) + f(sp[i])) : f(yp[i]);
        sum = fmaf(val[i], val[i], sum);
    }
    float r = rsqrtf(reduce(sum) / Hidden + 1e-5f);
    uint2 pw = reinterpret_cast<const uint2 *>(hc.post)[t];
    const B *pp = reinterpret_cast<const B *>(&pw);
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] = roundB(roundB(val[i] * r) * f(pp[i]));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float g = post[tok * 4 + j];
        auto *ptr = reinterpret_cast<uint2 *>(streams + (tok * 4 + j) * Hidden) + t;
        uint2 ho = *ptr;
        B hp[4];
        *reinterpret_cast<uint2 *>(hp) = ho;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            hp[i] = b(fmaf(v[i], g, f(hp[i])));
        *ptr = *reinterpret_cast<uint2 *>(hp);
    }
}
// Single-pass fused post-residual norm + 4-stream update + next iHC dot/mix + pre-norm.
// Processes 4 tokens per CTA (768 threads, 4 consecutive channels/thread) so the
// 384 KiB hc.fn table is reused 4x from L2 and the 48 MiB residual tensor h is read
// and written exactly once instead of four times.
template <int Rows = 8>
__global__ void __launch_bounds__(768, 1)
fusedResidualHyperMixNorm(HC hcPrev, HC hcNext, B *streams, const B *y, const B *shared, B *xOut,
                          float *post, int n) {
    constexpr int T = 4;
    const int tid = threadIdx.x, lane = tid % 32, warpId = tid / 32;
    const int base = blockIdx.x * T;
    const int valid = min(T, n - base);
    __shared__ __align__(16) B sVal[T][Hidden]; // Keep normalized rows in shared memory across reductions.
    __shared__ float sm[36][24];
    __shared__ float postOld[T][4], invY[T], sqInv[T], gates[T][4], invX[T];
    if (tid < T * 4) {
        int t = tid / 4, j = tid % 4;
        postOld[t][j] = t < valid ? post[(base + t) * 4 + j] : 0.f;
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float sum = 0;
        if (t < valid) {
            uint2 yv = __ldcs(reinterpret_cast<const uint2 *>(y + (base + t) * Hidden) + tid);
            uint2 sv = shared ? __ldcs(reinterpret_cast<const uint2 *>(shared + (base + t) * Hidden) + tid) : uint2{};
            const B *yp = reinterpret_cast<const B *>(&yv), *sp = reinterpret_cast<const B *>(&sv);
            B vp[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = shared ? roundB(f(yp[k]) + f(sp[k])) : f(yp[k]);
                vp[k] = b(v);
                sum = fmaf(v, v, sum);
            }
            reinterpret_cast<uint2 *>(sVal[t])[tid] = *reinterpret_cast<uint2 *>(vp);
        }
        sum = warp(sum);
        if (!lane)
            sm[t][warpId] = sum;
    }
    __syncthreads();
    if (warpId < T) {
        float tot = warp(lane < 24 ? sm[warpId][lane] : 0.f);
        if (!lane)
            invY[warpId] = rsqrtf(tot / Hidden + 1e-5f);
    }
    __syncthreads();
    uint2 pw = __ldg(reinterpret_cast<const uint2 *>(hcPrev.post) + tid);
    const B *pp = reinterpret_cast<const B *>(&pw);
    float postW[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
        postW[k] = f(pp[k]);
    uint2 hv[T][4];
    float sq[T]{};
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t < valid) {
            uint2 vv = reinterpret_cast<const uint2 *>(sVal[t])[tid];
            const B *vp = reinterpret_cast<const B *>(&vv);
            float v[4];
            float r = invY[t];
#pragma unroll
            for (int k = 0; k < 4; ++k)
                v[k] = roundB(roundB(f(vp[k]) * r) * postW[k]);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                float g = postOld[t][s];
                auto *ptr = reinterpret_cast<uint2 *>(streams + ((base + t) * 4 + s) * Hidden) + tid;
                uint2 ho = __ldcs(ptr);
                B hp[4];
                *reinterpret_cast<uint2 *>(hp) = ho;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    B nb = b(fmaf(v[k], g, f(hp[k])));
                    hp[k] = nb;
                    float fv = f(nb);
                    sq[t] = fmaf(fv, fv, sq[t]);
                }
                uint2 packed = *reinterpret_cast<uint2 *>(hp);
                __stcs(ptr, packed);
                hv[t][s] = packed;
            }
        }
        float sTot = warp(sq[t]);
        if (!lane)
            sm[t][warpId] = sTot;
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        float dot[T]{};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float4 w = __ldg(reinterpret_cast<const float4 *>(hcNext.fn + r * (4 * Hidden) + s * Hidden) + tid);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (t < valid) {
                    B hp[4];
                    *reinterpret_cast<uint2 *>(hp) = hv[t][s];
                    dot[t] = fmaf(f(hp[0]), w.x, dot[t]);
                    dot[t] = fmaf(f(hp[1]), w.y, dot[t]);
                    dot[t] = fmaf(f(hp[2]), w.z, dot[t]);
                    dot[t] = fmaf(f(hp[3]), w.w, dot[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float dt = warp(dot[t]);
            if (!lane)
                sm[4 + r * T + t][warpId] = dt;
        }
    }
    __syncthreads();
    if (warpId < T) {
        float tot = warp(lane < 24 ? sm[warpId][lane] : 0.f);
        if (!lane)
            sqInv[warpId] = rsqrtf(tot / (Hidden * 4) + 1e-5f);
    }
    __syncthreads();
    for (int idx = warpId; idx < Rows * T; idx += 24) {
        int r = idx / T, t = idx % T;
        float dt = warp(lane < 24 ? sm[4 + idx][lane] : 0.f);
        if (!lane && t < valid) {
            float a = sig(dt * sqInv[t] * hcNext.scale[r / 4] + hcNext.base[r]);
            if (r < 4)
                gates[t][r] = a + 1e-6f;
            else
                post[(base + t) * 4 + (r - 4)] = 2.f * a + 1e-6f;
        }
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float msq = 0;
        if (t < valid) {
            float g0 = gates[t][0], g1 = gates[t][1], g2 = gates[t][2], g3 = gates[t][3];
            B h0[4], h1[4], h2[4], h3[4], vp[4];
            *reinterpret_cast<uint2 *>(h0) = hv[t][0];
            *reinterpret_cast<uint2 *>(h1) = hv[t][1];
            *reinterpret_cast<uint2 *>(h2) = hv[t][2];
            *reinterpret_cast<uint2 *>(h3) = hv[t][3];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float acc = fmaf(g0, f(h0[k]), 0.f);
                acc = fmaf(g1, f(h1[k]), acc);
                acc = fmaf(g2, f(h2[k]), acc);
                acc = fmaf(g3, f(h3[k]), acc);
                float v = roundB(acc);
                vp[k] = b(v);
                msq = fmaf(v, v, msq);
            }
            reinterpret_cast<uint2 *>(sVal[t])[tid] = *reinterpret_cast<uint2 *>(vp);
        }
        msq = warp(msq);
        if (!lane)
            sm[t][warpId] = msq;
    }
    __syncthreads();
    if (warpId < T) {
        float tot = warp(lane < 24 ? sm[warpId][lane] : 0.f);
        if (!lane)
            invX[warpId] = rsqrtf(tot / Hidden + 1e-5f);
    }
    __syncthreads();
    uint2 gw = __ldg(reinterpret_cast<const uint2 *>(hcNext.gamma) + tid);
    const B *gp = reinterpret_cast<const B *>(&gw);
    float gamma[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
        gamma[k] = f(gp[k]);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t < valid) {
            uint2 vv = reinterpret_cast<const uint2 *>(sVal[t])[tid];
            const B *vp = reinterpret_cast<const B *>(&vv);
            float r = invX[t];
            B out[4];
#pragma unroll
            for (int k = 0; k < 4; ++k)
                out[k] = b(roundB(f(vp[k]) * r) * gamma[k]);
            __stcs(reinterpret_cast<uint2 *>(xOut + (base + t) * Hidden) + tid,
                   *reinterpret_cast<uint2 *>(out));
        }
    }
}
struct MixOutput {
    HC norm{};
    B *out = nullptr;
    unsigned *counts = nullptr;
    PeerRows peers{};
    const void *panel = nullptr;
    int first = 0;
};
// Fuse the sandwich norm and residual into the next iHC projection.
// One CTA owns a 512-element stream tile. Re-reading the 6 KiB FFN output
// from L1 avoids a grid barrier and a second trip through the residual.
template <bool Mix = false>
__global__ void residualDot(HC hc, B *streams, const B *y, const B *shared, float *post,
                            const float *next, float *tmp, ProjectionReady ready = {}, const void *weight = nullptr,
                            MixOutput mix = {}) {
    if (blockIdx.x >= 24) {
        if constexpr (Mix) {
            if (blockIdx.x >= mix.first) {
                prefetchTile(mix.panel, mix.first);
                return;
            }
        }
        prefetchTile(weight, 24);
        return;
    }
    int tid = threadIdx.x;
    streams += blockIdx.y * 4 * Hidden;
    y += blockIdx.y * Hidden;
    if (shared)
        shared += blockIdx.y * Hidden;
    post += blockIdx.y * 4;
    tmp += blockIdx.y * 216;
    const int start = blockIdx.x * 512;
    // Six groups of 128 lanes load the next eight rows before the RMS
    // reduction. Preserve the per-lane FMA and XOR summation order.
    float coefficients[2][4];
#pragma unroll
    for (int x = 0; x < 2; ++x) {
        int j = x * 6 + tid / 128;
        if (j < 8) {
#pragma unroll
            for (int k = 0; k < 4; ++k)
                coefficients[x][k] = next[j * 4 * Hidden + start + tid % 128 + k * 128];
        }
    }
    __shared__ float last[4][128];
    ready.wait();
    // Preload 512 independent residual channels while the other lanes
    // contribute to the RMS. Reuse their rounded outputs for all nine dots.
    float val = 0, laneWeight = 0, skip = 0, gain = 0;
    if (tid < 512) {
        int j = start + tid, col = j % Hidden;
        val = shared ? roundB(f(y[col]) + f(shared[col])) : f(y[col]);
        skip = f(streams[j]);
        gain = post[j / Hidden];
        laneWeight = f(hc.post[col]);
    }
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i = tid + k * 768;
        float v = shared ? roundB(f(y[i]) + f(shared[i])) : f(y[i]);
        sum = fmaf(v, v, sum);
    }
    float inv = rsqrtf(reduce(sum) / Hidden + 1e-5f);
    if (tid < 512) {
        float v = roundB(roundB(val * inv) * laneWeight);
        B a = b(fmaf(v, gain, skip));
        streams[start + tid] = a;
        last[tid / 128][tid % 128] = f(a);
    }
    __syncthreads();
    __shared__ float parts[9][4];
#pragma unroll
    for (int x = 0; x < 2; ++x) {
        int j = x * 6 + tid / 128;
        if (j < 9) {
            float a = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = last[k][tid % 128];
                a = fmaf(v, j == 8 ? v : coefficients[x][k], a);
            }
            a = warp(a);
            if (tid % 32 == 0)
                parts[j][tid % 128 / 32] = a;
        }
    }
    __syncthreads();
    if (tid < 9) {
        auto row = parts[tid];
        tmp[tid * 24 + blockIdx.x] = (row[0] + row[2]) + (row[1] + row[3]);
    }
    if constexpr (Mix) {
        if (lastTile(mix.counts[blockIdx.y], 24))
            mixRow(mix.norm, streams, tmp, mix.out, post, 8, mix.peers, blockIdx.y);
    }
}
__global__ void head(MatrixView w, const B *x, float *logits) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    float dot = dotRow<false>(w, x + blockIdx.y * Hidden, row);
    if (threadIdx.x % 32 == 0)
        logits[blockIdx.y * Vocab + row] = dot;
}
__global__ void argmax(const float *logits, int *ids) {
    logits += blockIdx.x * Vocab;
    float v = -CUDART_INF_F;
    int best = Vocab;
    for (int i = threadIdx.x; i < Vocab; i += blockDim.x)
        if (logits[i] > v) {
            v = logits[i];
            best = i;
        }
    float maxval = reduce<true>(v);
    __shared__ int winner;
    if (!threadIdx.x)
        winner = Vocab;
    __syncthreads();
    if (v == maxval)
        atomicMin(&winner, best);
    __syncthreads();
    if (!threadIdx.x)
        ids[blockIdx.x] = winner;
}
} // namespace hy
