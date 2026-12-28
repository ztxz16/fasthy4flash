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
    float sum = 0, val[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int p = blockIdx.x * Hidden + t + i * 768;
        val[i] = shared ? roundB(f(y[p]) + f(shared[p])) : f(y[p]);
        sum = fmaf(val[i], val[i], sum);
    }
    float r = rsqrtf(reduce(sum) / Hidden + 1e-5f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int col = t + i * 768;
        float v = roundB(roundB(val[i] * r) * f(hc.post[col]));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int p = (blockIdx.x * 4 + j) * Hidden + col;
            streams[p] = b(fmaf(v, post[blockIdx.x * 4 + j], f(streams[p])));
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
        // Publish all tile stores before this CTA reports completion.
        // Only the last CTA per token continues. No block spins on a
        // block that may not have been scheduled yet.
        __syncthreads();
        bool lastTile = false;
        if (!tid) {
            cuda::atomic_ref<unsigned, cuda::thread_scope_device> count(mix.counts[blockIdx.y]);
            lastTile = count.fetch_add(1, cuda::memory_order_acq_rel) == 23;
            if (lastTile)
                count.store(0, cuda::memory_order_relaxed);
        }
        if (__syncthreads_or(lastTile))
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
