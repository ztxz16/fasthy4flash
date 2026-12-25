#include "matmul.h"

namespace hy {
// These two attention outputs account for a large fraction of single-row
// traffic. Specialize the inner dimension without changing the dot order.
template <int K> __global__ void attentionOutput(MatrixView w, const B *x, B *dst) {
    int row = (blockDim.x * blockIdx.x + threadIdx.x) / 32;
    float y = dotRow<true, K>(w, x, row);
    if (!(threadIdx.x % 32))
        dst[row] = b(y);
}
template <bool FP8> __global__ void project(Op a, Op b1, Op c, Op d, Op e) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    Op z = a;
    if (row >= a.mat.n) {
        row -= a.mat.n;
        z = b1;
        if (row >= b1.mat.n) {
            row -= b1.mat.n;
            z = c;
            if (row >= c.mat.n) {
                row -= c.mat.n;
                z = d;
                if (row >= d.mat.n) {
                    row -= d.mat.n;
                    z = e;
                }
            }
        }
    }
    if (row >= z.mat.n)
        return;
    // Fused attention can append BF16 KV and index projections after
    // FP8 query and gate projections. Each warp owns a single output row.
    float val = FP8 && z.mat.scale ? dotRow<true>(z.mat, z.x, row) : dotRow<false>(z.mat, z.x, row);
    if (!(threadIdx.x % 32))
        z.y[blockIdx.y * z.mat.n + row] = b(val);
}
// Reuse a weight row across a small verification block. Reductions stay
// independent and follow the same warp order as single-token GEMV.
template <int N, bool FP8>
__device__ inline void dotRows(MatrixView w, int row, const B *x, int n, float (&sum)[N]) {
    int lane = threadIdx.x % 32;
    if constexpr (FP8) {
        auto p = static_cast<const Byte *>(w.w) + size_t(row) * w.k;
        auto scale = w.scale + (row / 128) * (w.k / 128);
        for (int i = lane * 4; i < w.k; i += 128) {
            unsigned bits = *reinterpret_cast<const unsigned *>(p + i);
            float v[4];
            unpack4(bits, v);
            float sc = f(scale[i / 128]);
#pragma unroll
            for (int t = 0; t < N; ++t) {
                unsigned long long z =
                    *reinterpret_cast<const unsigned long long *>(x + min(t, n - 1) * w.k + i);
                float acc = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc = fmaf(v[j], f(B(z >> (16 * j))), acc);
                sum[t] = fmaf(acc, sc, sum[t]);
            }
        }
    } else {
        auto p = static_cast<const B *>(w.w) + size_t(row) * w.k;
        for (int i = lane * 8; i < w.k; i += 256) {
            auto a = w.tails ? restore(w, row * w.k + i) : vec(p + i);
#pragma unroll
            for (int t = 0; t < N; ++t) {
                auto z = vec(x + min(t, n - 1) * w.k + i);
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    sum[t] = fmaf(f(a.x[j]), f(z.x[j]), sum[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t)
        sum[t] = warp(sum[t]);
}
template <int N, bool FP8> __global__ void verifyProject(int n, Op a, Op b1, Op c, Op d, Op e) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    Op o = a;
    if (row >= o.mat.n) {
        row -= o.mat.n;
        o = b1;
    }
    if (row >= o.mat.n) {
        row -= o.mat.n;
        o = c;
    }
    if (row >= o.mat.n) {
        row -= o.mat.n;
        o = d;
    }
    if (row >= o.mat.n) {
        row -= o.mat.n;
        o = e;
    }
    if (row >= o.mat.n)
        return;
    float y[N] = {};
    if (FP8 && o.mat.scale)
        dotRows<N, true>(o.mat, row, o.x, n, y);
    else
        dotRows<N, false>(o.mat, row, o.x, n, y);
    if (threadIdx.x % 32 == 0)
        for (int t = 0; t < n; ++t)
            o.y[t * o.mat.n + row] = b(y[t]);
}
template <int N, bool FP8> __global__ void verifyHead(MatrixView w, const B *x, int n, float *logits) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    float y[N] = {};
    dotRows<N, FP8>(w, row, x, n, y);
    if (threadIdx.x % 32 == 0)
        for (int t = 0; t < n; ++t)
            logits[t * Vocab + row] = y[t];
}
template <int N> inline void projectBatch(cudaStream_t s, int n, int count, Op a, Op b, Op c, Op d, Op e) {
    if (a.mat.scale)
        verifyProject<N, true><<<(count + 7) / 8, 256, 0, s>>>(n, a, b, c, d, e);
    else
        verifyProject<N, false><<<(count + 7) / 8, 256, 0, s>>>(n, a, b, c, d, e);
}
// Use the exact width for typical DFly candidate counts. A four-token
// draft needs five target rows including its anchor.
template <int N> inline void batchHead(cudaStream_t s, MatrixView w, const B *x, int n, float *logits) {
    if (w.scale)
        verifyHead<N, true><<<Vocab / 8, 256, 0, s>>>(w, x, n, logits);
    else
        verifyHead<N, false><<<Vocab / 8, 256, 0, s>>>(w, x, n, logits);
}
void projectHead(cudaStream_t s, MatrixView w, const B *x, int n, float *logits) {
    switch (n) {
    case 1:
        return batchHead<1>(s, w, x, n, logits);
    case 2:
        return batchHead<2>(s, w, x, n, logits);
    case 3:
        return batchHead<3>(s, w, x, n, logits);
    case 4:
        return batchHead<4>(s, w, x, n, logits);
    case 5:
        return batchHead<5>(s, w, x, n, logits);
    default:
        return batchHead<8>(s, w, x, n, logits);
    }
}
void Matmul::run(int n, Op a, Op b, Op c, Op d, Op e) {
    if (n > 3 && !verify) {
        for (Op o : {a, b, c, d, e})
            if (o.mat.n)
                gemm(o, n);
        return;
    }
    int count = a.mat.n + b.mat.n + c.mat.n + d.mat.n + e.mat.n;
    if (n > 1) {
        if (n == 2)
            projectBatch<2>(stream, n, count, a, b, c, d, e);
        else if (n == 3)
            projectBatch<3>(stream, n, count, a, b, c, d, e);
        else if (n == 4)
            projectBatch<4>(stream, n, count, a, b, c, d, e);
        else if (n == 5)
            projectBatch<5>(stream, n, count, a, b, c, d, e);
        else
            projectBatch<8>(stream, n, count, a, b, c, d, e);
        return;
    }
    if (a.mat.scale && count == Hidden && a.mat.n == Hidden && (a.mat.k == 8192 || a.mat.k == 16384)) {
        constexpr int threads = 512;
        if (a.mat.k == 16384)
            attentionOutput<16384><<<Hidden * 32 / threads, threads, 0, stream>>>(a.mat, a.x, a.y);
        else
            attentionOutput<8192><<<Hidden * 32 / threads, threads, 0, stream>>>(a.mat, a.x, a.y);
        return;
    }
    dim3 grid((count + 7) / 8, n);
    if (a.mat.scale)
        project<true><<<grid, 256, 0, stream>>>(a, b, c, d, e);
    else
        project<false><<<grid, 256, 0, stream>>>(a, b, c, d, e);
}
} // namespace hy
