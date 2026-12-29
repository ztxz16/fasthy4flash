#include "matmul.h"
#include "cache.cuh"
#include <type_traits>

namespace hy {
// A TP4 output has only 768 rows. Give the CTA a complete row and
// parallelize its independent 128-column FP8 blocks. The first warp
// combines the partials in the exact dotRow order, including each FMA.
template <int K, int Threads> __global__ void tensorOutput(MatrixView w, const B *x, B *dst) {
    constexpr int groups = K / 128;
    static_assert(Threads >= groups && K % (Threads * 4) == 0);
    __shared__ float partial[groups][32], scale[groups];
    int row = blockIdx.x, tid = threadIdx.x, lane = tid % 32;
    x += blockIdx.y * K;
    dst += blockIdx.y * Hidden;
    if (tid < groups)
        scale[tid] = f(w.scale[row / 128 * groups + tid]);
    auto data = static_cast<const unsigned *>(w.w) + row * (K / 4);
#pragma unroll
    for (int i = tid; i < K / 4; i += Threads) {
        uint2 z = reinterpret_cast<const uint2 *>(x)[i];
        float v[4], sum = 0;
        unpack4(__ldcs(data + i), v);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            sum = fmaf(v[j], f(B((j < 2 ? z.x : z.y) >> (16 * (j & 1)))), sum);
        partial[i / 32][lane] = sum;
    }
    __syncthreads();
    if (tid < 32) {
        float sum = 0;
#pragma unroll 16
        for (int i = 0; i < groups; ++i)
            sum = fmaf(partial[i][lane], scale[i], sum);
        sum = warp(sum);
        if (!tid)
            dst[row] = b(sum);
    }
}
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
        z.y[blockIdx.y * z.outputStride() + row] = b(val);
}
// Reuse a weight row across a small verification block. Reductions stay
// independent and follow the same warp order as single-token GEMV.
template <int N, bool FP8, int Unroll = 2>
__device__ inline void dotRows(MatrixView w, int row, const B *x, int n, float (&sum)[N], int pitch = 0) {
    int lane = threadIdx.x % 32;
    if constexpr (FP8) {
        auto p = static_cast<const Byte *>(w.w) + size_t(row) * w.k;
        auto scale = w.scale + (row / 128) * (w.k / 128);
#pragma unroll Unroll
        for (int i = lane * 4; i < w.k; i += 128) {
            unsigned bits = __ldcs(reinterpret_cast<const unsigned *>(p + i));
            float v[4];
            unpack4(bits, v);
            float sc = f(scale[i / 128]);
#pragma unroll
            for (int t = 0; t < N; ++t) {
                uint2 z = *reinterpret_cast<const uint2 *>(x + (N == 8 ? min(t, n - 1) : t) * (pitch ? pitch : w.k) + i);
                float acc = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc = fmaf(v[j], f(B((j < 2 ? z.x : z.y) >> (16 * (j & 1)))), acc);
                sum[t] = fmaf(acc, sc, sum[t]);
            }
        }
    } else {
        auto p = static_cast<const B *>(w.w) + size_t(row) * w.k;
        for (int i = lane * 8; i < w.k; i += 256) {
            auto a = w.tails ? restore(w, row * w.k + i) : vec(p + i);
#pragma unroll
            for (int t = 0; t < N; ++t)
                sum[t] = dot8(a, vec(x + min(t, n - 1) * w.k + i), sum[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t)
        sum[t] = warp(sum[t]);
}
// Use exact widths through a four-token draft plus its anchor. Larger
// blocks mask the remaining rows of the eight-row specialization.
template <class Fn> void forRows(int n, Fn launch) {
    switch (n) {
    case 1: return launch(std::integral_constant<int, 1>{});
    case 2: return launch(std::integral_constant<int, 2>{});
    case 3: return launch(std::integral_constant<int, 3>{});
    case 4: return launch(std::integral_constant<int, 4>{});
    case 5: return launch(std::integral_constant<int, 5>{});
    default: return launch(std::integral_constant<int, 8>{});
    }
}
// Reuse each activation across adjacent output rows, without changing
// the four-element FP8 partials, scale order or warp reduction.
template <bool FP8, bool Packed = false, int Rows = 2, int N = 8, int Unroll = 1>
__device__ __forceinline__ void panelRows(MatrixView a, const B *x, int row, int n, float (&s)[Rows][N],
                                            int pitch = 0) {
    int lane = threadIdx.x % 32;
    constexpr int Step = FP8 ? 4 : 8;
#pragma unroll Unroll
    for (int i = lane * Step; i < a.k; i += 32 * Step) {
        Vec av[Rows];
        float d[Rows][4];
#pragma unroll
        for (int j = 0; j < Rows; ++j) {
            int idx = (row + j) * a.k + i;
            if constexpr (FP8)
                unpack4(__ldcs(reinterpret_cast<const unsigned *>(static_cast<const Byte *>(a.w) + idx)), d[j]);
            else
                av[j] = Packed ? restore(a, idx) : vec(static_cast<const B *>(a.w) + idx);
        }
#pragma unroll
        for (int t = 0; t < N; ++t) {
            if constexpr (FP8) {
                auto z = *reinterpret_cast<const uint2 *>(x + min(t, n - 1) * (pitch ? pitch : a.k) + i);
                float sc = f(a.scale[row / 128 * (a.k / 128) + i / 128]);
#pragma unroll
                for (int j = 0; j < Rows; ++j) {
                    float acc = 0;
#pragma unroll
                    for (int h = 0; h < 4; ++h)
                        acc = fmaf(d[j][h], f(B((h < 2 ? z.x : z.y) >> (16 * (h & 1)))), acc);
                    s[j][t] = fmaf(acc, sc, s[j][t]);
                }
            } else {
                auto v = vec(x + min(t, n - 1) * (pitch ? pitch : a.k) + i);
#pragma unroll
                for (int j = 0; j < Rows; ++j)
                    s[j][t] = dot8(av[j], v, s[j][t]);
            }
        }
    }
}
// Query heads are kept at the full window pitch on each rank.
// Share each FP8 block across the verification rows before reducing.
template <int N>
__global__ void windowRowsOut(MatrixView w, const B *x, float *out, int n) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    float sum[N]{};
    dotRows<N, true>(w, row, x, n, sum, 64 * 256);
    if (threadIdx.x % 32 == 0)
        for (int t = 0; t < n; ++t)
            out[t * Hidden + row] = sum[t];
}
template <int Rows, int N>
__global__ void windowPanel(MatrixView w, const B *x, float *out, int n) {
    int row = (blockIdx.x * 4 + threadIdx.x / 32) * Rows;
    float sum[Rows][N]{};
    panelRows<true, false, Rows, N, 2>(w, x, row, n, sum, 64 * 256);
#pragma unroll
    for (int t = 0; t < N; ++t) {
#pragma unroll
        for (int j = 0; j < Rows; ++j) {
            float v = warp(sum[j][t]);
            if (threadIdx.x % 32 == 0 && t < n)
                out[t * Hidden + row + j] = v;
        }
    }
}
void projectWindowRows(cudaStream_t s, MatrixView w, const B *x, float *out, int n) {
    if (w.k == 4096 && n >= 6 && n <= 8)
        return windowPanel<4, 8><<<Hidden / 16, 128, 0, s>>>(w, x, out, n);
    if (w.k == 4096 && n == 4)
        return windowPanel<2, 4><<<Hidden / 8, 128, 0, s>>>(w, x, out, n);
    forRows(n, [&](auto rows) {
        windowRowsOut<decltype(rows)::value><<<Hidden / 4, 128, 0, s>>>(w, x, out, n);
    });
}
// Pair adjacent warps for gate/up. Keep the BF16 rounding of both
// projections before applying SiLU, without staging either in global memory.
template <int N, bool FP8>
__global__ void draftGateRows(int n, MatrixView gate, MatrixView up, const B *x, B *out) {
    int warpId = threadIdx.x / 32;
    int first = blockIdx.x * 4;
    float values[N] = {};
    dotRows<N, FP8>(warpId & 1 ? up : gate, first + warpId / 2, x, n, values);
    __shared__ B tile[N][8];
    if (!(threadIdx.x % 32))
        for (int j = 0; j < N; ++j)
            tile[j][warpId] = b(values[j]);
    __syncthreads();
    int t = threadIdx.x / 4, i = threadIdx.x % 4;
    if (t < n)
        out[t * gate.n + first + i] = silu(f(tile[t][2 * i]), f(tile[t][2 * i + 1]), false);
}
void projectDraftGate(cudaStream_t s, int n, MatrixView gate, MatrixView up, const B *x, B *out) {
    forRows(n, [&](auto rows) {
        constexpr int N = decltype(rows)::value;
        if (gate.scale)
            draftGateRows<N, true><<<gate.n / 4, 256, 0, s>>>(n, gate, up, x, out);
        else
            draftGateRows<N, false><<<gate.n / 4, 256, 0, s>>>(n, gate, up, x, out);
    });
}
template <int N>
__global__ void routedRows(int n, Op op, const __grid_constant__ StripeBarrier ready) {
    const int first = blockIdx.x * 8;
    if (blockIdx.x < ready.blocks)
        prefetchTile(op.mat.w, 0);
    if constexpr (N == 1) {
        ready.link.direct<true>(ready.rank, ready.ticket);
        int row = first + threadIdx.x / 32;
        float value = dotRow<false, Width>(op.mat, op.x, row);
        if (threadIdx.x % 32 == 0)
            op.y[row] = b(value);
        return;
    }
    ready.join();
    op.mat.k = Width;
    float values[N] = {};
    dotRows<N, false>(op.mat, first + threadIdx.x / 32, op.x, n, values);
    __shared__ Vec tile[N];
    if (threadIdx.x % 32 == 0)
        for (int j = 0; j < N; ++j)
            tile[j].x[threadIdx.x / 32] = b(values[j]);
    __syncthreads();
    if (threadIdx.x < n)
        *reinterpret_cast<Vec *>(op.y + threadIdx.x * Hidden + first) = tile[threadIdx.x];
}
// Prefetch CTAs must never acknowledge a projection or wait for an input.
__device__ inline bool beginAttention(const StripeBarrier &ready, MatrixView gate) {
    if (blockIdx.x < ready.blocks) {
        prefetchTile(gate.w, 0);
        return false;
    }
    if (ready.rank)
        ready.link.acquire(ready.rank, ready.ticket);
    else
        ready.link.release(ready.ticket);
    return true;
}
// Global attention consumes Q on the owner before absorption. The
// coordinator keeps the full Q stride, while workers use a local stripe.
template <int N, bool Indexed>
__global__ void latentRows(int n, Op q, Op gate, const __grid_constant__ StripeBarrier ready, Op index,
                           Absorption out) {
    if (!beginAttention(ready, gate.mat))
        return;
    int row = (blockIdx.x - ready.blocks) * 8 + threadIdx.x / 32;
    bool query = row < q.mat.n;
    int tail = row - q.mat.n - gate.mat.n - index.mat.n;
    if (tail < 0) {
        Op o = query ? q : gate;
        if (!query)
            row -= q.mat.n;
        o.mat.k = query ? 1024 : Hidden;
        float values[N]{};
        if (Indexed && !query && row >= gate.mat.n) {
            row -= gate.mat.n;
            o = index;
            dotRows<N, false>(o.mat, row, o.x, n, values);
            int t = row % 128 - 64;
            if (out.base && t >= 0) {
                __shared__ B tile[N][64];
                if (!(threadIdx.x % 32))
                    for (int j = 0; j < N; ++j)
                        tile[j][t] = b(values[j]);
                __syncthreads();
                if (!(threadIdx.x % 32))
                    for (int j = 0; j < n; ++j) {
                        int pos = *out.base + j;
                        int phase = out.image ? out.image->position(pos, t) : pos;
                        o.y[j * o.outputStride() + row] = rope(tile[j], t, phase, 1e7f);
                    }
                return;
            }
        } else
            dotRows<N, true>(o.mat, row, o.x, n, values);
        if (!(threadIdx.x % 32)) {
#pragma unroll
            for (int j = 0; j < N; ++j)
                if (j < n)
                    o.y[j * o.outputStride() + row] = b(values[j]);
        }
    }
    if (!out.absorbed || (!query && tail < 0))
        return;
    // Each head needs all 32 eight-channel tiles. Two CTAs per token
    // absorb disjoint halves of its 512 columns, without a grid barrier.
    int head = query ? row / 256 : tail / 8 % (q.mat.n / 256);
    auto jobs = handoff(ready.link.inbox[ready.rank]->absorb[head], query, 32, n * 2);
    for (int i = jobs.first; i < jobs.end; ++i)
        out.run(q.y, q.outputStride(), i / 2, head, (i & 1) * 256 + threadIdx.x);
}
// Consecutive verification rows share each weight read. Write the BF16
// window directly to its ring, including speculative positions that may
// be overwritten next round. Each CTA owns eight adjacent output rows.
template <int N>
__global__ void windowRows(int n, Cache cache, const int *base, const B *kva, Op q, Op gate,
                           MatrixView kv, const B *key, const __grid_constant__ StripeBarrier ready) {
    if (!beginAttention(ready, gate.mat))
        return;
    int row = (blockIdx.x - ready.blocks) * 8 + threadIdx.x / 32;
    int heads = q.mat.n / 256;
    int start = *base;
    if (row >= 2 * q.mat.n + kv.n) {
        int t = threadIdx.x;
        if (t < 64) {
            for (int j = 0; j < n; ++j) {
                int pos = start + j;
                cache.pe[(pos % cache.capacity) * 64 + t] =
                    rope(kva + j * 576 + 512, t, cache.rotary(pos, t), 1e4f);
            }
        }
        return;
    }
    float values[N] = {};
    if (row >= 2 * q.mat.n) {
        row -= 2 * q.mat.n;
        kv.k = 512;
        dotRows<N, false>(kv, row, key, n, values);
        if (!(threadIdx.x % 32)) {
#pragma unroll
            for (int j = 0; j < N; ++j)
                if (j < n)
                    cache.write(start + j, heads)[row] = b(values[j]);
        }
        return;
    }
    bool query = row < q.mat.n;
    Op o = query ? q : gate;
    if (!query)
        row -= q.mat.n;
    o.mat.k = query ? 1024 : Hidden;
    dotRows<N, true>(o.mat, row, o.x, n, values);
    int rot = row % 256 - 192;
    bool rotate = query && rot >= 0;
    __shared__ B tile[N][64];
    if (rotate) {
        if (!(threadIdx.x % 32)) {
#pragma unroll
            for (int j = 0; j < N; ++j)
                tile[j][rot] = b(values[j]);
        }
        __syncthreads();
    }
    if (!(threadIdx.x % 32)) {
#pragma unroll
        for (int j = 0; j < N; ++j)
            if (j < n)
                o.y[j * o.mat.n + row] = rotate ? rope(tile[j], rot, cache.rotary(start + j, rot), 1e4f)
                                                 : b(values[j]);
    }
}
void projectLatent(cudaStream_t s, int n, Op q, Op gate, StripeBarrier ready, Op index, Absorption out) {
    int blocks = (q.mat.n + gate.mat.n + index.mat.n) / 8 + ready.blocks;
    if (out.absorbed)
        blocks += (q.mat.n / 256) * n * 2;
    forRows(n, [&](auto rows) {
        if (index.mat.n)
            latentRows<decltype(rows)::value, true><<<blocks, 256, 0, s>>>(n, q, gate, ready, index, out);
        else
            latentRows<decltype(rows)::value, false><<<blocks, 256, 0, s>>>(n, q, gate, ready, index, out);
    });
}
void projectWindow(cudaStream_t s, int n, Cache cache, const int *base, const B *kva, Op q, Op gate,
                   MatrixView kv, const B *key, StripeBarrier ready) {
    int blocks = (q.mat.n * 2 + kv.n) / 8 + 1 + ready.blocks;
    forRows(n, [&](auto rows) {
        windowRows<decltype(rows)::value><<<blocks, 256, 0, s>>>(n, cache, base, kva, q, gate, kv, key, ready);
    });
}
__device__ inline Op projectionOp(int &row, Op a, Op b1, Op c, Op d, Op e) {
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
    return o;
}
__global__ void verifyPairs(int n, Op a, Op b1, Op c, Op d, Op e) {
    int row = (blockIdx.x * 4 + threadIdx.x / 32) * 2;
    Op o = projectionOp(row, a, b1, c, d, e);
    float y[2][8]{};
    if (o.mat.scale)
        panelRows<true>(o.mat, o.x, row, n, y);
    else if (o.mat.tails)
        panelRows<false, true>(o.mat, o.x, row, n, y);
    else
        panelRows<false>(o.mat, o.x, row, n, y);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        auto val = bits(b(warp(y[0][t])), b(warp(y[1][t])));
        if (t < n && !(threadIdx.x % 32))
            *reinterpret_cast<unsigned *>(o.y + t * o.outputStride() + row) = val;
    }
}
template <int N, bool FP8> __global__ void verifyProject(int n, Op a, Op b1, Op c, Op d, Op e, bool gather) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    Op o = projectionOp(row, a, b1, c, d, e);
    if (row >= o.mat.n)
        return;
    float y[N] = {};
    if (FP8 && o.mat.scale)
        dotRows<N, true>(o.mat, row, o.x, n, y);
    else
        dotRows<N, false>(o.mat, row, o.x, n, y);
    // Each warp owns one row. Group the eight adjacent results into a
    // single vector on strided TP outputs to avoid two-byte PCIe writes.
    if (gather) {
        __shared__ Vec tile[N];
        if (!(threadIdx.x % 32))
            for (int t = 0; t < n; ++t)
                tile[t].x[threadIdx.x / 32] = b(y[t]);
        __syncthreads();
        if (threadIdx.x < n)
            *reinterpret_cast<Vec *>(o.y + threadIdx.x * o.outputStride() + row) = tile[threadIdx.x];
    } else if (threadIdx.x % 32 == 0)
        for (int t = 0; t < n; ++t)
            o.y[t * o.outputStride() + row] = b(y[t]);
}
// One or two tokens per warp. The paired path unrolls eight FP8 groups
// with a register budget for eight resident CTAs. Y selects the tokens
// so neighboring CTAs read consecutive rows of the same weight panel.
template <int Rows>
__global__ void __launch_bounds__(128, Rows == 1 ? 1 : 8)
outputRows(Op op, int n, const __grid_constant__ StripeBarrier ready) {
    ready.join();
    int base = blockIdx.x * 4;
    int token = blockIdx.y * Rows, row = base + threadIdx.x / 32;
    // An odd tail reuses the previous input, but only stores its own row.
    int first = Rows == 1 ? token : min(token, n - Rows);
    float values[Rows]{};
    dotRows<Rows, true, Rows == 1 ? 4 : 8>(op.mat, row, op.x + first * op.mat.k, Rows, values);
    __shared__ B tile[Rows][4];
    if (!(threadIdx.x % 32))
        for (int i = 0; i < Rows; ++i)
            tile[i][threadIdx.x / 32] = b(values[i]);
    __syncthreads();
    int j = threadIdx.x / 4;
    if (j < Rows && first + j >= token)
        op.y[(first + j) * Hidden + base + threadIdx.x % 4] = tile[j][threadIdx.x % 4];
}
// With only 768 output rows, one warp per row underfills the GPU.
// Split tokens instead of K, preserving every dot product's FMA order.
template <int Rows>
__global__ void verifyStripe(Op op, int n, int parts) {
    int base = (blockIdx.x / parts) * 8, start = (blockIdx.x % parts) * Rows;
    int row = base + threadIdx.x / 32;
    // A short tail may reread the preceding token, but never writes it.
    int first = min(start, n - Rows);
    float values[Rows]{};
    dotRows<Rows, true>(op.mat, row, op.x + first * op.mat.k, Rows, values);
    __shared__ Vec tile[Rows];
    if (!(threadIdx.x % 32))
        for (int j = 0; j < Rows; ++j)
            tile[j].x[threadIdx.x / 32] = b(values[j]);
    __syncthreads();
    int j = threadIdx.x;
    if (j < Rows && first + j >= start)
        *reinterpret_cast<Vec *>(op.y + (first + j) * Hidden + base) = tile[j];
}
void projectPeer(cudaStream_t s, int n, Op op, StripeBarrier ready) {
    if (!op.mat.scale)
        return forRows(n, [&](auto rows) {
            routedRows<decltype(rows)::value><<<op.mat.n / 8, 256, 0, s>>>(n, op, ready);
        });
    if (n <= 4)
        outputRows<1><<<dim3(op.mat.n / 4, n), 128, 0, s>>>(op, n, ready);
    else
        outputRows<2><<<dim3(op.mat.n / 4, (n + 1) / 2), 128, 0, s>>>(op, n, ready);
}
template <int N, bool FP8> __global__ void verifyHead(MatrixView w, const B *x, int n, float *logits) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    float y[N] = {};
    dotRows<N, FP8>(w, row, x, n, y);
    __shared__ float tile[N][8];
    if (threadIdx.x % 32 == 0)
        for (int t = 0; t < n; ++t)
            tile[t][threadIdx.x / 32] = y[t];
    __syncthreads();
    int i = threadIdx.x;
    if (i < n * 8)
        logits[(i / 8) * Vocab + blockIdx.x * 8 + i % 8] = tile[i / 8][i % 8];
}
template <int N> inline void projectBatch(cudaStream_t s, int n, int count, Op a, Op b, Op c, Op d, Op e) {
    auto aligned = [](Op o) {
        return !((o.mat.n | o.stride) & 7) && !(reinterpret_cast<uintptr_t>(o.y) % alignof(Vec));
    };
    bool gather = a.stride && aligned(a) && aligned(b) && aligned(c) && aligned(d) && aligned(e);
    if (a.mat.scale)
        verifyProject<N, true><<<(count + 7) / 8, 256, 0, s>>>(n, a, b, c, d, e, gather);
    else
        verifyProject<N, false><<<(count + 7) / 8, 256, 0, s>>>(n, a, b, c, d, e, gather);
}
void projectHead(cudaStream_t s, MatrixView w, const B *x, int n, float *logits) {
    forRows(n, [&](auto rows) {
        constexpr int N = decltype(rows)::value;
        if (w.scale)
            verifyHead<N, true><<<w.n / 8, 256, 0, s>>>(w, x, n, logits);
        else
            verifyHead<N, false><<<w.n / 8, 256, 0, s>>>(w, x, n, logits);
    });
}
void Matmul::run(int n, Op a, Op b, Op c, Op d, Op e) {
    if (n > 3 && !verify) {
        const B *lastX = nullptr;
        int lastK = 0, lastMode = -1;
        for (Op o : {a, b, c, d, e})
            if (o.mat.n) {
                int mode = lastMode;
                bool reuse = imma && lastMode >= 0 && o.x == lastX && o.mat.k == lastK;
                if (gemm(o, n, reuse, &mode)) {
                    lastX = o.x;
                    lastK = o.mat.k;
                    lastMode = mode;
                } else {
                    lastX = nullptr;
                    lastK = 0;
                    lastMode = -1;
                }
            }
        return;
    }
    int count = a.mat.n + b.mat.n + c.mat.n + d.mat.n + e.mat.n;
    bool attention = a.mat.scale && count == a.mat.n && a.stride == Hidden && a.mat.n < Hidden &&
                     (a.mat.k == 8192 || a.mat.k == 16384);
    // Two TP4 rows still benefit from splitting K across a whole CTA.
    // Wider verification blocks reuse the FP8 panels in verifyStripe.
    if (attention && (n == 1 || (n == 2 && !legacy && count == Hidden / 4))) {
        dim3 grid(count, n);
        if (a.mat.k == 16384)
            tensorOutput<16384, 512><<<grid, 512, 0, stream>>>(a.mat, a.x, a.y);
        else
            tensorOutput<8192, 512><<<grid, 512, 0, stream>>>(a.mat, a.x, a.y);
        return;
    }
    if (attention && count == Hidden / 4 && n >= 3 && !(reinterpret_cast<uintptr_t>(a.y) % alignof(Vec))) {
        if (legacy && n > 4)
            verifyStripe<4><<<count * 2 / 8, 256, 0, stream>>>(a, n, 2);
        else {
            int parts = (n + 1) / 2;
            verifyStripe<2><<<count * parts / 8, 256, 0, stream>>>(a, n, parts);
        }
        return;
    }
    if (imma && n >= 6 && n <= 8 && count >= 1536 &&
        !((a.mat.n | b.mat.n | c.mat.n | d.mat.n | e.mat.n) & 7) &&
        !((a.stride | b.stride | c.stride | d.stride | e.stride) & 1) &&
        !((uintptr_t(a.y) | uintptr_t(b.y) | uintptr_t(c.y) | uintptr_t(d.y) | uintptr_t(e.y)) & 3)) {
        verifyPairs<<<count / 8, 128, 0, stream>>>(n, a, b, c, d, e);
        return;
    }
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
