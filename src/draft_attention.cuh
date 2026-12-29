#pragma once
#include "attention.cuh"
#include "attention_mma.cuh"
#include "matmul.h"

namespace hy {
// Gather the selected latents once for all heads and all draft queries.
// Only the suffix comes from the draft. Never write into the provider's
// ring or rotary keys, even if speculation rolls back over a spill.
constexpr int DraftStride = 2080; // 2048 history + up to 7 future rows, padded to 32
__global__ void draftRows(Cache c, const int *base, const int *chosen, const B *k, const B *kva,
                          B *q, B *rows, B *pe, int n) {
    int i = blockIdx.x, t = threadIdx.x, history = visibleKeys(*base - 1);
    if (i >= history + n)
        return;
    int future = i - history;
    int pos = future >= 0   ? *base + future
              : *base <= 2048 ? i
                              : chosen[((*base - 1) % 8) * 512 + i / 4] * 4 + i % 4;
    Vec &dst = reinterpret_cast<Vec *>(rows + i * 512)[t];
    if (future < 0) {
        const B *src = c.read(pos, 32, base[-1]);
        dst = c.units == LatentFP8 ? quantLoad(src, LatentFP8, t) : vec(src + t * 8);
        pe[i * 64 + t] = c.pe[pos * 64 + t];
        return;
    }
    dst = vec(k + future * 512 + t * 8);
    int phase = c.rotary(pos, t);
    pe[i * 64 + t] = rope(kva + future * 576 + 512, t, phase, 1e7f);
    for (int h = 0; h < 32; ++h) {
        B *x = q + (future * 32 + h) * 256 + 192;
        B v = rope(x, t, phase, 1e7f);
        __syncwarp();
        x[t] = v;
    }
}

// Pack the draft-only scratch into the native m16n8k8 layouts. A
// 16x16 tile holds eight 128-bit row chunks per quad, shared by all
// heads. Also write the transposed tile for the value projection.
constexpr int DraftKeyBlocks = (2048 + 15 + 7) / 16 * 9;
__global__ void packDraftKeys(const int *base, const B *rows, const B *pe, uint4 *keys, uint4 *values,
                              const B *absorbed, const B *q, B *queries, int n) {
    // Pack Q once, in the same launch. Previously every key tile
    // converted the same 576 BF16 query elements independently.
    if (blockIdx.x >= DraftKeyBlocks) {
        int v = (blockIdx.x - DraftKeyBlocks) * blockDim.x + threadIdx.x;
        int r = v / 72, col = v % 72 * 8;
        if (r < n * 32) {
            Vec x = vec(col < 512 ? absorbed + r * 512 + col : q + r * 256 + col - 320);
#pragma unroll
            for (auto &b : x.x)
                b = __half_as_ushort(__float2half_rn(f(b)));
            reinterpret_cast<Vec *>(queries)[v] = x;
        }
        return;
    }
    int tile = blockIdx.x * 4 + threadIdx.x / 32;
    int lane = threadIdx.x % 32, row = tile / 36 * 16, col = tile % 36 * 16;
    int count = visibleKeys(*base - 1) + n;
    if (row >= count)
        return;
    int i = row + lane / 2;
    Vec v{};
    if (i < count)
        v = vec((col < 512 ? rows + i * 512 + col : pe + i * 64 + col - 512) + lane % 2 * 8);
#pragma unroll
    for (auto &x : v.x)
        x = __half_as_ushort(__float2half_rn(f(x)));
    __shared__ __align__(16) B sm[4][16][24];
    auto &p = sm[threadIdx.x / 32];
    *reinterpret_cast<Vec *>(&p[lane / 2][lane % 2 * 8]) = v;
    __syncwarp();
    int a = lane / 4, b1 = lane % 4 * 2;
    keys[tile * 32 + lane] = make_uint4(pairB(p[a] + b1), pairB(p[a+8] + b1),
                                       pairB(p[a] + b1 + 8), pairB(p[a+8] + b1 + 8));
    if (col < 512) {
        auto tr = [&](int r, int c) { return bits(p[r][c], p[r + 1][c]); };
        values[(col / 16 * (DraftStride / 16) + row / 16) * 32 + lane] =
            make_uint4(tr(b1, a), tr(b1, a + 8), tr(b1 + 8, a), tr(b1 + 8, a + 8));
    }
}
// Reuse each loaded K/V fragment across adjacent heads. Each head
// retains its own FP32 accumulator and the original reduction order.
constexpr int DraftStrip = 2;
__global__ void draftQK(const int *base, const uint4 *keys, const B *queries, float *scores, int n) {
    int lane = threadIdx.x % 32, head = blockIdx.x * DraftStrip;
    int first = (blockIdx.y * 4 + threadIdx.x / 32) * 16;
    int count = visibleKeys(*base - 1) + n;
    if (first >= count)
        return;
    int row = min(lane / 4, n - 1) * 32 + head;
    int t = lane % 4 * 2;
    Acc a[DraftStrip]{};
#pragma unroll 4
    for (int k = 0; k < 576; k += 16) {
        uint4 v = keys[(first / 16 * 36 + k / 16) * 32 + lane];
#pragma unroll
        for (int j = 0; j < DraftStrip; ++j) {
            auto p = queries + (row + j) * 576 + k + t;
            attentionMma<true>(a[j], v.x, v.y, v.z, v.w, pairB(p), pairB(p + 8));
        }
    }
#pragma unroll
    for (int j = 0; j < DraftStrip; ++j) {
        auto write = [&](int r, int i, float val) {
            if (r < n)
                scores[(r * 32 + head + j) * DraftStride + i] = val * .0625f;
        };
        int i = first + lane / 4;
        write(t, i, a[j].x);
        write(t + 1, i, a[j].y);
        write(t, i + 8, a[j].z);
        write(t + 1, i + 8, a[j].w);
    }
}
__global__ void draftPV(const int *base, const uint4 *values, const float *scores, B *output, int n) {
    int lane = threadIdx.x % 32, w = threadIdx.x / 32;
    int count = visibleKeys(*base - 1) + n;
    int col = blockIdx.y * 16 + lane / 4;
    int t = lane % 4 * 2, head = blockIdx.x * DraftStrip;
    int row = min(lane / 4, n - 1) * 32 + head;
    Acc a[DraftStrip]{};
#pragma unroll 4
    for (int i = w * 16; i < count; i += 64) {
        uint4 v = values[(blockIdx.y * (DraftStride / 16) + i / 16) * 32 + lane];
#pragma unroll
        for (int j = 0; j < DraftStrip; ++j) {
            auto p = reinterpret_cast<const B *>(scores + (row + j) * DraftStride) + i + t;
            attentionMma<true>(a[j], v.x, v.y, v.z, v.w, pairB(p), pairB(p + 8));
        }
    }
    __shared__ float4 tmp[DraftStrip][4][32];
#pragma unroll
    for (int j = 0; j < DraftStrip; ++j)
        tmp[j][w][lane] = make_float4(a[j].x, a[j].y, a[j].z, a[j].w);
    __syncthreads();
    if (w)
        return;
#pragma unroll
    for (int j = 0; j < DraftStrip; ++j) {
#pragma unroll
        for (int i = 1; i < 4; ++i) {
            float4 v = tmp[j][i][lane];
            a[j].x += v.x;
            a[j].y += v.y;
            a[j].z += v.z;
            a[j].w += v.w;
        }
        auto store = [&](int r, int k, float val) {
            if (r < n)
                output[(r * 32 + head + j) * 512 + k] = b(val / ProbabilityShift);
        };
        store(t, col, a[j].x);
        store(t + 1, col, a[j].y);
        store(t, col + 8, a[j].z);
        store(t + 1, col + 8, a[j].w);
    }
}
template <int N>
__global__ void draftScores(const int *base, const B *rows, const B *pe, const B *absorbed, const B *q,
                            float *scores, int n) {
    int head = blockIdx.y, lane = threadIdx.x % 32;
    int count = visibleKeys(*base - 1) + n;
    for (int i = blockIdx.x * 8 + threadIdx.x / 32; i < count; i += gridDim.x * 8) {
        float dot[N]{};
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            Vec k = vec(rows + i * 512 + part * 256 + lane * 8);
#pragma unroll
            for (int j = 0; j < N; ++j) {
                int row = min(j, n - 1) * 32 + head;
                dot[j] = dot8(k, vec(absorbed + row * 512 + part * 256 + lane * 8), dot[j]);
            }
        }
        if (lane < 8) {
            Vec key = vec(pe + i * 64 + lane * 8);
#pragma unroll
            for (int j = 0; j < N; ++j) {
                int row = min(j, n - 1) * 32 + head;
                dot[j] = dot8(key, vec(q + row * 256 + 192 + lane * 8), dot[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float v = warp(dot[j]) * (1.f / 16);
            if (!lane && j < n)
                scores[(j * 32 + head) * DraftStride + i] = v;
        }
    }
}
__global__ void draftSoftmax(const int *base, const float *sinks, float *scores, bool packed) {
    int row = blockIdx.x;
    int count = visibleKeys(*base - 1) + row / 32 + 1;
    int t = threadIdx.x;
    float mx = sinks[row % 32], v[9];
    scores += row * DraftStride;
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        int i = t + 256 * j;
        v[j] = i < count ? scores[i] : -CUDART_INF_F;
        mx = fmaxf(mx, v[j]);
    }
    mx = reduce<true>(mx);
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        v[j] = __expf(v[j] - mx);
        sum += v[j];
    }
    float inv = 1.f / (reduce(sum) + __expf(sinks[row % 32] - mx));
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        int i = t + 256 * j;
        if (i < DraftStride) {
            // The reductions have consumed this entire row. Reuse its
            // first half for the exact operands previously formed in PV.
            if (packed)
                reinterpret_cast<B *>(scores)[i] = attentionProb<true>(v[j] * inv);
            else
                scores[i] = roundB(v[j] * inv);
        }
    }
}
template <int N>
__global__ void draftValues(const int *base, const B *rows, const float *scores, B *output, int n) {
    constexpr int P = 2;
    int tid = threadIdx.x, stripe = tid / 32, lane = tid % 32;
    int head = blockIdx.y;
    int count = visibleKeys(*base - 1) + n;
    int col = (blockIdx.x * 32 + lane) * P;
    float sum[N][P] = {};
#pragma unroll 4
    for (int i = stripe; i < count; i += 8) {
        auto p = rows + i * 512 + col;
        unsigned value = pairB(p);
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float w = scores[(min(j, n - 1) * 32 + head) * DraftStride + i];
#pragma unroll
            for (int k = 0; k < P; ++k)
                sum[j][k] = fmaf(w, f(B(value >> (16 * k))), sum[j][k]);
        }
    }
    __shared__ float partial[8][N * P * 32];
#pragma unroll
    for (int j = 0; j < N; ++j)
#pragma unroll
        for (int k = 0; k < P; ++k)
            partial[stripe][(j * P + k) * 32 + lane] = sum[j][k];
    __syncthreads();
    for (int i = tid; i < n * P * 32; i += 256) {
        float s = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            s += partial[j][i];
        int row = i / (P * 32);
        int idx = (row * 32 + head) * 512 + col + (i / 32) % P;
        output[idx] = b(s);
    }
}

__global__ void draftGate(B *out, const B *gate) {
    int i = blockIdx.x * 256 + threadIdx.x;
    out[i] = b(f(out[i]) * roundB(sig(f(gate[i]))));
}

inline void attendDraft(const Matmul &mm, const int *base, Cache history, Attn a, const int *selected,
                        const B *k, const B *kva, B *q, const B *gate, B *out, int n) {
    // The two 512-wide matrices, visible rows and probabilities are
    // temporary. Both strided projections use the draft's own BF16 weights.
    constexpr size_t heads = 8 * 32;
    static_assert(DraftStride * (576 + 576 + 512 + heads * sizeof(float) / sizeof(B)) + heads * (1024 + 576) <=
                  Matmul::ScratchElements);
    B *rows = mm.scratch, *pe = rows + DraftStride * 512;
    B *absorbed = pe + DraftStride * 64, *latent = absorbed + heads * 512;
    auto scores = reinterpret_cast<float *>(latent + heads * 512);
    auto stream = mm.stream;
    draftRows<<<2048 + n, 64, 0, stream>>>(history, base, selected, k, kva, q, rows, pe, n);
    auto w = static_cast<const B *>(a.kvb.w);
    mm.multiply(CUBLAS_OP_N, 512, n, 192, w, 512, q, 32 * 256, absorbed, 32 * 512, 32, 448 * 512, 256, 512);
    constexpr size_t keyWords = DraftStride * 576 / 8;
    auto keys = reinterpret_cast<uint4 *>(scores + heads * DraftStride);
    auto values = keys + keyWords;
    bool packed = mm.imma && n >= 5;
    if (packed) {
        auto queries = reinterpret_cast<B *>(values + DraftStride * 512 / 8);
        packDraftKeys<<<DraftKeyBlocks + n * 18, 128, 0, stream>>>(
            base, rows, pe, keys, values, absorbed, q, queries, n);
        draftQK<<<dim3(32 / DraftStrip, 33), 128, 0, stream>>>(base, keys, queries, scores, n);
    } else if (n <= 4)
        draftScores<4><<<dim3(32, 32), 256, 0, stream>>>(base, rows, pe, absorbed, q, scores, n);
    else
        draftScores<8><<<dim3(32, 32), 256, 0, stream>>>(base, rows, pe, absorbed, q, scores, n);
    draftSoftmax<<<n * 32, 256, 0, stream>>>(base, a.sink, scores, packed);
    if (packed)
        draftPV<<<dim3(32 / DraftStrip, 32), 128, 0, stream>>>(base, values, scores, latent, n);
    else if (n <= 4)
        draftValues<4><<<dim3(8, 32), 256, 0, stream>>>(base, rows, scores, latent, n);
    else
        draftValues<8><<<dim3(8, 32), 256, 0, stream>>>(base, rows, scores, latent, n);
    mm.multiply(CUBLAS_OP_T, 256, n, 512, w + 192 * 512, 512, latent, 32 * 512, out, 32 * 256, 32,
                448 * 512, 512, 256);
    draftGate<<<n * 32, 256, 0, stream>>>(out, gate);
}
} // namespace hy
