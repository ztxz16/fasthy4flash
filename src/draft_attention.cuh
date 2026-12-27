#pragma once
#include "attention.cuh"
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
__global__ void draftSoftmax(const int *base, const float *sinks, float *scores) {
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
    for (int j = 0; j < 9; ++j)
        if (t + 256 * j < DraftStride)
            scores[t + 256 * j] = roundB(v[j] * inv);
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
    static_assert(DraftStride * (576 + heads * sizeof(float) / sizeof(B)) + heads * 1024 <=
                  Matmul::ScratchElements);
    B *rows = mm.scratch, *pe = rows + DraftStride * 512;
    B *absorbed = pe + DraftStride * 64, *latent = absorbed + heads * 512;
    auto scores = reinterpret_cast<float *>(latent + heads * 512);
    auto stream = mm.stream;
    draftRows<<<2048 + n, 64, 0, stream>>>(history, base, selected, k, kva, q, rows, pe, n);
    auto w = static_cast<const B *>(a.kvb.w);
    mm.multiply(CUBLAS_OP_N, 512, n, 192, w, 512, q, 32 * 256, absorbed, 32 * 512, 32, 448 * 512, 256, 512);
    if (n <= 4)
        draftScores<4><<<dim3(32, 32), 256, 0, stream>>>(base, rows, pe, absorbed, q, scores, n);
    else
        draftScores<8><<<dim3(32, 32), 256, 0, stream>>>(base, rows, pe, absorbed, q, scores, n);
    draftSoftmax<<<n * 32, 256, 0, stream>>>(base, a.sink, scores);
    if (n <= 4)
        draftValues<4><<<dim3(8, 32), 256, 0, stream>>>(base, rows, scores, latent, n);
    else
        draftValues<8><<<dim3(8, 32), 256, 0, stream>>>(base, rows, scores, latent, n);
    mm.multiply(CUBLAS_OP_T, 256, n, 512, w + 192 * 512, 512, latent, 32 * 512, out, 32 * 256, 32,
                448 * 512, 512, 256);
    draftGate<<<n * 32, 256, 0, stream>>>(out, gate);
}
} // namespace hy
