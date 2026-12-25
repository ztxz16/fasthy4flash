#pragma once
#include "attention.cuh"
#include "matmul.h"

namespace hy {
// All draft slots share one selected history and see a causal prefix of
// future slots. Resolve ring and staged addresses once. Process each key
// across queries, retaining the reference warp sum, softmax lanes, BF16
// probability rounding and eight independent value stripes.
constexpr int DraftStride = 2080; // 2048 + up to 7 future rows, padded to 32
__global__ void draftRows(Cache cache, const int *base, const int *chosen, const B **list, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int history = visibleKeys(*base - 1);
    if (i >= history + n)
        return;
    int pos = i >= history    ? *base + i - history
              : *base <= 2048 ? i
                              : chosen[((*base - 1) % 8) * 512 + i / 4] * 4 + i % 4;
    list[i] = pos >= *base ? cache.kv + size_t(cache.hot + pos % 8) * 32 * 448 : cache.read(pos, 32, base[-1]);
    list[i + DraftStride] = cache.pe + pos * 64;
}
template <int N>
__global__ void draftScores(const int *base, const B **list, const B *q, float *scores, int n) {
    int head = blockIdx.y, lane = threadIdx.x % 32;
    int history = visibleKeys(*base - 1), count = history + n;
    Vec qry[N];
#pragma unroll
    for (int j = 0; j < N; ++j)
        qry[j] = vec(q + (min(j, n - 1) * 32 + head) * 256 + lane * 8);
    for (int i = blockIdx.x * 8 + threadIdx.x / 32; i < count; i += gridDim.x * 8) {
        Vec k = lane < 24 ? vec(list[i] + head * 448 + lane * 8) : vec(list[i + DraftStride] + (lane - 24) * 8);
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float dot = 0;
#pragma unroll
            for (int c = 0; c < 8; ++c)
                dot = fmaf(f(qry[j].x[c]), f(k.x[c]), dot);
            dot = warp(dot) * (1.f / 16);
            if (!lane && j < n)
                scores[(j * 32 + head) * DraftStride + i] = dot;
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
__global__ void draftValues(const int *base, const B **list, const float *scores, const B *gate, B *output,
                            int n) {
    constexpr int P = 2;
    int tid = threadIdx.x, stripe = tid / 32, lane = tid % 32;
    int head = blockIdx.y;
    int count = visibleKeys(*base - 1) + n;
    int col = (blockIdx.x * 32 + lane) * P;
    float sum[N][P] = {};
#pragma unroll 4
    for (int i = stripe; i < count; i += 8) {
        auto p = list[i] + head * 448 + 192 + col;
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
        int idx = (row * 32 + head) * 256 + col + (i / 32) % P;
        output[idx] = b(roundB(s) * roundB(sig(f(gate[idx]))));
    }
}

inline void attendDraft(const Matmul &mm, const int *base, Cache history, const B *q, const B *gate,
                        const float *sink, const int *selected, B *out, int n) {
    // The projection scratch is idle while the draft reads attention.
    constexpr size_t offsets = 2 * DraftStride * sizeof(const B *) / sizeof(B);
    static_assert(offsets + 8 * 32 * DraftStride * sizeof(float) / sizeof(B) <= Matmul::ScratchElements);
    auto list = reinterpret_cast<const B **>(mm.scratch);
    auto scores = reinterpret_cast<float *>(mm.scratch + offsets);
    auto stream = mm.stream;
    draftRows<<<9, 256, 0, stream>>>(history, base, selected, list, n);
    if (n <= 4)
        draftScores<4><<<dim3(32, 32), 256, 0, stream>>>(base, list, q, scores, n);
    else
        draftScores<8><<<dim3(32, 32), 256, 0, stream>>>(base, list, q, scores, n);
    draftSoftmax<<<n * 32, 256, 0, stream>>>(base, sink, scores);
    if (n <= 4)
        draftValues<4><<<dim3(4, 32), 256, 0, stream>>>(base, list, scores, gate, out, n);
    else
        draftValues<8><<<dim3(4, 32), 256, 0, stream>>>(base, list, scores, gate, out, n);
}
} // namespace hy