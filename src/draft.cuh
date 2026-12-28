#pragma once
#include "attention.cuh"

namespace hy {
struct History {
    Cache cache{};
    int *selected = nullptr;
};
// The last accepted target row selects history for all draft queries.
// Keep every possible rollback point, even across the dense/sparse boundary.
__global__ void rememberSelection(const int *base, int *selected, const int *chosen, int n) {
    int row = n - 1 - blockIdx.x, pos = *base + row;
    if (pos >= 2048)
        reinterpret_cast<int2 *>(selected + (pos % 8) * 512)[threadIdx.x] =
            reinterpret_cast<const int2 *>(chosen + row * 512)[threadIdx.x];
}
// Only expanded target caches need separate provider latents.
__global__ void storeDraftLatent(Cache c, const int *base, const B *k) {
    int row = blockIdx.x, t = threadIdx.x;
    reinterpret_cast<Vec *>(c.write(*base + row, 32))[t] = vec(k + row * 512 + t * 8);
}
__global__ void remember(const int *base, const B *hidden, int n, B *ring) {
    int row = n - 1 - blockIdx.y;
    int i = blockIdx.x * 256 + threadIdx.x;
    ring[((*base + row) % 8) * Hidden + i] = hidden[row * Hidden + i];
}
__global__ void draftInit(const int *control, MatrixView embed, const B *target, const B *enorm, const B *hnorm,
                          B *rows, B *both) {
    int t = blockIdx.x;
    auto input = static_cast<const B *>(embed.w) + (t ? 120009 : control[1]) * Hidden;
    for (int i = threadIdx.x; i < Hidden; i += 256)
        rows[t * Hidden + i] = input[i];
    if (t)
        return;
    auto h = target + ((control[0] - 1) % 8) * Hidden;
    float a = rms(input, Hidden), c = rms(h, Hidden);
    for (int i = threadIdx.x; i < Hidden; i += 256) {
        both[i] = norm(input[i], a, enorm[i]);
        both[i + Hidden] = norm(h[i], c, hnorm[i]);
    }
}
struct DraftFusion {
    const B *gates[3]{};
};
__global__ void draftNorm(B *h, const B *gamma, B *out, const B *residual = nullptr,
                          const B *before = nullptr, DraftFusion fusion = {}) {
    h += blockIdx.x * Hidden;
    out += blockIdx.x * Hidden;
    if (fusion.gates[0]) {
        // Only the first three positions mix in the common target feature.
        if (blockIdx.x < 3) {
            auto gate = fusion.gates[blockIdx.x];
            for (int i = threadIdx.x; i < Hidden; i += 256)
                h[i] = b(f(h[i]) + roundB(f(gate[i]) * f(residual[i])));
            __syncthreads();
        }
    } else if (residual) {
        residual += blockIdx.x * Hidden;
        float z = before ? rms(residual, Hidden) : 0;
        for (int i = threadIdx.x; i < Hidden; i += 256) {
            auto y = before ? norm(residual[i], z, before[i]) : residual[i];
            h[i] = b(f(h[i]) + f(y));
        }
        __syncthreads();
    }
    float scale = rms(h, Hidden);
    for (int i = threadIdx.x; i < Hidden; i += 256)
        out[i] = norm(h[i], scale, gamma[i]);
}
__global__ void previousToken(const int *ids, MatrixView embed, const B *hidden, const B *hn, const B *en,
                              B *both) {
    const B *e = static_cast<const B *>(embed.w) + *ids * Hidden;
    float a = rms(hidden, Hidden), c = rms(e, Hidden);
    for (int i = threadIdx.x; i < Hidden; i += 256) {
        both[i] = norm(hidden[i], a, hn[i]);
        both[i + Hidden] = norm(e[i], c, en[i]);
    }
}
template <bool Packed> __device__ inline float deltaDot(MatrixView w, const B *x, int row) {
    if constexpr (!Packed)
        return dotRow<false>(w, x, row);
    int lane = threadIdx.x % 32;
    auto data = static_cast<const Byte *>(w.w) + size_t(row) * w.k / 2;
    auto scale = w.scale + row * (w.k / 128);
    float sum = 0;
    for (int i = lane * 4; i < w.k; i += 128) {
        unsigned q = *reinterpret_cast<const unsigned short *>(data + i / 2);
        float v = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            v = fmaf(float(int((q >> (j * 4)) & 15) - 8), f(x[i + j]), v);
        sum = fmaf(v, f(scale[i / 128]), sum);
    }
    return warp(sum);
}
template <bool Packed> __global__ void correctGate(MatrixView g, MatrixView u, const B *in, B *mid) {
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    float a = deltaDot<Packed>(g, in, row), v = deltaDot<Packed>(u, in, row);
    if (threadIdx.x % 32 == 0)
        mid[row] = silu(roundB(a), roundB(v), false);
}
template <bool Packed> __global__ void correctLow(MatrixView w, const B *mid, const B *slot, B *out) {
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    float v = deltaDot<Packed>(w, mid, row);
    if (threadIdx.x % 32 == 0)
        out[row] = b(roundB(v) * f(*slot));
}
// Confidence only needs the low-rank features, so it can run alongside
// the vocabulary correction in a separate CTA with the same reduction.
template <bool Packed>
__global__ void correctLogits(MatrixView proj, const B *low, float *logits, const B *w, const B *bias,
                              const B *hidden, float *out) {
    if (blockIdx.x < Vocab / 8) {
        int row = blockIdx.x * 8 + threadIdx.x / 32;
        float v = deltaDot<Packed>(proj, low, row);
        if (threadIdx.x % 32 == 0)
            logits[row] += roundB(v);
        return;
    }
    float dot = 0;
    for (int i = threadIdx.x; i < 3200; i += 256)
        dot = fmaf(f(w[i]), i < Hidden ? f(hidden[i]) : f(low[i - Hidden]), dot);
    dot = reduce(dot);
    if (!threadIdx.x)
        *out = sig(dot + f(*bias));
}
} // namespace hy
