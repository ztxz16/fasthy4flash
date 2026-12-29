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
    const B *src = blockIdx.x ? static_cast<const B *>(embed.w) + *ids * Hidden : hidden;
    float scale = rms(src, Hidden);
    for (int i = threadIdx.x; i < Hidden; i += 256)
        both[blockIdx.x * Hidden + i] = norm(src[i], scale, (blockIdx.x ? en : hn)[i]);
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
__device__ inline void draftConfidence(const B *low, const B *w, const B *bias, const B *hidden, float *out) {
    float dot = 0;
    for (int i = threadIdx.x; i < 3200; i += 256)
        dot = fmaf(f(w[i]), i < Hidden ? f(hidden[i]) : f(low[i - Hidden]), dot);
    dot = reduce(dot);
    if (!threadIdx.x)
        *out = sig(dot + f(*bias));
}
// Fuse the packed 128-wide correction and the first stage of argmax.
// Keep the same 32-lane FP32 reduction and tie-break on token ID.
struct DraftCandidate {
    float logit;
    int id;
    __device__ void add(float value, int index) {
        if (value > logit || (value == logit && index < id)) {
            logit = value;
            id = index;
        }
    }
    __device__ void merge() {
#pragma unroll
        for (int d = 16; d; d >>= 1)
            add(__shfl_xor_sync(0xffffffff, logit, d), __shfl_xor_sync(0xffffffff, id, d));
    }
};
__global__ void scoreDraft(MatrixView proj, const B *low, const float *logits, DraftCandidate *best,
                           const B *w, const B *bias, const B *hidden, float *out) {
    static_assert(Vocab % 128 == 0);
    if (blockIdx.x == Vocab / 128)
        return draftConfidence(low, w, bias, hidden, out);
    int lane = threadIdx.x % 32;
    __shared__ float values[128];
    auto *codes = static_cast<const B *>(proj.w);
#pragma unroll 4
    for (int i = threadIdx.x / 32; i < 64; i += 8) {
        int row = blockIdx.x * 128 + i;
        unsigned pair = bits(codes[row * 32 + lane], codes[(row + 64) * 32 + lane]);
        float2 v{};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 weight = unpackSignedPair(pair >> (j * 4));
            float x = f(low[lane * 4 + j]);
            v.x = fmaf(weight.x, x, v.x);
            v.y = fmaf(weight.y, x, v.y);
        }
        float a = warp(v.x * f(proj.scale[row]));
        float b = warp(v.y * f(proj.scale[row + 64]));
        if (!lane) {
            values[i] = roundB(a);
            values[i + 64] = roundB(b);
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        DraftCandidate top{-CUDART_INF_F, Vocab};
#pragma unroll
        for (int i = lane; i < 128; i += 32) {
            int row = blockIdx.x * 128 + i;
            top.add(logits[row] + values[i], row);
        }
        top.merge();
        if (!lane)
            best[blockIdx.x] = top;
    }
}
__global__ void pickDraft(const DraftCandidate *best, int *token) {
    DraftCandidate top{-CUDART_INF_F, Vocab};
    int lane = threadIdx.x % 32;
    for (int i = threadIdx.x; i < Vocab / 128; i += 256)
        top.add(best[i].logit, best[i].id);
    top.merge();
    __shared__ DraftCandidate partial[8];
    if (!lane)
        partial[threadIdx.x / 32] = top;
    __syncthreads();
    if (threadIdx.x < 32) {
        top = partial[lane % 8];
        top.merge();
        if (!lane)
            *token = top.id;
    }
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
    draftConfidence(low, w, bias, hidden, out);
}
} // namespace hy
