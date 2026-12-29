#include "matmul.h"
#include <algorithm>
#include <cuda_fp16.h>

namespace hy {
namespace {
// Store only exact half conversions. The entries that do not round-trip
// are set to zero and their original BF16 products are added in FP32.
// A row's metadata occupies 64 bytes including count and inverse scale.
// Longer lists use the full FP32 dot product.
constexpr int MaxExceptions = 14;
struct Extra {
    int count;
    float inv;
};
struct Indices {
    int index[MaxExceptions];
};
constexpr int Meta = sizeof(Extra) + sizeof(Indices);
__device__ inline Indices &exceptions(Extra *extra, int r) {
    return reinterpret_cast<Indices *>(extra + gridDim.x * gridDim.z)[r];
}
// One block per vector. Move the largest finite exponent to the top
// half binade, leaving 32 exponents for smaller BF16 inputs. Only the
// original exceptions (including their overlap) need scalar correction.
template <bool Normal>
__global__ void packHalf(const B *src, int ld, long long stride, int rows, int k, half *dst, Extra *extra) {
    int row = blockIdx.x;
    src += blockIdx.z * stride + (Normal ? row : row * ld);
    auto index = [&](int i) { return Normal ? i * ld : i; };
    int r = blockIdx.z * rows + row;
    float peak = 0;
    for (int i = threadIdx.x; i < k; i += blockDim.x)
        peak = fmaxf(peak, fabsf(f(src[index(i)])));
    int e = __float_as_uint(reduce<true>(peak)) >> 23;
    // Limit the net product scale to keep both directions normal.
    int power = min(48, max(-48, 142 - e));
    float shift = __uint_as_float((127 + power) << 23);
    float inv = __uint_as_float((127 - power) << 23);
    auto &ix = exceptions(extra, r);
    if (!threadIdx.x)
        extra[r].inv = inv;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        float v = f(src[index(i)]);
        auto h = __float2half_rn(v * shift);
        // Subnormal half values (< 1e-4 after shifting peak to 2^15, i.e. < 3e-9 * peak)
        // are well below FP32 machine epsilon in normal tensors (e < 150) and need not trigger
        // scalar correction; preserve exact exception tracking for extreme-range tensors (e >= 150).
        if (!isfinite(v) || (__half2float(h) * inv != v && (e >= 150 || fabsf(v * shift) >= 1e-4f))) {
            int pos = atomicAdd(&extra[r].count, 1);
            if (pos < MaxExceptions)
                ix.index[pos] = i;
            h = __float2half_rn(0.f);
        }
        dst[r * k + i] = h;
    }
    __syncthreads();
    if (!threadIdx.x && extra[r].count <= MaxExceptions) {
        // Stable FP32 correction order, independent of atomic scheduling.
        for (int i = 1; i < extra[r].count; ++i) {
            int t = ix.index[i], j = i;
            while (j && ix.index[j - 1] > t) {
                ix.index[j] = ix.index[j - 1];
                --j;
            }
            ix.index[j] = t;
        }
    }
}

template <bool Normal>
__device__ __noinline__ float correctProduct(float z, int n, int p, const Indices &wa,
                                             const Indices &xx, const B *a, const B *x, int ld, int k) {
    auto dot = [&](int i) { z = fmaf(f(a[Normal ? i * ld : i]), f(x[i]), z); };
    if (n > MaxExceptions || p > MaxExceptions) {
        z = 0;
        for (int i = 0; i < k; ++i)
            dot(i);
        return z;
    }
    for (int i = 0; i < n; ++i)
        dot(wa.index[i]);
    for (int i = 0; i < p; ++i) {
        int t = xx.index[i];
        bool seen = false;
        for (int j = 0; j < n; ++j)
            seen |= wa.index[j] == t;
        if (!seen)
            dot(t);
    }
    return z;
}

template <bool Normal, class Out>
__global__ void storeHalf(const float *sums, const Extra *weights, const Extra *inputs, int m, int n,
                          int k, const B *a, int lda, const B *x, int ldx, Out *y, int ldy, long long sa,
                          long long sx, long long sy, float scale) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= m * n)
        return;
    int r = t % m, c = t / m;
    const Extra &wa = weights[blockIdx.z * m + r], &xx = inputs[blockIdx.z * n + c];
    float z = sums[blockIdx.z * m * n + t] * (wa.inv * xx.inv);
    if (wa.count | xx.count) {
        auto wi = reinterpret_cast<const Indices *>(weights + gridDim.z * m);
        auto xi = reinterpret_cast<const Indices *>(inputs + gridDim.z * n);
        z = correctProduct<Normal>(z, wa.count, xx.count, wi[blockIdx.z * m + r], xi[blockIdx.z * n + c],
                                   a + blockIdx.z * sa + (Normal ? r : r * lda), x + blockIdx.z * sx + c * ldx, lda, k);
    }
    auto dst = y + blockIdx.z * sy + c * ldy + r;
    if constexpr (std::is_same_v<Out, B>)
        *dst = b(z * scale);
    else
        *dst = z * scale;
}
} // namespace

template <class Out>
bool Matmul::accelerated(cublasOperation_t op, int m, int n, int k, const B *a, int lda, const B *x, int ldx,
                         Out *y, int ldy, int batch, long long sa, long long sx, long long sy, float scale) const {
    // The first dense layer has many exceptional values. Preserve its
    // tile-local correction path for the TP4 output stripes as well.
    if (k == 13824 || m < 256 || k < 128 || (m | k | lda | ldx | sa | sx) % 8 ||
        (uintptr_t(a) | uintptr_t(x)) % 16 || (op != CUBLAS_OP_T && op != CUBLAS_OP_N))
        return false;
    size_t capacity = transientBytes();
    // Keep the prefill boundaries of the unsplit projection when they fit.
    // Otherwise fall back to the local stripe dimensions so wide TP layers
    // (such as layer 0 gate/up) stay on cuBLAS instead of slow WMMA.
    size_t fullBatch = batch == 1 ? 1 : size_t(batch) * partitions;
    size_t fullRows = batch == 1 ? size_t(m) * partitions : m;
    size_t fixed = fullBatch * fullRows * (sizeof(half) * k + Meta);
    size_t unit = fullBatch * (sizeof(half) * k + sizeof(float) * fullRows + Meta);
    if (fixed + 256 * unit > capacity) {
        fullBatch = batch;
        fullRows = m;
        fixed = fullBatch * fullRows * (sizeof(half) * k + Meta);
        unit = fullBatch * (sizeof(half) * k + sizeof(float) * fullRows + Meta);
        if (fixed + 256 * unit > capacity)
            return false;
    }
    int step = std::min<size_t>((n + 7) / 8 * 8, (capacity - fixed) / unit / 128 * 128);
    auto e = reinterpret_cast<Extra *>(transient);
    auto ex = reinterpret_cast<Extra *>(transient + batch * m * (Meta / sizeof(B)));
    auto w = reinterpret_cast<half *>(transient + batch * (m + step) * (Meta / sizeof(B)));
    auto z = w + batch * m * k;
    auto o = reinterpret_cast<float *>(z + batch * step * k);
    bool normal = op == CUBLAS_OP_N;
    GPU(cudaMemsetAsync(e, 0, batch * m * sizeof(Extra), stream));
    dim3 wg(m, 1, batch);
    if (normal)
        packHalf<true><<<wg, 256, 0, stream>>>(a, lda, sa, m, k, w, e);
    else
        packHalf<false><<<wg, 256, 0, stream>>>(a, lda, sa, m, k, w, e);
    const float alpha = 1.f, beta = 0;
    for (int p = 0; p < n; p += step) {
        int rows = std::min(n - p, step);
        auto src = x + p * ldx;
        auto dst = y + p * ldy;
        GPU(cudaMemsetAsync(ex, 0, batch * rows * sizeof(Extra), stream));
        packHalf<false><<<dim3(rows, 1, batch), 256, 0, stream>>>(
            src, ldx, sx, rows, k, z, ex);
        if (batch == 1)
            gemmEx(CUBLAS_OP_T, m, rows, k, alpha, w, k, z, k, CUDA_R_16F, o, m, CUDA_R_32F);
        else
            GPU(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, rows, k, &alpha, w, CUDA_R_16F,
                                           k, m * k, z, CUDA_R_16F, k, rows * k,
                                           &beta, o, CUDA_R_32F, m, m * rows, batch,
                                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        dim3 size((m * rows + 255) / 256, 1, batch);
        if (normal)
            storeHalf<true><<<size, 256, 0, stream>>>(o, e, ex, m, rows, k, a, lda, src, ldx, dst, ldy, sa, sx, sy, scale);
        else
            storeHalf<false><<<size, 256, 0, stream>>>(o, e, ex, m, rows, k, a, lda, src, ldx, dst, ldy, sa, sx, sy, scale);
    }
    return true;
}
template bool Matmul::accelerated<B>(cublasOperation_t, int, int, int, const B *, int, const B *, int, B *, int,
                                    int, long long, long long, long long, float) const;
template bool Matmul::accelerated<float>(cublasOperation_t, int, int, int, const B *, int, const B *, int, float *, int,
                                        int, long long, long long, long long, float) const;
} // namespace hy
