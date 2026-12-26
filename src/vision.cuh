#pragma once
#include "device.cuh"
#include <algorithm>
#include <cmath>

namespace hy::vision {
constexpr int Channels = 1152, Heads = 16, Dim = 72, Tile = 128;

// Convert RGB into row-major patches, channel first within each 16x16 patch.
__global__ void patchify(const Byte *raw, int cols, B *patches) {
    int row = blockIdx.x / cols, col = blockIdx.x % cols;
    int t = threadIdx.x, offset = ((row * 16 + t / 16) * cols * 16 + col * 16 + t % 16) * 3;
    for (int c = 0; c < 3; ++c)
        patches[blockIdx.x * 768 + c * 256 + t] = b(raw[offset + c] * (2.f / 255.f) - 1.f);
}
__global__ void positions(B *h, const B *bias, const B *table, int rows, int cols) {
    int row = blockIdx.x / cols, col = blockIdx.x % cols;
    float y = fmaxf(0.f, (row + .5f) * 128 / (rows + .1f) - .5f);
    float x = fmaxf(0.f, (col + .5f) * 128 / (cols + .1f) - .5f);
    int i = min(127, int(y)), j = min(127, int(x));
    float u = y - i, v = x - j;
    for (int c = threadIdx.x; c < Channels; c += blockDim.x) {
        auto at = [&](int a, int d) { return f(table[(1 + min(127, a) * 128 + min(127, d)) * Channels + c]); };
        float a = at(i, j) * (1 - v) + at(i, j + 1) * v;
        float d = at(i + 1, j) * (1 - v) + at(i + 1, j + 1) * v;
        int k = blockIdx.x * Channels + c;
        h[k] = b(roundB(f(h[k]) + f(bias[c])) + roundB(a * (1 - u) + d * u));
    }
}
__global__ void layerNorm(const B *h, const B *scale, const B *bias, B *x) {
    int row = blockIdx.x * Channels;
    float sum = 0;
    for (int j = threadIdx.x; j < Channels; j += blockDim.x)
        sum += f(h[row + j]);
    float mean = reduce(sum) / Channels;
    sum = 0;
    for (int j = threadIdx.x; j < Channels; j += blockDim.x) {
        float a = f(h[row + j]) - mean;
        sum = fmaf(a, a, sum);
    }
    float inv = rsqrtf(reduce(sum) / Channels + 1e-6f);
    for (int j = threadIdx.x; j < Channels; j += blockDim.x)
        x[row + j] = b((f(h[row + j]) - mean) * inv * f(scale[j]) + f(bias[j]));
}
__global__ void biasQKV(B *q, B *k, B *v, const B *bq, const B *bk, const B *bv) {
    int c = threadIdx.x + (blockIdx.x % 3) * 384;
    int i = blockIdx.x * 384 + threadIdx.x;
    q[i] = b(f(q[i]) + f(bq[c]));
    k[i] = b(f(k[i]) + f(bk[c]));
    v[i] = b(f(v[i]) + f(bv[c]));
}
__global__ void softmax(const float *scores, B *probability, int n) {
    scores += blockIdx.x * n;
    probability += blockIdx.x * n;
    float m = -CUDART_INF_F;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        m = fmaxf(m, scores[i]);
    m = reduce<true>(m);
    float sum = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        sum += __expf(scores[i] - m);
    float inv = 1.f / reduce(sum);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        probability[i] = b(__expf(scores[i] - m) * inv);
}
__global__ void residual(B *h, const B *x, const B *bias) {
    int i = blockIdx.x * 384 + threadIdx.x;
    h[i] = b(f(h[i]) + roundB(f(x[i]) + f(bias[i % Channels])));
}
__global__ void gelu(B *up, const B *bias, int width) {
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        int k = blockIdx.x * width + i;
        float a = roundB(f(up[k]) + f(bias[i]));
        up[k] = b(.5f * a * (1.f + erff(a * .70710678f)));
    }
}
__global__ void merge(const B *h, const B *norm, B *patches, int cols) {
    int r = blockIdx.x / cols, c = blockIdx.x % cols;
    int base = ((r / 2) * (cols / 2) + c / 2) * Channels * 4 + (r % 2) * 2 + c % 2;
    h += blockIdx.x * Channels;
    float inv = rms(h, Channels);
    for (int i = threadIdx.x; i < Channels; i += blockDim.x)
        patches[base + 4 * i] = b(roundB(f(h[i]) * inv) * f(norm[i]));
}
__global__ void arrange(const B *x, const B *bias, const B *newline, B *dst, int cols) {
    int row = blockIdx.x / (cols + 1), col = blockIdx.x % (cols + 1);
    for (int i = threadIdx.x; i < Hidden; i += blockDim.x)
        dst[blockIdx.x * Hidden + i] =
            col == cols ? newline[i] : b(f(x[(row * cols + col) * Hidden + i]) + f(bias[i]));
}
struct Encoder {
    Byte *raw{};
    B *h{}, *x{}, *q{}, *k{}, *v{}, *up{}, *prob{}, *output{};
    float *scores{};
    int capacity{};
    template <class Pool> void allocate(Pool &pool, int context) {
        capacity = std::min(16384, context * 4);
        size_t n = capacity;
        raw = pool.template allocate<Byte>(n * 768);
        h = pool.template allocate<B>(n * Channels);
        x = pool.template allocate<B>(n * Channels);
        q = pool.template allocate<B>(n * Channels);
        k = pool.template allocate<B>(n * Channels);
        v = pool.template allocate<B>(n * Channels);
        up = pool.template allocate<B>(n * 4304);
        prob = pool.template allocate<B>(n * Heads * Tile);
        scores = pool.template allocate<float>(n * Heads * Tile);
        output = pool.template allocate<B>(std::min(context, 8192) * Hidden);
    }
    void attention(Matmul mm, int n) {
        const float scale = 1.f / std::sqrt(float(Dim));
        for (int first = 0; first < n; first += Tile) {
            int m = std::min(n - first, Tile);
            GPU(cublasGemmStridedBatchedEx(mm.handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, Dim, &scale, k,
                                           CUDA_R_16BF, Channels, Dim, q + first * Channels, CUDA_R_16BF,
                                           Channels, Dim, &Matmul::zero, scores, CUDA_R_32F, n, n * m, Heads,
                                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            softmax<<<Heads * m, 256, 0, mm.stream>>>(scores, prob, n);
            GPU(cublasGemmStridedBatchedEx(mm.handle, CUBLAS_OP_N, CUBLAS_OP_N, Dim, m, n, &Matmul::one, v,
                                           CUDA_R_16BF, Channels, Dim, prob, CUDA_R_16BF, n, n * m,
                                           &Matmul::zero, x + first * Channels, CUDA_R_16BF, Channels, Dim,
                                           Heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
    }
    void run(Matmul mm, const Vision &model, const Image &image, int offset) {
        int rows = image.height / 16, cols = image.width / 16, n = rows * cols;
        auto s = mm.stream;
        require(n <= capacity && image.tokens() <= 8192, "Image exceeds visual workspace");
        GPU(cudaMemcpyAsync(raw, image.rgb.data(), size_t(n) * 768, cudaMemcpyHostToDevice, s));
        patchify<<<n, 256, 0, s>>>(raw, cols, x);
        mm.gemm({model.patches.weight, x, h}, n);
        positions<<<n, 256, 0, s>>>(h, model.patches.bias, model.pos, rows, cols);
        for (auto &l : model.layers) {
            layerNorm<<<n, 256, 0, s>>>(h, l.pre, l.preBias, x);
            mm.gemm({l.q.weight, x, q}, n);
            mm.gemm({l.k.weight, x, k}, n);
            mm.gemm({l.v.weight, x, v}, n);
            biasQKV<<<n * 3, 384, 0, s>>>(q, k, v, l.q.bias, l.k.bias, l.v.bias);
            attention(mm, n);
            mm.gemm({l.o.weight, x, q}, n);
            residual<<<n * 3, 384, 0, s>>>(h, q, l.o.bias);
            layerNorm<<<n, 256, 0, s>>>(h, l.post, l.postBias, x);
            mm.gemm({l.up.weight, x, up}, n);
            gelu<<<n, 256, 0, s>>>(up, l.up.bias, 4304);
            mm.gemm({l.down.weight, up, q}, n);
            residual<<<n * 3, 384, 0, s>>>(h, q, l.down.bias);
        }
        merge<<<n, 256, 0, s>>>(h, model.norm, x, cols);
        mm.gemm({model.merge.weight, x, up}, n / 4);
        gelu<<<n / 4, 256, 0, s>>>(up, model.merge.bias, 4608);
        mm.gemm({model.project.weight, up, q}, n / 4);
        arrange<<<image.tokens(), 256, 0, s>>>(q, model.project.bias, model.newline,
                                               output + size_t(offset) * Hidden, cols / 2);
        GPU(cudaGetLastError());
        GPU(cudaStreamSynchronize(s));
    }
};
} // namespace hy::vision
