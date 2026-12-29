#pragma once
#include "primitives.cuh"
#include "stripe_sync.cuh"

namespace hy {
struct Op {
    MatrixView mat;
    const B *x;
    B *y;
    int stride = 0; // TP writes a slice of each destination token.
    __host__ __device__ int outputStride() const { return stride ? stride : mat.n; }
};
struct Matmul {
    static constexpr size_t ScratchElements = size_t(Hidden) * 16384;
    cudaStream_t stream;
    cublasHandle_t handle;
    B *scratch;
    bool verify = false;
    bool fusedW8 = false;
    bool splitKV = false;
    bool legacy = false;
    bool imma = false;
    B *transient = nullptr;
    size_t transientLimit = 0;
    size_t transientBytes() const {
        size_t cap = (scratch - transient) * sizeof(B);
        return transientLimit && transientLimit < cap ? transientLimit : cap;
    }
    int partitions = 1;
    static constexpr size_t BlasBytes = 32ul << 20;
    Byte *workspace = nullptr;
    void configure(int device, bool fastPrefill, bool scalesFit);
    void gemmEx(cublasOperation_t op, int m, int n, int k, float scale, const void *a, int lda,
                const void *x, int ldx, cudaDataType_t input, void *y, int ldy, cudaDataType_t output) const;
    // Column-major C = scale * op(A) * X. A and X always store BF16.
    template <class Out>
    void multiply(cublasOperation_t op, int m, int n, int k, const void *a, int lda, const B *x, int ldx,
                  Out *y, int ldy, int batch = 1, long long sa = 0, long long sx = 0, long long sy = 0,
                  float scale = 1) const;
    template <class Out>
    bool accelerated(cublasOperation_t op, int m, int n, int k, const B *a, int lda, const B *x, int ldx,
                     Out *y, int ldy, int batch, long long sa, long long sx, long long sy, float scale) const;
    const void *dense(MatrixView w);
    bool gemm(Op o, int n, bool reuseAct = false, int *usedMode = nullptr);
    bool isImmaG128(MatrixView w) const;
    void quantizePerRow(const B *x, int n, int k, void *dst) const;
    size_t prepareAct(MatrixView w, const B *x, int n, int &mode) const;
    bool expandKvb(MatrixView kvb, const B *latent, int length, B *dst, int ldy, bool reuseAct = false,
                   bool preferHalf = false) const;
    void runRouterIn(MatrixView router, MatrixView in, const B *x, int n, float *scores, B *taskX,
                     int taskStride);
    void run(int n, Op a, Op b = {}, Op c = {}, Op d = {}, Op e = {});
};
void projectHead(cudaStream_t s, MatrixView w, const B *x, int n, float *logits);
void projectWindowRows(cudaStream_t s, MatrixView w, const B *x, float *out, int n);
void projectDraftGate(cudaStream_t s, int n, MatrixView gate, MatrixView up, const B *x, B *out);
struct Cache;
void projectPeer(cudaStream_t s, int n, Op op, StripeBarrier ready);
struct Absorption {
    MatrixView kvb;
    B *rotary, *absorbed;
    const int *base = nullptr;
    const ImageSpan *image = nullptr;
    __device__ void run(const B *local, int stride, int r, int h, int col) const {
        auto x = local + r * stride + h * 256;
        auto w = static_cast<const B *>(kvb.w) + h * 448 * 512;
        if (rotary && local != rotary && col < 64)
            rotary[(r * 32 + h) * 256 + 192 + col] = x[192 + col];
        float sum = 0;
#pragma unroll 4
        for (int j = 0; j < 192; j += 8) {
            Vec z = vec(x + j);
#pragma unroll
            for (int k = 0; k < 8; ++k)
                sum = fmaf(f(w[(j + k) * 512 + col]), f(z.x[k]), sum);
        }
        absorbed[(r * 32 + h) * 512 + col] = b(sum);
    }
};
void projectLatent(cudaStream_t s, int n, Op q, Op gate, StripeBarrier ready, Op index = {}, Absorption out = {});
void projectWindow(cudaStream_t s, int n, Cache cache, const int *base, const B *kva, Op q, Op gate,
                   MatrixView kv, const B *key, StripeBarrier ready = {});
} // namespace hy
