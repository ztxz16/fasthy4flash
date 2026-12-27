#pragma once
#include "primitives.cuh"

namespace hy {
struct Op {
    MatrixView mat;
    const B *x;
    B *y;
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
    B *transient = nullptr;
    void configure(int device, bool fastPrefill, bool scalesFit);
    // Column-major C = scale * op(A) * X. A and X always store BF16.
    template <class Out>
    void multiply(cublasOperation_t op, int m, int n, int k, const void *a, int lda, const B *x, int ldx,
                  Out *y, int ldy, int batch = 1, long long sa = 0, long long sx = 0, long long sy = 0,
                  float scale = 1) const;
    template <class Out>
    bool accelerated(cublasOperation_t op, int m, int n, int k, const B *a, int lda, const B *x, int ldx,
                     Out *y, int ldy, int batch, long long sa, long long sx, long long sy, float scale) const;
    const void *dense(MatrixView w);
    void gemm(Op o, int n);
    void run(int n, Op a, Op b = {}, Op c = {}, Op d = {}, Op e = {});
};
void projectHead(cudaStream_t s, MatrixView w, const B *x, int n, float *logits);
} // namespace hy
