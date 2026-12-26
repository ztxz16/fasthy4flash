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
    const void *dense(MatrixView w);
    void gemm(Op o, int n);
    void run(int n, Op a, Op b = {}, Op c = {}, Op d = {}, Op e = {});
    static constexpr float one = 1, zero = 0;
};
void projectHead(cudaStream_t s, MatrixView w, const B *x, int n, float *logits);
bool initProjection(int device);
} // namespace hy
