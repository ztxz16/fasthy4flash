#include "matmul.h"
#include "projection.cuh"

namespace hy {
bool initProjection(int device) {
    return prepareProjection(device);
}
__global__ void unpackDense(MatrixView w, B *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w.n * w.k / 8)
        reinterpret_cast<Vec *>(out)[i] = restore(w, i * 8);
}
// cuBLAS consumes one temporary matrix on this stream. Reuse the FP8
// workspace. The output head is projected directly, never expanded.
const void *Matmul::dense(MatrixView w) {
    if (!w.tails)
        return w.w;
    require(size_t(w.n) * w.k <= ScratchElements, "Dense projection exceeds scratch space");
    unpackDense<<<(w.n * w.k + 2047) / 2048, 256, 0, stream>>>(w, scratch);
    return scratch;
}
void Matmul::gemm(Op o, int n) {
    auto w = o.mat;
    w.w = dense(w);
    if (w.scale) {
        // The long-K output projection can use split-K at smaller
        // sizes in cuBLAS. Keep its original reduction in those cases.
        if (fusedW8 && n % 256 == 0) {
            auto data = static_cast<const Byte *>(w.w);
            dim3 grid(w.n / 128, n / 256);
            if (w.n == 16384 && w.k == Hidden && n < 2048) {
                projectW8<16384, Hidden><<<grid, 256, ProjectionBytes, stream>>>(o.x, data, w.scale, o.y);
                return;
            }
            if (w.n == Hidden && w.k == 16384 && (n == 1024 || n == 2048 || n == 4096 || n == 8192)) {
                projectW8<Hidden, 16384><<<grid, 256, ProjectionBytes, stream>>>(o.x, data, w.scale, o.y);
                return;
            }
        }
        expand<<<(w.k * w.n + 2047) / 2048, 256, 0, stream>>>(w, scratch);
        w.w = scratch;
    }
    // Two sets of 32 sliding heads share the same latent input. Keep
    // the original token stride and the full 512-element reduction.
    // On SM12x this avoids a slower wide GEMM for long chunks.
    if (splitKV && n >= 8192 && w.n == 64 * 448 && w.k == 512) {
        constexpr int half = 32 * 448;
        GPU(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, half, n, 512, &one, w.w, CUDA_R_16BF,
                                       512, half * 512, o.x, CUDA_R_16BF, 512, 0, &zero, o.y, CUDA_R_16BF, w.n,
                                       half, 2, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        return;
    }
    GPU(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, w.n, n, w.k, &one, w.w, CUDA_R_16BF, w.k, o.x,
                     CUDA_R_16BF, w.k, &zero, o.y, CUDA_R_16BF, w.n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
} // namespace hy
