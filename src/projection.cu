#include "matmul.h"
#include "projection.cuh"
#ifdef HY4_LEGACY_GEMM
#include "legacy_gemm.cuh"
#endif

namespace hy {
// A narrower TP stripe can trigger a different split-K reduction, even
// for the final partial tile. Use one FP32 sum for both BF16 and FP16.
void Matmul::gemmEx(cublasOperation_t op, int m, int n, int k, float scale, const void *a, int lda,
                    const void *x, int ldx, cudaDataType_t input, void *y, int ldy, cudaDataType_t output) const {
    constexpr float zero = 0;
    if (partitions > 1)
        GPU(cublasSetWorkspace(handle, nullptr, 0));
    auto status = cublasGemmEx(handle, op, CUBLAS_OP_N, m, n, k, &scale, a, input, lda, x, input, ldx,
                               &zero, y, output, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (partitions > 1)
        GPU(cublasSetWorkspace(handle, workspace, BlasBytes));
    check(status, "cublasGemmEx");
}

template <class Out>
void Matmul::multiply(cublasOperation_t op, int m, int n, int k, const void *a, int lda, const B *x, int ldx,
                      Out *y, int ldy, int batch, long long sa, long long sx, long long sy, float scale) const {
#ifdef HY4_LEGACY_GEMM
    if (legacy) {
        if (transient && n >= 256 && accelerated(op, m, n, k, static_cast<const B *>(a), lda, x, ldx, y,
                                                ldy, batch, sa, sx, sy, scale))
            return;
        legacy::Gemm g{static_cast<const B *>(a), x, m, n, k, lda, ldx, ldy, scale, sa, sx, sy};
        if (op == CUBLAS_OP_T)
            legacy::launch<true>(stream, g, y, batch);
        else
            legacy::launch<false>(stream, g, y, batch);
        return;
    }
#endif
    constexpr float zero = 0;
    constexpr auto dtype = std::is_same_v<Out, float> ? CUDA_R_32F : CUDA_R_16BF;
    if (batch == 1)
        gemmEx(op, m, n, k, scale, a, lda, x, ldx, CUDA_R_16BF, y, ldy, dtype);
    else
        GPU(cublasGemmStridedBatchedEx(handle, op, CUBLAS_OP_N, m, n, k, &scale, a, CUDA_R_16BF, lda, sa, x,
                                       CUDA_R_16BF, ldx, sx, &zero, y, dtype, ldy, sy, batch,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
template void Matmul::multiply<float>(cublasOperation_t, int, int, int, const void *, int, const B *, int,
                                      float *, int, int, long long, long long, long long, float) const;
template void Matmul::multiply<B>(cublasOperation_t, int, int, int, const void *, int, const B *, int, B *, int,
                                  int, long long, long long, long long, float) const;

void Matmul::configure(int device, bool fastPrefill, bool scalesFit) {
    int major = 0;
    GPU(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    legacy = major < 8;
    splitKV = fastPrefill && major == 12 && prepareProjection(device);
    fusedW8 = splitKV && scalesFit;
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
        multiply(CUBLAS_OP_T, half, n, 512, w.w, 512, o.x, 512, o.y, w.n, 2, half * 512, 0, half);
        return;
    }
    multiply(CUBLAS_OP_T, w.n, n, w.k, w.w, w.k, o.x, w.k, o.y, o.outputStride());
}
} // namespace hy
