#pragma once
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800

namespace hy {
// The warp keeps the same 16x8 output and BF16 operand layout on all SMs.
// For narrow MMA fragments, shuffles and FP32 FMAs avoid changing the
// arithmetic of neighboring rows when a BF16 value lies outside FP16.
__device__ inline float bfLow(unsigned p) {
    return __uint_as_float(p << 16);
}
__device__ inline float bfHigh(unsigned p) {
    return __uint_as_float(p & 0xffff0000u);
}
__device__ inline void simtDot(float &a, unsigned x, unsigned w) {
    a = fmaf(bfLow(x), bfLow(w), a);
    a = fmaf(bfHigh(x), bfHigh(w), a);
}
__device__ inline void legacy8(Acc &a, unsigned x0, unsigned x1, unsigned y) {
    int lane = threadIdx.x % 32;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned v = __shfl_sync(0xffffffff, x0, (lane & ~3) + j);
        unsigned w = __shfl_sync(0xffffffff, x1, (lane & ~3) + j);
        unsigned b = __shfl_sync(0xffffffff, y, (lane & 3) * 8 + j);
        unsigned c = __shfl_sync(0xffffffff, y, (lane & 3) * 8 + j + 4);
        simtDot(a.x, v, b);
        simtDot(a.y, v, c);
        simtDot(a.z, w, b);
        simtDot(a.w, w, c);
    }
}
#if __CUDA_ARCH__ < 750
// Volta has no ldmatrix. Like ldmatrix, each group of eight lanes
// supplies the base addresses of the eight rows of one 8x8 matrix.
template <bool Transpose = false> __device__ inline unsigned matrixPair(unsigned addr, int tile) {
    int lane = threadIdx.x % 32;
    unsigned base = tile * 8;
    if constexpr (Transpose) {
        int row = base + (lane % 4) * 2;
        auto lo = __shfl_sync(0xffffffff, addr, row);
        auto hi = __shfl_sync(0xffffffff, addr, row + 1);
        auto p = static_cast<B *>(__cvta_shared_to_generic(lo));
        auto q = static_cast<B *>(__cvta_shared_to_generic(hi));
        return p[lane / 4] | (unsigned(q[lane / 4]) << 16);
    }
    unsigned row = __shfl_sync(0xffffffff, addr, base + lane / 4);
    return static_cast<unsigned *>(__cvta_shared_to_generic(row))[lane % 4];
}
#endif
} // namespace hy
#endif
