#pragma once
#include "weights.h"
#include <cuda_runtime.h>

namespace hy {
struct Acc {
    float x, y, z, w;
};
} // namespace hy
#include "legacy_mma.cuh"
namespace hy {
__device__ inline void mma(Acc &a, unsigned x0, unsigned x1, unsigned x2, unsigned x3, unsigned b0,
                           unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    legacy8(a, x0, x1, b0);
    legacy8(a, x2, x3, b1);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(a.x), "+f"(a.y), "+f"(a.z), "+f"(a.w)
                 : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(b0), "r"(b1));
#endif
}
template <int Columns> __device__ inline unsigned matrixAddr(B x[][Columns], int r, int v) {
    return __cvta_generic_to_shared(&x[r][(v ^ (r & 7)) * 8]);
}
__device__ inline void copyAsync16(unsigned dst, const B *src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    *static_cast<uint4 *>(__cvta_shared_to_generic(dst)) = *reinterpret_cast<const uint4 *>(src);
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
#endif
}
__device__ inline void commitCopies() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int Pending = 0> __device__ inline void waitCopies() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" ::"n"(Pending) : "memory");
#endif
}
__device__ inline uint4 loadMatrix4(unsigned addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
    return {matrixPair(addr, 0), matrixPair(addr, 1), matrixPair(addr, 2), matrixPair(addr, 3)};
#else
    uint4 x;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                 : "r"(addr));
    return x;
#endif
}
} // namespace hy
