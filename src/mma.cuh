#pragma once
#include "weights.h"
#include <cuda_runtime.h>

namespace hy {
struct Acc {
    float x, y, z, w;
};
__device__ inline void mma(Acc &a, unsigned x0, unsigned x1, unsigned x2, unsigned x3, unsigned b0,
                           unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(a.x), "+f"(a.y), "+f"(a.z), "+f"(a.w)
                 : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(b0), "r"(b1));
}
template <int Columns> __device__ inline unsigned matrixAddr(B x[][Columns], int r, int v) {
    return __cvta_generic_to_shared(&x[r][(v ^ (r & 7)) * 8]);
}
__device__ inline void copyAsync16(unsigned dst, const B *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ inline uint4 loadMatrix4(unsigned addr) {
    uint4 x;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                 : "r"(addr));
    return x;
}
} // namespace hy
