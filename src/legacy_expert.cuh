#pragma once
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#include <mma.h>

namespace hy::legacy {
namespace wmma = nvcuda::wmma;

// A warp computes 16 gate and 16 up channels (or 32 down channels)
// for the same 32 tokens. Only one 128-element scale group is live.
struct alignas(32) ExpertBlock {
    half x[32][136], a[4][16][24];
    unsigned wide[32];
    float dot[4][32][16];
};
__device__ inline void unpackInt4(half *dst, unsigned q) {
    // In the binade [1024, 2048) half has unit spacing.
    alignas(16) half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned v = __byte_perm(q, q >> 4, 0x0400 + j * 0x0101);
        unsigned p = 0x64006400 | (v & 0x000f000f);
        h[j] = __hsub2(*reinterpret_cast<half2 *>(&p), __float2half2_rn(1032.f));
    }
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<uint4 *>(h);
}

__device__ __noinline__ float wideInt4(const unsigned *w, const B *x) {
    float dot = 0;
#pragma unroll 1
    for (int i = 0; i < 16; ++i) {
        unsigned q = w[i];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            dot = fmaf(float(int((q >> (4 * j)) & 15) - 8), f(x[i * 8 + j]), dot);
    }
    return dot;
}
template <bool Gate, bool Split>
__device__ inline void legacyExpert(Expert expert, const Task *tasks, const int *slots, Tile tile,
                                    const B *input, B *out, Partition part, float *partial = nullptr) {
    __shared__ __align__(32) unsigned char storage[sizeof(ExpertBlock)];
    auto &s = *reinterpret_cast<ExpertBlock *>(storage);
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int first = blockIdx.x * (Gate ? 64 : 128) + warp * 16;
    int channels = Split ? part.width : Width, step = Gate ? channels : (Split && first + 64 >= channels ? 0 : 64);
    int origin = (tile.expert - (Split ? part.begin : 0)) * channels * (Gate ? 2 : 1) + first;
    auto data = static_cast<const unsigned *>(Gate ? expert.gu : expert.down);
    auto scales = Gate ? expert.guScale : expert.downScale;
    slots += tile.first;
    auto source = [&](int r) {
        int slot = slots[min(r, tile.valid - 1)];
        return Gate ? tasks[slot / Routes].x : input + slot * Width;
    };
    float y[2][16]{};
    constexpr float factor = 512.f;
#pragma unroll 1
    for (int g = 0; g < Groups; ++g) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = warp + 4 * i;
            const B *x = source(r) + g * 128 + lane * 4;
            bool wide = false;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = f(x[j]) * factor;
                half h = __float2half_rn(v);
                s.x[r][lane * 4 + j] = h;
                wide |= __half2float(h) / factor != f(x[j]);
            }
            unsigned mask = __ballot_sync(0xffffffff, wide);
            if (!lane)
                s.wide[r] = mask;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int base = origin + h * step;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
            wmma::fill_fragment(acc[0], 0.f);
            wmma::fill_fragment(acc[1], 0.f);
            auto w = data + (base + lane / 2) * (Width / 8) + g * 16 + lane % 2;
#pragma unroll
            for (int k = 0; k < 128; k += 16) {
                unpackInt4(&s.a[warp][lane / 2][(lane % 2) * 8], w[k / 8]);
                __syncwarp();
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                wmma::load_matrix_sync(a, &s.a[warp][0][0], 24);
                __syncwarp();
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> x;
                    wmma::load_matrix_sync(x, &s.x[j * 16][k], 136);
                    wmma::mma_sync(acc[j], a, x, acc[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < 2; ++j)
                wmma::store_matrix_sync(&s.dot[warp][j * 16][0], acc[j], 16, wmma::mem_col_major);
            __syncwarp();
            int row = base + lane % 16;
            float scale = f(scales[row * Groups + g]);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                int r = 2 * i + lane / 16;
                float d = s.dot[warp][r][lane % 16] / factor;
                if (s.wide[r])
                    d = wideInt4(data + row * (Width / 8) + g * 16, source(r) + g * 128);
                y[h][i] = fmaf(scale, d, y[h][i]);
            }
            __syncwarp();
        }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int r = 2 * i + lane / 16;
        if (r < tile.valid) {
            int slot = slots[r];
            if constexpr (!Gate) {
                if (partial) {
                    int row = slot / Routes;
                    float w = tasks[row].weight[slot % Routes];
                    float *dst = partial + row * Width + first + lane % 16 + (Split ? part.col : 0);
                    atomicAdd(dst, w * roundB(y[0][i]));
                    if (step)
                        atomicAdd(dst + 64, w * roundB(y[1][i]));
                    continue;
                }
            }
            B *dst = out + slot * Width + first + lane % 16 + (Split ? part.col : 0);
            if constexpr (Gate)
                *dst = silu(roundB(y[0][i]), roundB(y[1][i]), true);
            else {
                *dst = b(y[0][i]);
                if (step)
                    dst[64] = b(y[1][i]);
            }
        }
    }
}
#if __CUDA_ARCH__ == 750
__device__ inline unsigned weightPair(unsigned q, int i) {
    unsigned v = __byte_perm(q, q >> 4, 0x0400 + i * 0x0101);
    unsigned p = 0x64006400 | (v & 0x000f000f);
    half2 result = __hsub2(*reinterpret_cast<const half2 *>(&p), __float2half2_rn(1032.f));
    return *reinterpret_cast<unsigned *>(&result);
}

__device__ inline void step4(Acc &a, unsigned p, unsigned r, unsigned x) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(a.x), "+f"(a.y), "+f"(a.z), "+f"(a.w)
                 : "r"(p), "r"(r), "r"(x));
}

__device__ __noinline__ float correctInt4(unsigned mask, float sum, const unsigned *w, const B *x) {
    while (mask) {
        int i = __ffs(mask) - 1;
        mask &= mask - 1;
        unsigned q = w[i];
        Vec a = vec(x + i * 8);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float v = f(a.x[k]);
            if (__half2float(__float2half_rn(v * 512.f)) != v * 512.f)
                sum = fmaf(float(int((q >> (4 * k)) & 15) - 8), v, sum);
        }
    }
    return sum;
}
template <bool Gate, bool Split>
__device__ inline void expertTuring(Expert expert, const Task *tasks, const int *slots, Tile tile,
                                   const B *input, B *out, Partition part, float *partial = nullptr) {
    __shared__ __align__(16) B x[32][128];
    __shared__ unsigned wide[32];
    int tid = threadIdx.x, lane = tid % 32;
    int first = blockIdx.x * (Gate ? 64 : 128);
    int col = tid / 32 * 16 + lane / 4;
    int channels = Split ? part.width : Width;
    int step = Gate ? channels : (Split && first + 64 >= channels ? 0 : 64);
    int origin = (tile.expert - (Split ? part.begin : 0)) * channels * (Gate ? 2 : 1) + first;
    auto data = static_cast<const unsigned *>(Gate ? expert.gu : expert.down);
    auto scales = Gate ? expert.guScale : expert.downScale;
    slots += tile.first;
    auto source = [&](int r) {
        int slot = slots[min(r, tile.valid - 1)];
        return Gate ? tasks[slot / Routes].x : input + slot * Width;
    };
    const B *src[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        src[j] = source(tid / 16 + j * 8) + tid % 16 * 8;
    Acc y[2][4]{};
    constexpr float factor = 512.f;
#pragma unroll 1
    for (int g = 0; g < Groups; ++g) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int r = tid / 16 + j * 8;
            Vec a = vec(src[j] + g * 128);
            bool bad = false;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float v = f(a.x[k]) * factor;
                half h = __float2half_rn(v);
                bad |= __half2float(h) != v;
                a.x[k] = __half2float(h) != v ? 0 : __half_as_ushort(h);
            }
            *reinterpret_cast<Vec *>(x[r] + ((tid % 16) ^ (r & 7)) * 8) = a;
            unsigned mask = __ballot_sync(0xffffffff, bad);
            if (lane % 16 == 0)
                wide[r] = (mask >> (lane & 16)) & 65535;
        }
        __syncthreads();
        Acc dot[2][4]{};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint4 a[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int r = k * 8 + lane / 4;
                a[k] = *reinterpret_cast<const uint4 *>(x[r] + ((j * 4 + lane % 4) ^ (r & 7)) * 8);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int row = origin + col + h * step;
                auto p = data + row * (Width / 8) + g * 16 + j * 4 + lane % 4;
                unsigned u = *p, v = p[Width];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    unsigned w0 = weightPair(u, i), w1 = weightPair(v, i);
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        step4(dot[h][k], w0, w1, reinterpret_cast<unsigned *>(&a[k])[i]);
                }
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int row = origin + col + h * step;
            float s0 = f(scales[row * Groups + g]), s1 = f(scales[(row + 8) * Groups + g]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int r = k * 8 + lane % 4 * 2;
                auto add = [&](float &sum, float d, float scale, int idx, int c) {
                    d /= factor;
                    if (wide[idx])
                        d = correctInt4(wide[idx], d, data + c * (Width / 8) + g * 16, source(idx) + g * 128);
                    sum = fmaf(d, scale, sum);
                };
                auto &a = y[h][k], z = dot[h][k];
                add(a.x, z.x, s0, r, row);
                add(a.y, z.y, s0, r + 1, row);
                add(a.z, z.z, s1, r, row + 8);
                add(a.w, z.w, s1, r + 1, row + 8);
            }
        }
    }
    auto save = [&](int token, int c, float a, float u) {
        if (token < tile.valid) {
            int slot = slots[token];
            if constexpr (!Gate) {
                if (partial) {
                    int row = slot / Routes;
                    float w = tasks[row].weight[slot % Routes];
                    float *dst = partial + row * Width + first + col + c + (Split ? part.col : 0);
                    atomicAdd(dst, w * roundB(a));
                    if (step)
                        atomicAdd(dst + 64, w * roundB(u));
                    return;
                }
            }
            B *ptr = out + slot * Width + first + col + c + (Split ? part.col : 0);
            if constexpr (Gate)
                *ptr = silu(roundB(a), roundB(u), true);
            else {
                *ptr = b(a);
                if (step)
                    ptr[64] = b(u);
            }
        }
    };
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int r = k * 8 + lane % 4 * 2;
        auto a = y[0][k], u = y[1][k];
        save(r, 0, a.x, u.x);
        save(r + 1, 0, a.y, u.y);
        save(r, 8, a.z, u.z);
        save(r + 1, 8, a.w, u.w);
    }
}
#endif
} // namespace hy::legacy
#endif
