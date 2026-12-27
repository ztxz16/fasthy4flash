#pragma once
#include <mma.h>
#include <type_traits>

namespace hy::legacy {
struct Gemm {
    const B *a, *x;
    int rows, cols, k, lda, ldx, ldy;
    float scale;
    long long strideA, strideX, strideY;

    template <bool Transposed> __device__ float weight(int r, int i) const {
        return f(a[blockIdx.z * strideA + (Transposed ? r * lda + i : i * lda + r)]);
    }
    __device__ float input(int c, int i) const { return f(x[blockIdx.z * strideX + c * ldx + i]); }
    template <class Out> __device__ void store(Out *y, int r, int c, float v) const {
        auto dst = y + blockIdx.z * strideY + c * ldy + r;
        if constexpr (std::is_same_v<Out, float>)
            *dst = v * scale;
        else
            *dst = b(v * scale);
    }
};

// MLA verification shares the same weight panel across tokens. The
// reduction order of each column is identical to the single-token GEMV.
template <bool Transposed, int N, class Out> __global__ void gemv(Gemm g, Out *y) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int row = Transposed ? t / 32 : t;
    if (row >= g.rows)
        return;
    float v[N]{};
#pragma unroll 4
    for (int i = Transposed ? t % 32 : 0; i < g.k; i += Transposed ? 32 : 1) {
        float a = g.weight<Transposed>(row, i);
#pragma unroll
        for (int c = 0; c < N; ++c)
            v[c] = fmaf(a, g.input(N == 1 ? 0 : min(c, g.cols - 1), i), v[c]);
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        float value = Transposed ? warp(v[c]) : v[c];
        if (c < g.cols && (!Transposed || t % 32 == 0))
            g.store(y, row, c, value);
    }
}

namespace wmma = nvcuda::wmma;
constexpr int Side = 64, K = 16, Pitch = K + 8;
struct alignas(32) Tile {
    union {
        half a[Side][Pitch];
        float at[K][Side];
    };
    union {
        half x[Side][Pitch];
        float xt[K][Side];
    };
    // A warp exchanges one accumulator fragment at a time. The layout
    // of its registers is architecture dependent.
    float out[4][16][16];
};
using Sum = wmma::fragment<wmma::accumulator, 16, 16, K, float>;

// Half inputs have three more fraction bits but fewer exponent bits than
// BF16. A power-of-two shift covers common small weights. Tiles that
// cannot round-trip use the original BF16 operands, with FP32 accumulation.
constexpr float Shift = 256.f, Product = Shift * Shift;
__device__ void wideTile(Tile &t, int mr, int mc, Sum &sum) {
    int r = threadIdx.x % 4 * 4, c = threadIdx.x % 32 / 4 * 2;
    auto &dst = t.out[threadIdx.x / 32];
    wmma::store_matrix_sync(&dst[0][0], sum, 16, wmma::mem_col_major);
    __syncwarp();
    // Each lane updates four consecutive rows of two token columns.
    float4 v[2];
#pragma unroll
    for (int j = 0; j < 2; ++j)
        v[j] = *reinterpret_cast<float4 *>(&dst[c + j][r]);
#pragma unroll 2
    for (int i = 0; i < K; ++i) {
        float4 a = *reinterpret_cast<float4 *>(&t.at[i][mr + r]);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float x = t.xt[i][mc + c + j];
            v[j].x = fmaf(a.x, x, v[j].x);
            v[j].y = fmaf(a.y, x, v[j].y);
            v[j].z = fmaf(a.z, x, v[j].z);
            v[j].w = fmaf(a.w, x, v[j].w);
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j)
        *reinterpret_cast<float4 *>(&dst[c + j][r]) = v[j];
    __syncwarp();
    wmma::load_matrix_sync(sum, &dst[0][0], 16, wmma::mem_col_major);
    __syncwarp();
}

// Two threads stage a row. The normal projection layout reads two
// aligned vectors. MLA and partial tiles also support arbitrary strides.
__device__ inline bool stageHalf(half *dst, Vec raw) {
    alignas(16) half packed[8];
    bool wide = false;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = f(raw.x[i]);
        packed[i] = __float2half_rn(v * Shift);
        wide |= __half2float(packed[i]) / Shift != v;
    }
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<uint4 *>(packed);
    return wide;
}

template <bool Transposed, class Out, bool Aligned = false> __global__ void gemm(Gemm g, Out *y) {
    __shared__ __align__(32) unsigned char storage[sizeof(Tile)];
    Tile &t = *reinterpret_cast<Tile *>(storage);
    int mr = (threadIdx.x / 32 % 2) * 32, mc = (threadIdx.x / 64) * 32;
    // Adjacent CTAs reuse weight rows across up to 2,048 tokens.
    // Bound the working set for long chunks and include partial groups.
    constexpr unsigned Group = 32;
    unsigned firstTile = blockIdx.y / Group * Group;
    unsigned tiles = min(Group, gridDim.y - firstTile);
    unsigned linear = blockIdx.y % Group * gridDim.x + blockIdx.x;
    unsigned rowTile = linear / tiles, colTile = firstTile + linear % tiles;
    Sum accum[2][2];
#pragma unroll
    for (auto &row : accum)
        for (Sum &s : row)
            wmma::fill_fragment(s, 0.f);

    for (int first = 0; first < g.k; first += K) {
        int r = threadIdx.x / 2, k = (threadIdx.x % 2) * 8;
        int row = rowTile * Side + r, col = colTile * Side + r;
        Vec w{}, z{};
        if constexpr (Aligned) {
            if (row < g.rows)
                w = vec(g.a + blockIdx.z * g.strideA + row * g.lda + first + k);
            if (col < g.cols)
                z = vec(g.x + blockIdx.z * g.strideX + col * g.ldx + first + k);
        } else {
#pragma unroll
            for (int i = 0; i < 8 && first + k + i < g.k; ++i) {
                if (row < g.rows)
                    w.x[i] = b(g.weight<Transposed>(row, first + k + i));
                if (col < g.cols)
                    z.x[i] = b(g.input(col, first + k + i));
            }
        }
        bool wide = stageHalf(&t.a[r][k], w);
        wide |= stageHalf(&t.x[r][k], z);
        if (__syncthreads_or(wide)) {
            // Overwrite the half tiles with transposed original operands.
            // All four warps reuse the same FP32 conversion.
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                t.at[k + i][r] = f(w.x[i]);
                t.xt[k + i][r] = f(z.x[i]);
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    wideTile(t, mr + 16 * i, mc + 16 * j, accum[j][i]);
        } else {
            wmma::fragment<wmma::matrix_a, 16, 16, K, half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, K, half, wmma::col_major> x[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                wmma::load_matrix_sync(a[i], &t.a[mr + 16 * i][0], Pitch);
                wmma::load_matrix_sync(x[i], &t.x[mc + 16 * i][0], Pitch);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    // Unscale the product before adding it. A preceding
                    // FP32 slice may have a much larger exponent.
                    Sum part;
                    wmma::fill_fragment(part, 0.f);
                    wmma::mma_sync(part, a[i], x[j], part);
#pragma unroll
                    for (int e = 0; e < part.num_elements; ++e)
                        accum[j][i].x[e] += part.x[e] / Product;
                }
        }
        __syncthreads();
    }
    auto &dst = t.out[threadIdx.x / 32];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            wmma::store_matrix_sync(&dst[0][0], accum[j][i], 16, wmma::mem_col_major);
            __syncwarp();
            for (int u = threadIdx.x % 32; u < 16 * 16; u += 32) {
                int r = rowTile * Side + mr + i * 16 + u % 16;
                int c = colTile * Side + mc + j * 16 + u / 16;
                if (r < g.rows && c < g.cols)
                    g.store(y, r, c, dst[u / 16][u % 16]);
            }
            __syncwarp();
        }
}
template <bool Transposed, class Out> void launch(cudaStream_t stream, Gemm g, Out *y, int batch) {
    if (g.cols <= 8) {
        int threads = g.rows * (Transposed ? 32 : 1);
        dim3 grid((threads + 127) / 128, 1, batch);
        if (g.cols == 1)
            gemv<Transposed, 1><<<grid, 128, 0, stream>>>(g, y);
        else if (g.cols <= 4)
            gemv<Transposed, 4><<<grid, 128, 0, stream>>>(g, y);
        else
            gemv<Transposed, 8><<<grid, 128, 0, stream>>>(g, y);
    } else {
        dim3 grid((g.rows + Side - 1) / Side, (g.cols + Side - 1) / Side, batch);
        if constexpr (Transposed) {
            if (g.k % K == 0 && (g.lda | g.ldx | g.strideA | g.strideX) % 8 == 0 &&
                (uintptr_t(g.a) | uintptr_t(g.x)) % 16 == 0) {
                gemm<true, Out, true><<<grid, 128, 0, stream>>>(g, y);
                return;
            }
        }
        gemm<Transposed><<<grid, 128, 0, stream>>>(g, y);
    }
}
} // namespace hy::legacy
