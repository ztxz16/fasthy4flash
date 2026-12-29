#pragma once
#include "grouped.h"
#include "primitives.cuh"

#include "legacy_expert.cuh"

namespace hy {
// Set the BF16 exponent to 2^7 so consecutive bit patterns differ by one.
// Signed values are stored with an offset of eight, not in two's complement.
__device__ inline unsigned pair4(unsigned value, int j) {
    // Select matching bytes from the low/high nibble streams. The mask and
    // exponent become one LOP3, shared across all token packs.
    unsigned pair = __byte_perm(value, value >> 4, 0x0400 + j * 0x0101);
    unsigned bits = 0x43004300u | (pair & 0x000f000fu);
    const auto v = __hsub2(*reinterpret_cast<__nv_bfloat162 *>(&bits), __float2bfloat162_rn(136.f));
    return *reinterpret_cast<const unsigned *>(&v);
}
__device__ inline void mma4(Acc &a, unsigned g0, unsigned g1, uint4 x) {
    mma(a, pair4(g0, 0), pair4(g1, 0), pair4(g0, 1), pair4(g1, 1), x.x, x.y);
    mma(a, pair4(g0, 2), pair4(g1, 2), pair4(g0, 3), pair4(g1, 3), x.z, x.w);
}
__device__ inline void scaleAdd(Acc &a, const Acc &v, const B *scale) {
    float s0 = f(*scale), s1 = f(scale[8 * Groups]);
    a.x = fmaf(v.x, s0, a.x);
    a.y = fmaf(v.y, s0, a.y);
    a.z = fmaf(v.z, s1, a.z);
    a.w = fmaf(v.w, s1, a.w);
}
template <bool Gate, bool Packed = true, bool Split = false, int Packs = 1>
__global__ void groupedExpert(Expert expert, const Task *tasks, const int *slots, const Tile *tiles,
                              const int *total, const B *input, B *out, Partition part = {}) {
    if (blockIdx.y >= *total)
        return;
    auto t = tiles[blockIdx.y];
    int lane = threadIdx.x % 32;
    int row = (blockIdx.x * 4 + threadIdx.x / 32) * 16 + lane / 4;
    int token = lane / 4;
    const B *in[Packs];
#pragma unroll
    for (int r = 0; r < Packs; ++r) {
        int slot = slots[t.first + min(token + 8 * r, t.valid - 1)];
        in[r] = Gate ? tasks[slot / Routes].x : input + size_t(slot) * Width;
    }
    int channels = Split ? part.width : Width;
    int a = (t.expert - (Split ? part.begin : 0)) * (Gate ? channels * 2 : channels) + row;
    Acc y[Packs]{}, z[Packs]{};
    if constexpr (Packed) {
        auto w = static_cast<const unsigned *>(Gate ? expert.gu : expert.down) + size_t(a) * (Width / 8);
        auto scale = (Gate ? expert.guScale : expert.downScale) + a * Groups;
#pragma unroll 2
        for (int g = 0; g < Groups; ++g) {
            Acc p[Packs]{}, q[Packs]{};
#pragma unroll
            for (int j = 0; j < 128; j += 32) {
                int i = g * 128 + j + (lane % 4) * 8;
                // A weight fragment and its scale serve several independent
                // m16n8k16 products. Keep the K reduction order unchanged.
                unsigned g0 = w[i / 8], g1 = w[i / 8 + Width];
                unsigned u0 = 0, u1 = 0;
                if constexpr (Gate) {
                    u0 = w[i / 8 + channels * (Width / 8)];
                    u1 = w[i / 8 + channels * (Width / 8) + Width];
                }
#pragma unroll
                for (int r = 0; r < Packs; ++r) {
                    uint4 v = *reinterpret_cast<const uint4 *>(in[r] + i);
                    mma4(p[r], g0, g1, v);
                    if constexpr (Gate)
                        mma4(q[r], u0, u1, v);
                }
            }
#pragma unroll
            for (int r = 0; r < Packs; ++r) {
                scaleAdd(y[r], p[r], scale + g);
                if constexpr (Gate)
                    scaleAdd(z[r], q[r], scale + channels * Groups + g);
            }
        }
    } else {
        static_assert(Packs == 1);
        auto x = in[0];
        auto w = static_cast<const B *>(Gate ? expert.gu : expert.down) + size_t(a) * Width;
        for (int k = 0; k < Width; k += 16) {
            int i = k + (lane % 4) * 2;
            auto load = [&](const B *p) { return *reinterpret_cast<const unsigned *>(p + i); };
            auto dot = [&](Acc &acc, const B *p) {
                mma(acc, load(p), load(p + 8 * Width), load(p + 8), load(p + 8 * Width + 8), load(x),
                    load(x + 8));
            };
            dot(y[0], w);
            if constexpr (Gate)
                dot(z[0], w + channels * Width);
        }
    }
    auto save = [&](int token, int col, float v, float u) {
        if (token < t.valid)
            out[slots[t.first + token] * Width + col + (Split ? part.col : 0)] =
                Gate ? silu(roundB(v), roundB(u), true) : b(v);
    };
#pragma unroll
    for (int r = 0; r < Packs; ++r) {
        int t0 = (lane % 4) * 2 + r * 8;
        save(t0, row, y[r].x, z[r].x);
        save(t0 + 1, row, y[r].y, z[r].y);
        save(t0, row + 8, y[r].z, z[r].z);
        save(t0 + 1, row + 8, y[r].w, z[r].w);
    }
}
// Compute 32 tokens for the same expert. A block loads 128 weight rows
// and 32 activation rows per scale group. The two 64-row halves are
// gate/up for W1 and neighboring output channels for W2. Keep the
// checkpoint layout and the same eight MMA products per scale group.
template <bool Gate, bool Split>
__global__ void groupedExpertTile(Expert expert, const Task *tasks, const int *slots, const Tile *tiles,
                                  const int *total, const B *input, B *out, Partition part,
                                  PeerRows peers = {}, float *partial = nullptr) {
    if (blockIdx.y >= *total)
        return;
    auto tile = tiles[blockIdx.y];
    const int *owners = slots + tile.first;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    legacy::expertTuring<Gate, Split>(expert, tasks, slots, tile, input, out, part, partial);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    legacy::legacyExpert<Gate, Split>(expert, tasks, slots, tile, input, out, part, partial);
#else
    const int tid = threadIdx.x, lane = tid % 32;
    const int first = blockIdx.x * (Gate ? 64 : 128);
    const int col = tid / 32 * 16 + lane / 4;
    const int channels = Split ? part.width : Width;
    const int step = Gate ? channels : (Split && first + 64 >= channels ? 0 : 64);
    const int id = tile.expert - (Split ? part.begin : 0);
    const int origin = id * (Gate ? channels * 2 : channels) + first;
    auto data = static_cast<const unsigned *>(Gate ? expert.gu : expert.down);
    auto scales = Gate ? expert.guScale : expert.downScale;
    __shared__ __align__(16) B x[2][32][128];
    __shared__ __align__(16) unsigned w[2][128 * 16];
    // Swizzle 16-byte vectors to separate adjacent rows in each warp's
    // 128-bit activation loads and 32-bit packed weight loads.
    auto xa = [](int r, int v) { return (v ^ ((r & 1) * 4)) * 8; };
    auto wa = [](int r, int v) { return ((r * 4 + v) ^ (r & 7)) * 4; };
    slots += tile.first;
    const B *src[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int r = tid / 16 + j * 8;
        int slot = slots[min(r, tile.valid - 1)];
        src[j] = (Gate ? tasks[slot / Routes].x : input + slot * Width) + tid % 16 * 8;
    }
    auto stage = [&](int g) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int r = tid / 16 + j * 8;
            copyAsync16(__cvta_generic_to_shared(x[g & 1][r] + xa(r, tid % 16)), src[j] + g * 128);
            int row = tid / 4 + j * 32;
            auto p = data + (origin + row % 64 + row / 64 * step) * (Width / 8) + g * 16 + tid % 4 * 4;
            copyAsync16(__cvta_generic_to_shared(w[g & 1] + wa(row, tid % 4)), reinterpret_cast<const B *>(p));
        }
        commitCopies();
    };
    Acc y[2][4]{};
    stage(0);
#pragma unroll 1
    for (int g = 0; g < Groups; ++g) {
        waitCopies();
        __syncthreads();
        if (g + 1 < Groups)
            stage(g + 1);
        Acc partial[2][4]{};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint4 a[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int r = k * 8 + lane / 4;
                a[k] = *reinterpret_cast<const uint4 *>(x[g & 1][r] + xa(r, j * 4 + lane % 4));
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int r = col + h * 64;
                unsigned u = w[g & 1][wa(r, j) + lane % 4];
                unsigned v = w[g & 1][wa(r + 8, j) + lane % 4];
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    mma4(partial[h][k], u, v, a[k]);
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            auto s = scales + (origin + col + h * step) * Groups + g;
#pragma unroll
            for (int k = 0; k < 4; ++k)
                scaleAdd(y[h][k], partial[h][k], s);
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
#endif
    // One CTA owns a complete 64-channel W1 slice. Coalesce the MMA
    // fragment stores into 128-byte sends while later tiles still run.
    if constexpr (Gate && Split) {
        if (peers.dst[0]) {
            __syncthreads();
            for (int i = threadIdx.x; i < tile.valid * 8; i += blockDim.x) {
                int j = owners[i / 8] * (Width / 8) + part.col / 8 + blockIdx.x * 8 + i % 8;
                peers.store(j, reinterpret_cast<const Vec *>(out)[j]);
            }
        }
    }
}
// W1 builds the token list once. W2 reuses it on the same stream,
// including TP after the intermediate rows have been gathered.
template <bool Gate, bool Packed, int Packs, bool Split>
void Grouped::project(cudaStream_t stream, int n, Partition part, Expert e, const Task *p, B *mid,
                      B *out, const PeerRows *peers, float *partial) const {
    constexpr int rows = Packs * 8;
    int limit = part.end - part.begin + (n * Routes + rows - 1) / rows;
    if constexpr (Gate)
        route<Packs>(stream, n, part, p);
    const B *input = Gate ? nullptr : mid;
    B *dst = Gate ? mid : out;
    if constexpr (Packed && Packs == 4) {
        // TP stripes are multiples of 64. On an odd W2 tail both halves
        // read the same 64 channels and only the first half writes back.
        dim3 grid(Gate ? part.width / 64 : (part.width + 127) / 128, limit);
        groupedExpertTile<Gate, Split><<<grid, 128, 0, stream>>>(
            e, p, slots, tiles, total, input, dst, part, peers ? *peers : PeerRows{}, partial);
    } else {
        dim3 grid(part.width / 64, limit);
        groupedExpert<Gate, Packed, Split, Packs>
            <<<grid, 128, 0, stream>>>(e, p, slots, tiles, total, input, dst, part);
    }
}
template <bool Packed, int Packs>
void Grouped::launch(cudaStream_t stream, int n, int keep, Expert e, const Task *p, B *mid, B *out) const {
    project<true, Packed, Packs>(stream, n, {0, keep}, e, p, mid, out);
    project<false, Packed, Packs>(stream, n, {0, keep}, e, p, mid, out);
}
} // namespace hy
