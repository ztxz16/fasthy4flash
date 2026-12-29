#include "grouped.cuh"
#include "expert_imma_sm75.cuh"
#include <type_traits>
#include "quant_grouped.cuh"

namespace hy {
namespace {
// An expert can switch between the CPU and this kernel on each chunk.
// Match int4Dot's high/low FMA order, scale once per 128 columns, then
// reduce the same 16 lanes. Gate/up share inputs, W2 pairs output rows.
constexpr int StageRows = 8, StagePairs = 8;
template <bool Gate>
__global__ void stagedProjection(Expert e, const Task *tasks, Grouped work, B *mid, B *out) {
    constexpr int N = StageRows;
    if (blockIdx.y >= *work.total)
        return;
    Tile t = work.tiles[blockIdx.y];
    int lane = threadIdx.x % 16;
    int row = blockIdx.x * (Gate ? 1 : 2) * StagePairs + threadIdx.x / 16;
    int source = (Gate ? t.expert * 2 : t.expert) * Width + row;
    constexpr int gap = Gate ? Width : StagePairs;
    auto p = static_cast<const Byte *>(Gate ? e.gu : e.down) + source * (Width / 2) + lane;
    auto s = (Gate ? e.guScale : e.downScale) + source * Groups;
    float a[N]{}, u[N]{};
    const unsigned *x[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        int slot = work.slots[t.first + min(i, t.valid - 1)];
        x[i] = reinterpret_cast<const unsigned *>(Gate ? tasks[slot / Routes].x : mid + slot * Width) + lane;
    }
#pragma unroll 1
    for (int g = 0; g < Groups; ++g) {
        float first[N]{}, second[N]{};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int off = g * 64 + j * 16;
            unsigned q = p[off], z = p[off + gap * (Width / 2)];
            float g0 = int(q & 15) - 8, g1 = int(q >> 4) - 8, u0 = int(z & 15) - 8, u1 = int(z >> 4) - 8;
#pragma unroll
            for (int i = 0; i < N; ++i) {
                unsigned v = x[i][off];
                float lo = __uint_as_float(v << 16), hi = __uint_as_float(v & 0xffff0000);
                first[i] = fmaf(g0, lo, fmaf(g1, hi, first[i]));
                second[i] = fmaf(u0, lo, fmaf(u1, hi, second[i]));
            }
        }
        float sg = f(s[g]), su = f(s[g + gap * Groups]);
#pragma unroll
        for (int i = 0; i < N; ++i) {
            a[i] = fmaf(first[i], sg, a[i]);
            u[i] = fmaf(second[i], su, u[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        if (i >= t.valid)
            break;
#pragma unroll
        for (int k = 8; k; k >>= 1) {
            a[i] += __shfl_down_sync(0xffffffff, a[i], k, 16);
            u[i] += __shfl_down_sync(0xffffffff, u[i], k, 16);
        }
        if (lane == 0) {
            int pos = work.slots[t.first + i] * Width + row;
            if constexpr (Gate) {
                float y = fminf(10.f, roundB(a[i]));
                float z = fminf(10.f, fmaxf(-10.f, roundB(u[i])));
                mid[pos] = b(roundB(y / (1.f + expf(-y))) * z);
            } else {
                out[pos] = b(a[i]);
                out[pos + gap] = b(u[i]);
            }
        }
    }
}
} // namespace
void Grouped::stagedInt4(cudaStream_t s, int n, int keep, Expert e, const Task *p, B *mid, B *out,
                         const int *map) const {
    // Use the same grouped projection as resident experts. Only the
    // original-to-staged ID map differs, and W2 reuses the W1 routing.
    if (n >= 512) {
        route<4>(s, n, {0, keep}, p, map);
        int limit = keep + (n * Routes + 31) / 32;
        groupedExpertTile<true, false><<<dim3(Width / 64, limit), 128, 0, s>>>(
            e, p, slots, tiles, total, nullptr, mid, {});
        groupedExpertTile<false, false><<<dim3(Width / 128, limit), 128, 0, s>>>(
            e, p, slots, tiles, total, mid, out, {});
        return;
    }
    static_assert(Width % (2 * StagePairs) == 0);
    route<StageRows / 8>(s, n, {0, keep}, p, map);
    int limit = keep + (n * Routes + StageRows - 1) / StageRows;
    constexpr int threads = StagePairs * 16;
    stagedProjection<true><<<dim3(Width / StagePairs, limit), threads, 0, s>>>(e, p, *this, mid, out);
    stagedProjection<false><<<dim3(Width / (2 * StagePairs), limit), threads, 0, s>>>(e, p, *this, mid, out);
}

void Grouped::quantized(cudaStream_t s, int n, int keep, Expert e, const Task *p, B *mid, B *out,
                        const int *map) const {
    quantizedPhase(s, n, {0, keep}, e, p, mid, out, true, map);
    quantizedPhase(s, n, {0, keep}, e, p, mid, out, false, map);
}
// Reuse the same tile lists for W1 and W2. TP gathers the intermediate
// projections between the phases, EP keeps them on the owning rank.
void Grouped::quantizedPhase(cudaStream_t s, int n, Partition part, Expert e, const Task *p, B *mid, B *out,
                             bool gate, const int *map) const {
    auto dispatch = [&](auto size) {
        constexpr int packs = decltype(size)::value, rows = packs * 8;
        if (gate)
            route<packs>(s, n, part, p, map);
        int keep = part.end - part.begin;
        int limit = keep + (n * Routes + rows - 1) / rows;
        auto project = [&](auto phase) {
            constexpr bool Gate = decltype(phase)::value;
            quant::launch<Gate, packs>(s, limit, part, *this, e, p, mid, out);
            if constexpr (packs == 8)
                quant::launch<Gate, 4>(s, keep, part, tails(n), e, p, mid, out);
        };
        if (gate)
            project(std::true_type{});
        else
            project(std::false_type{});
    };
    // A tile spans both projections, even for mixed W1/W2 encodings.
    // Large groups amortize unpacking over 64 routed tokens.
    if ((n >= 1024 || map) && quant::wide(e.guType) && quant::wide(e.downType))
        dispatch(std::integral_constant<int, 8>{});
    else
        dispatch(std::integral_constant<int, 4>{});
}
void Grouped::run(cudaStream_t s, int n, int keep, Expert e, const Task *p, B *mid, B *out, bool packed) const {
    if (packed)
        launch<true>(s, n, keep, e, p, mid, out);
    else
        launch<false>(s, n, keep, e, p, mid, out);
}
void Grouped::shard(cudaStream_t stream, int n, const Shard &shard, const Task *tasks, B *mid, B *out,
                    bool gate, bool packed, const PeerRows *peers, float *partial) const {
    auto p = shard.part;
    auto dispatch = [&](auto phase) {
        constexpr bool Gate = decltype(phase)::value;
        if (packed)
            project<Gate, true, 4, true>(stream, n, p, shard.weights, tasks, mid, out, peers, partial);
        else
            project<Gate, false, 1, true>(stream, n, p, shard.weights, tasks, mid, out);
    };
    if (gate)
        dispatch(std::true_type{});
    else
        dispatch(std::false_type{});
}
void Grouped::shardImma(cudaStream_t stream, int n, const Shard &shard, const CompactTask *tasks, B *mid,
                        B *out, bool gate, float *partial, const int *map) const {
    if (shard.part.begin >= shard.part.end || !shard.part.width)
        return;
    if (gate) {
        routeCompact<8>(stream, n, shard.part, tasks, map);
        imma75::launchExpertImma<true, true>(stream, n, shard, *this, tasks, mid, out, partial);
    } else {
        imma75::launchExpertImma<false, true>(stream, n, shard, *this, tasks, mid, out, partial);
    }
}
} // namespace hy
