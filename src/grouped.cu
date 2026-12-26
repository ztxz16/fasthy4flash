#include "grouped.cuh"
#include <type_traits>
#include "quant_grouped.cuh"

namespace hy {
void Grouped::quantized(cudaStream_t s, int n, int keep, Expert e, const Task *p, B *mid, B *out,
                        const int *map) const {
    auto dispatch = [&](auto size) {
        constexpr int packs = decltype(size)::value, rows = packs * 8;
        route<packs>(s, n, {0, keep}, p, map);
        int limit = keep + (n * Routes + rows - 1) / rows;
        quant::launch<true, packs>(s, limit, *this, e, p, mid, out);
        quant::launch<false, packs>(s, limit, *this, e, p, mid, out);
        if constexpr (packs == 8) {
            auto tail = tails(n);
            quant::launch<true, 4>(s, keep, tail, e, p, mid, out);
            quant::launch<false, 4>(s, keep, tail, e, p, mid, out);
        }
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
                    bool gate, bool packed) const {
    auto p = shard.part;
    // TP may leave an odd number of 64-channel stripes. Use the narrower W2 tile for those shards.
    auto dispatch = [&](auto phase) {
        constexpr bool Gate = decltype(phase)::value;
        if (packed) {
            if (p.width % 128 == 0)
                project<Gate, true, 4, true>(stream, n, p, shard.weights, tasks, mid, out);
            else
                project<Gate, true, 2, true>(stream, n, p, shard.weights, tasks, mid, out);
        } else
            project<Gate, false, 1, true>(stream, n, p, shard.weights, tasks, mid, out);
    };
    if (gate)
        dispatch(std::true_type{});
    else
        dispatch(std::false_type{});
}
} // namespace hy
