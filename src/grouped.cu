#include "grouped.cuh"
#include <type_traits>

namespace hy {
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
