#include "indexer.cuh"
#include "kernel_support.cuh"

namespace {
__global__ void checkScoreTiles(int start, const B *q, const B *w, const B *keys, float *scores, int stride) {
    scoreIndexTile(int(blockIdx.x) - 1, start, q, w, keys, scores, stride);
}
void checkLongSelection() {
    constexpr int n = 35, stride = 32793, offset = 37;
    Buffer<float> scores(n * stride);
    Buffer<int> base(1), selected(n * 512);
    std::mt19937 gen(1234);
    for (int r = 0; r < n; ++r)
        for (int i = 0; i < stride; ++i) {
            int mod = r % 5 == 0 ? 1 : r % 5 == 1 ? 5 : 100000;
            scores[r * stride + i] = float(int(gen() % mod) - mod / 2);
        }
    for (int pos : {2040, 4094, 8399, 131071}) {
        base[0] = pos - offset;
        launchSelect(nullptr, n, base.ptr, scores.ptr, stride, selected.ptr, nullptr, nullptr, offset);
        GPU(cudaDeviceSynchronize());
        for (int r = 0; r < n; ++r) {
            int own = (pos + r) / 4;
            if (own < 512)
                continue;
            auto p = scores.ptr + r * stride;
            std::vector<int> order(own);
            for (int i = 0; i < own; ++i)
                order[i] = i;
            std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return p[i] > p[j]; });
            auto dst = selected.ptr + r * 512;
            require(std::equal(order.begin(), order.begin() + 511, dst) && dst[511] == own,
                    "Long-context index order changed");
        }
    }
}
void checkIndexAnchors() {
    if (!turingAttention(0))
        return;
    // Unaligned start, two complete anchor blocks and a partial one.
    constexpr int n = 523, stride = 1249;
    Buffer<int> base(1), chosen(n * 512), anchors(n * 512);
    Buffer<B> q(n * 2048), keys(stride * 128), weights(n * 16), packed(n * 2048);
    Buffer<float> scores(n * stride), original(n * stride), scaled(n * 16);
    base[0] = 4163;
    std::mt19937 gen(197);
    for (auto buf : {std::make_pair(q.ptr, n * 2048), std::make_pair(keys.ptr, stride * 128),
                     std::make_pair(weights.ptr, n * 16)})
        for (int i = 0; i < buf.second; ++i)
            buf.first[i] = encodeB((int(gen() % 2047) - 1023) / 333.f);
    indexMmaSm75<<<dim3((stride + 63) / 64, (n + 31) / 32), 128>>>(
        base.ptr, q.ptr, weights.ptr, keys.ptr, original.ptr, n, stride);
    GPU(cudaDeviceSynchronize());
    for (int step : {1, 32, 64, 128, 256}) {
        int probes = (n + step - 1) / step;
        packIndexQueries<<<probes, 256>>>(q.ptr, weights.ptr, packed.ptr, scaled.ptr, step);
        indexMmaSm75<<<dim3((stride + 63) / 64, (probes + 31) / 32), 128>>>(
            base.ptr, packed.ptr, weights.ptr, keys.ptr, scores.ptr, probes, stride, 0, scaled.ptr, step);
        launchSelect(nullptr, probes, base.ptr, scores.ptr, stride, anchors.ptr, nullptr, nullptr, 0, step);
        expandIndexAnchors<<<n, 256>>>(base.ptr, step, anchors.ptr, chosen.ptr);
        GPU(cudaDeviceSynchronize());
        for (int a = 0; a < probes; ++a) {
            int first = a * step, group = (base[0] + first) / 4;
            auto p = original.ptr + first * stride;
            require(std::equal(p, p + group, scores.ptr + a * stride), "Packed index score mismatch");
            std::vector<int> order(group);
            for (int j = 0; j < group; ++j)
                order[j] = j;
            std::partial_sort(order.begin(), order.begin() + 511, order.end(), [&](int i, int j) {
                return p[i] == p[j] ? i < j : p[i] > p[j];
            });
            for (int r = first; r < std::min(first + step, n); ++r) {
                int own = (base[0] + r) / 4, keep = 511 - (own - group);
                auto dst = chosen.ptr + r * 512;
                require(std::equal(order.begin(), order.begin() + keep, dst), "Anchor ranking mismatch");
                for (int j = keep; j < 512; ++j)
                    require(dst[j] == own + j - 511, "Anchor local history mismatch");
            }
        }
    }
}
void checkGroups() {
    // Cross the selection boundary, including incomplete key tiles.
    constexpr int n = 61, columns = 527;
    Buffer<B> q(n * 2048), w(n * 16), keys(columns * 128);
    Buffer<float> reference(n * columns), actual(n * columns);
    Buffer<int> base(1);
    base[0] = 2037;
    std::mt19937 gen(829);
    for (auto buf : {std::make_pair(q.ptr, n * 2048), std::make_pair(w.ptr, n * 16),
                     std::make_pair(keys.ptr, columns * 128)})
        for (int i = 0; i < buf.second; i++)
            buf.first[i] = encodeB((int(gen() % 2047) - 1023) / 333.f);
    Cache c{};
    c.groups = keys.ptr;
    GPU(cudaMemset(reference.ptr, 0, n * columns * sizeof(float)));
    GPU(cudaMemset(actual.ptr, 0, n * columns * sizeof(float)));
    scoreGroups<<<dim3((columns + 7) / 8, n), 256>>>(base.ptr, q.ptr, w.ptr, c, reference.ptr, columns);
    scoreGroupTile<8>
        <<<dim3((columns + 63) / 64, n), 256>>>(base.ptr, q.ptr, w.ptr, keys.ptr, actual.ptr, columns);
    GPU(cudaDeviceSynchronize());
    require(std::equal(reference.ptr, reference.ptr + n * columns, actual.ptr),
            "Index score tile changed results");
    if (turingAttention(0)) {
        // The final tile starts at a different logical base and has a partial warp.
        constexpr int offset = 32, tail = n - offset;
        Buffer<int> full(n * 512), tiled(tail * 512);
        indexMmaSm75<<<dim3((columns + 63) / 64, 2), 128>>>(
            base.ptr, q.ptr, w.ptr, keys.ptr, reference.ptr, n, columns);
        launchSelect(nullptr, n, base.ptr, reference.ptr, columns, full.ptr);
        indexMmaSm75<<<dim3((columns + 63) / 64, 1), 128>>>(
            base.ptr, q.ptr + offset * 2048, w.ptr + offset * 16, keys.ptr, actual.ptr, tail, columns, offset);
        launchSelect(nullptr, tail, base.ptr, actual.ptr, columns, tiled.ptr, nullptr, nullptr, offset);
        GPU(cudaDeviceSynchronize());
        require(std::equal(tiled.ptr, tiled.ptr + tail * 512, full.ptr + offset * 512), "Tiled selection mismatch");
        GPU(cudaMemset(reference.ptr, 0, n * columns * sizeof(float)));
        scoreGroups<<<dim3((columns + 7) / 8, n), 256>>>(base.ptr, q.ptr, w.ptr, c, reference.ptr, columns);
        GPU(cudaDeviceSynchronize());
    }
    for (int start : {2043, 2044, 2045, 2046, 2055}) {
        int offset = start - base[0];
        GPU(cudaMemset(actual.ptr, 0, 8 * columns * sizeof(float)));
        checkScoreTiles<<<dim3(1 + HistoryTiles, 8), 128>>>(
            start, q.ptr + offset * 2048, w.ptr + offset * 16, keys.ptr, actual.ptr, columns);
        GPU(cudaDeviceSynchronize());
        require(std::equal(actual.ptr, actual.ptr + 8 * columns, reference.ptr + offset * columns),
                "Fused score ownership changed across the sparse boundary");
    }
    constexpr int stride = 2348;
    Buffer<int> pos(1), chosen(512);
    Buffer<float> scores(stride);
    pos[0] = 4 * (stride - 1) + 1;
    for (int i = 0; i < stride; ++i)
        scores[i] = float(i);
    launchSelect(nullptr, 1, pos.ptr, scores.ptr, stride, chosen.ptr);
    GPU(cudaDeviceSynchronize());
    for (int i = 0; i < 511; ++i)
        require(chosen[i] == stride - 2 - i, "Prior group rank");
    require(chosen[511] == stride - 1, "Missing own group");
    for (int groups : {512, 1024, 1025}) {
        pos[0] = 4 * groups;
        std::fill_n(scores.ptr, stride, 1.f);
        launchSelect(nullptr, 1, pos.ptr, scores.ptr, stride, chosen.ptr);
        GPU(cudaDeviceSynchronize());
        for (int i = 0; i < 511; ++i)
            require(chosen[i] == i, "Group score ties changed order");
        require(chosen[511] == groups, "Missing own group at sort boundary");
    }
}
void checkIndexFilter() {
    constexpr int n = 97, stride = 3171;
    Buffer<B> q(n * 2048), w(n * 16), keys(stride * 128);
    Buffer<float> scores(n * stride);
    Buffer<int> pos(1), expected(n * 512), actual(n * 512);
    Buffer<unsigned> mx(1);
    Buffer<GroupList> list(n);
    pos[0] = stride * 4 - n;
    mx[0] = 0;
    std::mt19937 gen(447);
    for (auto buf : {std::make_pair(q.ptr, n * 2048), std::make_pair(w.ptr, n * 16),
                     std::make_pair(keys.ptr, stride * 128)})
        for (int i = 0; i < buf.second; ++i)
            buf.first[i] = encodeB((int(gen() % 2047) - 1023) / 333.f);
    // Equal scores force the full scan. Duplicate keys check stable order
    // on the compact path, including all four positions in a group.
    std::fill_n(w.ptr, 16, B(0));
    std::fill_n(w.ptr + 16, 16, encodeB(-1.f));
    for (int j = 1; j < stride; j += 2)
        std::copy_n(keys.ptr + (j - 1) * 128, 128, keys.ptr + j * 128);
    Cache c{};
    c.groups = keys.ptr;
    scoreGroups<<<dim3((stride + 7) / 8, n), 256>>>(pos.ptr, q.ptr, w.ptr, c, scores.ptr, stride);
    launchSelect(nullptr, n, pos.ptr, scores.ptr, stride, expected.ptr);
    launchNorm(nullptr, keys.ptr, stride, mx.ptr);
    indexMma<<<dim3((stride + 63) / 64, (n + 31) / 32), 128>>>(pos.ptr, q.ptr, w.ptr, keys.ptr, scores.ptr, n,
                                                               stride);
    launchFilter(nullptr, n, pos.ptr, q.ptr, w.ptr, scores.ptr, stride, mx.ptr, list.ptr);
    scoreGroupTile<8, true>
        <<<dim3(16, n), 256>>>(pos.ptr, q.ptr, w.ptr, keys.ptr, scores.ptr, stride, list.ptr);
    launchSelect(nullptr, n, pos.ptr, scores.ptr, stride, actual.ptr, nullptr, list.ptr);
    GPU(cudaDeviceSynchronize());
    require(list[0].count == pos[0] / 4 && list[2].count <= 1024, "Index filter path not exercised");
    require(std::equal(expected.ptr, expected.ptr + n * 512, actual.ptr), "Index selection order changed");
    for (int j = 0; j < 511; ++j)
        require(actual[j] == j, "Unstable tied index scores");
}
} // namespace

void testIndex() {
    checkLongSelection();
    checkIndexAnchors();
    checkGroups();
    checkIndexFilter();
}
