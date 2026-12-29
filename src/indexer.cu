#include "attention_launch.cuh"
#include "indexer.cuh"

namespace hy {
void selectSharedIndex(cudaStream_t stream, const int *base, int n, int past, int block, const B *q,
                       const B *weights, const B *keys, float *scores, int groups, B *scratch, int *chosen) {
    int probes = (n + block - 1) / block;
    auto scaled = reinterpret_cast<float *>(scratch + size_t(probes) * 2048);
    auto anchors = reinterpret_cast<int *>(scaled + probes * 16);
    packIndexQueries<<<probes, 256, 0, stream>>>(q, weights, scratch, scaled, block);
    dim3 grid(((past + n - 1) / 4 + 63) / 64, (probes + 31) / 32);
    indexMmaSm75<<<grid, 128, 0, stream>>>(base, scratch, weights, keys, scores, probes, groups, 0, scaled, block);
    launchSelect(stream, probes, base, scores, groups, anchors, nullptr, nullptr, 0, block);
    expandIndexAnchors<<<n, 256, 0, stream>>>(base, block, anchors, chosen);
}
void selectTiledIndex(cudaStream_t stream, const int *base, int n, int past, int offset,
                      const B *queries, const B *weights, const B *keys, float *scores, int groups,
                      B *scratch, int *chosen, int scoreRows) {
    auto scaled = reinterpret_cast<float *>(scratch + size_t(n) * 2048);
    packIndexQueries<<<n, 256, 0, stream>>>(queries, weights, scratch, scaled);
    for (int first = 0; first < n; first += scoreRows) {
        int rows = std::min(scoreRows, n - first);
        int last = past + offset + first + rows - 1;
        if (last < 2048)
            continue;
        dim3 grid((last / 4 + 63) / 64, (rows + 31) / 32);
        indexMmaSm75<<<grid, 128, 0, stream>>>(base, scratch + size_t(first) * 2048, weights + first * 16,
                                                keys, scores, rows, groups, offset + first, scaled + first * 16);
        launchSelect(stream, rows, base, scores, groups, chosen + first * 512, nullptr, nullptr, offset + first);
    }
}
void selectIndex(cudaStream_t stream, Cache c, const int *base, int n, int past, bool fast, const B *queries,
                 const B *weights, float *scores, int groups, B *scratch, int *chosen, int scoreRows) {
    int device = 0;
    bool pack = fast && !c.rows && n >= 128 && past >= 4096;
    if (pack)
        GPU(cudaGetDevice(&device));
    if (n > scoreRows || (pack && turingAttention(device))) {
        // Only enabled for non-batched SM75 prefill. Keep the same 32-row
        // MMA tiles, score precision and stable top-k order as the full pass.
        require(fast && !c.rows && scoreRows >= 32, "Invalid MLA score tile");
        selectTiledIndex(stream, base, n, past, 0, queries, weights, c.groups, scores, groups, scratch, chosen,
                         scoreRows);
        return;
    }
    GroupList *lists = nullptr;
    if (n >= 32 && fast)
        lists = scorePrefill(stream, base, n, past, queries, weights, c.groups, scores, groups, scratch);
    else if (n <= MaxVerifyRows && !c.rows && fast)
        scoreGroupTile<4><<<dim3((groups + 31) / 32, n), 256, 0, stream>>>(
            base, queries, weights, c.groups, scores, groups);
    else
        scoreGroups<<<dim3((groups + 7) / 8, n), 256, 0, stream>>>(base, queries, weights, c, scores, groups);
    launchSelect(stream, n, base, scores, groups, chosen, c.rows, lists);
}
} // namespace hy
