#include "attention_launch.cuh"
#include "indexer.cuh"

namespace hy {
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
        auto scaled = reinterpret_cast<float *>(scratch + size_t(n) * 2048);
        packIndexQueries<<<n, 256, 0, stream>>>(queries, weights, scratch, scaled);
        for (int first = 0; first < n; first += scoreRows) {
            int rows = std::min(scoreRows, n - first);
            int last = past + first + rows - 1;
            if (last < 2048)
                continue;
            dim3 grid((last / 4 + 63) / 64, (rows + 31) / 32);
            indexMmaSm75<<<grid, 128, 0, stream>>>(base, scratch + size_t(first) * 2048, weights + first * 16,
                                                    c.groups, scores, rows, groups, first, scaled + first * 16);
            launchSelect(stream, rows, base, scores, groups, chosen + first * 512, nullptr, nullptr, first);
        }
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
