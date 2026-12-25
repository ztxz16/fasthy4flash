#include "attention_launch.cuh"
#include "indexer.cuh"

namespace hy {
void selectIndex(cudaStream_t stream, Cache c, const int *base, int n, int past, bool fast, const B *queries,
                 const B *weights, float *scores, int groups, B *scratch, int *chosen) {
    GroupList *lists = nullptr;
    if (n >= 32 && fast)
        lists = scorePrefill(stream, base, n, past, queries, weights, c.groups, scores, groups, scratch);
    else
        scoreGroups<<<dim3((groups + 7) / 8, n), 256, 0, stream>>>(base, queries, weights, c, scores, groups);
    launchSelect(stream, n, base, scores, groups, chosen, c.rows, lists);
}
} // namespace hy
