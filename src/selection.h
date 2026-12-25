#pragma once
#include "cache.cuh"

namespace hy {
struct GroupList {
    int id[1024], count;
};
void launchNorm(cudaStream_t stream, const B *keys, int count, unsigned *maximum);
void launchFilter(cudaStream_t stream, int n, const int *base, const B *q, const B *weights,
                  const float *scores, int stride, const unsigned *maximum, GroupList *lists);
void launchSelect(cudaStream_t stream, int n, const int *base, const float *scores, int stride, int *chosen,
                  const Placement *rows = nullptr, const GroupList *list = nullptr);
} // namespace hy
