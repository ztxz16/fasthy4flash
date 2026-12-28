#pragma once
#include "cache.cuh"

namespace hy {
inline constexpr int MaxVerifyRows = 8;
inline constexpr int MlaDecodeSplits = 64;
bool initSliding(int device, int heads = 64);
void launchSliding(cudaStream_t stream, Cache c, const int *base, int n, B *q, const B *kva, const B *kv,
                   B *keys, const B *gate, const float *sink, B *att, bool pair, B *work, int heads = 64);
void launchTiled(cudaStream_t stream, Cache c, const int *base, int heads, bool small, int n, B *q,
                 const B *gate, const float *sink, B *att, float *scores, bool window = false);
struct NativeMla {
    using Kernel = void (*)(Cache, const int *, const int *, const B *, const B *, B *, float *, float *, const int *);
    Kernel kernel;
    int bytes;
    Kernel packed = nullptr;
};
NativeMla initNativeMla(int device, bool fp8);
void launchMla(cudaStream_t stream, Cache c, const int *base, const int *chosen, int n, const B *absorbed,
               const B *q, B *latent, float *lse, float *split, NativeMla plan, B *work, int history,
               PeerRows owners = {}, const float *sink = nullptr);
void selectIndex(cudaStream_t stream, Cache c, const int *base, int n, int past, bool fast, const B *queries,
                 const B *weights, float *scores, int groups, B *scratch, int *chosen);
} // namespace hy
