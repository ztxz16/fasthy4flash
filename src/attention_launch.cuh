#pragma once
#include "cache.cuh"

namespace hy {
inline constexpr int MaxVerifyRows = 8;
inline constexpr int MlaDecodeSplits = 64;
bool initSliding(int device, int heads = 64);
void launchSliding(cudaStream_t stream, Cache c, const int *base, int n, B *q, const B *kva, const B *kv,
                   B *keys, const B *gate, const float *sink, B *att, bool pair, B *work, int heads = 64,
                   bool compactPe = false);
void launchTiled(cudaStream_t stream, Cache c, const int *base, int heads, bool small, int n, B *q,
                 const B *gate, const float *sink, B *att, float *scores, bool window = false);
constexpr int FlashMaxSparseGroups = 2048;
size_t sparseBlocksBytes(int n, int maxGroups);
void launchBuildSparseBlocks(cudaStream_t stream, const int *base, const int *chosen, int n,
                             int maxGroups, void *work);
void launchGlobalFlash(cudaStream_t stream, const int *base, Cache c, const B *q, const B *gate,
                       const float *sink, int n, B *att, const B *kvChunk, const B *peChunk,
                       int headOffset, bool interleave8, bool sparse, int maxGroups,
                       const void *sparseWork, bool localGate = false, bool localOut = false,
                       bool halfKv = false);
void launchCollectActiveGroups(cudaStream_t stream, const int *base, const int *chosen, int n,
                               int maxGroups, int *groupToCompact, int *activeGroups, int *numActiveOut);
void launchGatherCompactKvPe(cudaStream_t stream, const int *segOrigGroups, int segCnt, int length,
                             Cache cache, int high, B *compactLatent, B *compactPe);
void launchBuildSparseBlocksSeg(cudaStream_t stream, const int *base, const int *chosen, int n,
                                int maxGroups, const int *groupToCompact, int segStart, int segCnt,
                                void *work);
void launchGlobalFlashSeg(cudaStream_t stream, const int *base, const B *q, const B *gate,
                          const float *sink, int n, B *att, const B *kvChunk, const B *peChunk,
                          int headOffset, bool interleave8, int segCnt, int segTokens,
                          const int *segOrigGroups, const void *sparseWork,
                          float *stateAcc, float2 *stateMS, bool isFirst, bool isLast,
                          bool localGate = false, bool localOut = false, bool halfKv = false,
                          bool localQuery = false, int kvHeads = 16);
struct NativeMla {
    using Kernel = void (*)(Cache, const int *, const int *, const B *, const B *, B *, float *, float *, const int *);
    Kernel kernel;
    int bytes;
    Kernel packed = nullptr;
};
NativeMla initNativeMla(int device, bool fp8);
void launchMla(cudaStream_t stream, Cache c, const int *base, const int *chosen, int n, const B *absorbed,
               const B *q, B *latent, float *lse, float *split, NativeMla plan, B *work, int history,
               PeerRows owners = {}, const float *sink = nullptr, size_t workBytes = 0);
void selectTiledIndex(cudaStream_t stream, const int *base, int n, int past, int offset,
                      const B *queries, const B *weights, const B *keys, float *scores, int groups,
                      B *scratch, int *chosen, int scoreRows);
void selectIndex(cudaStream_t stream, Cache c, const int *base, int n, int past, bool fast, const B *queries,
                 const B *weights, float *scores, int groups, B *scratch, int *chosen, int scoreRows);
} // namespace hy
