#include "attention_launch.cuh"
#include "flash_sm75.cuh"
#include "prefill.cuh"

namespace hy {
bool initSliding(int device, int heads) {
    if (heads == 32)
        return prepareSliding<32>(device);
    return heads == 16 ? prepareSliding<16>(device) : prepareSliding<64>(device);
}
void launchSliding(cudaStream_t stream, Cache c, const int *base, int n, B *q, const B *kva, const B *kv,
                   B *keys, const B *gate, const float *sink, B *att, bool pair, B *work, int heads,
                   bool compactPe) {
    if (!c.image)
        rotateSlidingFast<<<n, 256, 0, stream>>>(c, base, q, kva, keys, heads, compactPe ? 64 : 576,
                                                 compactPe ? 0 : 512);
    else if (compactPe) {
        // Vision M-RoPE with compact PE input: pass kva as 64-wide PE.
        rotateSlidingFast<<<n, 256, 0, stream>>>(c, base, q, kva, keys, heads, 64, 0);
    } else
        rotateSliding<<<dim3(heads / 4, n), 256, 0, stream>>>(c, base, q, kva, keys);
    if (work && n >= 32) {
        // SM75 unified FlashAttention-2 replaces packSliding + legacy8 fallback + tiledAttention.
        if (heads == 16)
            fa75::launchFlashSm75<0, 16, 16, 64>(stream, base, c, q, gate, sink, n, att, kv, keys, 16, 0);
        else if (heads == 32)
            fa75::launchFlashSm75<0, 32, 32, 64>(stream, base, c, q, gate, sink, n, att, kv, keys, 32, 0);
        else
            fa75::launchFlashSm75<0, 64, 64, 64>(stream, base, c, q, gate, sink, n, att, kv, keys, 64, 0);
    } else if (heads == 16)
        slidingTiles<16>(stream, c, base, n, q, kv, keys, gate, sink, att, pair, work);
    else if (heads == 32)
        slidingTiles<32>(stream, c, base, n, q, kv, keys, gate, sink, att, pair, work);
    else
        slidingTiles<64>(stream, c, base, n, q, kv, keys, gate, sink, att, pair, work);
    int threads = heads == 16 ? 128 : 256;
    dim3 grid(heads * 448 / (8 * threads), std::min(n, c.capacity));
    commitSliding<<<grid, threads, 0, stream>>>(c, base, kv, keys, n);
}
size_t sparseBlocksBytes(int n, int maxGroups) {
    return fa75::sparseWorkBytes(n, maxGroups);
}
void launchBuildSparseBlocks(cudaStream_t stream, const int *base, const int *chosen, int n,
                             int maxGroups, void *work) {
    int *blockCount = nullptr;
    uint16_t *blockGroups = nullptr;
    uint32_t *blockMask = nullptr;
    fa75::sparseWorkPtrs(work, n, maxGroups, blockCount, blockGroups, blockMask);
    fa75::buildSparseBlocks<<<(n + 31) / 32, 256, 0, stream>>>(base, chosen, n, maxGroups, blockCount,
                                                               blockGroups, blockMask);
}
void launchGlobalFlash(cudaStream_t stream, const int *base, Cache c, const B *q, const B *gate,
                       const float *sink, int n, B *att, const B *kvChunk, const B *peChunk,
                       int headOffset, bool interleave8, bool sparse, int maxGroups,
                       const void *sparseWork, bool localGate, bool localOut, bool halfKv) {
    int *blockCount = nullptr;
    uint16_t *blockGroups = nullptr;
    uint32_t *blockMask = nullptr;
    if (sparse)
        fa75::sparseWorkPtrs(const_cast<void *>(sparseWork), n, maxGroups, blockCount, blockGroups, blockMask);
    auto dispatch = [&](auto halfTag) {
        constexpr bool Half = decltype(halfTag)::value;
        if (sparse) {
            if (localGate && localOut)
                fa75::launchFlashSparseBr32<16, 32, 16, 16, Half>(stream, base, q, gate, sink, n, att, kvChunk,
                                                                  peChunk, 16, headOffset, interleave8,
                                                                  blockCount, blockGroups, blockMask, maxGroups);
            else if (localGate)
                fa75::launchFlashSparseBr32<16, 32, 32, 16, Half>(stream, base, q, gate, sink, n, att, kvChunk,
                                                                  peChunk, 16, headOffset, interleave8,
                                                                  blockCount, blockGroups, blockMask, maxGroups);
            else if (localOut)
                fa75::launchFlashSparseBr32<16, 32, 16, 32, Half>(stream, base, q, gate, sink, n, att, kvChunk,
                                                                  peChunk, 16, headOffset, interleave8,
                                                                  blockCount, blockGroups, blockMask, maxGroups);
            else
                fa75::launchFlashSparseBr32<16, 32, 32, 32, Half>(stream, base, q, gate, sink, n, att, kvChunk,
                                                                  peChunk, 16, headOffset, interleave8,
                                                                  blockCount, blockGroups, blockMask, maxGroups);
        } else {
            if (localGate && localOut)
                fa75::launchFlashSm75<1, 16, 32, 16, 16, Half>(stream, base, c, q, gate, sink, n, att, kvChunk,
                                                               peChunk, 16, headOffset, interleave8);
            else if (localGate)
                fa75::launchFlashSm75<1, 16, 32, 32, 16, Half>(stream, base, c, q, gate, sink, n, att, kvChunk,
                                                               peChunk, 16, headOffset, interleave8);
            else if (localOut)
                fa75::launchFlashSm75<1, 16, 32, 16, 32, Half>(stream, base, c, q, gate, sink, n, att, kvChunk,
                                                               peChunk, 16, headOffset, interleave8);
            else
                fa75::launchFlashSm75<1, 16, 32, 32, 32, Half>(stream, base, c, q, gate, sink, n, att, kvChunk,
                                                               peChunk, 16, headOffset, interleave8);
        }
    };
    if (halfKv)
        dispatch(std::true_type{});
    else
        dispatch(std::false_type{});
}
void launchCollectActiveGroups(cudaStream_t stream, const int *base, const int *chosen, int n,
                               int maxGroups, int *groupToCompact, int *activeGroups, int *numActiveOut) {
    GPU(cudaMemsetAsync(groupToCompact, 0, size_t(maxGroups) * sizeof(int), stream));
    int blocks = std::min<int>((n * 512 + 255) / 256, 2048);
    if (blocks > 0)
        fa75::markActiveGroups<<<blocks, 256, 0, stream>>>(base, chosen, n, maxGroups, groupToCompact);
    fa75::compactActiveGroups<<<1, 256, 0, stream>>>(maxGroups, groupToCompact, activeGroups, numActiveOut);
}
void launchGatherCompactKvPe(cudaStream_t stream, const int *segOrigGroups, int segCnt, int length,
                             Cache cache, int high, B *compactLatent, B *compactPe) {
    if (segCnt > 0)
        fa75::gatherCompactKvPe<<<std::min(segCnt, 96), 256, 0, stream>>>(
            segOrigGroups, segCnt, length, cache, high, compactLatent, compactPe);
}
void launchBuildSparseBlocksSeg(cudaStream_t stream, const int *base, const int *chosen, int n,
                                int maxGroups, const int *groupToCompact, int segStart, int segCnt,
                                void *work) {
    int *blockCount = nullptr;
    uint16_t *blockGroups = nullptr;
    uint32_t *blockMask = nullptr;
    fa75::sparseWorkPtrs(work, n, segCnt, blockCount, blockGroups, blockMask);
    fa75::buildSparseBlocksSeg<<<(n + 31) / 32, 256, 0, stream>>>(
        base, chosen, n, maxGroups, groupToCompact, segStart, segCnt, blockCount, blockGroups, blockMask);
}
void launchGlobalFlashSeg(cudaStream_t stream, const int *base, const B *q, const B *gate,
                          const float *sink, int n, B *att, const B *kvChunk, const B *peChunk,
                          int headOffset, bool interleave8, int segCnt, int segTokens,
                          const int *segOrigGroups, const void *sparseWork,
                          float *stateAcc, float2 *stateMS, bool isFirst, bool isLast,
                          bool localGate, bool localOut, bool halfKv, bool localQuery, int kvHeads) {
    int *blockCount = nullptr;
    uint16_t *blockGroups = nullptr;
    uint32_t *blockMask = nullptr;
    fa75::sparseWorkPtrs(const_cast<void *>(sparseWork), n, segCnt, blockCount, blockGroups, blockMask);
    auto dispatch = [&](auto halfTag) {
        constexpr bool Half = decltype(halfTag)::value;
        if (kvHeads == 8 && !interleave8)
            fa75::launchFlashSparseBr32Seg<8, 8, 8, 8, Half>(
                stream, base, q, gate, sink, n, att, kvChunk, peChunk, 8, headOffset, false,
                blockCount, blockGroups, blockMask, segCnt, segTokens, segOrigGroups, stateAcc, stateMS,
                isFirst, isLast, true);
        else if (localGate && localOut)
            fa75::launchFlashSparseBr32Seg<16, 32, 16, 16, Half>(
                stream, base, q, gate, sink, n, att, kvChunk, peChunk, kvHeads, headOffset, interleave8,
                blockCount, blockGroups, blockMask, segCnt, segTokens, segOrigGroups, stateAcc, stateMS,
                isFirst, isLast, localQuery);
        else if (localGate)
            fa75::launchFlashSparseBr32Seg<16, 32, 32, 16, Half>(
                stream, base, q, gate, sink, n, att, kvChunk, peChunk, kvHeads, headOffset, interleave8,
                blockCount, blockGroups, blockMask, segCnt, segTokens, segOrigGroups, stateAcc, stateMS,
                isFirst, isLast, localQuery);
        else if (localOut)
            fa75::launchFlashSparseBr32Seg<16, 32, 16, 32, Half>(
                stream, base, q, gate, sink, n, att, kvChunk, peChunk, kvHeads, headOffset, interleave8,
                blockCount, blockGroups, blockMask, segCnt, segTokens, segOrigGroups, stateAcc, stateMS,
                isFirst, isLast, localQuery);
        else
            fa75::launchFlashSparseBr32Seg<16, 32, 32, 32, Half>(
                stream, base, q, gate, sink, n, att, kvChunk, peChunk, kvHeads, headOffset, interleave8,
                blockCount, blockGroups, blockMask, segCnt, segTokens, segOrigGroups, stateAcc, stateMS,
                isFirst, isLast, localQuery);
    };
    if (halfKv)
        dispatch(std::true_type{});
    else
        dispatch(std::false_type{});
}
void launchTiled(cudaStream_t stream, Cache c, const int *base, int heads, bool small, int n, B *q,
                 const B *gate, const float *sink, B *att, float *scores, bool window) {
    dim3 grid(heads, (n + 15) / 16);
    if (heads == 16)
        tiledAttention<16, 528><<<grid, 256, 0, stream>>>(base, c, q, gate, sink, n, att, scores);
    else if (heads == 64)
        tiledAttention<64, 528><<<grid, 256, 0, stream>>>(base, c, q, gate, sink, n, att, scores);
    else if (window)
        tiledAttention<32, 528, false, false, false, true><<<grid, 256, 0, stream>>>(
            base, c, q, gate, sink, n, att, scores);
    else if (small)
        tiledAttention<32, 528><<<grid, 256, 0, stream>>>(base, c, q, gate, sink, n, att, scores);
    else
        tiledAttention<32, 2048><<<grid, 256, 0, stream>>>(base, c, q, gate, sink, n, att, scores);
}
} // namespace hy
