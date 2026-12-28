#include "attention_launch.cuh"
#include "prefill.cuh"

namespace hy {
bool initSliding(int device, int heads) {
    if (heads == 32)
        return prepareSliding<32>(device);
    return heads == 16 ? prepareSliding<16>(device) : prepareSliding<64>(device);
}
void launchSliding(cudaStream_t stream, Cache c, const int *base, int n, B *q, const B *kva, const B *kv,
                   B *keys, const B *gate, const float *sink, B *att, bool pair, B *work, int heads) {
    rotateSliding<<<dim3(heads / 4, n), 256, 0, stream>>>(c, base, q, kva, keys);
    if (heads == 16)
        slidingTiles<16>(stream, c, base, n, q, kv, keys, gate, sink, att, pair, work);
    else if (heads == 32)
        slidingTiles<32>(stream, c, base, n, q, kv, keys, gate, sink, att, pair, work);
    else
        slidingTiles<64>(stream, c, base, n, q, kv, keys, gate, sink, att, pair, work);
    int threads = heads == 16 ? 128 : 256;
    dim3 grid(heads * 448 / (8 * threads), std::min(n, c.capacity));
    commitSliding<<<grid, threads, 0, stream>>>(c, base, kv, keys, n);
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
