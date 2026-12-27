#include "attention_launch.cuh"
#include "prefill.cuh"

namespace hy {
bool initSliding(int device) {
    return prepareSliding(device);
}
void launchSliding(cudaStream_t stream, Cache c, const int *base, int n, B *q, const B *kva, const B *kv,
                   B *keys, const B *gate, const float *sink, B *att, bool pair, B *work) {
    rotateSliding<<<dim3(16, n), 256, 0, stream>>>(c, base, q, kva, keys);
    slidingTiles(stream, c, base, n, q, kv, keys, gate, sink, att, pair, work);
    commitSliding<<<dim3(14, std::min(n, c.capacity)), 256, 0, stream>>>(c, base, kv, keys, n);
}
void launchTiled(cudaStream_t stream, Cache c, const int *base, int heads, bool small, int n, B *q,
                 const B *gate, const float *sink, B *att, float *scores) {
    dim3 grid(heads, (n + 15) / 16);
    if (heads == 64)
        tiledAttention<64, 528><<<grid, 256, 0, stream>>>(base, c, q, gate, sink, n, att, scores);
    else if (small)
        tiledAttention<32, 528><<<grid, 256, 0, stream>>>(base, c, q, gate, sink, n, att, scores);
    else
        tiledAttention<32, 2048><<<grid, 256, 0, stream>>>(base, c, q, gate, sink, n, att, scores);
}
} // namespace hy
