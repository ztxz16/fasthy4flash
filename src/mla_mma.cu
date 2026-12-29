#include "attention_launch.cuh"
#include "mla_mma.cuh"

namespace hy {
NativeMla initNativeMla(int device, bool fp8) {
    return prepareMla(device, fp8);
}
void launchMla(cudaStream_t stream, Cache c, const int *base, const int *chosen, int n, const B *absorbed,
               const B *q, B *latent, float *lse, float *split, NativeMla plan, B *work, int history,
               PeerRows owners, const float *sink, size_t workBytes) {
    // Keep the softmax partition and merge order independent of the
    // number of draft rows. Longer prefills still size splits by occupancy.
    int count = n <= MaxVerifyRows ? MlaDecodeSplits : mlaSplits(n);
    int *wide = nullptr;
    // Borrow the idle routed output until the first MoE operation.
    int length = n + history;
    size_t elements = (size_t(n) * 32 + length) * 576 + 2 * (n + 1);
    size_t limit = workBytes ? workBytes : size_t(n) * Routes * Width * sizeof(B);
    if (plan.packed && work && n >= 256 && c.units == LatentBF16 && !c.rows && !c.cold && length <= c.hot &&
        elements * sizeof(B) <= limit) {
        B *keys = work + size_t(n) * 32 * 576;
        wide = reinterpret_cast<int *>(keys + length * 576);
        GPU(cudaMemsetAsync(wide, 0, (n + 1) * sizeof(int), stream));
        packMla<true><<<(n * 32 * 72 + 255) / 256, 256, 0, stream>>>(absorbed, q, work, n * 32, wide);
        packMla<false><<<(length * 72 + 255) / 256, 256, 0, stream>>>(c.kv, c.pe, keys, length, wide);
        plan.packed<<<dim3(1, n), 256, plan.bytes, stream>>>(c, base, chosen, work, keys, latent, lse, split, wide);
    }
    if (plan.packed && count == MlaDecodeSplits) {
        if (n == 1 && c.units == LatentBF16)
            mlaVerify<false, 1><<<dim3(count, n, 4), 256, 0, stream>>>(c, base, chosen, absorbed, q, split);
        else {
            auto verify = c.units == LatentFP8 ? mlaVerify<true> : mlaVerify<false>;
            verify<<<dim3(count, n), 256, 0, stream>>>(c, base, chosen, absorbed, q, split);
        }
    } else
        plan.kernel<<<dim3(count, n), 256, plan.bytes, stream>>>(c, base, chosen, absorbed, q, latent, lse, split, wide);
    if (count > 1)
        mlaMerge<<<dim3(32, n), 256, 0, stream>>>(base, c.rows, count, split, latent, lse, owners, sink);
}
} // namespace hy
