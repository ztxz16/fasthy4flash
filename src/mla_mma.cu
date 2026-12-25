#include "attention_launch.cuh"
#include "mla_mma.cuh"

namespace hy {
void initNativeMla() {
    GPU(cudaFuncSetAttribute(mlaMma, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(MlaTile)));
}
void launchMla(cudaStream_t stream, Cache c, const int *base, const int *chosen, int n, const B *absorbed,
               const B *q, B *latent, float *lse, float *split) {
    // Keep the softmax partition and merge order independent of the
    // number of draft rows. Longer prefills still size splits by occupancy.
    int count = n <= MaxVerifyRows ? MlaDecodeSplits : mlaSplits(n);
    mlaMma<<<dim3(count, n), 256, sizeof(MlaTile), stream>>>(c, base, chosen, absorbed, q, latent, lse, split);
    if (count > 1)
        mlaMerge<<<dim3(32, n), 256, 0, stream>>>(base, c.rows, count, split, latent, lse);
}
} // namespace hy
