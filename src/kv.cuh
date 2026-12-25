#pragma once
#include "primitives.cuh"
namespace hy {
// The optional KV encodings share a BF16 scale per group of 32. A head
// contains 192 key + 256 value elements, then 14 scales and alignment.
__host__ __device__ inline int kvUnits(int bits) {
    return bits == 16 ? 448 : bits == 8 ? 240 : 128;
}
// Cache strides use per-head units. A latent row is one shared 512-vector
// across 32 heads. Draft providers retain their own expanded KV projection.
inline int cacheUnits(const Options &o, int heads, bool draft) {
    if (draft)
        return 448;
    return heads == 32 && o.mla != Mla::Off ? 512 / 32 : kvUnits(o.kvBits);
}
__device__ inline unsigned code4(float x) {
    // E2M1 nearest, ties to even. Magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6.
    float a = fabsf(x);
    unsigned m = (a > .25f) + (a >= .75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.f);
    return m | (x < 0 ? 8 : 0);
}
__device__ inline float value4(unsigned x) {
    float v = float((0x0c08060403020100ull >> (8 * (x & 7))) & 255) * .5f;
    return (x & 8) ? -v : v;
}
__device__ inline void quantStore(B *dst, int units, int t, Vec v) {
    bool fp8 = units == 240;
    float a = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        a = fmaxf(a, fabsf(f(v.x[j])));
    unsigned mask = __activemask();
    a = fmaxf(a, __shfl_xor_sync(mask, a, 1));
    a = fmaxf(a, __shfl_xor_sync(mask, a, 2));
    float scale = roundB(fmaxf(a, 1e-20f) / (fp8 ? 448.f : 6.f));
    if (!(t % 4))
        dst[units - 16 + t / 4] = b(scale);
    if (fp8) {
        unsigned long long data = 0;
#pragma unroll
        for (int j = 0; j < 8; j++)
            data |= static_cast<unsigned long long>(__nv_fp8_e4m3(f(v.x[j]) / scale).__x) << (8 * j);
        reinterpret_cast<unsigned long long *>(dst)[t] = data;
    } else {
        unsigned data = 0;
#pragma unroll
        for (int j = 0; j < 8; j++)
            data |= code4(f(v.x[j]) / scale) << (4 * j);
        reinterpret_cast<unsigned *>(dst)[t] = data;
    }
}
__device__ inline Vec quantLoad(const B *src, int units, int t) {
    float scale = f(src[units - 16 + t / 4]);
    Vec value;
    if (units == 240) {
        auto bits = reinterpret_cast<const unsigned long long *>(src)[t];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            value.x[i] = b(f8(Byte(bits >> (8 * i))) * scale);
    } else {
        unsigned bits = reinterpret_cast<const unsigned *>(src)[t];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            value.x[i] = b(value4(bits >> (4 * i)) * scale);
    }
    return value;
}
} // namespace hy
