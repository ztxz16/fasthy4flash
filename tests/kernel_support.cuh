#pragma once
#include "primitives.cuh"
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
using namespace hy;
namespace {
template <class T> struct Buffer {
    T *ptr = nullptr;
    explicit Buffer(size_t n) { GPU(cudaMallocManaged(&ptr, n * sizeof(T))); }
    ~Buffer() { cudaFree(ptr); }
    T &operator[](size_t i) { return ptr[i]; }
};
inline float readB(B bits) {
    return __bfloat162float(__ushort_as_bfloat16(bits));
}
inline B encodeB(float v) {
    return __bfloat16_as_ushort(__float2bfloat16(v));
}
} // namespace
