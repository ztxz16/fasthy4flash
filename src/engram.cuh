#pragma once
#include "device.cuh"
#include "quant_blocks.h"
#include <cstring>
#include <fastllm_runtime/file.h>
namespace hy {
// NumPy PCG64(seed + 10007 * layer_id), compressed vocabulary of 92620.
// These constants are part of the released tokenizer/checkpoint contract.
inline void gather(const Memory &mem, int layer, const int *ids, B *out) {
    static constexpr uint64_t factors[4][3] = {{81853575799317, 39690085502883, 24229915018165},
                                               {19457948045719, 44729556510419, 84779352922315},
                                               {72974230057307, 21530602121221, 55998057243097},
                                               {29128509562787, 16745155128523, 22474588302733}};
    uint64_t hash = 0;
    for (int i = 0; i < 3; ++i) {
        int id = ids[-i];
        int key = mem.lookup[id < 120818 ? id : 120002];
        hash ^= uint64_t(key) * factors[layer / 10][i];
        if (i == 0)
            continue;
        for (int j = 0; j < 8; ++j) {
            int h = (i - 1) * 8 + j;
            size_t row = mem.offset[h] + hash % mem.sizes[h];
            if (mem.rowBytes) {
                alignas(16) Byte buffer[96 * sizeof(float)];
                const Byte *p;
                if (mem.mode == Engram::Disk) {
                    require(
                        flrt::io::readExact(mem.fd, buffer, mem.rowBytes, mem.fileOffset + row * mem.rowBytes),
                        "Cannot read GGUF Engram vector");
                    p = buffer;
                } else
                    p = mem.encoded + row * mem.rowBytes;
                float scale = 1;
                if (mem.rowScale || mem.scaleFd >= 0) {
                    B factor;
                    if (mem.rowScale)
                        factor = mem.rowScale[row];
                    else
                        require(flrt::io::readExact(mem.scaleFd, &factor, sizeof(B),
                                                    mem.scaleOffset + row * sizeof(B)),
                                "Cannot read GGUF Engram scale");
                    uint32_t bits = uint32_t(factor) << 16;
                    std::memcpy(&scale, &bits, 4);
                }
                for (int k = 0; k < 96; ++k) {
                    float value =
                        (mem.tableType == 43 ? gg::e4m3(p[k]) : gg::element(p, mem.tableType, k)) * scale;
                    uint32_t bits;
                    std::memcpy(&bits, &value, 4);
                    out[h * 96 + k] = B((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
                }
            } else if (mem.mode == Engram::Cuda) {
                auto idx = static_cast<uint32_t>(row);
                std::memcpy(out + 2 * h, &idx, sizeof(idx));
            } else if (mem.mode == Engram::Disk) {
                constexpr size_t bytes = 96 * sizeof(B);
                require(flrt::io::readExact(mem.fd, out + 96 * h, bytes, mem.fileOffset + row * bytes),
                        "Cannot read Engram vector");
            } else
                std::memcpy(out + 96 * h, mem.embedding + row * 96, 96 * sizeof(B));
        }
    }
}
__global__ void memoryNorm(Memory mem, const B *table, B *out) {
    int t = threadIdx.x, p = blockIdx.y * Width + blockIdx.x * 96 + t;
    int source = p;
    if (mem.mode == Engram::Cuda) {
        int row = reinterpret_cast<const uint32_t *>(table + blockIdx.y * Width)[blockIdx.x];
        table = mem.embedding + size_t(row) * 96;
        source = t;
    }
    float a = t < 96 ? f(table[source]) : 0;
    float scale = roundB(fmaxf(reduce<true>(fabsf(a)), 1e-12f) / 448.f);
    float y = roundB(float(__nv_fp8_e4m3(roundB(a / scale))) * scale);
    y = roundB(a + roundB(y - a));
    float inv = rsqrtf(reduce(y * y) / 96 + 1e-5f);
    if (t < 96)
        out[p] = b(roundB(y * inv) * f(mem.norm[blockIdx.x][t]));
}
__global__ void memoryGates(Memory mem, const B *projs, int n, B *streams, float *gates) {
    int h = blockIdx.x, t = threadIdx.x;
    auto q = streams + (blockIdx.y * 4 + h) * Hidden;
    auto k = projs + (h * n + blockIdx.y) * Hidden;
    float sq = 0, sk = 0, x[4], y[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = t + j * 768;
        x[j] = f(q[i]);
        y[j] = roundB(f(k[i]) + f(mem.bias[h][i]));
        sq += x[j] * x[j];
        sk += y[j] * y[j];
    }
    float rq = rsqrtf(reduce(sq) / Hidden + 1e-5f);
    float rk = rsqrtf(reduce(sk) / Hidden + 1e-5f);
    float v = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = t + j * 768;
        float a = roundB(roundB(x[j] * rq) * f(mem.qn[h][i]));
        float z = roundB(roundB(y[j] * rk) * f(mem.kn[h][i]));
        v += roundB(a * z);
    }
    v = roundB(roundB(reduce(v)) * rsqrtf(float(Hidden)));
    if (!t)
        gates[blockIdx.y * 4 + h] = roundB(sig(copysignf(roundB(sqrtf(fmaxf(fabsf(v), 1e-6f))), v)));
}
__global__ void memoryAdd(Memory mem, const B *value, B *streams, const float *gates, const int *ids) {
    if (ids[blockIdx.x] == 120120 || ids[blockIdx.x] == 120002)
        return;
    int t = threadIdx.x;
    float sum = 0, v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = t + j * 768;
        v[j] = roundB(f(value[blockIdx.x * Hidden + i]) + f(mem.bias[4][i]));
        sum += v[j] * v[j];
    }
    float r = rsqrtf(reduce(sum) / Hidden + 1e-5f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = t + j * 768;
        float a = roundB(roundB(v[j] * r) * f(mem.gamma[i]));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int pos = (blockIdx.x * 4 + k) * Hidden + i;
            float u = roundB(roundB(a * gates[blockIdx.x * 4 + k]) + roundB(a * f(mem.branch[k][i])));
            streams[pos] = b(f(streams[pos]) + u);
        }
    }
}
} // namespace hy
