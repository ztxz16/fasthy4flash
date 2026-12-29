#pragma once
#include "device.cuh"
#include "quant_blocks.h"
#include <algorithm>
#include <atomic>
#include <cuda/atomic>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>
#include <fastllm_runtime/file.h>
namespace hy {
// NumPy PCG64(seed + 10007 * layer_id), compressed vocabulary of 92620.
// These constants are part of the released tokenizer/checkpoint contract.
inline void gather(const Memory &mem, int layer, const int *ids, B *out, bool bigram = true,
                   int firstHead = 0, int endHead = 16) {
    static constexpr uint64_t factors[4][3] = {{81853575799317, 39690085502883, 24229915018165},
                                               {19457948045719, 44729556510419, 84779352922315},
                                               {72974230057307, 21530602121221, 55998057243097},
                                               {29128509562787, 16745155128523, 22474588302733}};
    uint64_t hash = 0;
    for (int i = 0; i < 3; ++i) {
        int id = ids[-i];
        int key = mem.lookup[id < 120818 ? id : 120002];
        hash ^= uint64_t(key) * factors[layer / 10][i];
        if (i == 0 || (i == 1 && !bigram))
            continue;
        for (int j = 0; j < 8; ++j) {
            int h = (i - 1) * 8 + j;
            if (h < firstHead || h >= endHead)
                continue;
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
// Only the first table is needed at layer 1. Read the others while
// previous layers run. The host MoE team remains independent: its CUDA
// callbacks must never wait on disk. The pinned destinations are disjoint.
class EngramReader {
    std::vector<int> order;
    struct Source { int bigram, trigram; };
    std::vector<Source> source;
    std::mutex mutex;
    std::condition_variable start, done;
    std::vector<std::thread> workers;
    std::exception_ptr failure;
    unsigned epoch = 0;
    bool stop = false;
    int remaining[4]{};
    int *published = nullptr;
    std::atomic<int> cursor[4]{};
    const Model *model = nullptr;
    const int *ids = nullptr;
    B *output = nullptr;
    int rows = 0;

    // Use the full token IDs, not hashes. Equal IDs imply identical
    // lookups even when different layers compress their vocabulary differently.
    void plan() {
        for (int i = 0; i < rows; ++i)
            order[i] = i;
        std::sort(order.begin(), order.begin() + rows, [&](int a, int b) {
            for (int j = 0; j < 3; ++j)
                if (ids[a - j] != ids[b - j])
                    return ids[a - j] < ids[b - j];
            return a < b;
        });
        int two = order[0], three = two;
        for (int j = 0; j < rows; ++j) {
            int i = order[j];
            if (ids[i] != ids[two] || ids[i - 1] != ids[two - 1])
                two = three = i;
            else if (ids[i - 2] != ids[three - 2])
                three = i;
            source[i] = {two, three};
        }
    }
    void work() {
        std::unique_lock lock(mutex);
        for (unsigned seen = 0;;) {
            start.wait(lock, [&] { return stop || seen != epoch; });
            if (stop)
                return;
            seen = epoch;
            for (int j = 0; j < 4; ++j) {
                lock.unlock();
                int layer = j * 10 + 1;
                try {
                    for (;;) {
                        int i = cursor[j].fetch_add(1, std::memory_order_relaxed);
                        if (rows <= 8) {
                            if (i >= rows * 16)
                                break;
                            int h = i % 16, t = i / 16;
                            gather(model->layers[layer].mem, layer, ids + t,
                                   output + (j * rows + t) * Width, true, h, h + 1);
                            continue;
                        }
                        if (i >= rows)
                            break;
                        auto src = source[i];
                        if (src.bigram == i || src.trigram == i)
                            gather(model->layers[layer].mem, layer, ids + i, output + (j * rows + i) * Width,
                                   src.bigram == i);
                    }
                } catch (...) {
                    std::lock_guard guard(mutex);
                    if (!failure)
                        failure = std::current_exception();
                }
                lock.lock();
                if (!--remaining[j]) {
                    // A captured consumer must always be released. On error
                    // it sees finite data and the caller discards the step.
                    if (published) {
                        if (failure)
                            std::memset(output + j * rows * Width, 0, rows * Width * sizeof(B));
                        cuda::atomic_ref<int, cuda::thread_scope_system>(published[j])
                            .store(1, cuda::memory_order_release);
                    }
                    done.notify_all();
                }
            }
        }
    }
    void finish() {
        {
            std::lock_guard lock(mutex);
            stop = true;
        }
        start.notify_all();
        for (auto &t : workers)
            t.join();
    }

  public:
    EngramReader(int threads, int chunk) : order(chunk), source(chunk) {
        try {
            for (int i = 0; i < threads; ++i)
                workers.emplace_back([this] { work(); });
        } catch (...) {
            finish();
            throw;
        }
    }
    ~EngramReader() { finish(); }
    void begin(const Model &m, const int *tokens, int count, B *dst, int *ready = nullptr) {
        std::lock_guard lock(mutex);
        model = &m;
        ids = tokens;
        output = dst;
        rows = count;
        published = ready;
        if (published) {
            require(rows <= 8, "Only decode rows can publish Engram tables");
            for (int j = 0; j < 4; ++j)
                cuda::atomic_ref<int, cuda::thread_scope_system>(published[j])
                    .store(0, cuda::memory_order_relaxed);
        }
        if (rows > 8)
            plan();
        failure = nullptr;
        for (auto &left : remaining)
            left = workers.size();
        for (auto &ticket : cursor)
            ticket.store(0, std::memory_order_relaxed);
        ++epoch;
        start.notify_all();
    }
    void drain() {
        std::unique_lock lock(mutex);
        done.wait(lock, [&] { return !remaining[3]; });
    }
    void wait(int j) {
        {
            std::unique_lock lock(mutex);
            done.wait(lock, [&] { return !remaining[j]; });
            if (failure)
                std::rethrow_exception(failure);
        }
        if (rows <= 8)
            return;
        B *table = output + j * rows * Width;
        for (int i = 0; i < rows; ++i) {
            auto src = source[i];
            auto copy = [&](int first, int offset) {
                if (i != first)
                    std::memcpy(table + i * Width + offset, table + first * Width + offset,
                                Width / 2 * sizeof(B));
            };
            copy(src.bigram, 0);
            copy(src.trigram, Width / 2);
        }
    }
};

// One system acquire per table. The following kernel reads its disjoint
// pinned rows only after the last disk worker has published them.
__global__ void waitEngram(int *ready) {
    cuda::atomic_ref<int, cuda::thread_scope_system> signal(*ready);
    while (!signal.load(cuda::memory_order_acquire))
        __nanosleep(100);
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
