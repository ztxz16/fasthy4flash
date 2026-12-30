#include "host_kernels.h"
#include "quant_blocks.h"
#include <fastllm_runtime/host.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace hy {
namespace {
inline void relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}
struct alignas(64) Signal {
    std::atomic<unsigned> value{0};
};
} // namespace

struct HostTeam::State : host::Work {
    std::vector<std::thread> team;
    std::unique_ptr<Signal[]> done;
    Signal epoch;
    std::condition_variable cv;
    std::mutex mutex;
    std::atomic<int> sleepers{0};
    enum Phase { Populate, Gate, Down, Lookup };
    Phase mode = Populate;
    std::atomic<int> next{0};
    void *context = nullptr;
    void (*work)(void *, int) = nullptr;
    std::exception_ptr failure;
    void distribute() {
        try {
            for (;;) {
                int i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count)
                    break;
                work(context, i);
            }
        } catch (...) {
            next.store(count, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(mutex);
            if (!failure)
                failure = std::current_exception();
        }
    }
    State(int workers, int chunk, Format type, size_t cacheBytes, HostIsa ceiling, Byte *cacheStorage)
        : Work(workers, chunk, type, host::select(ceiling)), done(new Signal[workers]) {
        if (cacheBytes)
            cache = std::make_unique<SsdCache>(cacheBytes, type, cacheStorage);
        try {
            for (int i = 0; i < threads; ++i)
                team.emplace_back([this, i] { loop(i); });
        } catch (...) {
            stop();
            throw;
        }
    }
    void stop() {
        publish(~0u);
        for (auto &t : team)
            t.join();
    }
    ~State() { stop(); }
    void publish(unsigned id) {
        epoch.value.store(id, std::memory_order_seq_cst);
        if (sleepers.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lock(mutex);
            cv.notify_all();
        }
    }
    void plan() {
        batches.clear();
        const bool small = count <= 8 * Routes && format == Format::Int4 && kernels.isa == HostIsa::AVX2;
        if (count < 2 || batchLimit == 1 || (count <= Routes && (!small || jobs[count - 1] < Routes)))
            return;
        int offsets[Experts + 1] = {};
        auto expert = [&](int slot) { return tasks[slot / Routes].id[slot % Routes]; };
        for (int i = 0; i < count; ++i)
            ++offsets[expert(jobs[i]) + 1];
        for (int i = 1; i <= Experts; ++i)
            offsets[i] += offsets[i - 1];
        for (int i = 0; i < count; ++i)
            ordered[offsets[expert(jobs[i])]++] = jobs[i];
        int offset = 0;
        for (int id = skip; id < Experts; ++id) {
            while (offset < offsets[id]) {
                int left = offsets[id] - offset;
                // Reuse an INT4 expert across all its verification rows.
                int n = std::min(left, small ? 8 : batchLimit);
                if (!small && n > 1)
                    n &= ~1;
                batches.push_back({offset, n});
                offset += n;
            }
        }
    }
    void loop(int tid) {
        flrt::host::pinTeamWorker(tid, threads);
        bool shortStep = false;
        unsigned prev = 0;
        for (;;) {
            unsigned id;
            // Keep a recently active small expert team responsive across
            // the GPU-only prefix. Large chunks and idle sessions still sleep.
            const int limit = prev && shortStep ? 3200000 : 60000;
            int spins = 0;
            while ((id = epoch.value.load(std::memory_order_acquire)) == prev) {
                if (++spins < limit) {
                    relax();
                    continue;
                }
                std::unique_lock<std::mutex> lock(mutex);
                sleepers.fetch_add(1);
                cv.wait(lock, [&] { return epoch.value.load() != prev; });
                sleepers.fetch_sub(1);
            }
            if (id == ~0u)
                return;
            if (mode == Populate)
                cache->populate(source, tid, threads);
            else if (mode == Lookup)
                distribute();
            else
                kernels.compute(*this, tid, mode == Gate);
            shortStep = mode == Down && count <= 8 * Routes;
            prev = id;
            done[tid].value.store(id, std::memory_order_release);
        }
    }
    void phase(Phase step) {
        mode = step;
        unsigned id = epoch.value.load(std::memory_order_relaxed) + 1;
        publish(id);
        for (int i = 0; i < threads; ++i)
            while (done[i].value.load(std::memory_order_acquire) != id)
                relax();
    }
};
HostTeam::HostTeam(int workers, int chunk, Format type, size_t cacheBytes, HostIsa ceiling, Byte *cacheStorage) {
    require(workers > 0 && workers <= 512 && chunk > 0 && chunk <= 16384,
            "Bad host worker count or chunk size");
    state = std::make_unique<State>(workers, chunk, type, cacheBytes, ceiling, cacheStorage);
}
HostTeam::~HostTeam() = default;
HostIsa HostTeam::isa() const {
    return state->kernels.isa;
}
const char *HostTeam::backend() const {
    return state->kernels.name;
}
int HostTeam::workers() const {
    return state->threads;
}
int HostTeam::shards() const {
    return flrt::host::topology().shards(workers());
}
uint64_t HostTeam::hits() const {
    return state->cache ? state->cache->hits : 0;
}
uint64_t HostTeam::lookups() const {
    return state->cache ? state->cache->lookups : 0;
}
size_t HostTeam::slots() const {
    return state->cache ? state->cache->capacity() : 0;
}
void HostTeam::parallelFor(int count, void *context, void (*fn)(void *, int)) {
    auto &s = *state;
    s.count = count;
    s.next.store(0, std::memory_order_relaxed);
    s.work = fn;
    s.context = context;
    s.failure = nullptr;
    s.phase(State::Lookup);
    if (s.failure)
        std::rethrow_exception(s.failure);
}
// For entirely host-resident layers only one BF16 vector per token needs
// to cross PCIe. Match combine()'s route order, fused rounding and final cast.
void HostTeam::sumRoutes(int n, const Task *tasks, const B *out, B *sum) {
    auto merge = [&](int r) { state->kernels.sum(tasks[r], out + r * Routes * Width, sum + r * Width); };
    parallelFor(n, &merge, [](void *ctx, int r) { (*static_cast<decltype(merge) *>(ctx))(r); });
}
StageLayout stageLayout(Expert e) {
    if (e.guScale)
        return {Matrix / 2, Matrix / 2, Width * Groups * sizeof(B)};
    auto bytes = [](int t) { return t < 0 ? NvMatrix : Matrix / gg::blockSize(t) * gg::blockBytes(t); };
    return {bytes(e.guType), bytes(e.downType)};
}
// Keep the original blocks and scales, even when W1 and W2 use different encodings. Only the CPU's
// packet is edited. The device keeps the original routing and reduction order.
void HostTeam::stageHot(Expert cold, int resident, int rows, Task *tasks, int count, Byte *buffer,
                        int peer, bool direct) {
    int histogram[Experts] = {}, order[Experts];
    auto unit = stageLayout(cold);
    auto map = reinterpret_cast<int *>(buffer);
    // In direct mode only the two maps and the sorted physical slots
    // are staged. Each device fetches its weights from their owner.
    size_t offset = direct ? StageLayout::Header : unit.bytes(count);
    auto second = peer ? reinterpret_cast<int *>(buffer + offset) : nullptr;
    if (second)
        std::fill_n(second, Experts, -1);
    for (int i = 0; i < Experts; ++i) {
        map[i] = -1;
        order[i] = i;
    }
    for (int i = 0; i < rows; ++i)
        for (int id : tasks[i].id)
            ++histogram[id];
    std::partial_sort(order + resident, order + resident + count + peer, order + Experts, [&](int a, int b) {
        return histogram[a] > histogram[b] || (histogram[a] == histogram[b] && a < b);
    });
    for (int i = 0; i < count; ++i)
        map[order[resident + i]] = i;
    for (int i = 0; i < peer; ++i) {
        int id = order[resident + count + i];
        map[id] = -2; // Owned by the peer. Skip the local scatter and promotion.
        second[id] = i;
    }
    for (int i = 0; i < rows; ++i)
        for (int &id : tasks[i].id)
            if (map[id] != -1)
                id = -1;
    if (direct) {
        std::copy_n(order + resident, count + peer, map + 2 * Experts);
        return;
    }
    // Split each projection into four independent stripes for short chunks.
    int parts = (count + peer) * 3 < workers() ? 4 : 1;
    auto copy = [&](int index) {
        int j = index / parts / 3, proj = index / parts % 3;
        int id = order[resident + j] - resident;
        Byte *dst = buffer;
        int capacity = count;
        if (j >= count) {
            j -= count;
            dst += unit.bytes(count);
            capacity = peer;
        }
        bool down = proj == 2;
        int source = down ? id : id * 2 + proj;
        int target = down ? j : j * 2 + proj;
        auto stripe = [&](const void *src, size_t base, size_t size) {
            size_t slice = size / parts;
            size_t offset = (index % parts) * slice;
            std::memcpy(dst + base + target * size + offset,
                        static_cast<const Byte *>(src) + source * size + offset, slice);
        };
        if (down)
            stripe(cold.down, unit.downOffset(capacity), unit.down);
        else
            stripe(cold.gu, StageLayout::Header, unit.gu);
        if (unit.scale)
            stripe(down ? cold.downScale : cold.guScale, unit.scaleOffset(capacity, down), unit.scale);
    };
    parallelFor((count + peer) * 3 * parts, &copy, [](void *p, int i) { (*static_cast<decltype(copy) *>(p))(i); });
}
void HostTeam::restoreCold(Expert cold, int count, const Byte *buffer, int limit, const Promotions &plan) {
    auto src = stageLayout(cold).view(buffer, count, cold);
    auto copy = [&](int index) {
        int j = index / 3, plane = index % 3;
        if (plan.hot[j] < 0)
            return;
        bool down = plane == 2;
        int from = down ? j : 2 * j + plane;
        int to = down ? plan.cold[j] : 2 * plan.cold[j] + plane;
        auto replace = [&](const void *dst, const void *data, size_t bytes) {
            std::memcpy(static_cast<Byte *>(const_cast<void *>(dst)) + to * bytes,
                        static_cast<const Byte *>(data) + from * bytes, bytes);
        };
        replace(down ? cold.down : cold.gu, down ? src.down : src.gu, Matrix / 2);
        replace(down ? cold.downScale : cold.guScale, down ? src.downScale : src.guScale,
                Width * Groups * sizeof(B));
    };
    parallelFor(limit * 3, &copy, [](void *p, int i) { (*static_cast<decltype(copy) *>(p))(i); });
}
void HostTeam::run(Expert experts, int resident, int n, const Task *tasks, B *out, int layer) {
    auto &s = *state;
    s.tasks = tasks;
    s.source = experts;
    s.out = out;
    s.skip = resident;
    s.count = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < Routes; ++j)
            if (tasks[i].id[j] >= resident)
                s.jobs[s.count++] = i * Routes + j;
    if (!s.count)
        return;
    s.plan();
    if (s.cache) {
        s.cache->prepare(layer, experts, resident, tasks, n);
        if (s.cache->pending)
            s.phase(State::Populate);
    }
    s.phase(State::Gate);
    s.phase(State::Down);
}
} // namespace hy
