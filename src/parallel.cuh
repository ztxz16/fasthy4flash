#pragma once
#include "grouped.h"
#include "experts.cuh"
#include "attention.cuh"
#include "workspace.cuh"
namespace hy {
// Each rank computes complete output rows. In TP the intermediate rows
// are gathered before W2, keeping the same dot product on every device.
// In EP each selected expert is evaluated on just one rank.
__global__ void gatherPart(Partition p, const Task *tasks, const B *local, B *root) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = i / (p.width / 8), col = i % (p.width / 8);
    int expert = tasks[row / Routes].id[row % Routes];
    if (expert >= p.begin && expert < p.end) {
        int j = row * (Width / 8) + p.col / 8 + col;
        reinterpret_cast<Vec *>(root)[j] = reinterpret_cast<const Vec *>(local)[j];
    }
}
struct Rank {
    int device;
    cudaStream_t stream{}, upload{};
    cudaEvent_t ready{}, uploaded{};
    void enableImport() {
        GPU(cudaStreamCreateWithFlags(&upload, cudaStreamNonBlocking));
        GPU(cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming));
    }
    Task *packets{};
    NvScale *nv = nullptr;
    Placement *slots = nullptr;
    int *pos = nullptr;
    B *mid{}, *out{};
    Grouped group{};
    Workspace memory;
    void init(int id, size_t n, int mb) {
        device = id;
        GPU(cudaSetDevice(id));
        int ok = 0;
        GPU(cudaDeviceCanAccessPeer(&ok, id, 0));
        require(ok != 0, "TP/EP requires peer access to device 0");
        auto rc = cudaDeviceEnablePeerAccess(0, 0);
        if (rc == cudaErrorPeerAccessAlreadyEnabled)
            cudaGetLastError();
        else
            GPU(rc);
        GPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        GPU(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        memory.init(id, mb);
        packets = alloc<Task>(n);
        mid = alloc<B>(n * Routes * Width);
        out = alloc<B>(n * Routes * Width);
        group = {alloc<int>(n * Experts), alloc<Tile>(Experts + n * Routes / 8), alloc<int>(Grouped::Counts)};
        GPU(cudaSetDevice(0));
    }
    Rank() = default;
    Rank(const Rank &) = delete;
    ~Rank() {
        cudaSetDevice(device);
        if (stream)
            cudaStreamSynchronize(stream);
        if (upload) {
            cudaStreamSynchronize(upload);
            cudaStreamDestroy(upload);
        }
        if (uploaded)
            cudaEventDestroy(uploaded);
        if (ready)
            cudaEventDestroy(ready);
        if (stream)
            cudaStreamDestroy(stream);
        cudaSetDevice(0);
    }
    template <class T> T *alloc(size_t n) { return memory.allocate<T>(n); }
};

struct Stripes {
    std::vector<std::unique_ptr<Rank>> ranks;
    cudaEvent_t signal{};
    bool duplex = false;
    void init(int size, int n, int mb) {
        for (int id = 1; id < size; ++id)
            ranks.emplace_back(std::make_unique<Rank>())->init(id, n, mb);
        GPU(cudaEventCreateWithFlags(&signal, cudaEventDisableTiming));
        if (size == 2) {
            int can = 0;
            GPU(cudaDeviceCanAccessPeer(&can, 0, 1));
            if (can) {
                auto rc = cudaDeviceEnablePeerAccess(1, 0);
                duplex = rc == cudaSuccess || rc == cudaErrorPeerAccessAlreadyEnabled;
                if (rc == cudaErrorPeerAccessAlreadyEnabled || rc == cudaErrorTooManyPeers)
                    cudaGetLastError();
                else
                    GPU(rc);
            }
        }
    }
    ~Stripes() {
        if (signal)
            cudaEventDestroy(signal);
    }
    template <bool Gate, Format F>
    void work(cudaStream_t stream, const Shard &shard, Grouped group, Task *tasks, B *mid, B *out, int n,
              bool grouped) {
        auto p = shard.part;
        if (p.begin >= p.end)
            return;
        if (grouped) {
            if constexpr (F == Format::NVFP4 || F == Format::GGUF)
                group.quantizedPhase(stream, n, p, shard.weights, tasks, mid, out, Gate);
            else
                group.shard(stream, n, shard, tasks, mid, out, Gate, F == Format::Int4);
        } else {
            dim3 grid(p.width / 8, Routes, n);
            if constexpr (Gate)
                expertGate<F, true>
                    <<<grid, 256, 0, stream>>>(shard.weights, p.end, tasks, mid, {}, nullptr, nullptr, p);
            else
                expertDown<F, true><<<grid, 256, 0, stream>>>(shard.weights, p.end, tasks, mid, out, p);
        }
    }
    template <bool Gate, Format F>
    void phase(cudaStream_t stream, const Layer &l, Grouped group, Task *tasks, B *mid, B *out, int n,
               bool grouped, bool ep, bool directOut) {
        // With two-way P2P, send each W1 stripe directly to the opposite
        // rank while it sends its own. The writes target disjoint columns.
        bool exchange = duplex && !ep;
        if (Gate || !ep)
            GPU(cudaEventRecord(signal, stream));
        for (auto &r : ranks) {
            auto shard = l.ranks[r->device];
            auto p = shard.part;
            GPU(cudaSetDevice(r->device));
            auto sub = r->stream;
            if (Gate || !ep)
                GPU(cudaStreamWaitEvent(sub, signal));
            if constexpr (Gate)
                GPU(cudaMemcpyAsync(r->packets, tasks, n * sizeof(Task), cudaMemcpyDeviceToDevice, sub));
            else if (!ep && !exchange)
                GPU(cudaMemcpyAsync(r->mid, mid, n * Routes * Width * sizeof(B), cudaMemcpyDeviceToDevice,
                                    sub));
            if constexpr (F == Format::NVFP4) {
                // Reuse a single scratch table across all layers, including
                // graph replay after a placement change.
                if constexpr (Gate)
                    if (p.begin < p.end)
                        GPU(cudaMemcpyAsync(r->nv, shard.weights.nv, (p.end - p.begin) * sizeof(NvScale),
                                            cudaMemcpyDeviceToDevice, sub));
                shard.weights.nv = r->nv;
            }
            // Grouped W2 writes only its assigned routes and columns.
            // Writing them directly leaves r->out available during W1/W2.
            work<Gate, F>(sub, shard, r->group, r->packets, r->mid, directOut ? out : r->out, n, grouped);
            if (!Gate || !ep) {
                int blocks = n * Routes * (p.width / 8) / 128;
                if (blocks && (Gate || !directOut))
                    gatherPart<<<blocks, 128, 0, sub>>>(p, r->packets, Gate ? r->mid : r->out,
                                                        Gate ? mid : out);
                GPU(cudaEventRecord(r->ready, sub));
            }
            GPU(cudaGetLastError());
        }
        GPU(cudaSetDevice(0));
        work<Gate, F>(stream, l.ranks.front(), group, tasks, mid, out, n, grouped);
        if constexpr (Gate) {
            if (exchange) {
                auto p = l.ranks.front().part;
                int blocks = n * Routes * (p.width / 8) / 128;
                if (blocks && l.ranks[1].part.width)
                    gatherPart<<<blocks, 128, 0, stream>>>(p, tasks, mid, ranks.front()->mid);
            }
        }
        if (!Gate || !ep)
            for (auto &r : ranks)
                GPU(cudaStreamWaitEvent(stream, r->ready));
    }
    template <Format F>
    void run(cudaStream_t s, const Layer &l, Grouped group, Task *tasks, B *mid, B *out, int n, bool grouped,
             bool ep, bool directOut = false) {
        phase<true, F>(s, l, group, tasks, mid, out, n, grouped, ep, directOut);
        phase<false, F>(s, l, group, tasks, mid, out, n, grouped, ep, directOut);
    }
};
} // namespace hy
