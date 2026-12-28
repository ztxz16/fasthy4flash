#pragma once
#include "grouped.h"
#include "experts.cuh"
#include "attention.cuh"
#include "attention_launch.cuh"
#include "workspace.cuh"
#include "matmul.h"
#include <algorithm>
#include <climits>
namespace hy {
struct SlidingInput {
    const int *base = nullptr;
    const float *sink = nullptr;
    const B *kva = nullptr;
    int heads = 0;
    const Placement *slots = nullptr;
};
static_assert(sizeof(SlidingState) <= sizeof(Task));
struct Broadcast {
    const B *x;
    int width;
    const B *q = nullptr, *k = nullptr;
    SlidingInput window{};
    const Task *task = nullptr;
    int pitch = 0;
    enum Source { Root, Mid, Out } source = Root;
};
// A projection reads each input thousands of times. Import it once per
// worker and write disjoint output stripes through the peer mapping.
__global__ void importInputs(B *dst, Broadcast a, int n, int size, Task *local, int rank) {
    int i = (blockDim.x * blockIdx.x + threadIdx.x) * 8;
    if (a.task && i < sizeof(Task) / sizeof(B))
        reinterpret_cast<Vec *>(local)[i / 8] = reinterpret_cast<const Vec *>(a.task)[i / 8];
    if (a.window.base && i < a.window.heads * 8) {
        auto &state = *reinterpret_cast<SlidingState *>(local);
        int t = i / 8;
        if (t < 3)
            state.control[t] = a.window.base[t - 2];
        if (a.window.slots && t < n)
            state.slots[t] = a.window.slots[t];
        state.sink[t] = a.window.sink[rank * a.window.heads + t];
    }
    if (i >= size)
        return;
    const B *src;
    if (a.pitch)
        src = a.x + (i / a.width) * a.pitch + rank * a.width + i % a.width;
    else if (!a.q || i < n * Hidden)
        src = a.x + i;
    else if (i < n * (Hidden + 1024))
        src = a.q + (i - n * Hidden);
    else if (i < n * (Hidden + 1024 + 512))
        src = a.k + (i - n * (Hidden + 1024));
    else
        src = a.window.kva + (i - n * (Hidden + 1024 + 512));
    *reinterpret_cast<Vec *>(dst + i) = vec(src);
}
// Tile MMA emits scalar pairs in fragment order. Stage those writes in
// local memory and send consecutive 128-byte segments across PCIe.
__global__ void sendHeads(B *dst, const B *src, PeerRows peers = {}) {
    int i = blockIdx.y * (64 * 256 / 8) + blockIdx.x * 256 + threadIdx.x;
    auto v = reinterpret_cast<const Vec *>(src)[i];
    if (dst)
        reinterpret_cast<Vec *>(dst)[i] = v;
    peers.store(i, v);
}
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
// For long chunks, send each rank's own rows once to each other rank.
// A root gather followed by three full broadcasts saturates one PCIe link.
__global__ void exchangeRows(Partition p, const B *local, PeerRows peers) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = i / (p.width / 8), col = i % (p.width / 8);
    int j = row * (Width / 8) + p.col / 8 + col;
    peers.store(j, reinterpret_cast<const Vec *>(local)[j]);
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
    Matmul mm{};
    bool pair = false, direct = false;
    Workspace memory;
    void init(int id, size_t n, int mb, int parts) {
        device = id;
        GPU(cudaSetDevice(id));
        direct = tryPeerAccess(id, 0);
        GPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        GPU(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        memory.init(id, mb);
        packets = alloc<Task>(n);
        constexpr int slidingInputs = Hidden + 1024 + 512 + 576;
        size_t rows = Routes * Width;
        if (parts)
            rows = std::max(rows, size_t(slidingInputs + (64 / parts) * (512 + 448) + 64));
        size_t verify = std::min(n, size_t(MaxVerifyRows)) * (Routes + (parts != 0)) * Width;
        mid = alloc<B>(std::max(n * rows, verify));
        // Outside expert phases, mid holds projection inputs. The packed
        // sliding output uses a 64-head stride and can overlap the GEMM
        // scratch after unpacking. Only TP2 needs more than one panel.
        size_t panel = n * Routes * Width;
        size_t stage = parts == 2 ? n * 2 * 64 * 256 : 0;
        out = alloc<B>(std::max(stage, panel + (parts ? Matmul::ScratchElements / parts : 0)));
        if (parts) {
            mm.stream = stream;
            mm.scratch = out + panel;
            GPU(cublasCreate(&mm.handle));
            GPU(cublasSetMathMode(mm.handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
            GPU(cublasSetStream(mm.handle, stream));
            mm.workspace = alloc<Byte>(Matmul::BlasBytes);
            GPU(cublasSetWorkspace(mm.handle, mm.workspace, Matmul::BlasBytes));
            mm.configure(id, false, false);
            pair = initSliding(id, 64 / parts);
        }
        group = {alloc<int>(n * Experts), alloc<Tile>(Experts + n * Routes / 8), alloc<int>(Grouped::Counts)};
        GPU(cudaSetDevice(0));
    }
    Rank() = default;
    Rank(const Rank &) = delete;
    ~Rank() {
        cudaSetDevice(device);
        if (stream)
            cudaStreamSynchronize(stream);
        if (mm.handle)
            cublasDestroy(mm.handle);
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

// Each incoming flag has exactly one remote writer. No peer atomic
// read-modify-write is required. Only the receiver polls its own memory.
template <bool Send = true, bool Wait = true, bool RootOnly = false>
__global__ void rendezvous(const __grid_constant__ StripeLink link, int rank, unsigned ticket,
                           const void *weight = nullptr) {
    if (blockIdx.x) {
        prefetchTile(weight, 1);
        return;
    }
    int peer = threadIdx.x;
    if (RootOnly && peer)
        return;
    if (peer >= 4 || peer == rank || !link.inbox[peer])
        return;
    if constexpr (Send)
        link.arrive(rank, peer, ticket);
    if constexpr (!Wait)
        return;
    link.inbox[rank]->wait(peer, ticket);
}
struct NextProjection {
    const Layer *layer = nullptr;
    MatrixView TensorShard::*field = nullptr;
};
struct SlidingPlan {
    bool publish = false;
    bool projectRing = false;
    unsigned inputTicket = 0;
};
struct Stripes {
    StripeLink link;
    unsigned ticket = 0;
    std::vector<std::unique_ptr<Rank>> ranks;
    cudaEvent_t signal{};
    bool duplex = false, pair = false, mesh = false;
    bool mappedResults = false;
    // On a disconnected topology rank zero owns the KV and collects the
    // disjoint projection columns in mapped, portable host storage. Each
    // broadcast and its result share the existing fork/join event edges.
    B *hostInput = nullptr, *hostOutput = nullptr;
    bool staged() const { return hostInput != nullptr; }
    B *destination(int rank, B *dst, size_t offset = 0) const {
        return rank && staged() ? hostOutput + offset : dst;
    }
    template <class T>
    void collect(cudaStream_t stream, T *dst, int rows, int width, int local, size_t offset = 0) const {
        if (staged() && local < width) {
            auto *src = reinterpret_cast<T *>(hostOutput + offset);
            size_t pitch = size_t(width) * sizeof(T);
            GPU(cudaMemcpy2DAsync(dst + local, pitch, src + local, pitch, pitch - local * sizeof(T),
                                  rows, cudaMemcpyHostToDevice, stream));
        }
    }
    void upload(cudaStream_t s, const void *src, size_t bytes, size_t offset = 0) const {
        GPU(cudaMemcpyAsync(reinterpret_cast<Byte *>(hostInput) + offset, src, bytes, cudaMemcpyDeviceToHost, s));
    }
    int expertBlocks = 0;
    static constexpr size_t MaxPrefetch = 8 << 20;
    size_t prefetchBudget = MaxPrefetch;
    // Only captured TP handshakes have slack to hide independent reads.
    // Stay within the local shard's payload (excluding scales and tails)
    // and reserve at least half the smallest L2 for live activations.
    int prefetchBlocks(MatrixView w, int threads, int rows = 1, size_t limit = MaxPrefetch) const {
        if (!ticket || !w.w)
            return 0;
        size_t elements = size_t(w.n) * w.k;
        // The compact BF16 payload stores 12 bits per element.
        size_t bytes = w.scale ? elements : w.tails ? elements * 3 / 2 : elements * sizeof(B);
        return int(std::min({bytes, limit, prefetchBudget}) / (threads * WeightLine * rows));
    }
    bool enableMesh(int size) {
        for (int i = 0; i < size; ++i)
            for (int j = 1; j < size; ++j) {
                if (i == j)
                    continue;
                GPU(cudaSetDevice(i));
                bool ok = tryPeerAccess(i, j);
                GPU(cudaSetDevice(0));
                if (!ok)
                    return false;
            }
        return true;
    }
    PeerRows peers(int rank, B *root) const {
        PeerRows rows;
        int i = 0;
        if (rank)
            rows.dst[i++] = root;
        for (auto &r : ranks)
            if (r->device != rank)
                rows.dst[i++] = r->mid;
        return rows;
    }
    PeerRows workerRows(B *Rank::*buffer, int offset = 0) const {
        PeerRows rows;
        if (mesh)
            for (size_t i = 0; i < ranks.size(); ++i)
                rows.dst[i] = (ranks[i].get()->*buffer) + offset;
        return rows;
    }
    PeerRows outputs(int offset = 0) const { return workerRows(&Rank::out, offset); }
    PeerTasks routePeers() const {
        PeerTasks p;
        for (size_t i = 0; i < ranks.size(); ++i)
            p.packets[i] = ranks[i]->packets;
        return p;
    }
    AttentionPeers attentionPeers(const B *x) const {
        AttentionPeers p;
        p.hidden = x;
        p.rows = workerRows(&Rank::mid);
        for (size_t i = 0; i < ranks.size(); ++i)
            p.state[i] = reinterpret_cast<SlidingState *>(ranks[i]->packets);
        return p;
    }
    void init(int size, int n, int mb, bool tensor, int batch) {
        for (int id = 1; id < size; ++id)
            ranks.emplace_back(std::make_unique<Rank>())->init(id, n, mb, tensor ? size : 0);
        GPU(cudaEventCreateWithFlags(&signal, cudaEventDisableTiming));
        if (std::any_of(ranks.begin(), ranks.end(), [](const auto &r) { return !r->direct; })) {
            constexpr unsigned flags = cudaHostAllocPortable | cudaHostAllocMapped;
            size_t input = std::max(size_t(n) * Routes * Width * sizeof(B),
                                    size_t(n) * sizeof(Task) + Experts * sizeof(NvScale));
            size_t output = size_t(n) * Routes * Width * sizeof(B);
            if (tensor)
                output = std::max(size_t(n) * 64 * (256 + 256 + 448) * sizeof(B),
                                  size_t(std::max(batch, 8)) * Vocab * sizeof(float));
            GPU(cudaHostAlloc(&hostInput, input, flags));
            GPU(cudaHostAlloc(&hostOutput, output, flags));
            std::fprintf(stderr, "TP%d transport=pinned host memory, attention and KV on device 0\n", size);
            return;
        }
        duplex = size == 2 && tryPeerAccess(0, 1);
        if (tensor) {
            pair = initSliding(0, 64 / size);
            mesh = size == 2 ? duplex : enableMesh(size);
            mappedResults = true;
            // Bound a cooperative launch by the least capacious rank.
            // A single unsupported GPU keeps the ordinary two launches.
            if (mesh && size == 4)
                expertBlocks = INT_MAX;
            for (int id = 0; id < size; ++id) {
                if (expertBlocks) {
                    int coop = 0, sm = 0, blocks = 0;
                    GPU(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, id));
                    if (coop) {
                        GPU(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, id));
                        GPU(cudaSetDevice(id));
                        GPU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, expertGrid, 512, 0));
                        GPU(cudaSetDevice(0));
                    }
                    expertBlocks = std::min(expertBlocks, blocks * sm);
                }
                int mapped = 0;
                GPU(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, id));
                mappedResults &= mapped != 0;
                int l2 = 0;
                GPU(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, id));
                prefetchBudget = std::min(prefetchBudget, size_t(l2) / 2);
            }
        }
    }
    void graphStorage(Workspace &root) {
        link.inbox[0] = root.allocate<StripeFlags>(1);
        for (auto &r : ranks) {
            GPU(cudaSetDevice(r->device));
            link.inbox[r->device] = r->alloc<StripeFlags>(1);
        }
        GPU(cudaSetDevice(0));
    }
    void join(cudaStream_t stream) {
        for (auto &r : ranks) {
            GPU(cudaSetDevice(r->device));
            if (ticket)
                rendezvous<true, false><<<1, 32, 0, r->stream>>>(link, r->device, ticket);
            GPU(cudaEventRecord(r->ready, r->stream));
        }
        GPU(cudaSetDevice(0));
        for (auto &r : ranks)
            GPU(cudaStreamWaitEvent(stream, r->ready));
    }
    void beginGraph(cudaStream_t stream) {
        GPU(cudaEventRecord(signal, stream));
        GPU(cudaMemsetAsync(link.inbox[0], 0, sizeof(StripeFlags), stream));
        for (auto &r : ranks) {
            GPU(cudaSetDevice(r->device));
            GPU(cudaStreamWaitEvent(r->stream, signal));
            GPU(cudaMemsetAsync(link.inbox[r->device], 0, sizeof(StripeFlags), r->stream));
        }
        join(stream);
        GPU(cudaEventRecord(signal, stream));
        for (auto &r : ranks) {
            GPU(cudaSetDevice(r->device));
            GPU(cudaStreamWaitEvent(r->stream, signal));
        }
        GPU(cudaSetDevice(0));
        ticket = 1;
    }
    ~Stripes() {
        if (hostInput)
            cudaFreeHost(hostInput);
        if (hostOutput)
            cudaFreeHost(hostOutput);
        if (signal)
            cudaEventDestroy(signal);
    }
    // In a captured TP decode, each rank has one ordered stream. A
    // single handshake both finishes the preceding phase and starts the
    // next. Set chain only when another handshake or ProjectionReady
    // precedes the first consumer. Other paths join with CUDA events.
    // With Fused, the operation handles its own handshake on each rank.
    enum class Phase { All, Fused };
    template <class Fn>
    void parallel(Matmul root, int n, Broadcast a, Fn fn, bool chain = false, Phase phase = Phase::All,
                  NextProjection next = {}) {
        root.partitions = int(ranks.size()) + 1;
        const B *rootInput = a.x;
        if (staged()) {
            require(a.source == Broadcast::Root && !a.task && !a.window.base, "Invalid staged broadcast");
            size_t width = size_t(n) * (a.pitch ? a.pitch : a.width);
            upload(root.stream, a.x, width * sizeof(B));
            a.x = hostInput;
            if (a.q) {
                upload(root.stream, a.q, size_t(n) * 1024 * sizeof(B), width * sizeof(B));
                a.q = hostInput + width;
                width += size_t(n) * 1024;
            }
            if (a.k) {
                upload(root.stream, a.k, size_t(n) * 512 * sizeof(B), width * sizeof(B));
                a.k = hostInput + width;
            }
        }
        if (!ticket)
            GPU(cudaEventRecord(signal, root.stream));
        for (auto &r : ranks) {
            GPU(cudaSetDevice(r->device));
            if (ticket) {
                if (phase == Phase::All)
                    sync(r->device, r->stream, next);
            } else
                GPU(cudaStreamWaitEvent(r->stream, signal));
            auto local = r->mm;
            local.verify = root.verify;
            local.partitions = root.partitions;
            local.transient = root.transient ? r->out : nullptr;
            B *input = a.source == Broadcast::Out ? r->out : r->mid;
            if (a.task) {
                static_assert(sizeof(Task) <= 256 * sizeof(Vec));
                importInputs<<<1, 256, 0, r->stream>>>(nullptr, a, 1, 0, r->packets, r->device);
            } else if (a.source == Broadcast::Root && (a.q || a.pitch || ticket || n == 1 || staged())) {
                int size = n * (a.width + (a.q ? 1024 : 0) + (a.k ? 512 : 0) + (a.window.kva ? 576 : 0));
                importInputs<<<(size + 2047) / 2048, 256, 0, r->stream>>>(input, a, n, size, r->packets,
                                                                         r->device);
            } else if (a.source == Broadcast::Root)
                GPU(cudaMemcpyAsync(r->mid, a.x, size_t(n) * a.width * sizeof(B), cudaMemcpyDeviceToDevice,
                                    r->stream));
            fn(local, r->device, input);
            GPU(cudaGetLastError());
            if (!ticket)
                GPU(cudaEventRecord(r->ready, r->stream));
        }
        GPU(cudaSetDevice(0));
        if (ticket) {
            if (phase == Phase::All)
                sync(0, root.stream, next);
            ++ticket;
        }
        fn(root, 0, rootInput);
        if (ticket) {
            // Workers acknowledge this stage at the start of their next
            // one. A coordinator-only consumer needs just the wait half.
            if (!chain)
                rendezvous<false><<<1, 32, 0, root.stream>>>(link, 0, ticket);
            return;
        }
        for (auto &r : ranks)
            GPU(cudaStreamWaitEvent(root.stream, r->ready));
    }
    void sync(int rank, cudaStream_t stream, NextProjection next) const {
        // Rank zero already starts the attention gate in latentNormalize.
        MatrixView w;
        if (next.layer && (rank || next.field != &TensorShard::gate))
            w = next.layer->tensors[rank].*next.field;
        int extra = prefetchBlocks(w, 256);
        rendezvous<<<1 + extra, extra ? 256 : 32, 0, stream>>>(link, rank, ticket, w.w);
    }
    Op stripe(MatrixView w, int rank, const B *x, B *y) const {
        return {w, x, y + rank * w.n, int(ranks.size() + 1) * w.n};
    }
    ProjectionReady project(Matmul mm, int n, const Layer &l, MatrixView TensorShard::*field,
                            const B *x, B *y, bool published = false) {
        Broadcast input{x, (l.tensors.front().*field).k};
        if (published && mesh)
            input.source = n <= MaxVerifyRows || field == &TensorShard::routed ? Broadcast::Out : Broadcast::Mid;
        bool fuseWait = ticket && field != &TensorShard::downProj;
        // All ranks already hold the input. Fold the all-peer barrier
        // into the projection only for the corresponding GEMV layouts.
        bool fp8 = field == &TensorShard::out && n >= 2 && l.tensors.front().out.scale &&
                   (ranks.size() == 3 || n == 2) && !mm.legacy;
        bool routed = field == &TensorShard::routed && !l.tensors.front().routed.scale;
        unsigned inputTicket = published && (fp8 || routed) && n <= MaxVerifyRows ? ticket : 0;
        parallel(mm, n, input, [&](Matmul &local, int rank, const B *src) {
            Op o = stripe(l.tensors[rank].*field, rank, src, destination(rank, y));
            if (inputTicket) {
                int blocks = fp8 ? 0 : prefetchBlocks(o.mat, 256);
                projectPeer(local.stream, n, o, {link, rank, inputTicket, blocks});
            } else
                local.run(n, o);
        }, fuseWait, inputTicket ? Phase::Fused : Phase::All, {&l, field});
        int columns = (l.tensors.front().*field).n;
        collect(mm.stream, y, n, columns * int(l.tensors.size()), columns);
        return fuseWait ? ProjectionReady{link.inbox[0], ticket, unsigned(ranks.size())} : ProjectionReady{};
    }
    // The worker's output is still in local staging. Exchange each
    // contiguous stripe once, instead of serializing a full broadcast
    // from rank zero after gathering the sliding attention results.
    void exchangeHeads(Matmul mm, int n, B *att) {
        int heads = 64 / int(ranks.size() + 1);
        Broadcast local{att, 0};
        local.source = Broadcast::Mid;
        parallel(mm, n, local, [&](Matmul &part, int rank, const B *) {
            int offset = rank * heads * 256;
            auto src = rank ? ranks[rank - 1]->out + n * heads * 512 : att;
            sendHeads<<<dim3(heads / 8, n), 256, 0, part.stream>>>(
                rank ? att + offset : nullptr, src, workerRows(&Rank::mid, offset));
        });
    }
    void dense(Matmul mm, const Layer &l, int n, const B *x, B *gu, B *up, B *out) {
        bool fused = n == 1 || (n <= 3 && !mm.verify);
        int width = l.down.k;
        parallel(mm, n, {x, Hidden}, [&](Matmul &local, int rank, const B *src) {
            const auto &w = l.tensors[rank];
            if (!w.gateProj.n)
                return;
            int panel = width / local.partitions;
            int offset = l.gateOffset(rank);
            B *gateOut = destination(rank, gu);
            B *upOut = destination(rank, up, size_t(n) * width);
            Op gate{w.gateProj, src, gateOut + offset, width};
            if (fused)
                sharedFFN<<<dim3(gate.mat.n / 8, n), 256, 0, local.stream>>>(gate.mat, w.upProj, src,
                                                                             gate.y, width);
            else if (local.legacy || local.verify || n <= 3 || w.gateProj.n == panel) {
                local.partitions = width / w.gateProj.n;
                local.run(n, gate, {w.upProj, src, upOut + offset, width});
            } else {
                // Retain the original cuBLAS reduction tree on both stripes.
                auto block = [&](MatrixView mat, B *dst, int row) {
                    mat.w = static_cast<const B *>(mat.w) + row * Hidden;
                    mat.n = panel;
                    return Op{mat, src, dst + offset + row, width};
                };
                for (int row : {0, panel})
                    local.run(n, block(w.gateProj, gateOut, row), block(w.upProj, upOut, row));
            }
        }, fused);
        int owned = l.tensors.front().gateProj.n;
        collect(mm.stream, gu, n, width, owned);
        if (!fused)
            collect(mm.stream, up, n, width, owned, size_t(n) * width);
        if (!fused)
            activate<<<(n * width + 255) / 256, 256, 0, mm.stream>>>(gu, up, gu, n * width);
        project(mm, n, l, &TensorShard::downProj, gu, out);
    }
    void vocabulary(Matmul mm, const Model &m, const B *x, int n, float *scores) {
        parallel(mm, n, {x, Hidden}, [&](Matmul &local, int rank, const B *src) {
            auto w = m.vocab[rank];
            float *dst = rank && staged() ? reinterpret_cast<float *>(hostOutput) : scores;
            projectHead(local.stream, w, src, n, dst + rank * w.n);
        });
        collect(mm.stream, scores, n, Vocab, m.vocab.front().n);
    }
    int windowSlots = 1;
    void slidingCache(Cache &c, int slots) {
        windowSlots = slots;
        for (auto &r : ranks) {
            GPU(cudaSetDevice(r->device));
            int heads = 64 / int(ranks.size() + 1);
            c.peer[r->device - 1] = r->memory.persistent<B>(size_t(c.capacity) * (heads * 448 + 64) * slots);
        }
        GPU(cudaSetDevice(0));
    }
    // Complete attention heads stay on their owner from Q/K/V expansion
    // through gating. Only the final BF16 vector crosses the peer link.
    template <int H>
    void sliding(Matmul &mm, int rank, int n, Attn w, Cache c, const int *base, const B *x, const B *qa,
                 const B *k, const B *kva, B *scratch, B *att, int rewind, bool pack, bool fast, int slot,
                 SlidingPlan plan) {
        bool paired = pair;
        auto sink = w.sink;
        B *stage = nullptr;
        if (rank) {
            auto &r = *ranks[rank - 1];
            auto state = reinterpret_cast<SlidingState *>(r.packets);
            base = state->control + 2;
            sink = state->sink;
            kva = k + n * 512;
            c.kv = c.peer[rank - 1];
            c.pe = c.kv + size_t(c.capacity) * H * 448 * windowSlots;
            if (c.rows)
                c.rows = state->slots;
            else if (slot)
                c = c.slot(slot, H);
            scratch = r.mid + n * (Hidden + 1024 + 512 + 576);
            paired = r.pair;
            if (fast && n >= 32)
                stage = r.out + n * H * 512;
        }
        B *q = scratch, *gate = q + n * H * 256, *kv = gate + n * H * 256;
        B *keys = kv + n * H * 448;
        att += rank * H * 256;
        auto s = mm.stream;
        if (n == 1 && !c.rows) {
            // latentNormalize has already stored the coordinator's position.
            int blocks = H * (512 + 448) / 8 + (rank != 0);
            const B *pos = rank ? kva : nullptr;
            if (w.qb.scale) {
                // The previous projection still needs each worker's ACK.
                // Keep its gate prefetch off the single-row compute path.
                if (rank && plan.inputTicket)
                    rendezvous<true, true, true><<<1 + prefetchBlocks(w.gate, 256), 256, 0, s>>>(
                        link, rank, plan.inputTicket, w.gate.w);
                expandQKV<true, true><<<blocks, 256, 0, s>>>(base, c, w, H, qa, k, x, q, gate, nullptr,
                                                           nullptr, 0, pos, link, rank ? 0 : plan.inputTicket);
            } else
                expandQKV<false, true><<<blocks, 256, 0, s>>>(base, c, w, H, qa, k, x, q, gate, nullptr,
                                                         nullptr, 0, pos);
        } else if (plan.projectRing) {
            StripeBarrier ready{};
            if (plan.inputTicket)
                ready = {link, rank, plan.inputTicket, rank ? prefetchBlocks(w.gate, 256) : 0};
            projectWindow(s, n, c, base, kva, {w.qb, qa, q}, {w.gate, x, gate}, w.kvb, k, ready);
        } else {
            mm.run(n, {w.qb, qa, q}, {w.gate, x, gate}, {w.kvb, k, kv});
            if (n > rewind || (fast && n >= 32)) {
                if (n > rewind)
                    launchSliding(s, c, base, n, q, kva, kv, keys, gate, sink, stage ? stage : att, paired,
                                  pack ? mm.transient : nullptr, H);
                else {
                    packKV<<<dim3(H, n), 64, 0, s>>>(c, kv, kva, q, base, H, 0, true);
                    launchTiled(s, c, base, H, true, n, q, gate, sink, stage ? stage : att, nullptr, true);
                }
                if (stage && !mesh)
                    sendHeads<<<dim3(H / 8, n), 256, 0, s>>>(att, stage);
                return;
            }
            packKV<<<dim3(H, n), 64, 0, s>>>(c, kv, kva, q, base, H, 0, true);
        }
        PeerRows dest = plan.publish ? outputs(rank * H * 256) : PeerRows{};
        if (n >= 2 && n <= MaxVerifyRows && mm.legacy && !c.rows)
            attendWindow<<<dim3((n + 1) / 2, H), 512, 0, s>>>(base, c, n, q, gate, sink, att);
        else if (n <= 2)
            attend<H, false, false, 32, false, true><<<dim3(H, n), 1024, 0, s>>>(
                base, c, q, gate, sink, nullptr, att, dest);
        else
            attend<H, false, false, 8, false, true><<<dim3(H, n), 256, 0, s>>>(base, c, q, gate, sink, nullptr, att, dest);
    }
    template <class Post>
    void decode(Matmul mm, const Layer &l, int n, const B *x, Task *task, B *mid, B *routed, B *shared,
                float *scores, int *counter, Post post) {
        auto packet = [&](int rank) { return rank ? ranks[rank - 1]->packets : task; };
        auto destinations = workerRows(&Rank::mid);
        Broadcast input{x, Hidden};
        if (mesh)
            input.source = Broadcast::Out;
        // The attention residual already acquired every worker's output.
        // Only the coordinator has to release the normalized hidden rows.
        unsigned normalized = ticket;
        parallel(mm, n, input, [&](Matmul &local, int rank, const B *src) {
            if (!rank) {
                routerIn<<<dim3((Experts + Width) / 8, n), 256, 0, mm.stream>>>(
                    l.router, l.in, x, scores, task, {}, {}, nullptr, counter, l.bias, l.map, l.counts,
                    nullptr, mesh ? routePeers() : PeerTasks{}, link, normalized);
                post();
                return;
            }
            const auto &w = l.tensors[rank];
            int tiles = w.gateProj.n / 8;
            int extra = ranks.size() == 3
                            ? std::min(tiles, prefetchBlocks(w.gateProj, 256, n, prefetchBudget / 2)) : 0;
            tensorShared<<<dim3(tiles + extra, n), 256, 0, local.stream>>>(
                w.gateProj, w.upProj, src, l.gateOffset(rank), mid, destinations,
                link, rank, normalized, l.resident != 0);
        }, true, Phase::Fused);
        Broadcast hidden{x, 0};
        if (mesh)
            hidden.source = Broadcast::Out;
        else
            hidden.task = task;
        // Shared W1 consumes out, routed W1 writes mid. Only the
        // coordinator's route packet is a dependency between them.
        unsigned routedReady = ticket;
        // Only fully resident stripes can reduce all 16 routes locally.
        // Placement may still leave an individual rank without a stripe.
        const bool wide = ticket && l.resident == Experts && !mm.legacy;
        if (wide && expertBlocks) {
            parallel(mm, n, hidden, [&](Matmul &local, int rank, const B *) {
                auto &shard = l.ranks[rank];
                auto down = l.tensors[rank].downProj;
                StripeBarrier ready{link, rank, routedReady + 1, prefetchBlocks(down, 512)};
                MoeGrid grid{shard, down, packet(rank), mid, rank ? ranks[rank - 1]->mid : mid, routed,
                             shared, destinations, outputs(), ready, n};
                void *args[] = {&grid};
                GPU(cudaLaunchCooperativeKernel(expertGrid, expertBlocks, 512, args, 0, local.stream));
            }, true, Phase::Fused);
            ++ticket; // The grid also consumed the W2 phase.
            return;
        }
        if (l.resident)
            parallel(mm, n, hidden, [&](Matmul &local, int rank, const B *) {
                auto &shard = l.ranks[rank];
                if (wide && n >= 2 && shard.part.end)
                    tensorGate<true><<<dim3(shard.part.width / 16, Routes, n), 256, 0, local.stream>>>(
                        shard, packet(rank), mid, destinations, link, rank ? 0 : routedReady);
                else if (shard.part.end)
                    tensorGate<<<dim3(shard.part.width / 8, Routes, n), 256, 0, local.stream>>>(
                        shard, packet(rank), mid, destinations, link, rank ? 0 : routedReady);
                else if (!rank && routedReady)
                    rendezvous<true, false><<<1, 32, 0, local.stream>>>(link, 0, routedReady);
            }, true, Phase::Fused);
        Broadcast activated{mid, (Routes + 1) * Width};
        if (mesh)
            activated.source = Broadcast::Mid;
        unsigned gateTicket = wide && ranks.size() == 3 ? ticket : 0;
        parallel(mm, n, activated, [&](Matmul &local, int rank, const B *src) {
            auto down = l.tensors[rank].downProj;
            auto &shard = l.ranks[rank];
            int blocks = (shard.part.end ? shard.part.width : 0) + down.n / Routes;
            StripeBarrier ready{};
            if (gateTicket)
                ready = {link, rank, gateTicket, prefetchBlocks(down, Routes * 32, n)};
            if (wide && n >= 2) {
                int tiles = shard.part.width / 4 + down.n / Routes;
                tensorDown<false, 4><<<dim3(tiles, n), Routes * 32, 0, local.stream>>>(
                    shard, down, packet(rank), src, routed, shared, rank * down.n, outputs(), ready);
            } else if (wide) {
                int tiles = shard.part.width / 2 + down.n / Routes;
                tensorDown<false, 2><<<dim3(tiles + ready.blocks, n), Routes * 32, 0, local.stream>>>(
                    shard, down, packet(rank), src, routed, shared, rank * down.n, outputs(), ready);
            } else if (l.resident == Experts)
                tensorDown<<<dim3(blocks, n), Routes * 32, 0, local.stream>>>(
                    shard, down, packet(rank), src, routed, shared, rank * down.n, outputs());
            else
                tensorDown<true><<<blocks, Routes * 32, 0, local.stream>>>(
                    shard, down, packet(rank), src, routed, shared, rank * down.n);
        }, l.resident == Experts, gateTicket ? Phase::Fused : Phase::All, {&l, &TensorShard::downProj});
    }
    template <bool Gate, Format F>
    void work(cudaStream_t stream, const Shard &shard, Grouped group, Task *tasks, B *mid, B *out, int n,
              bool grouped, PeerRows send) {
        auto p = shard.part;
        if (p.begin >= p.end)
            return;
        if (grouped) {
            if constexpr (F == Format::NVFP4 || F == Format::GGUF)
                group.quantizedPhase(stream, n, p, shard.weights, tasks, mid, out, Gate);
            else
                group.shard(stream, n, shard, tasks, mid, out, Gate, F == Format::Int4, &send);
        } else {
            dim3 grid(p.width / 8, Routes, n);
            if constexpr (Gate)
                expertGate<F, true>
                    <<<grid, 256, 0, stream>>>(shard.weights, p.end, tasks, mid, {}, nullptr, nullptr, p);
            else
                expertDown<F, true><<<grid, 256, 0, stream>>>(shard.weights, p.end, tasks, mid, out, p);
        }
    }
    struct Reduction {
        B *dst = nullptr;
        const B *host = nullptr;
        cudaEvent_t ready = nullptr;
    };
    template <bool Gate, Format F>
    void phase(cudaStream_t stream, const Layer &l, Grouped group, Task *tasks, B *mid, B *out, int n,
               bool grouped, bool ep, bool directOut, Reduction sum) {
        auto reduce = [&](cudaStream_t s, Partition p, const B *gpu, const Task *routes, B *dst) {
            // Only access cold rows after the host callback completes.
            // A route's output never needs a full broadcast across PCIe.
            if (sum.ready)
                GPU(cudaStreamWaitEvent(s, sum.ready));
            combine<<<dim3(p.width / 64, n), 64, 0, s>>>(
                gpu, sum.host, routes, l.resident, dst, nullptr, p.col);
        };
        // With two-way P2P, send each W1 stripe directly to the opposite
        // rank while it sends its own. The writes target disjoint columns.
        bool exchange = duplex && !ep;
        // One direct peer can drain a full CTA stripe while W1 runs.
        // Fan-out to three peers stalls the MMA loop on long chunks.
        bool fused = Gate && F == Format::Int4 && grouped && mesh && duplex && l.resident == Experts;
        if (staged()) {
            if (Gate) {
                upload(stream, tasks, size_t(n) * sizeof(Task));
                if constexpr (F == Format::NVFP4)
                    upload(stream, l.experts.nv, l.resident * sizeof(NvScale), size_t(n) * sizeof(Task));
            } else if (!ep)
                upload(stream, mid, size_t(n) * Routes * Width * sizeof(B));
        }
        if (Gate || !ep)
            GPU(cudaEventRecord(signal, stream));
        for (auto &r : ranks) {
            auto shard = l.ranks[r->device];
            auto p = shard.part;
            GPU(cudaSetDevice(r->device));
            auto sub = r->stream;
            if (Gate || !ep)
                GPU(cudaStreamWaitEvent(sub, signal));
            const auto kind = staged() ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;
            if constexpr (Gate) {
                const Task *src = staged() ? reinterpret_cast<const Task *>(hostInput) : tasks;
                GPU(cudaMemcpyAsync(r->packets, src, n * sizeof(Task), kind, sub));
            } else if (!ep && !exchange && !mesh)
                GPU(cudaMemcpyAsync(r->mid, staged() ? hostInput : mid, size_t(n) * Routes * Width * sizeof(B),
                                    kind, sub));
            if constexpr (F == Format::NVFP4) {
                // Reuse a single scratch table across all layers, including
                // graph replay after a placement change.
                if constexpr (Gate)
                    if (p.begin < p.end) {
                        auto *src = shard.weights.nv;
                        if (staged())
                            src = reinterpret_cast<const NvScale *>(reinterpret_cast<Task *>(hostInput) + n) + p.begin;
                        GPU(cudaMemcpyAsync(r->nv, src, (p.end - p.begin) * sizeof(NvScale), kind, sub));
                    }
                shard.weights.nv = r->nv;
            }
            // Grouped W2 writes only its assigned routes and columns.
            // Writing them directly leaves r->out available during W1/W2.
            work<Gate, F>(sub, shard, r->group, r->packets, r->mid, directOut ? out : r->out, n, grouped,
                          fused ? peers(r->device, mid) : PeerRows{});
            if (!Gate || !ep) {
                int blocks = n * Routes * (p.width / 8) / 128;
                // W2 owns complete output columns for every route. Sum on
                // the owner before crossing PCIe, preserving the route order.
                if (sum.dst && p.width)
                    reduce(sub, p, r->out, r->packets, staged() ? hostOutput : sum.dst);
                else if (Gate && mesh && blocks && !fused)
                    exchangeRows<<<blocks, 128, 0, sub>>>(p, r->mid, peers(r->device, mid));
                else if (blocks && !fused && (Gate || !directOut))
                    gatherPart<<<blocks, 128, 0, sub>>>(p, r->packets, Gate ? r->mid : r->out,
                                                        staged() ? hostOutput : Gate ? mid : out);
                GPU(cudaEventRecord(r->ready, sub));
            }
            GPU(cudaGetLastError());
        }
        GPU(cudaSetDevice(0));
        work<Gate, F>(stream, l.ranks.front(), group, tasks, mid, out, n, grouped,
                      fused ? peers(0, mid) : PeerRows{});
        if (sum.dst && l.ranks.front().part.width)
            reduce(stream, l.ranks.front().part, out, tasks, sum.dst);
        if constexpr (Gate) {
            if (mesh) {
                auto p = l.ranks.front().part;
                int blocks = n * Routes * (p.width / 8) / 128;
                if (blocks && !fused)
                    exchangeRows<<<blocks, 128, 0, stream>>>(p, mid, peers(0, mid));
            } else if (exchange) {
                auto p = l.ranks.front().part;
                int blocks = n * Routes * (p.width / 8) / 128;
                if (blocks && l.ranks[1].part.width)
                    gatherPart<<<blocks, 128, 0, stream>>>(p, tasks, mid, ranks.front()->mid);
            }
        }
        if (!Gate || !ep) {
            for (auto &r : ranks)
                GPU(cudaStreamWaitEvent(stream, r->ready));
            if (staged()) {
                if (sum.dst)
                    collect(stream, sum.dst, n, Width, l.ranks.front().part.width);
                else if (!ep)
                    collect(stream, Gate ? mid : out, n * Routes, Width, l.ranks.front().part.width);
                else {
                    // EP assigns complete routes. Leave rank zero's rows intact.
                    auto p = l.ranks.front().part;
                    p.begin = p.end;
                    p.end = l.resident;
                    p.width = Width;
                    p.col = 0;
                    gatherPart<<<n * Routes * (Width / 8) / 128, 128, 0, stream>>>(p, tasks, hostOutput, out);
                }
            }
        }
    }
    template <Format F>
    void run(cudaStream_t s, const Layer &l, Grouped group, Task *tasks, B *mid, B *out, int n, bool grouped,
             bool ep, bool directOut, Reduction sum) {
        phase<true, F>(s, l, group, tasks, mid, out, n, grouped, ep, directOut, {});
        phase<false, F>(s, l, group, tasks, mid, out, n, grouped, ep, directOut, sum);
    }
};
} // namespace hy
