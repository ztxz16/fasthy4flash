#include "mla.cuh"
#include "device.cuh"
#include "parallel.cuh"
#include "decode_dispatch.cuh"
#include "vision.cuh"
#include "staging.cuh"
#include "draft.cuh"
#include "draft_attention.cuh"
#include "engram.cuh"
#include <algorithm>
#include <cstdio>
#include <chrono>

namespace hy {
namespace {
// cudaMemcpyPeerAsync cannot be captured on some driver versions. Use the
// peer mapping directly and keep each stage's graph local to its device.
__global__ void copyStreams(B *dst, const B *src) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    reinterpret_cast<Vec *>(dst)[index] = reinterpret_cast<const Vec *>(src)[index];
}
struct Resources {
    int device;
    cudaStream_t stream{}, side{}, upload{};
    cudaEvent_t packed{}, uploaded{};
    cudaEvent_t ready{}, finished{};
    cudaGraphExec_t draft{}, verify[18]{}, batch[9]{};
    cublasHandle_t handle{};
    Workspace dev;
    std::vector<void *> host;
    bool sealed = false;
    explicit Resources(int id) : device(id) {
        GPU(cudaSetDevice(device));
        GPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        GPU(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
        GPU(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        GPU(cudaEventCreateWithFlags(&finished, cudaEventDisableTiming));
        GPU(cublasCreate(&handle));
        GPU(cublasSetStream(handle, stream));
    }
    void enableUpload() {
        GPU(cudaStreamCreateWithFlags(&upload, cudaStreamNonBlocking));
        GPU(cudaEventCreateWithFlags(&packed, cudaEventDisableTiming));
        GPU(cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming));
    }
    ~Resources() {
        cudaSetDevice(device);
        cudaStreamSynchronize(stream);
        cudaStreamSynchronize(side);
        if (upload)
            cudaStreamSynchronize(upload);
        if (draft)
            cudaGraphExecDestroy(draft);
        for (auto v : verify)
            if (v)
                cudaGraphExecDestroy(v);
        for (auto v : batch)
            if (v)
                cudaGraphExecDestroy(v);
        cublasDestroy(handle);
        for (auto p : host)
            cudaFreeHost(p);
        cudaEventDestroy(ready);
        cudaEventDestroy(finished);
        cudaStreamDestroy(stream);
        cudaStreamDestroy(side);
        if (upload)
            cudaStreamDestroy(upload);
        if (packed)
            cudaEventDestroy(packed);
        if (uploaded)
            cudaEventDestroy(uploaded);
    }
    template <class T> T *allocate(size_t count, bool pinned = false) {
        require(!sealed, "Attempt to grow a sealed engine workspace");
        if (!pinned)
            return dev.allocate<T>(count);
        auto &p = host.emplace_back(nullptr);
        GPU(cudaMallocHost(&p, count * sizeof(T)));
        return static_cast<T *>(p);
    }
};
} // namespace

struct Engine::Impl {
    Options opts;
    int device, first, end;
    Impl *previous;
    std::unique_ptr<Impl> next;
    B *staging = nullptr;
    bool peer = false;
    std::unique_ptr<Store> owned;
    Store *store;
    std::unique_ptr<HostTeam> team;
    struct Sequence {
        std::vector<int> history;
        int memoLength = 0, memoNext = 0;
        bool memoScores = false;
        std::vector<float> scores;
        int used = 0, highWater = 0;
    } sequences[8];
    int current = 0, groups = 0;
    Sequence &seq() { return sequences[current]; }
    Placement *layout = nullptr, *layoutHost = nullptr;
    bool batching = false, indexQueries = false;
    Cache caches[Layers]{};
    Dispatch dispatch[Layers]{};
    DecodeSignals *signals = nullptr;
    bool capturingDecode = false;
    int *candidateRoutes = nullptr;
    RouteCounters routeCounters;
    Stripes stripes;
    Resources res;
    std::unique_ptr<DecodeService> service;
    cudaStream_t s;
    Matmul mm;
    Grouped group;
    int *counters, *input, *control, *result, *answer, *chosen;
    float *tmp, *post, *scores, *logits, *groupScores;
    B *h, *x, *y, *qa, *kva, *k, *q, *kv, *gate, *att, *shared, *gu, *up, *mid, *gpuOut, *cpuOut, *routed;
    B *keys, *queries, *weights, *memInput, *memStage, *memProj, *memX;
    Task *packets, *cpuPacket;
    // Live state across a suspended MoE. All transient GEMM and attention
    // buffers stay on the same stream and can be reused by the next chunk.
    struct Frame {
        int *input = nullptr;
        B *h, *memInput, *shared;
        Task *packets;
        float *post;
    } spare{};
    int prefix = 0, rewindRows = 0;
    bool pairWindows = false;
    struct Lookahead {
        Frame frame;
        int position = 0, high = 0, rows = 0, done = 0;
    };
    void exchangeFrame(Frame &f) {
        std::swap(input, f.input);
        std::swap(h, f.h);
        std::swap(memInput, f.memInput);
        std::swap(shared, f.shared);
        std::swap(packets, f.packets);
        std::swap(post, f.post);
    }
    void exchangeChunk(Lookahead &a, int &n) {
        exchangeFrame(a.frame);
        std::swap(seq().used, a.position);
        std::swap(seq().highWater, a.high);
        std::swap(n, a.rows);
        indexQueries = seq().used + n > 2048;
    }
    History providers[5]{};
    DraftPages draftPages[5]{};
    B *ring = nullptr, *draftH = nullptr, *low = nullptr;
    float *confidenceOut = nullptr, *hostConfidence = nullptr;
    int *predictions = nullptr;
    bool verifying = false;
    bool hasHidden = false;
    B *hostOut;
    ImageSpan *span = nullptr;
    ImageSpan imageLayout{};
    vision::Encoder encoder;
    ColdWorkspace cold;
    MlaWorkspace mla;
    explicit Impl(const std::string &path, Options o, int id = 0, Impl *prev = nullptr,
                  Store *resident = nullptr)
        : opts(o), device(id), first(Layers * id / o.pp), end(Layers * (id + 1) / o.pp), previous(prev),
          res(id), s(res.stream) {
        res.dev.init(id, o.deviceMB);
        GPU(cublasSetWorkspace(res.handle, res.allocate<Byte>(32ul << 20), 32ul << 20));
        if (!o.deviceCache.empty())
            opts.cache = o.deviceCache.at(device);
        require(o.chunk >= 1 && o.chunk <= 16384 && o.context >= 1 && o.context <= 1048576 && o.threads >= 1 &&
                    o.threads <= 512 && o.cache >= -1 && o.cache <= 2048,
                "Invalid engine options");
        for (int i = 0; i < o.batch; ++i) {
            sequences[i].history.resize(o.context + 2, 120002);
            if (o.history && !o.dfly)
                sequences[i].scores.resize(Vocab);
        }
        if (o.batch > 1) {
            layout = res.allocate<Placement>(o.batch);
            layoutHost = res.allocate<Placement>(o.batch, true);
        }
        groups = (o.context + 3) / 4;
        size_t n = opts.chunk = std::min(o.chunk, o.context);
        // Bound only the sliding attention write window. Global attention,
        // dense projections and routed experts still process the full chunk.
        bool compact = o.compactSliding && !o.history && o.fastPrefill && o.kvBits == 16 && o.dp == 1;
        rewindRows = compact ? std::min(opts.chunk, std::max(o.compactRewind, 32)) : opts.chunk;
        pairWindows = rewindRows < opts.chunk && initSliding(device);
        require(o.kvmem >= 0 && o.kvmem <= o.context && (!o.kvmem || o.kvmem >= opts.chunk),
                "kvmem must fit chunk and not exceed context");
        if (o.vision) {
            span = res.allocate<ImageSpan>(1);
            GPU(cudaMemsetAsync(span, 0, sizeof(ImageSpan), s));
            if (!previous)
                encoder.allocate(res, o.context);
        }
        if (o.tp > 1)
            stripes.init(o.tp, n, o.deviceMB);
        for (int rank = 1; rank < o.dp; ++rank) {
            int ok = 0;
            GPU(cudaDeviceCanAccessPeer(&ok, 0, rank));
            require(ok != 0, "Attention DP needs bidirectional peer access");
            auto rc = cudaDeviceEnablePeerAccess(rank, 0);
            if (rc == cudaErrorPeerAccessAlreadyEnabled)
                cudaGetLastError();
            else
                GPU(rc);
            auto &worker = *stripes.ranks[rank - 1];
            GPU(cudaSetDevice(rank));
            worker.slots = worker.alloc<Placement>(o.batch);
            worker.pos = worker.alloc<int>(3) + 2;
            GPU(cudaSetDevice(0));
        }
        cold.init(res, o);
        auto allocateCache = [&](Cache &c, int heads, int length, bool draft) {
            c.image = span;
            c.capacity = length;
            c.units = cacheUnits(o, heads, draft);
            c.hot = heads == 32 && o.kvmem ? o.kvmem : length;
            c.owners = o.dp;
            size_t perSlot = size_t(c.hot + (draft ? 8 : 0)) * heads * c.units;
            if (o.dp > 1)
                perSlot += size_t(length) * 64;
            c.kv = res.dev.persistent<B>(perSlot * ((o.batch + o.dp - 1) / o.dp));
            for (int rank = 1; rank < o.dp; ++rank) {
                GPU(cudaSetDevice(rank));
                c.peer[rank - 1] = stripes.ranks[rank - 1]->memory.persistent<B>(
                    perSlot * ((o.batch + o.dp - 1 - rank) / o.dp));
            }
            if (o.dp > 1)
                GPU(cudaSetDevice(0));
            if (c.hot < length)
                c.cold = res.allocate<B>(size_t(length - c.hot) * heads * c.units * o.batch, true);
        };
        for (int i = first; i < end; ++i) {
            auto &c = caches[i];
            bool global = sparse(i);
            int length = global ? o.context : std::min(o.context, 512 + rewindRows);
            allocateCache(c, global ? 32 : 64, length, false);
            c.pe = o.dp > 1 ? c.kv + size_t(c.hot) * (global ? 32 : 64) * c.units
                            : res.dev.persistent<B>(size_t(length) * 64 * o.batch);
            if (global && o.context > 2048) {
                // Only the last incomplete group needs old unpooled keys.
                // Allow a full chunk (including rewind) plus those three
                // keys, aligned so no four-key group straddles the wrap.
                c.tokenRows = Cache::poolRows(opts.chunk);
                c.tokens = res.dev.persistent<B>(c.tokenRows * 128ul * o.batch);
                c.groups = res.dev.persistent<B>(groups * 128ul * o.batch);
            }
        }
        if (o.dfly) {
            require(n >= size_t(o.dfly + 1), "DFly requires chunk and context >= dfly+1");
            for (int j = 0; j < 5; ++j) {
                auto &z = providers[j];
                allocateCache(z.cache, 32, o.context, true);
                z.cache.pe = caches[25 + 4 * j].pe;
                z.selected = res.allocate<int>(8 * 512);
                if (z.cache.cold)
                    draftPages[j].init(res, s, o.context);
            }
            ring = res.allocate<B>(8 * Hidden);
            draftH = res.allocate<B>(8 * Hidden);
            low = res.allocate<B>(128);
            confidenceOut = res.allocate<float>(8);
            hostConfidence = res.allocate<float>(8, true);
            predictions = res.allocate<int>(8, true);
        }
        // The CPU result buffer doubles as the staging window. Keep the
        // projection workspace adjacent for layers that do not need it
        // between the router and the expert reduction.
        cpuOut = res.allocate<B>(n * Routes * Width + Matmul::ScratchElements);
        mm = {s, res.handle, cpuOut + n * Routes * Width};
        group = {res.allocate<int>(n * Experts), res.allocate<Tile>(Experts + n * Routes / 8),
                 res.allocate<int>(Grouped::Counts)};
        counters = res.allocate<int>(n);
        GPU(cudaMemsetAsync(counters, 0, n * sizeof(int), s));
        input = res.allocate<int>(n + 3) + 2;
        control = res.allocate<int>(n + 3, true) + 2;
        result = res.allocate<int>(n);
        answer = res.allocate<int>(n, true);
        chosen = res.allocate<int>(n * 512);
        tmp = res.allocate<float>(n * 216);
        post = res.allocate<float>(n * 4);
        scores = res.allocate<float>(n * Experts);
        logits = res.allocate<float>((opts.dfly ? 8 : opts.batch) * Vocab);
        // Only the dense prefix uses the 2048-column attention scratch.
        // Longer chunks select groups per row and need only indexer space.
        size_t work = o.mla == Mla::Off && o.kvBits == 16 && o.fastPrefill && n >= 32 && o.context > 528
                          ? ((std::min<size_t>(n, 2048) + 15) / 16) * 16 * 32 * 2048
                          : 0;
        h = res.allocate<B>(n * 4 * Hidden);
        x = res.allocate<B>(n * Hidden);
        y = res.allocate<B>(n * Hidden);
        qa = res.allocate<B>(n * 1024);
        kva = res.allocate<B>(n * 576);
        k = res.allocate<B>(n * 512);
        // Attention and the FFN share the coordinator stream. All attention
        // workers join before the FFN, and lookahead never needs live GPU
        // expert output. Keep the asynchronous host results separate.
        constexpr size_t headSize = 64 * 256, kvSize = 64 * 448, dense = 13824;
        constexpr size_t elements = 3 * headSize + kvSize;
        static_assert(2 * Width <= dense);
        static_assert(2 * (dense + Routes * Width) <= elements && 5 * Hidden <= headSize);
        q = res.allocate<B>(n * elements);
        kv = q + n * headSize;
        gate = kv + n * kvSize;
        att = gate + n * headSize;
        // Global MLA uses 32 query heads and never expands KV. Selection
        // completes before either latent projection touches this region.
        constexpr size_t mlaHeads = 32 * 256;
        if (o.mla != Mla::Off && size_t(groups) * sizeof(float) <= (headSize - mlaHeads + kvSize) * sizeof(B))
            groupScores = reinterpret_cast<float *>(q + n * mlaHeads);
        else
            groupScores = res.allocate<float>(std::max(n * groups, work));
        shared = res.allocate<B>(n * Hidden);
        gu = q;
        up = gu + n * dense;
        mid = up + n * dense;
        gpuOut = mid + n * Routes * Width;
        routed = res.allocate<B>(n * Width);
        keys = res.allocate<B>(n * 128);
        queries = res.allocate<B>(n * 2048);
        weights = res.allocate<B>(n * 16);
        memInput = res.allocate<B>(n * 4 * Width);
        memStage = res.allocate<B>(n * 4 * Width, true);
        memProj = att;
        memX = res.allocate<B>(n * Width);
        packets = res.allocate<Task>(n);
        cpuPacket = res.allocate<Task>(n, true);
        hostOut = res.allocate<B>(n * Routes * Width, true);
        if (previous) {
            int direct = 0;
            GPU(cudaDeviceCanAccessPeer(&direct, device, previous->device));
            if (direct) {
                auto rc = cudaDeviceEnablePeerAccess(previous->device, 0);
                if (rc == cudaErrorPeerAccessAlreadyEnabled)
                    cudaGetLastError();
                else
                    GPU(rc);
                peer = true;
            } else
                staging = res.allocate<B>(n * 4 * Hidden, true);
        }
        bool overlap = o.fastPrefill && !o.gpu && !o.exchange && !o.spread && o.pp == 1 && o.tp == 1 &&
                       n >= 128 && 2 * n <= size_t(o.context) && opts.cache != 0;
        if (overlap) {
            spare = {res.allocate<int>(n + 3) + 2,   res.allocate<B>(n * 4 * Hidden),
                     res.allocate<B>(n * 4 * Width), res.allocate<B>(n * Hidden),
                     res.allocate<Task>(n),          res.allocate<float>(n * 4)};
        }
        if (o.mla != Mla::Off)
            mla.init(res, n, o.mla);
        if (!resident)
            owned = std::make_unique<Store>(path, opts, first, end);
        store = resident ? resident : owned.get();
        if (store->model.format == Format::NVFP4)
            for (auto &r : stripes.ranks) {
                GPU(cudaSetDevice(r->device));
                r->nv = r->alloc<NvScale>(Experts);
                GPU(cudaSetDevice(device));
            }
        if (opts.fastPrefill && initProjection(device)) {
            mm.fusedW8 = store->projectionScalesFit;
            mm.splitKV = true;
        }
        if (o.exchange && o.dfly && store->stats.hostLayers) {
            candidateRoutes = res.allocate<int>(Layers * MaxVerifyRows * Routes);
            for (int i = first; i < end; ++i)
                routeCounters.layer[i] = store->model.layers[i].counts;
        }
        if (store->stats.hostLayers) {
            team = std::make_unique<HostTeam>(
                o.threads, opts.chunk, store->model.format,
                std::min<size_t>(size_t(o.ssdCache * 1073741824.0), store->stats.hostBytes));
            if (team->slots())
                fprintf(stderr, "SSD expert_slots=%zu bytes=%zu\n", team->slots(),
                        team->slots() * expertBytes(store->model.format));
            fprintf(stderr, "HOST workers=%d shards=%d placement=%s\n", team->workers(), team->shards(),
                    team->shards() > 1 ? "numa" : "local");
        }
        int mapped = 0;
        if (team)
            GPU(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device));
        if (mapped && o.graph && o.batch == 1 && o.pp == 1 && o.dp == 1 && !o.disk) {
            signals = res.allocate<DecodeSignals>(1, true);
            service = std::make_unique<DecodeService>(signals, dispatch);
        }
        // With mapped host results, the normal H2D output buffer is free
        // for a bounded, per-layer window of heavily used CPU experts.
        bool canStage = mapped && opts.fastPrefill &&
                        (store->model.format == Format::NVFP4 || store->model.format == Format::GGUF) &&
                        opts.pp == 1 && opts.dp == 1;
        size_t stageSize = 0;
        B *hostSum = nullptr;
        for (int i = first; i < end; ++i) {
            auto &l = store->model.layers[i];
            if (i && !l.resident && !hostSum && opts.fastPrefill && n >= 128)
                hostSum = res.allocate<B>(n * Width, true);
            dispatch[i] = {team.get(), l.cold,  l.resident, 0,
                           cpuPacket,  hostOut, i,          l.resident ? nullptr : hostSum};
            if (i && canStage && l.resident > 0 && l.resident < Experts) {
                auto layout = stageLayout(l.cold);
                // The transfer overlaps the shared FFN. Only plain BF16
                // projections leave mm.scratch unused for that whole interval.
                auto plain = [](MatrixView m) { return !m.scale && !m.tails; };
                if (store->model.format == Format::GGUF && plain(l.gate) && plain(l.up) && plain(l.down))
                    dispatch[i].spare = Matmul::ScratchElements * sizeof(B);
                int slots = std::min(Experts - l.resident, layout.slots(n, dispatch[i].spare));
                if (slots)
                    stageSize = std::max(stageSize, layout.bytes(slots));
            }
        }
        if (stageSize) {
            res.enableUpload();
            auto stage = res.allocate<Byte>(stageSize, true);
            for (int i = std::max(1, first); i < end; ++i)
                if (dispatch[i].keep > 0 && dispatch[i].keep < Experts)
                    dispatch[i].stage = stage;
        }
        if (overlap && store->model.layers[Layers - 1].resident == 0) {
            int cut = 1;
            while (store->model.layers[cut].resident == Experts)
                ++cut;
            if (cut > 1)
                prefix = cut;
        }
        if (device + 1 < o.pp) {
            next = std::make_unique<Impl>(path, o, device + 1, this);
            GPU(cudaSetDevice(device));
        }
    }
    void memory(const Memory &e, int n, int id) {
        memoryNorm<<<dim3(16, n), 128, 0, s>>>(e, memInput + id * n * Width, memX);
        auto proj = [&](int i) { return Op{e.proj[i], memX, memProj + i * n * Hidden}; };
        mm.run(n, proj(0), proj(1), proj(2), proj(3), proj(4));
        memoryGates<<<dim3(4, n), 768, 0, s>>>(e, memProj, n, h, post);
        memoryAdd<<<n, 768, 0, s>>>(e, memProj + 4 * n * Hidden, h, post, input + 1);
    }
    void hyper(HC hc, int n, int rows = 8) {
        if (opts.fastPrefill && n >= 32 && rows == 8)
            hyperDotTile<<<dim3(24, (n + 7) / 8), 128, 0, s>>>(hc, h, tmp, n);
        else
            hyperDot<<<dim3(rows * 24, n), 128, 0, s>>>(hc, h, tmp, rows);
        hyperMixNorm<<<n, 768, 0, s>>>(hc, h, tmp, x, post, rows);
    }
    void attention(const Layer &l, int i, int n) {
        auto &a = l.a;
        auto c = caches[i];
        int heads = sparse(i) ? 32 : 64;
        if (batching)
            c.rows = layout;
        else if (current)
            c = c.slot(current, heads);
        auto ix = a.index;
        if (!indexQueries) {
            ix.query = {};
            ix.weight = {};
        }
        bool absorbed = heads == 32 && opts.mla != Mla::Off;
        if (c.cold)
            spill<<<dim3(absorbed ? 1 : 7, n), 256, 0, s>>>(c, input);
        if (!absorbed && n == 1 && !batching) {
            mm.run(n, {a.qa, x, qa}, {a.kva, x, kva}, {ix.key, x, keys}, {ix.weight, x, weights});
            latentNormalize<<<2, 256, 0, s>>>(input, c, a, qa, kva, k, heads);
            int blocks = (heads * (512 + 448) + ix.query.n) / 8;
            B *expanded = c.units == 448 ? nullptr : kv;
            if (a.qb.scale)
                expandQKV<true>
                    <<<blocks, 256, 0, s>>>(input, c, a, heads, qa, k, x, q, gate, queries, expanded);
            else
                expandQKV<false>
                    <<<blocks, 256, 0, s>>>(input, c, a, heads, qa, k, x, q, gate, queries, expanded);
            if (expanded)
                compressKV<<<heads, 64, 0, s>>>(input, c, expanded, heads);
        } else {
            mm.run(n, {a.qa, x, qa}, {a.kva, x, kva}, {ix.key, x, keys}, {ix.weight, x, weights});
            normQK<<<dim3(n, 2), 256, 0, s>>>(a, qa, kva, k);
            if (absorbed) {
                mm.run(n, {a.qb, qa, q}, {a.gate, x, gate}, {ix.query, qa, queries});
                packLatent<<<dim3(32, n), 64, 0, s>>>(c, k, kva, q, input);
            } else {
                mm.run(n, {a.qb, qa, q}, {a.gate, x, gate}, {a.kvb, k, kv}, {ix.query, qa, queries});
                if (heads != 64 || n <= rewindRows)
                    packKV<<<dim3(heads, n), 64, 0, s>>>(c, kv, kva, q, input, heads);
            }
        }
        if (c.groups) {
            dim3 normalize(indexQueries ? 17 : 1, n);
            if (n == 1 || batching)
                indexNormalize<true><<<normalize, 128, 0, s>>>(input, ix, keys, queries, c);
            else {
                indexNormalize<<<normalize, 128, 0, s>>>(input, ix, keys, queries, c);
                poolKeys<<<n, 128, 0, s>>>(input, ix, c);
            }
            if (indexQueries) {
                selectIndex(s, c, input, n, seq().used, !batching && opts.fastPrefill, queries, weights,
                            groupScores, groups, att, chosen);
            }
        }
        cold.stage(mm, c, input, chosen, n, verifying ? -1 : seq().highWater);
        bool tile = opts.fastPrefill && n >= 32 && (heads == 64 || seq().used + n <= 2048);
        auto launch = [&](int rank, cudaStream_t stream) {
            c.rank = rank;
            const int *base = input;
            if (rank) {
                auto &worker = *stripes.ranks[rank - 1];
                base = worker.pos;
                if (batching)
                    c.rows = worker.slots;
            } else if (batching)
                c.rows = layout;
            if (heads == 64 && n > rewindRows) {
                // Compact BF16 ring. The sparse indexer's key scratch is
                // available here for the 64 shared positional columns.
                launchSliding(stream, c, base, n, q, kva, kv, keys, gate, a.sink, att, pairWindows);
            } else if (c.units != 448) {
                if (heads == 32)
                    attend<32, false, true>
                        <<<dim3(heads, n), 256, 0, stream>>>(base, c, q, gate, a.sink, chosen, att);
                else
                    attend<64, false, true>
                        <<<dim3(heads, n), 256, 0, stream>>>(base, c, q, gate, a.sink, chosen, att);
            } else if (n <= 2 && heads == 32)
                attend<32, false, false, 32>
                    <<<dim3(heads, n), 1024, 0, stream>>>(base, c, q, gate, a.sink, chosen, att);
            else if (n <= 2)
                attend<64, false, false, 32>
                    <<<dim3(heads, n), 1024, 0, stream>>>(base, c, q, gate, a.sink, chosen, att);
            else if (tile)
                launchTiled(stream, c, base, heads, seq().used + n <= 528, n, q, gate, a.sink, att,
                            groupScores);
            else if (heads == 32 && !c.cold && n >= 32 && opts.fastPrefill)
                attend<32, false, false, 8, true>
                    <<<dim3(n, heads), 256, 0, stream>>>(base, c, q, gate, a.sink, chosen, att);
            else if (heads == 32)
                attend<32><<<dim3(heads, n), 256, 0, stream>>>(base, c, q, gate, a.sink, chosen, att);
            else
                attend<64><<<dim3(heads, n), 256, 0, stream>>>(base, c, q, gate, a.sink, chosen, att);
        };
        if (absorbed) {
            // MLA has half the query heads and no expanded KV. Both
            // 512-wide intermediates fit between its queries and gates.
            static_assert(32 * (256 + 2 * 512) <= 64 * (256 + 448) && Experts >= 32);
            B *proj = q + n * 32 * 256;
            mla.run(mm, a, c, input, chosen, n, q, gate, proj, proj + n * 32 * 512, scores, att);
        } else if (opts.dp == 1)
            launch(0, s);
        else {
            // The projections stay on the coordinator. Each attention worker
            // owns complete KV slots and only evaluates its own batch rows.
            int owner = current % opts.dp;
            GPU(cudaEventRecord(stripes.signal, s));
            for (int r = 1; r < opts.dp; ++r)
                if (batching || owner == r) {
                    auto &worker = *stripes.ranks[r - 1];
                    GPU(cudaSetDevice(r));
                    GPU(cudaStreamWaitEvent(worker.stream, stripes.signal));
                    if (i == first) {
                        GPU(cudaMemcpyAsync(worker.pos - 2, input - 2, 3 * sizeof(int),
                                            cudaMemcpyDeviceToDevice, worker.stream));
                        if (batching)
                            GPU(cudaMemcpyAsync(worker.slots, layout, n * sizeof(Placement),
                                                cudaMemcpyDeviceToDevice, worker.stream));
                    }
                    launch(r, worker.stream);
                    GPU(cudaGetLastError());
                    GPU(cudaEventRecord(worker.ready, worker.stream));
                }
            GPU(cudaSetDevice(0));
            if (batching || !owner)
                launch(0, s);
            for (int r = 1; r < opts.dp; ++r)
                if (batching || owner == r)
                    GPU(cudaStreamWaitEvent(s, stripes.ranks[r - 1]->ready));
        }
        if (opts.dfly && i >= 25 && sparse(i)) {
            int j = (i - 25) / 4;
            mm.run(n, {store->model.draft.layers[j].a.kvb, k, kv});
            if (providers[j].cache.cold)
                spill<<<dim3(7, n), 256, 0, s>>>(providers[j].cache, input);
            historyKV<<<dim3(7, n), 256, 0, s>>>(input, providers[j], kv, chosen, n);
        }
        mm.run(n, {a.out, att, y});
        if (n <= 8)
            residualDot<<<dim3(24, n), 768, 0, s>>>(l.attn, h, y, nullptr, post, l.mlp.fn, tmp);
        else
            residualNorm<<<n, 768, 0, s>>>(l.attn, h, y, nullptr, post);
    }
    void dense(const Layer &l, int n) {
        if (n >= 1024 && l.gate.n == Width && opts.fastPrefill &&
            (store->model.format == Format::GGUF || store->model.format == Format::NVFP4)) {
            // The concatenated result fits in gu (sized for the 13824-wide
            // dense layer). Compact it into up before the down projection.
            auto w = l.gate;
            w.n *= 2;
            mm.run(n, {w, x, gu});
            activatePair<<<dim3(Width / 256, n), 256, 0, s>>>(gu, up);
            mm.run(n, {l.down, up, shared});
            return;
        }
        if (n == 1 || (n <= 3 && !mm.verify))
            sharedFFN<<<dim3(l.gate.n / 8, n), 256, 0, s>>>(l.gate, l.up, x, gu);
        else {
            mm.run(n, {l.gate, x, gu}, {l.up, x, up});
            int count = l.gate.n * n;
            activate<<<(count + 255) / 256, 256, 0, s>>>(gu, up, gu, count);
        }
        mm.run(n, {l.down, gu, shared});
    }
    template <Format F> void expertGPU(const Layer &l, int n) {
        bool tiled = n >= 32 && opts.fastPrefill;
        if (opts.tp > 1) {
            stripes.run<F>(s, l, group, packets, mid, gpuOut, n, tiled, opts.ep > 1);
            return;
        }
        if (tiled) {
            if constexpr (F == Format::GGUF || F == Format::NVFP4)
                group.quantized(s, n, l.resident, l.experts, packets, mid, gpuOut);
            else
                group.run(s, n, l.resident, l.experts, packets, mid, gpuOut, F == Format::Int4);
            return;
        }
        dim3 grid(Width / 8, Routes, n);
        dim3 first = grid;
        if (n <= 8)
            first.y += 2;
        expertGate<F><<<first, 256, 0, s>>>(l.experts, l.resident, packets, mid, l.down, gu, shared);
        expertDown<F><<<grid, 256, 0, s>>>(l.experts, l.resident, packets, mid, gpuOut);
    }
    void moe(const Layer &l, int i, int n, Lookahead *ahead) {
        // With mapped CPU dispatch, publish the routes before completing
        // the shared gate/up. Its down projection still runs in expertGate.
        bool fuse = n <= 8 && l.resident > 0 && opts.tp == 1;
        bool mapped = capturingDecode && l.resident < Experts;
        int rows = Width + Experts + (fuse && !mapped ? Width : 0);
        bool large = n >= 128 && opts.fastPrefill && !l.router.scale && !l.in.scale;
        if (large) {
            // Keep FP32 router output and write BF16 latents directly to the
            // strided dispatch packets, without a scatter or CPU repack.
            const float one = 1, zero = 0;
            GPU(cublasGemmEx(res.handle, CUBLAS_OP_T, CUBLAS_OP_N, Experts, n, Hidden, &one, mm.dense(l.router),
                             CUDA_R_16BF, Hidden, x, CUDA_R_16BF, Hidden, &zero, scores, CUDA_R_32F, Experts,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            GPU(cublasGemmEx(res.handle, CUBLAS_OP_T, CUBLAS_OP_N, Width, n, Hidden, &one, mm.dense(l.in),
                             CUDA_R_16BF, Hidden, x, CUDA_R_16BF, Hidden, &zero, packets->x, CUDA_R_16BF,
                             sizeof(Task) / sizeof(B), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            topRoutes<<<n, 256, 0, s>>>(scores, l.bias, packets, l.map, l.counts, true);
        } else
            routerIn<<<dim3(rows / 8, n), 256, 0, s>>>(
                l.router, l.in, x, scores, packets, l.gate, l.up, gu, counters, l.bias, l.map, l.counts,
                verifying && l.map ? candidateRoutes + i * n * Routes : nullptr);
        int kstage = dispatch[i].staged(n);
        auto map = kstage ? reinterpret_cast<int *>(cpuOut) : nullptr;
        bool hostSum = dispatch[i].compact(n);
        if (mapped) {
            int blocks = fuse ? 1 + n * Width / 8 : 1;
            postExperts<<<blocks, fuse ? 256 : 512, 0, s>>>(signals, i, packets, cpuPacket, n, l.gate, l.up, x,
                                                            gu);
        } else if (l.resident < Experts) {
            // A side stream runs the host work between ordered copies. Its
            // callback never calls CUDA. The main stream runs the shared FFN.
            GPU(cudaEventRecord(res.ready, s));
            GPU(cudaStreamWaitEvent(res.side, res.ready));
            GPU(cudaMemcpyAsync(cpuPacket, packets, n * sizeof(Task), cudaMemcpyDeviceToHost, res.side));
            // Fork the transfer from the callback stream after packing.
            // HostTeam then runs the remaining routes concurrently with DMA.
            if (kstage) {
                GPU(cudaLaunchHostFunc(res.side, Dispatch::pack, &dispatch[i]));
                GPU(cudaEventRecord(res.packed, res.side));
                GPU(cudaStreamWaitEvent(res.upload, res.packed));
                GPU(cudaMemcpyAsync(cpuOut, dispatch[i].stage, stageLayout(l.cold).bytes(kstage),
                                    cudaMemcpyHostToDevice, res.upload));
                GPU(cudaEventRecord(res.uploaded, res.upload));
            }
            GPU(cudaLaunchHostFunc(res.side, Dispatch::run, &dispatch[i]));
            if (!kstage)
                GPU(cudaMemcpyAsync(cpuOut, hostSum ? dispatch[i].sum : hostOut,
                                    n * (hostSum ? 1 : Routes) * Width * sizeof(B), cudaMemcpyHostToDevice,
                                    res.side));
            GPU(cudaEventRecord(res.finished, res.side));
        }
        if (!fuse)
            dense(l, n);
        if (l.resident) {
            switch (store->model.format) {
            case Format::Int4:
                expertGPU<Format::Int4>(l, n);
                break;
            case Format::BF16:
                expertGPU<Format::BF16>(l, n);
                break;
            case Format::NVFP4:
                expertGPU<Format::NVFP4>(l, n);
                break;
            case Format::GGUF:
                expertGPU<Format::GGUF>(l, n);
                break;
            }
        }
        // Reuse the resident route scratch after its W2 finishes. The
        // original slot numbers keep both writes to gpuOut disjoint.
        if (kstage) {
            GPU(cudaStreamWaitEvent(s, res.uploaded));
            auto gu = reinterpret_cast<const Byte *>(map + Experts);
            Expert e{
                gu, gu + 2 * kstage * stageLayout(l.cold).gu, nullptr, nullptr, l.cold.guType, l.cold.downType};
            group.quantized(s, n, kstage, e, packets, mid, gpuOut, map);
        }
        // Only fully host-routed layers leave gpuOut available. The next
        // chunk cannot cross the first host layer, so it cannot touch the
        // active callback, host packet, CPU results or side-stream events.
        if (ahead && !l.resident && ahead->done < prefix) {
            // Large expert tiles leave room to advance more of the next
            // chunk when almost all experts are on the device.
            const int credit = n >= 1024 ? 4 : 3;
            int remaining = end - i;
            int count = std::min(credit, (prefix - ahead->done + remaining - 1) / remaining);
            int stop = ahead->done + count;
            exchangeChunk(*ahead, n);
            layers(ahead->done, stop, n, nullptr);
            exchangeChunk(*ahead, n);
            ahead->done = stop;
        }
        if (mapped)
            waitExperts<<<1, 1, 0, s>>>(signals, i);
        else if (l.resident < Experts)
            GPU(cudaStreamWaitEvent(s, res.finished));
        if (!hostSum)
            combine<<<dim3(Width / 256, n), 256, 0, s>>>(gpuOut, (capturingDecode || kstage) ? hostOut : cpuOut,
                                                         packets, l.resident, routed, map);
        mm.run(n, {l.out, hostSum ? cpuOut : routed, y});
        if (n <= 8 && i + 1 < end && !memoryLayer(i + 1))
            residualDot<<<dim3(24, n), 768, 0, s>>>(l.mlp, h, y, shared, post,
                                                    store->model.layers[i + 1].attn.fn, tmp);
        else
            residualNorm<<<n, 768, 0, s>>>(l.mlp, h, y, shared, post);
    }
    void beginChunk(int n) {
        auto &m = store->model;
        GPU(cudaMemcpyAsync(input - 2, control - 2, (n + 3) * sizeof(int), cudaMemcpyHostToDevice, s));
        if (batching)
            GPU(cudaMemcpyAsync(layout, layoutHost, n * sizeof(Placement), cudaMemcpyHostToDevice, s));
        GPU(cudaMemcpyAsync(memInput, memStage, n * 4 * Width * sizeof(B), cudaMemcpyHostToDevice, s));
        if (!previous)
            embed<<<dim3(Hidden / 256, n), 256, 0, s>>>(m.embed, input + 1, h, span, encoder.output);
        else if (peer)
            copyStreams<<<n * 4 * Hidden / (256 * 8), 256, 0, s>>>(h, previous->h);
        else
            GPU(cudaMemcpyAsync(h, staging, n * 4 * Hidden * sizeof(B), cudaMemcpyHostToDevice, s));
    }
    void layers(int from, int to, int n, Lookahead *ahead) {
        auto &m = store->model;
        for (int i = from; i < to; ++i) {
            auto &l = m.layers[i];
            if (memoryLayer(i))
                memory(l.mem, n, i / 10);
            if (n <= 8 && i > first && !memoryLayer(i))
                hyperMixNorm<<<n, 768, 0, s>>>(l.attn, h, tmp, x, post, 8);
            else
                hyper(l.attn, n);
            attention(l, i, n);
            if (n <= 8)
                hyperMixNorm<<<n, 768, 0, s>>>(l.mlp, h, tmp, x, post, 8);
            else
                hyper(l.mlp, n);
            if (i)
                moe(l, i, n, ahead);
            else {
                dense(l, n);
                residualNorm<<<n, 768, 0, s>>>(l.mlp, h, shared, nullptr, post);
            }
        }
    }
    void finishChunk(int n, bool emit) {
        auto &m = store->model;
        if (next && next->staging)
            GPU(cudaMemcpyAsync(next->staging, h, n * 4 * Hidden * sizeof(B), cudaMemcpyDeviceToHost, s));
        if (!next && emit) {
            hyper(m.final, n, 4);
            if (opts.dfly)
                remember<<<dim3(Hidden / 256, std::min(n, 8)), 256, 0, s>>>(input, x, n, ring);
            int rows = verifying || batching ? n : 1;
            if (verifying || batching)
                projectHead(s, m.head, x, n, logits);
            else
                head<<<Vocab / 8, 256, 0, s>>>(m.head, x + (n - 1) * Hidden, logits);
            argmax<<<rows, 1024, 0, s>>>(logits, result);
            if (verifying && candidateRoutes)
                commitRoutes<<<Layers, n * Routes, 0, s>>>(routeCounters, candidateRoutes, input + 1, result);
            GPU(cudaMemcpyAsync(answer, result, rows * sizeof(int), cudaMemcpyDeviceToHost, s));
        }
        GPU(cudaGetLastError());
    }
    void forward(int n, bool emit) {
        beginChunk(n);
        layers(first, end, n, nullptr);
        finishChunk(n, emit);
    }
    int pipeline(const int *ids, int remaining, int n, bool emit) {
        // Every layer sees chunks in chronological order, including sliding
        // ring writes, index pooling and KV spill. Keep the original GEMM
        // shapes even when the last chunk is shorter than its predecessor.
        Lookahead ahead{spare};
        struct Restore {
            Impl *engine;
            Lookahead &ahead;
            ~Restore() {
                // Decode graphs capture fixed pointers, even after an odd
                // number of frame swaps or an exception while enqueueing.
                if (engine->h == engine->spare.h)
                    engine->exchangeFrame(ahead.frame);
            }
        } restore{this, ahead};
        beginChunk(n);
        while (remaining > n) {
            layers(ahead.done, prefix, n, nullptr);
            // Both pinned staging buffers and the worker team are now free.
            GPU(cudaStreamSynchronize(s));
            ids += n;
            remaining -= n;
            ahead.rows = std::min(n, remaining);
            ahead.position = seq().used + n;
            ahead.high = std::max(seq().highWater, ahead.position + ahead.rows);
            ahead.done = 0;
            control[-2] = seq().highWater;
            control[-1] = ahead.high;
            control[0] = ahead.position;
            exchangeChunk(ahead, n);
            std::copy_n(ids, n, control + 1);
            prepare(current, 0, n, ids, n);
            beginChunk(n);
            exchangeChunk(ahead, n);
            layers(prefix, end, n, &ahead);
            exchangeChunk(ahead, n);
        }
        if (n != opts.chunk) {
            // The previous suffix's host callbacks still reference dispatch.
            // All of them must finish before changing their row counts.
            GPU(cudaStreamSynchronize(s));
            for (auto &d : dispatch)
                d.rows = n;
        }
        layers(ahead.done, end, n, nullptr);
        finishChunk(n, emit);
        return n;
    }
    template <bool Packed> void correct(const Draft &d, int t) {
        correctGate<Packed><<<Hidden / 8, 256, 0, s>>>(d.gate, d.up, memProj, gu);
        correctLow<Packed><<<16, 256, 0, s>>>(d.down, gu, d.slot + t, low);
        correctLogits<Packed><<<Vocab / 8, 256, 0, s>>>(d.out, low, logits + t * Vocab);
    }
    void propose() {
        const auto &m = store->model;
        auto &d = m.draft;
        int n = opts.dfly;
        mm.verify = true;
        GPU(cudaMemcpyAsync(input - 2, control - 2, 4 * sizeof(int), cudaMemcpyHostToDevice, s));
        draftInit<<<n, 256, 0, s>>>(input, m.embed, ring, d.embedNorm, d.targetNorm, draftH, memProj);
        mm.run(1, {d.fuse, memProj, y});
        fuse012<<<dim3(Hidden / 256, std::min(n, 3)), 256, 0, s>>>(draftH, y, d.gates[0], d.gates[1],
                                                                   d.gates[2]);
        for (int j = 0; j < 5; ++j) {
            auto &l = d.layers[j];
            auto &a = l.a;
            auto &provider = providers[j];
            draftNorm<<<n, 256, 0, s>>>(draftH, l.input, x, j ? shared : nullptr);
            mm.run(n, {a.qa, x, qa}, {a.kva, x, kva});
            normQK<<<dim3(n, 2), 256, 0, s>>>(a, qa, kva, k);
            mm.run(n, {a.qb, qa, q}, {a.gate, x, gate}, {a.kvb, k, kv});
            Cache future = provider.cache;
            future.kv += size_t(future.hot) * 32 * 448;
            future.hot = 8;
            packKV<<<dim3(32, n), 64, 0, s>>>(future, kv, kva, q, input, 32);
            Cache history = provider.cache;
            if (history.cold)
                draftPages[j].gather(s, history, input, provider.selected);
            attendDraft(mm, input, history, q, gate, a.sink, provider.selected, att, n);
            mm.run(n, {a.out, att, y});
            draftNorm<<<n, 256, 0, s>>>(draftH, l.post, x, y, l.after);
            mm.run(n, {l.gate, x, gu}, {l.up, x, up});
            activate<<<n * 9216 / 256, 256, 0, s>>>(gu, up, gu, n * 9216);
            mm.run(n, {l.down, gu, shared});
        }
        draftNorm<<<n, 256, 0, s>>>(draftH, d.finalNorm, x, shared);
        mm.verify = false;
        projectHead(s, d.head, x, n, logits);
        for (int t = 0; t < n; ++t) {
            previousToken<<<1, 256, 0, s>>>(t ? result + t - 1 : input + 1, m.embed, x + t * Hidden,
                                            d.hiddenNorm, d.prevNorm, memProj);
            if (d.packed)
                correct<true>(d, t);
            else
                correct<false>(d, t);
            confidence<<<1, 256, 0, s>>>(d.confidence, d.bias, x + t * Hidden, low, confidenceOut + t);
            argmax<<<1, 1024, 0, s>>>(logits + t * Vocab, result + t);
        }
        GPU(cudaMemcpyAsync(predictions, result, n * sizeof(int), cudaMemcpyDeviceToHost, s));
        GPU(cudaMemcpyAsync(hostConfidence, confidenceOut, n * sizeof(float), cudaMemcpyDeviceToHost, s));
        GPU(cudaGetLastError());
    }
    template <class Fn> void capture(cudaGraphExec_t &exec, Fn fn) {
        cudaGraph_t graph{};
        GPU(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        try {
            fn();
        } catch (...) {
            cudaSetDevice(device);
            cudaStreamEndCapture(s, &graph);
            if (graph)
                cudaGraphDestroy(graph);
            throw;
        }
        GPU(cudaStreamEndCapture(s, &graph));
        auto result = cudaGraphInstantiate(&exec, graph, 0);
        GPU(cudaGraphDestroy(graph));
        GPU(result);
    }
    // Graph parameters are stable pointers to the request control buffers.
    // Capture every supported shape before accepting the first request.
    void seal() {
        GPU(cudaSetDevice(device));
        GPU(cudaStreamSynchronize(s));
        if (opts.graph) {
            if (opts.dfly)
                capture(res.draft, [&] { propose(); });
            capturingDecode = signals != nullptr;
            for (int phase = 0; phase <= (opts.context > 2048); ++phase) {
                indexQueries = phase != 0;
                for (int n = 1; n <= opts.dfly + 1; ++n) {
                    verifying = mm.verify = n > 1;
                    capture(res.verify[phase * 9 + (verifying ? n : 0)], [&] { forward(n, true); });
                    ++store->stats.graphs;
                }
            }
            verifying = false;
            capturingDecode = false;
            if (opts.batch > 1) {
                batching = mm.verify = true;
                indexQueries = opts.context > 2048;
                for (int n = 1; n <= opts.batch; ++n) {
                    capture(res.batch[n], [&] { forward(n, true); });
                    ++store->stats.graphs;
                }
            }
            batching = mm.verify = indexQueries = false;
        }
        res.dev.seal();
        for (auto &rank : stripes.ranks)
            rank->memory.seal();
        res.sealed = true;
        if (next)
            next->seal();
        GPU(cudaSetDevice(device));
    }
    int speculate(int anchor, int limit, int *out, int &proposed, double *draftSeconds,
                  const std::function<bool(int)> &mayStop) {
        auto &used = seq().used;
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        int width = opts.dfly;
        require(width > 0 && used > 0 && hasHidden && unsigned(anchor) < Vocab && limit > 0 && out &&
                    opts.context - used > width,
                "DFly requires an anchor, accepted history and enough KV capacity");
        GPU(cudaSetDevice(device));
        control[-1] = seq().highWater;
        control[0] = used;
        control[1] = anchor;
        if (opts.graph)
            GPU(cudaGraphLaunch(res.draft, s));
        else
            propose();
        GPU(cudaStreamSynchronize(s));
        // Never verify across a placement change. The next token must
        // see the same CPU/GPU owners as in a one-row greedy step.
        if (opts.exchange)
            limit = std::min(limit, store->exchangeWindow());
        int block[8] = {anchor};
        proposed = 0;
        while (proposed < width && proposed + 1 < limit && hostConfidence[proposed] >= opts.confidence &&
               unsigned(predictions[proposed]) < Vocab) {
            if (mayStop && mayStop(predictions[proposed]))
                break;
            block[proposed + 1] = predictions[proposed];
            ++proposed;
        }
        if (draftSeconds)
            *draftSeconds = std::chrono::duration<double>(Clock::now() - start).count();
        int before = used;
        verifying = mm.verify = proposed > 0;
        try {
            step(block, proposed + 1, true, nullptr);
        } catch (...) {
            verifying = mm.verify = false;
            throw;
        }
        verifying = mm.verify = false;
        int count = 0;
        do {
            out[count] = answer[count];
            ++count;
        } while (count <= proposed && answer[count - 1] == block[count]);
        if (opts.exchange && proposed)
            store->update(count);
        store->stats.draft += proposed;
        store->stats.accepted += count - 1;
        used = before + count;
        return count;
    }
    void prepare(int slot, int row, int n, const int *ids, int stride) {
        auto &z = sequences[slot];
        auto begin = z.history.data() + z.used + 2;
        std::copy_n(ids, n, begin);
        // Parallelize the independent random reads, especially demand faults
        // on sparse mmap tables. The history is immutable during this phase.
        auto lookup = [&](int t) {
            for (int i = 1; i < Layers; i += 10)
                if (i >= first && i < end && memoryLayer(i))
                    gather(store->model.layers[i].mem, i, begin + t,
                           memStage + ((i / 10) * stride + row + t) * Width);
        };
        if (team && n >= 32 && opts.engram != Engram::Cuda)
            team->parallelFor(n, &lookup, [](void *ctx, int t) { (*static_cast<decltype(lookup) *>(ctx))(t); });
        else
            for (int t = 0; t < n; ++t)
                lookup(t);
    }
    int step(const int *ids, int count, bool emit, float *out, const int *slots = nullptr,
             int *results = nullptr, float *const *batchLogits = nullptr) {
        GPU(cudaSetDevice(device));
        batching = slots != nullptr;
        int n = prefix && !batching ? std::min(opts.chunk, count) : count;
        // Keys are still built before position 2048. Scoring starts only
        // once a query can exclude a complete group.
        indexQueries = opts.context > 2048 && (batching || seq().used + n > 2048);
        mm.verify = verifying || batching;
        control[-2] = control[-1] = control[0] = 0;
        if (batching) {
            for (int t = 0; t < n; ++t) {
                auto &z = sequences[slots[t]];
                layoutHost[t] = {slots[t], z.used, z.highWater, std::max(z.highWater, z.used + 1)};
                prepare(slots[t], t, 1, ids + t, n);
            }
        } else {
            auto &z = seq();
            control[-2] = z.highWater;
            control[-1] = z.highWater = std::max(z.highWater, z.used + n);
            control[0] = z.used;
            prepare(current, 0, n, ids, n);
        }
        std::copy_n(ids, n, control + 1);
        for (auto &d : dispatch)
            d.rows = n;
        if ((batching || (!current && (n == 1 || verifying))) && emit && opts.graph) {
            auto &exec = batching ? res.batch[n] : res.verify[(indexQueries ? 9 : 0) + (verifying ? n : 0)];
            if (service && !batching)
                service->run(exec, s);
            else
                GPU(cudaGraphLaunch(exec, s));
        } else if (count > n)
            n = pipeline(ids, count, n, emit);
        else
            forward(n, emit);
        if (!next && emit && out)
            GPU(cudaMemcpyAsync(out, logits, sizeof(float) * Vocab, cudaMemcpyDeviceToHost, s));
        if (!next && batchLogits)
            for (int t = 0; t < n; ++t)
                if (batchLogits[t])
                    GPU(cudaMemcpyAsync(batchLogits[t], logits + t * Vocab, sizeof(float) * Vocab,
                                        cudaMemcpyDeviceToHost, s));
        GPU(cudaStreamSynchronize(s));
        if (opts.exchange && !verifying)
            store->update(n);
        if (batching || verifying || (n == 1 && seq().used > 0))
            store->stats.lastBatch = batching ? n : 1;
        if (batching) {
            for (int t = 0; t < n; ++t) {
                auto &z = sequences[slots[t]];
                z.highWater = layoutHost[t].high;
                ++z.used;
            }
            ++store->stats.batches;
            store->stats.batchRows += n;
        } else
            seq().used += n;
        if (next)
            return next->step(ids, n, emit, out, slots, results, batchLogits);
        if (emit)
            for (int i = 0; i < (verifying || batching ? n : 1); ++i)
                require(unsigned(answer[i]) < Vocab, "Non-finite prediction");
        if (results)
            std::copy_n(answer, n, results);
        hasHidden = emit;
        return emit ? *answer : -1;
    }
};
Engine::Engine(const std::string &dir, Options opts) : Engine(dir, std::move(opts), nullptr) {
}
Engine::Engine(const std::string &dir, Options opts, Store *resident) {
    int count = 0;
    GPU(cudaGetDeviceCount(&count));
    require(opts.deviceMB >= 0 && opts.deviceMB <= 2097152, "Invalid --device-mb");
    require(opts.pp >= 1 && opts.pp <= count && opts.pp <= Layers, "Invalid PP stage count");
    require(opts.mla == Mla::Off || opts.mla == Mla::Native || opts.mla == Mla::FlashInfer,
            "Invalid MLA backend");
    require(opts.mla == Mla::Off || (opts.dp == 1 && opts.kvBits == 16), "MLA requires BF16 KV and dp=1");
    require(opts.kvBits == 16 || opts.kvBits == 8 || opts.kvBits == 4, "Invalid KV precision");
    require(opts.loadThreads >= 1 && opts.loadThreads <= 256, "Invalid loader concurrency");
    require(opts.tp > 0 && opts.tp <= count && opts.tp <= 8 && 24 % opts.tp == 0,
            "TP requires 1, 2, 3, 4, 6 or 8 devices");
    require(opts.ep == 1 || (opts.ep == opts.tp && Experts % opts.ep == 0), "EP must be 1 or equal TP");
    require(opts.dp >= 1 && opts.dp <= opts.batch && opts.tp % opts.dp == 0 &&
                (opts.dp == 1 || (opts.gpu && opts.ep == opts.tp && !opts.kvmem)),
            "DP requires GPU experts, full EP, batch >= DP, DP dividing TP and KVMem off");
    require(opts.tp == 1 || opts.pp == 1, "TP cannot combine with PP");
    require(opts.deviceCache.empty() || opts.deviceCache.size() == size_t(std::max(opts.pp, opts.tp)),
            "Expected one expert budget per device");
    for (auto cap : opts.deviceCache)
        require(cap >= 0 && cap <= 2048, "Invalid device budget");
    require(opts.dfly >= 0 && opts.dfly <= 7 && opts.confidence >= 0 && opts.confidence <= 1,
            "DFly candidates must be 0..7, confidence 0..1");
    require(!opts.dfly || opts.pp == 1, "DFly needs single-device KV providers");
    require(opts.exchange >= 0 && opts.exchange <= Experts && opts.layers >= 0 && opts.layers <= 41,
            "Invalid layers or exchange count");
    require(opts.ssdCache >= 0 && opts.ssdCache <= 2048, "Invalid SSD cache size");
    require(!opts.ssdCache || (opts.disk && !opts.gpu && !opts.exchange && opts.pp == 1 && opts.tp == 1),
            "SSD cache requires single GPU, --disk and no exchange");
    require(!opts.spread || (!opts.disk && !opts.gpu && !opts.exchange && opts.pp == 1),
            "--spread requires static CPU/GPU placement without PP or disk experts");
    require(!opts.exchange || (!opts.disk && !opts.gpu),
            "Exclusive exchange requires writable CPU expert storage");
    require(opts.batch >= 1 && opts.batch <= 8 && opts.batch <= std::min(opts.context, opts.chunk),
            "batch must be 1..8 and fit context and chunk");
    require(!opts.vision || (!opts.dfly && opts.batch == 1 && !opts.history),
            "Image inputs require batch=1 without prefix reuse or DFly");
    require(opts.batch == 1 || !opts.dfly, "DFly requires batch=1");
    require(!resident || (opts.pp == 1 && opts.tp == 1 && opts.exchange == 0),
            "Resident weights require a fixed single-device partition");
    p = std::make_unique<Impl>(dir, opts, 0, nullptr, resident);
    p->seal();
}
Engine::~Engine() = default;
Stats Engine::stats() const {
    Stats total{};
    for (auto stage = p.get(); stage; stage = stage->next.get()) {
        auto &x = stage->store->stats;
        total.deviceBytes += x.deviceBytes;
        total.expertBytes += x.expertBytes;
        total.hostBytes += x.hostBytes;
        total.tableBytes += x.tableBytes;
        total.hostLayers += x.hostLayers;
        total.graphs += x.graphs;
        if (stage->team) {
            total.hits += stage->team->hits();
            total.lookups += stage->team->lookups();
        }
        total.hits += x.hits;
        total.lookups += x.lookups;
        total.exchanged += x.exchanged;
    }
    total.draft = p->store->stats.draft;
    total.accepted = p->store->stats.accepted;
    total.lastBatch = p->store->stats.lastBatch;
    total.batches = p->store->stats.batches;
    total.batchRows = p->store->stats.batchRows;
    return total;
}
int Engine::size() const {
    return p->seq().used;
}
void Engine::select(int slot) {
    require(unsigned(slot) < unsigned(p->opts.batch), "Invalid sequence slot");
    for (auto stage = p.get(); stage; stage = stage->next.get())
        stage->current = slot;
}
void Engine::decode(const int *slots, const int *tokens, int n, int *outputs, float *const *logits) {
    require(slots && tokens && outputs && n > 0 && n <= p->opts.batch && p->opts.batch > 1,
            "Invalid decode batch");
    unsigned mask = 0;
    for (int i = 0; i < n; ++i) {
        int k = slots[i];
        require(unsigned(k) < unsigned(p->opts.batch) && !(mask & (1u << k)),
                "Invalid or duplicate batch slot");
        require(unsigned(tokens[i]) < Vocab && p->sequences[k].used < p->opts.context,
                "Invalid token or context exceeded");
        mask |= 1u << k;
    }
    p->step(tokens, n, true, nullptr, slots, outputs, logits);
}
int Engine::prefill(const int *tokens, int count, int &cached, float *logits) {
    require(p->opts.history && tokens && count > 0 && count <= p->opts.context, "Invalid text prefix");
    auto &z = p->seq();
    int n = 0;
    while (n < z.used && n < count && z.history[n + 2] == tokens[n])
        ++n;
    // Re-running only the last token of a full prompt can change the dot
    // product order from GEMM to GEMV. Reuse the original prediction if
    // the complete prefix is still retained. DFly also needs its anchor state.
    if (n == count && z.memoLength == count && z.highWater - n <= p->opts.chunk && (!logits || z.memoScores)) {
        rewind(n);
        if (logits)
            std::copy_n(z.scores.data(), Vocab, logits);
        cached = n;
        return z.memoNext;
    }
    if (n == count)
        --n;
    if (z.highWater - n > p->opts.chunk)
        n = 0;
    rewind(n);
    cached = n;
    int next = append(tokens + n, count - n, logits);
    if (!p->opts.dfly) {
        z.memoLength = count;
        z.memoNext = next;
        z.memoScores = logits != nullptr;
        if (logits)
            std::copy_n(logits, Vocab, z.scores.data());
    }
    return next;
}
void Engine::setImage(const Image &image, int firstToken) {
    require(p->opts.vision && !size() && image.height >= 32 && image.width >= 32 && image.height % 32 == 0 &&
                image.width % 32 == 0 && int64_t(image.height) * image.width <= (1 << 22) &&
                image.rgb.size() == size_t(image.height) * image.width * 3 && firstToken >= 0 &&
                firstToken <= p->opts.context - image.tokens(),
            "Invalid image size or position");
    GPU(cudaSetDevice(0));
    auto &layout = p->imageLayout;
    require(layout.count < 8 && layout.used + image.tokens() <= 8192, "Too many visual tokens");
    if (layout.count) {
        const auto &prev = layout.grids[layout.count - 1];
        require(prev.begin + prev.rows * prev.cols <= firstToken, "Overlapping images");
    }
    p->encoder.run(p->mm, p->store->model.vision, image, layout.used);
    layout.grids[layout.count++] = {firstToken, image.height / 32, image.width / 32 + 1, layout.used};
    layout.used += image.tokens();
    for (auto stage = p.get(); stage; stage = stage->next.get()) {
        GPU(cudaSetDevice(stage->device));
        GPU(cudaMemcpyAsync(stage->span, &layout, sizeof(layout), cudaMemcpyHostToDevice, stage->s));
        GPU(cudaStreamSynchronize(stage->s));
    }
}
void Engine::reset() {
    rewind(0);
}
void Engine::rewind(int length) {
    require(length >= 0 && length <= p->seq().used &&
                (length == 0 || p->seq().highWater - length <= p->rewindRows),
            "Rewind exceeds sliding cache retention");
    for (auto stage = p.get(); stage; stage = stage->next.get()) {
        for (auto &r : stage->draftPages)
            r.reset(stage->s);
        stage->seq().used = length;
        stage->hasHidden = false;
        if (length < stage->seq().memoLength)
            stage->seq().memoLength = 0;
        if (!length) {
            stage->seq().highWater = 0;
            if (stage->span) {
                stage->imageLayout = {};
                GPU(cudaSetDevice(stage->device));
                GPU(cudaMemsetAsync(stage->span, 0, sizeof(ImageSpan), stage->s));
            }
        }
    }
}
int Engine::speculate(int anchor, int limit, int *out, int &proposed, double *draftSeconds) {
    return p->speculate(anchor, limit, out, proposed, draftSeconds, {});
}
int Engine::speculate(int anchor, int limit, int *out, int &proposed, double *draftSeconds,
                      const std::function<bool(int)> &mayStop) {
    return p->speculate(anchor, limit, out, proposed, draftSeconds, mayStop);
}
int Engine::append(const int *ids, int count, float *logits) {
    require(ids && count > 0 && count <= p->opts.context - p->seq().used, "Input exceeds context");
    for (int i = 0; i < count; ++i)
        require(unsigned(ids[i]) < Vocab, "Invalid token id");
    while (count > p->opts.chunk) {
        int rows = p->opts.chunk;
        if (p->prefix) {
            int tail = count % rows;
            if (!tail || tail >= 128)
                break;
            rows = count - tail;
        }
        p->step(ids, rows, false, nullptr);
        ids += rows;
        count -= rows;
    }
    return p->step(ids, count, true, logits);
}
} // namespace hy
