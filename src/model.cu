#include "mla.cuh"
#include "selection.h"
#include "attention_mma.cuh"
#include "device.cuh"
#include "parallel.cuh"
#include "decode_dispatch.cuh"
#include "vision.cuh"
#include "staging.cuh"
#include "draft.cuh"
#include "draft_attention.cuh"
#include "draft_mma.cuh"
#include "engram.cuh"
#include "draft_window.h"
#include <algorithm>
#include <cstdio>
#include <chrono>

namespace hy {
namespace {
// Independent CTA roles publish MLA and index data in one pass. Only
// the rotary attention heads depend on completion of the TP projections.
__global__ void publishLatent(Cache c, const int *base, const B *k, const B *kva, B *q,
                              ProjectionReady ready, Index ix, const B *keys, B *queries,
                              const B *weights, float *scores, int stride) {
    int pos = c.bind(base, blockIdx.y, 32);
    if (blockIdx.x < 16) {
        ready.wait();
        packLatentHead(c, k, kva, q, pos, blockIdx.x * 2 + threadIdx.x / 64);
        return;
    }
    int tile = int(blockIdx.x) - 17;
    if (tile < 0)
        publishIndexKeys(pos, ix, c, keys);
    if (scores)
        scoreIndexTile(tile, *base, queries, weights, c.groups, scores, stride);
    else if (tile >= 0)
        rotateIndexQuery(pos, c, queries, tile);
}
// cudaMemcpyPeerAsync cannot be captured on some driver versions. Use the
// peer mapping directly and keep each stage's graph local to its device.
__global__ void copyStreams(B *dst, const B *src) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    reinterpret_cast<Vec *>(dst)[index] = reinterpret_cast<const Vec *>(src)[index];
}
__global__ void countRecent(const Task *t, int n, int *hist) {
    __shared__ int h[Experts];
    for (int i = threadIdx.x; i < Experts; i += blockDim.x)
        h[i] = 0;
    __syncthreads();
    for (int j = threadIdx.x; j < Promotions::Recent * Routes; j += blockDim.x) {
        int age = j / Routes;
        atomicAdd(h + t[n - 1 - age].id[j % Routes], Promotions::Newest >> (age / Promotions::Band));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < Experts; i += blockDim.x)
        hist[i] = h[i];
}
// For short verification blocks the router and the input projection
// reuse the same BF16 weights across all queries. Preserve dotRow's
// eight-element chunks, warp reduction and output rounding.
template <int N>
__global__ void projectRoutes(MatrixView router, MatrixView in, const B *x, float *scores, Task *tasks, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    bool score = i < Experts;
    auto w = score ? router : in;
    int row = score ? i : i - Experts;
    float sum[N]{};
#pragma unroll 2
    for (int col = (threadIdx.x % 32) * 8; col < Hidden; col += 256) {
        int index = row * Hidden + col;
        Vec a = w.tails ? restore(w, index) : vec(static_cast<const B *>(w.w) + index);
#pragma unroll
        for (int t = 0; t < N; ++t)
            sum[t] = dot8(a, vec(x + min(t, n - 1) * Hidden + col), sum[t]);
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
        float v = warp(sum[t]);
        if (threadIdx.x % 32 == 0 && t < n) {
            if (score)
                scores[t * Experts + row] = sig(v);
            else
                tasks[t].x[row] = b(v);
        }
    }
}
struct Resources {
    int device;
    cudaStream_t stream{}, side{}, upload{};
    cudaEvent_t packed{}, uploaded{};
    cudaEvent_t ready{}, finished{};
    cudaEvent_t moved[2][Layers]{};
    cudaGraphExec_t draft[8]{}, verify[18]{}, batch[18]{};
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
        for (auto v : draft)
            if (v)
                cudaGraphExecDestroy(v);
        for (auto v : verify)
            if (v)
                cudaGraphExecDestroy(v);
        for (auto v : batch)
            if (v)
                cudaGraphExecDestroy(v);
        cublasDestroy(handle);
        for (auto p : host)
            cudaFreeHost(p);
        for (auto &rank : moved)
            for (auto e : rank)
                if (e)
                    cudaEventDestroy(e);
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
    int current = 0, groups = 0, scoreRows = 0;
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
    std::unique_ptr<EngramReader> reader;
    bool reading = false;
    int *engramReady = nullptr;
    bool captureTables = false;
    cudaStream_t s;
    Matmul mm;
    Grouped group;
    int *counters, *input, *control, *result, *answer, *chosen;
    float *tmp, *post, *scores, *logits, *groupScores;
    unsigned *mixCounts;
    B *h, *x, *y, *qa, *kva, *k, *q, *kv, *gate, *att, *shared, *gu, *up, *mid, *gpuOut, *cpuOut, *routed;
    B *keys, *queries, *weights, *memInput, *memStage, *memProj, *memX;
    Byte *prefetch[2]{};
    int window = 0;
    bool exchanging = false;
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
    bool pairWindows = false, packWindows = false;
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
    B *ring = nullptr, *draftH = nullptr, *low = nullptr;
    float *confidenceOut = nullptr, *hostConfidence = nullptr;
    DraftWindow adaptive;
    int *predictions = nullptr;
    float *targetRows = nullptr;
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
        auto blasWorkspace = res.allocate<Byte>(Matmul::BlasBytes);
        GPU(cublasSetWorkspace(res.handle, blasWorkspace, Matmul::BlasBytes));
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
        bool compact = o.compactSliding && !o.history && o.fastPrefill && o.dp == 1 &&
                       cacheUnits(o, 64, false) == kvUnits(16);
        rewindRows = compact ? std::min(opts.chunk, std::max(o.compactRewind, 32)) : opts.chunk;
        pairWindows = rewindRows < opts.chunk && initSliding(device);
        // Shared fast paths must be supported by every participating rank.
        bool allSm75 = opts.fastPrefill;
        for (int rank = 0; allSm75 && rank < std::max(opts.tp, opts.pp); ++rank)
            allSm75 = turingAttention(rank);
        packWindows = rewindRows < opts.chunk && allSm75;
        require(o.kvmem >= 0 && o.kvmem <= o.context && (!o.kvmem || o.kvmem >= opts.chunk),
                "kvmem must fit chunk and not exceed context");
        if (o.vision) {
            span = res.allocate<ImageSpan>(1);
            GPU(cudaMemsetAsync(span, 0, sizeof(ImageSpan), s));
            if (!previous)
                encoder.allocate(res, o.context);
        }
        // Only the official INT4 checkpoint splits non-expert projections.
        bool defer = tensorParallel(o);
        if (o.tp > 1 && !defer)
            stripes.init(o.tp, n, o.deviceMB, false, o.batch);
        for (int rank = 1; rank < o.dp; ++rank) {
            require(!stripes.staged() && tryPeerAccess(0, rank), "Attention DP needs bidirectional peer access");
            auto &worker = *stripes.ranks[rank - 1];
            GPU(cudaSetDevice(rank));
            worker.slots = worker.alloc<Placement>(o.batch);
            worker.pos = worker.alloc<int>(3) + 2;
            GPU(cudaSetDevice(0));
        }
        cold.init(res, o);
        auto allocateCache = [&](Cache &c, int heads, int length, bool draft, int parts = 1) {
            c.image = span;
            c.capacity = length;
            c.units = cacheUnits(o, heads, draft);
            c.hot = heads == 32 && o.kvmem ? o.kvmem : length;
            c.owners = o.dp;
            size_t perSlot = size_t(c.hot) * c.rowUnits(heads) / parts;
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
                c.cold = res.allocate<B>(size_t(length - c.hot) * c.rowUnits(heads) * o.batch, true);
        };
        for (int i = first; i < end; ++i) {
            auto &c = caches[i];
            bool global = sparse(i);
            if (defer && !global)
                continue;
            int length = global ? o.context : std::min(o.context, 512 + rewindRows);
            allocateCache(c, global ? 32 : 64, length, false);
            c.pe = o.dp > 1 ? c.kv + size_t(c.hot) * c.rowUnits(global ? 32 : 64)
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
                const auto &target = caches[25 + 4 * j];
                if (o.mla != Mla::Off)
                    z.cache = target;
                else {
                    allocateCache(z.cache, 32, o.context, true);
                    z.cache.pe = target.pe;
                }
                z.selected = res.allocate<int>(8 * 512);
            }
            ring = res.allocate<B>(8 * Hidden);
            draftH = res.allocate<B>(8 * Hidden);
            low = res.allocate<B>(128);
            confidenceOut = res.allocate<float>(8);
            hostConfidence = res.allocate<float>(8, true);
            predictions = res.allocate<int>(8, true);
            if (!o.exchange)
                targetRows = res.allocate<float>((o.dfly + 1) * Vocab, true);
        }
        // The CPU result buffer doubles as the staging window. Keep the
        // projection workspace adjacent for layers that do not need it
        // between the router and the expert reduction.
        cpuOut = res.allocate<B>(n * Routes * Width + Matmul::ScratchElements);
        mm = {s, res.handle, cpuOut + n * Routes * Width};
        mm.workspace = blasWorkspace;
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
        mixCounts = res.allocate<unsigned>(2 * MaxVerifyRows);
        GPU(cudaMemsetAsync(mixCounts, 0, 2 * MaxVerifyRows * sizeof(unsigned), s));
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
        // Non-fused MLA selects before writing the absorbed queries.
        // The fused decoder moves index scores into the idle MLA workspace.
        constexpr size_t mlaHeads = 32 * 256;
        // Keep the existing score plane even for long Turing prompts.
        // Finish selection for a row tile before reusing its storage.
        const size_t available = n * (headSize - mlaHeads + kvSize) * sizeof(B) / sizeof(float);
        const size_t rows = std::min(n, available / groups);
        scoreRows = int(n);
        const size_t tiledRows = rows / 32 * 32;
        if (o.mla != Mla::Off && (rows == n || (allSm75 && tiledRows >= std::max<size_t>(128, o.batch)))) {
            groupScores = reinterpret_cast<float *>(q + n * mlaHeads);
            if (rows < n)
                scoreRows = int(tiledRows);
        } else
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
            peer = tryPeerAccess(device, previous->device);
            if (!peer)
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
            mla.init(res, n, o.mla, o.kvBits == 8);
        int mapped = 0;
        GPU(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device));
        auto prepareRanks = [&](bool tensor) {
            auto streaming = [&] {
                return mapped && stripes.duplex && n >= 2048 && opts.fastPrefill &&
                       !o.disk && !o.ssdCache && opts.pp == 1 && opts.dp == 1;
            };
            if (!defer)
                return streaming();
            stripes.init(o.tp, n, o.deviceMB, tensor, o.batch);
            if (stripes.mesh && o.graph)
                stripes.graphStorage(res.dev);
            // Smaller TP tiles can trigger split-K. Do not round partial
            // FP32 sums to BF16 before the final reduction.
            if (tensor)
                GPU(cublasSetMathMode(res.handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
            bool split = tensor && !stripes.staged() && cacheUnits(o, 64, false) == 448;
            int length = std::min(o.context, 512 + rewindRows);
            for (int i = first; i < end; ++i) {
                if (sparse(i))
                    continue;
                auto &c = caches[i];
                // Only KV is striped. Each owner needs the positional key.
                allocateCache(c, 64, length, false, split ? o.tp : 1);
                c.pe = res.dev.persistent<B>(size_t(length) * 64 * o.batch);
                if (split)
                    stripes.slidingCache(c, o.batch);
            }
            return streaming();
        };
        if (resident)
            prepareRanks(!resident->model.vocab.empty());
        else
            owned = std::make_unique<Store>(path, opts, first, end, prepareRanks);
        store = resident ? resident : owned.get();
        if (store->model.format == Format::NVFP4)
            for (auto &r : stripes.ranks) {
                GPU(cudaSetDevice(r->device));
                r->nv = r->alloc<NvScale>(Experts);
                GPU(cudaSetDevice(device));
            }
        mm.configure(device, opts.fastPrefill, store->projectionScalesFit);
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
            fprintf(stderr, "HOST workers=%d shards=%d placement=%s isa=%s\n", team->workers(), team->shards(),
                    team->shards() > 1 ? "numa" : "local", team->backend());
        }
        if (team && mapped && o.graph && o.batch == 1 && o.pp == 1 && o.dp == 1 && !o.disk) {
            signals = res.allocate<DecodeSignals>(1, true);
            service = std::make_unique<DecodeService>(signals, dispatch);
        }
        // With mapped host results, the normal H2D output buffer is free
        // for a bounded, per-layer window of heavily used CPU experts.
        bool stageInt4 = store->model.format == Format::Int4 && team && !o.disk && !o.ssdCache &&
                         team->isa() == HostIsa::AVX2;
        // With fewer CPU workers, let the GPU take a larger share. At 96
        // workers, staging beyond 32 experts costs more than it saves.
        int stageLimit = stageInt4 ? std::clamp(32 * 96 / team->workers(), 32, 96) : Experts;
        bool canStage =
            mapped && opts.fastPrefill &&
            (stageInt4 || store->model.format == Format::NVFP4 || store->model.format == Format::GGUF) &&
            opts.pp == 1 && opts.dp == 1;
        const bool direct = store->direct;
        if (direct)
            initPrefetch(n);
        if (window && stageInt4 && o.adaptiveExchange && o.exchange && o.batch == 1 && owned) {
            store->decodePlan = res.allocate<Promotions>(Layers, true);
            if (signals) {
                for (int rank : {1, 0}) {
                    GPU(cudaSetDevice(rank));
                    for (int i = 1; i < Layers; ++i)
                        GPU(cudaEventCreateWithFlags(&res.moved[rank][i], cudaEventDisableTiming));
                }
            }
        }
        size_t stageSize = 0;
        B *hostSum = nullptr;
        for (int i = first; i < end; ++i) {
            auto &l = store->model.layers[i];
            if (i && !l.resident && !hostSum && opts.fastPrefill && n >= 128)
                hostSum = res.allocate<B>(n * Width, true);
            auto &d = dispatch[i];
            d = {team.get(), l.cold, l.resident, 0, cpuPacket, hostOut, i, l.resident ? nullptr : hostSum};
            if (i && canStage && (stageInt4 || l.resident > 0) && l.resident < Experts) {
                d.direct = direct;
                d.layout = stageLayout(l.cold);
                // INT4 uploads the tail after the shared FFN releases its scratch.
                auto plain = [](MatrixView m) { return !m.scale && !m.tails; };
                if (stageInt4 || (store->model.format == Format::GGUF && plain(l.gate) && plain(l.up) &&
                                  plain(l.down)))
                    d.spare = Matmul::ScratchElements * sizeof(B);
                d.stageLimit = direct ? Experts - l.resident : std::min(Experts - l.resident, stageLimit);
                int slots = d.staged(n);
                if (stageInt4 && stripes.duplex && l.resident)
                    d.peerStage = true;
                int peerSlots = d.peerCount(n);
                if (slots)
                    stageSize = std::max(stageSize, d.layout.bytes(slots) +
                                                       (peerSlots ? d.layout.bytes(peerSlots) : 0));
            }
        }
        if (stageSize) {
            res.enableUpload();
            auto stage = res.allocate<Byte>(direct ? 3 * StageLayout::Header : stageSize, true);
            Promotions *plan = nullptr;
            for (int i = std::max(1, first); i < end; ++i) {
                auto &d = dispatch[i];
                if (!d.stageLimit)
                    continue;
                d.stage = stage;
                if (stageInt4 && o.adaptiveExchange && store->model.layers[i].map &&
                    (o.tp == 1 || stripes.duplex)) {
                    if (!plan)
                        plan = res.allocate<Promotions>(1, true);
                    d.plan = plan;
                    d.store = store;
                }
            }
        }
        if (overlap && store->model.layers[Layers - 1].resident == 0) {
            int cut = 1;
            while (store->model.layers[cut].resident == Experts)
                ++cut;
            if (cut > 1)
                prefix = cut;
        }
        if (o.engram == Engram::Disk && o.pp == 1 && !prefix && n >= 512 && o.fastPrefill)
            reader = std::make_unique<EngramReader>(std::min(o.threads, 32), int(n));
        if (reader && !team && mapped && o.graph)
            engramReady = res.allocate<int>(4, true);
        if (device + 1 < o.pp) {
            next = std::make_unique<Impl>(path, o, device + 1, this);
            GPU(cudaSetDevice(device));
        }
    }
    void memory(const Memory &e, int n, int id) {
        if (reading) {
            reader->wait(id);
            GPU(cudaMemcpyAsync(memInput + id * n * Width, memStage + id * n * Width, n * Width * sizeof(B),
                                cudaMemcpyHostToDevice, s));
        }
        if (captureTables)
            waitEngram<<<1, 1, 0, s>>>(engramReady + id);
        const B *src = captureTables ? memStage : memInput;
        memoryNorm<<<dim3(16, n), 128, 0, s>>>(e, src + id * n * Width, memX);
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
    // The last tile of each row can finish the mix while other rows
    // still reduce. A single row benefits from a separate launch.
    bool fusedMix(int n) const {
        return stripes.ticket && n >= 2 && n <= MaxVerifyRows;
    }
    // TP4 prefetches both input matrices while waiting for peer outputs.
    void residualInput(int n, HC hc, const B *extra, HC next, ProjectionReady ready, MatrixView w,
                       MatrixView panel, PeerRows peers = {}) {
        int blocks = opts.tp == 4 ? stripes.prefetchBlocks(w, 768, n, 6 << 20) : 0;
        if (fusedMix(n)) {
            int hints = opts.tp == 4 ? stripes.prefetchBlocks(panel, 768, n) : 0;
            MixOutput mix{next, x, mixCounts, peers, panel.w, 24 + blocks};
            residualDot<true><<<dim3(24 + blocks + hints, n), 768, 0, s>>>(
                hc, h, y, extra, post, next.fn, tmp, ready, w.w, mix);
        } else
            residualDot<<<dim3(24 + blocks, n), 768, 0, s>>>(hc, h, y, extra, post, next.fn, tmp, ready, w.w);
    }
    void mixInput(int n, HC hc, MatrixView w, PeerRows peers = {}) {
        if (fusedMix(n))
            return;
        int blocks = opts.tp == 4 ? stripes.prefetchBlocks(w, 768) : 0;
        hyperMixNorm<<<n + blocks, 768, 0, s>>>(hc, h, tmp, x, post, 8, peers, w.w, n);
    }
    void attention(const Layer &l, int i, int n) {
        auto &a = l.a;
        auto c = caches[i];
        int heads = sparse(i) ? 32 : 64;
        bool distributed = heads == 64 && !l.tensors.empty() && c.peer[0];
        if (batching)
            c.rows = layout;
        else if (current)
            c = c.slot(current, distributed ? heads / opts.tp : heads);
        auto ix = a.index;
        if (!indexQueries) {
            ix.query = {};
            ix.weight = {};
        }
        bool absorbed = heads == 32 && opts.mla != Mla::Off;
        // The absorbed queries must survive sparse selection. In a TP
        // decode graph, index scores can use the native split-K buffer
        // until the attention kernel takes it over on the same stream.
        bool indexed = indexQueries && stripes.ticket && mla.split && !mm.legacy && !ix.query.scale &&
                       groups <= MlaWorkspace::SplitFloatsPerRow;
        bool decodeRows = n == 1 || (mm.verify && n <= MaxVerifyRows);
        bool earlyKey = absorbed && !stripes.staged() && !l.tensors.empty() && (!indexQueries || indexed) && decodeRows;
        bool gated = earlyKey && stripes.mesh && mla.split;
        // The worker's mid buffer holds the local gate beyond its Q
        // scratch. Leave room for all 32 output heads in front of the
        // local latent rows and gate factors.
        constexpr int full = 32 * 256;
        int localHeads = 32 / opts.tp, stripe = localHeads * 256;
        static_assert(full + 16 * 512 + 16 * sizeof(float) / sizeof(B) <= Routes * Width);
        static_assert(Hidden + 1024 + 16 * 256 <= full);
        auto localGate = [&](int rank) {
            return gated && rank ? stripes.ranks[rank - 1]->mid + n * full : gate + rank * stripe;
        };
        if (c.cold)
            spill<<<dim3(absorbed ? 1 : 7, n), 256, 0, s>>>(c, input);
        // The residual and attention share these counters on one stream.
        // Each token needs two independent reductions for sliding Q and KV.
        bool publish = stripes.mesh && decodeRows && (absorbed || distributed);
        bool projectWindowInput = distributed && publish && !batching && stripes.ticket && !mm.legacy &&
                                  !a.qa.scale && !a.kva.scale;
        if (!projectWindowInput)
            mm.run(n, {a.qa, x, qa}, {a.kva, x, kva}, {ix.key, x, keys}, {ix.weight, x, weights});
        // The short graph still builds index groups for a later switch
        // to sparse decoding. No consumer needs them in this layer yet.
        bool publishIndex = gated && stripes.ticket && !batching && c.groups && (indexQueries || n > 1);
        bool poolAside = !publishIndex && (n == 1 || batching) && stripes.ticket && !indexQueries && c.groups;
        if (poolAside) {
            GPU(cudaEventRecord(res.ready, s));
            GPU(cudaStreamWaitEvent(res.side, res.ready));
            indexNormalize<true><<<dim3(1, n), 128, 0, res.side>>>(input, ix, keys, queries, c);
            GPU(cudaEventRecord(res.finished, res.side));
        }
        bool direct = !absorbed && n == 1 && !batching && !stripes.staged();
        if (publish) {
            int blocks = AttentionPeers::Blocks + stripes.prefetchBlocks(a.gate, 256, n, 3 << 20);
            if (projectWindowInput)
                latentNormalize<true, true><<<dim3(blocks + AttentionPeers::Extra, n), 256, 0, s>>>(
                    input, c, a, qa, kva, k, heads, stripes.attentionPeers(x), mixCounts);
            else
                latentNormalize<true><<<dim3(blocks, n), 256, 0, s>>>(
                    input, c, a, qa, kva, k, heads, stripes.attentionPeers(x));
        } else if (direct)
            latentNormalize<<<2, 256, 0, s>>>(input, c, a, qa, kva, k, heads);
        else
            normQK<<<dim3(n, 2), 256, 0, s>>>(a, qa, kva, k);
        B *expanded = c.units == 448 ? nullptr : kv;
        // The attention producer and output projection must agree on where
        // the assembled heads live. Only consecutive rows can share a base.
        SlidingPlan sliding;
        sliding.publish = n == 1 || batching || (publish && stripes.ticket && n <= rewindRows && !mm.legacy);
        sliding.projectRing = distributed && sliding.publish && !batching && n > 1 && c.units == 448 && a.qb.scale;
        // Waiting in every CTA is more expensive on the wider TP2 shard.
        if (opts.tp == 4 && distributed && a.qb.scale && (sliding.projectRing || (n == 1 && !c.rows)))
            sliding.inputTicket = stripes.ticket;
        // The worker value projection acknowledges Q absorption before
        // waiting for the coordinator's MLA results.
        bool fuseValues = gated && stripes.ticket;
        unsigned latentTicket = fuseValues && a.qb.scale && !mm.legacy ? stripes.ticket : 0;
        bool scoreInline = publishIndex && indexQueries && latentTicket;
        auto expand = [&](Matmul &local, int rank, const B *src) {
            auto w = a;
            if (!l.tensors.empty()) {
                const auto &t = l.tensors[rank];
                w.qb = t.qb;
                w.kvb = t.kvb;
                w.gate = t.gate;
            }
            auto query = rank ? MatrixView{} : ix.query;
            const B *latent = rank ? src + n * Hidden : qa;
            const B *key = rank ? latent + n * 1024 : k;
            if (distributed) {
                if (opts.tp == 2)
                    return stripes.sliding<32>(local, rank, n, w, c, input, src, latent, key, kva, q, att,
                                               rewindRows, packWindows, opts.fastPrefill, current, sliding);
                return stripes.sliding<16>(local, rank, n, w, c, input, src, latent, key, kva, q, att,
                                           rewindRows, packWindows, opts.fastPrefill, current, sliding);
            }
            if (earlyKey) {
                B *part = rank ? stripes.ranks[rank - 1]->mid + n * (Hidden + 1024) : q;
                int start = rank * w.qb.n;
                Op queryOp{w.qb, latent, part, rank ? stripe : full};
                Op gateOp{w.gate, src, localGate(rank), gated ? stripe : full};
                Op index{query, latent, queries};
                if (latentTicket) {
                    StripeBarrier ready{stripes.link, rank, latentTicket,
                                        rank ? stripes.prefetchBlocks(w.gate, 256) : 0};
                    return projectLatent(local.stream, n, queryOp, gateOp, ready, index,
                                         {w.kvb, q + start, q + n * full + start * 2,
                                          scoreInline && !rank ? input : nullptr, c.image});
                }
                local.run(n, queryOp, gateOp, index);
                absorbHeads<<<dim3(16, localHeads, n), 32, 0, local.stream>>>(
                    w.kvb, part, q + start, q + n * full + start * 2, rank ? localHeads : 32);
            } else if (direct) {
                int blocks = (2 * w.qb.n + w.kvb.n + query.n) / 8;
                int head = rank * (w.qb.n / 256);
                if (w.qb.scale)
                    expandQKV<true><<<blocks, 256, 0, local.stream>>>(input, c, w, heads, latent, key, src,
                                                                     q, gate, queries, expanded, head);
                else
                    expandQKV<false><<<blocks, 256, 0, local.stream>>>(input, c, w, heads, latent, key, src,
                                                                      q, gate, queries, expanded, head);
            } else {
                auto op = [&](MatrixView mat, const B *in, B *dst) {
                    return Op{mat, in, dst + rank * mat.n, int(l.tensors.size()) * mat.n};
                };
                size_t plane = size_t(n) * heads * 256;
                local.run(n, op(w.qb, latent, stripes.destination(rank, q)),
                          op(w.gate, src, stripes.destination(rank, gate, plane)),
                          absorbed ? Op{} : op(w.kvb, key, stripes.destination(rank, kv, 2 * plane)),
                          {query, latent, queries});
            }
        };
        if (l.tensors.empty())
            expand(mm, 0, x);
        else {
            Broadcast inputs{x, Hidden, qa, absorbed ? nullptr : k};
            if (publish)
                inputs.source = Broadcast::Mid;
            if (distributed)
                inputs.window = {input, a.sink, kva, 64 / opts.tp, c.rows};
            auto phase = sliding.inputTicket || latentTicket ? Stripes::Phase::Fused : Stripes::Phase::All;
            stripes.parallel(mm, n, inputs, expand, distributed || fuseValues, phase, {&l, &TensorShard::gate});
            if (stripes.staged()) {
                int width = heads * 256;
                size_t plane = size_t(n) * width;
                stripes.collect(s, q, n, width, width / opts.tp);
                stripes.collect(s, gate, n, width, width / opts.tp, plane);
                if (!absorbed)
                    stripes.collect(s, kv, n, heads * 448, heads * 448 / opts.tp, 2 * plane);
            }
        }
        if (distributed) {
            bool exchange = stripes.mesh && opts.fastPrefill && n >= 32;
            if (exchange)
                stripes.exchangeHeads(mm, n, att);
            return attentionOutput(l, n, sliding.publish || exchange);
        }
        if (direct) {
            if (expanded)
                compressKV<<<heads, 64, 0, s>>>(input, c, expanded, heads);
        } else if (absorbed) {
            ProjectionReady ready{};
            if (fuseValues)
                ready = {stripes.link.inbox[0], stripes.ticket, unsigned(stripes.ranks.size())};
            if (publishIndex) {
                int tiles = scoreInline ? HistoryTiles : indexQueries ? 16 : 0;
                publishLatent<<<dim3(17 + tiles, n), 128, 0, s>>>(
                    c, input, k, kva, q, ready, ix, keys, queries, weights, scoreInline ? mla.split : nullptr, groups);
            } else
                packLatent<<<dim3(32, n), 64, 0, s>>>(c, k, kva, q, input, ready);
        } else if (heads != 64 || n <= rewindRows)
            packKV<<<dim3(heads, n), 64, 0, s>>>(c, kv, kva, q, input, heads);
        if (c.groups && !poolAside && !publishIndex) {
            dim3 normalize(indexQueries ? 17 : 1, n);
            if (n == 1 || batching)
                indexNormalize<true><<<normalize, 128, 0, s>>>(input, ix, keys, queries, c);
            else {
                indexNormalize<<<normalize, 128, 0, s>>>(input, ix, keys, queries, c);
                poolKeys<<<n, 128, 0, s>>>(input, ix, c);
            }
        }
        if (scoreInline)
            launchSelect(s, n, input, mla.split, groups, chosen);
        else if (c.groups && indexQueries)
            selectIndex(s, c, input, n, seq().used, !batching && opts.fastPrefill, queries, weights,
                        earlyKey ? mla.split : groupScores, groups, att, chosen, scoreRows);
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
                launchSliding(stream, c, base, n, q, kva, kv, keys, gate, a.sink, att, pairWindows,
                              packWindows ? mm.transient : nullptr);
            } else if (c.units != 448) {
                if (heads == 32)
                    attend<32, false, true>
                        <<<dim3(heads, n), 256, 0, stream>>>(base, c, q, gate, a.sink, chosen, att);
                else
                    attend<64, false, true>
                        <<<dim3(heads, n), 256, 0, stream>>>(base, c, q, gate, a.sink, chosen, att);
            } else if (heads == 64 && n >= 2 && n <= MaxVerifyRows && !batching && opts.dp == 1 && mm.legacy)
                attendWindow<<<dim3((n + 1) / 2, heads), 512, 0, stream>>>(base, c, n, q, gate, a.sink, att);
            else if (n <= 2 && heads == 32)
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
            PeerRows owners;
            if (gated || (n == 1 && stripes.mesh && mla.split))
                owners = stripes.outputs(gated ? n * full : 0);
            auto project = [&](bool key, const B *src, B *dst) {
                if (key && earlyKey)
                    return;
                if (l.tensors.empty())
                    return mla.project(mm, a.kvb, key, n, 0, src, dst);
                int width = localHeads * (key ? 256 : 512);
                Broadcast heads{src, width};
                heads.pitch = opts.tp * width;
                if (!key && owners.dst[0])
                    heads.source = Broadcast::Out;
                unsigned valueTicket = fuseValues ? stripes.ticket : 0;
                auto phase = fuseValues ? Stripes::Phase::Fused : Stripes::Phase::All;
                stripes.parallel(mm, n, heads, [&](Matmul &local, int rank, const B *part) {
                    // A cuBLAS GEMV can choose a different reduction when
                    // the head batch changes. Keep decode and verification
                    // independent of both TP degree and accepted length.
                    int pitch = rank ? localHeads : 32;
                    B *result = stripes.destination(rank, dst);
                    if (key && !mm.legacy && n <= MaxVerifyRows) {
                        absorbHeads<<<dim3(16, localHeads, n), 32, 0, local.stream>>>(
                            l.tensors[rank].kvb, part, nullptr, result + rank * stripe * 2, pitch);
                        return;
                    }
                    if (!key && (gated || n == 1 || (!mm.legacy && n <= MaxVerifyRows))) {
                        ValueGate scale{};
                        if (gated) {
                            if (rank)
                                part += n * full;
                            auto factor = rank ? reinterpret_cast<const float *>(part + n * localHeads * 512) : scores;
                            scale = {localGate(rank), factor, stripes.outputs(rank * stripe)};
                        }
                        projectValues<<<dim3(stripe / 8, n), 256, 0, local.stream>>>(
                            l.tensors[rank].kvb, part, result + rank * stripe, scale, pitch,
                            stripes.link, valueTicket, rank);
                        return;
                    }
                    mla.project(local, l.tensors[rank].kvb, key, n, rank, part, result);
                }, gated, phase);
                int outWidth = key ? 512 : 256;
                stripes.collect(s, dst, n, 32 * outWidth, localHeads * outWidth);
            };
            mla.run(mm, a, c, input, chosen, n, q, gate, proj, proj + n * 32 * 512, scores, att,
                    seq().used, project, owners, gated);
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
            auto &provider = providers[(i - 25) / 4];
            if (!absorbed) {
                if (provider.cache.cold)
                    spill<<<dim3(1, n), 256, 0, s>>>(provider.cache, input);
                storeDraftLatent<<<n, 64, 0, s>>>(provider.cache, input, k);
            }
            if (indexQueries)
                rememberSelection<<<std::min(n, 8), 256, 0, s>>>(input, provider.selected, chosen, n);
        }
        attentionOutput(l, n, gated);
        if (poolAside)
            GPU(cudaStreamWaitEvent(s, res.finished));
    }
    void attentionOutput(const Layer &l, int n, bool published = false) {
        ProjectionReady ready;
        if (l.tensors.empty())
            mm.run(n, {l.a.out, att, y});
        else
            ready = stripes.project(mm, n, l, &TensorShard::out, att, y, published);
        if (n <= 8)
            residualInput(n, l.attn, nullptr, l.mlp, ready, l.in, l.router,
                          mm.verify && l.resident == Experts ? stripes.outputs() : PeerRows{});
        else
            residualNorm<<<n, 768, 0, s>>>(l.attn, h, y, nullptr, post, ready);
    }
    void dense(const Layer &l, int n, cudaStream_t stream = nullptr) {
        Matmul mm = this->mm;
        cudaStream_t s = stream ? stream : this->s;
        mm.stream = s;
        // Shared experts use only 1536 of the 13824 allocated columns.
        // Preserve the concurrent staging window by packing into the spare
        // FFN columns. Leave space for one uncompressed projection.
        if (mm.legacy && opts.fastPrefill && n >= 1024 && l.down.k == Width && !prefix) {
            mm.transient = up + n * Width;
            mm.scratch = mid - Width * Hidden;
        }
        if (!l.tensors.empty())
            return stripes.dense(mm, l, n, x, gu, up, shared);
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
    template <Format F> void expertGPU(const Layer &l, int n, bool directOut = false, bool hostRows = false) {
        bool tiled = n >= 32 && opts.fastPrefill;
        if (opts.tp > 1) {
            Stripes::Reduction sum;
            if (hostRows)
                sum = {routed, hostOut, res.finished};
            else if (!l.tensors.empty() && l.resident == Experts)
                sum.dst = routed;
            stripes.run<F>(s, l, group, packets, mid, gpuOut, n, tiled, opts.ep > 1, directOut, sum);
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
    void uploadSelected(cudaStream_t stream, const Dispatch &d, B *dst, int count, bool peer, int offset) {
        auto map = reinterpret_cast<const int *>(d.stage);
        GPU(cudaMemcpyAsync(dst, map + peer * Experts, StageLayout::Header, cudaMemcpyHostToDevice, stream));
        auto t = d.layout.view(reinterpret_cast<const Byte *>(dst), count, d.cold);
        auto order = map + 2 * Experts + offset;
        auto send = [&](const void *out, const void *host, size_t bytes) {
            for (int i = 0; i < count;) {
                int j = i++;
                while (i < count && order[i] == order[i - 1] + 1)
                    ++i;
                auto to = static_cast<Byte *>(const_cast<void *>(out)) + size_t(j) * bytes;
                auto from = static_cast<const Byte *>(host) + size_t(order[j] - d.keep) * bytes;
                GPU(cudaMemcpyAsync(to, from, (i - j) * bytes, cudaMemcpyHostToDevice, stream));
            }
        };
        send(t.gu, d.cold.gu, 2 * d.layout.gu);
        send(t.down, d.cold.down, d.layout.down);
        send(t.guScale, d.cold.guScale, 2 * d.layout.scale);
        send(t.downScale, d.cold.downScale, d.layout.scale);
    }
    // Cold INT4 experts have a single host owner. For large chunks we
    // can overlap both uploads with attention, without displacing any
    // resident expert. A smaller cache or a fixed workspace still supports
    // the selected-expert path.
    void initPrefetch(size_t rows) {
        auto &r = *stripes.ranks.front();
        GPU(cudaSetDevice(r.device));
        r.enableImport();
        GPU(cudaSetDevice(device));
        if (opts.deviceMB || rows < 4096)
            return;
        // A tensor worker uses its W2 buffer for attention at the same
        // time as this upload. Reserve a separate window in that case.
        constexpr size_t fixed = Matrix + 3 * Width * Groups * sizeof(B);
        size_t peerBytes = fixed + (store->model.vocab.empty() ? 0 : Matrix / 2);
        constexpr size_t guard = size_t(256) << 20;
        size_t capacity = rows * Routes * Width * sizeof(B) / (Matrix / 2);
        for (int id : {r.device, device}) {
            size_t free, total;
            GPU(cudaSetDevice(id));
            GPU(cudaMemGetInfo(&free, &total));
            capacity = std::min(capacity, free > guard ? (free - guard) / (id ? peerBytes : fixed) : size_t(0));
        }
        for (int i = 1; i < Layers; ++i) {
            int keep = store->model.layers[i].resident, need = (Experts - keep + 1) / 2;
            if (keep && keep < Experts - 1 && size_t(need) <= capacity)
                window = std::max(window, need);
        }
        if (!window)
            return;
        prefetch[0] = res.allocate<Byte>(window * fixed);
        GPU(cudaSetDevice(r.device));
        prefetch[1] = r.alloc<Byte>(window * peerBytes);
        GPU(cudaSetDevice(device));
    }
    int windowCount(const Layer &l, int n) const {
        int count = Experts - l.resident;
        if (n < 4096 || !l.resident || count < 2 || count > 2 * window)
            return 0;
        return (count + 1) / 2;
    }
    Shard windowShard(const Layer &l, int n, int rank) const {
        int cut = l.resident + windowCount(l, n);
        Partition p{rank ? cut : l.resident, rank ? Experts : cut};
        auto gu = prefetch[rank];
        int count = p.end - p.begin;
        auto scales = reinterpret_cast<B *>(gu + count * Matrix);
        auto down = rank ? stripes.ranks.front()->out : cpuOut;
        if (rank && !l.tensors.empty())
            down = scales + 3 * count * Width * Groups;
        return {p, {gu, down, scales, scales + 2 * count * Width * Groups}};
    }
    void updateExperts(int n) {
        if (!store->update(n))
            return;
        auto &r = *stripes.ranks.front();
        for (int rank : {1, 0}) {
            auto stream = rank ? r.upload : res.side;
            GPU(cudaSetDevice(rank));
            for (int i = std::max(first, 1); i < end; ++i) {
                const auto &l = store->model.layers[i];
                auto *p = store->decodePlan + i;
                if (!l.map || !p->moved)
                    continue;
                const auto &shard = l.ranks[rank];
                if (shard.part.begin != shard.part.end && shard.part.width) {
                    // Leave SMs available for draft and target work.
                    promoteInt4<<<8, 256, 0, stream>>>(shard.weights, shard.part, l.cold, l.cold,
                                                       p, true, {}, Experts, p->moved);
                    GPU(cudaGetLastError());
                }
                if (!rank)
                    GPU(cudaMemcpyAsync(const_cast<int *>(l.map), p->map, sizeof(p->map), cudaMemcpyHostToDevice, stream));
                if (res.moved[rank][i])
                    GPU(cudaEventRecord(res.moved[rank][i], stream));
            }
            if (rank)
                GPU(cudaEventRecord(r.uploaded, stream));
        }
        GPU(cudaStreamWaitEvent(res.side, r.uploaded));
        GPU(cudaEventRecord(res.finished, res.side));
        exchanging = true;
    }
    void fetchWindow(const Layer &l, int n) {
        if (!windowCount(l, n))
            return;
        auto &r = *stripes.ranks.front();
        GPU(cudaEventRecord(res.ready, s));
        for (int rank = 0; rank < 2; ++rank) {
            auto stream = rank ? r.upload : res.upload;
            GPU(cudaSetDevice(rank));
            GPU(cudaStreamWaitEvent(stream, res.ready));
            auto segment = windowShard(l, n, rank);
            auto p = segment.part;
            auto e = segment.weights;
            auto send = [&](const void *dst, const void *src, size_t bytes) {
                auto from = static_cast<const Byte *>(src) + size_t(p.begin - l.resident) * bytes;
                GPU(cudaMemcpyAsync(const_cast<void *>(dst), from, (p.end - p.begin) * bytes,
                                    cudaMemcpyHostToDevice, stream));
            };
            send(e.gu, l.cold.gu, Matrix);
            if (rank)
                send(e.down, l.cold.down, Matrix / 2);
            send(e.guScale, l.cold.guScale, 2 * Width * Groups * sizeof(B));
            send(e.downScale, l.cold.downScale, Width * Groups * sizeof(B));
            if (rank)
                GPU(cudaEventRecord(r.uploaded, stream));
        }
        GPU(cudaSetDevice(device));
    }
    void windowExperts(const Layer &l, int n, Dispatch &d) {
        auto &r = *stripes.ranks.front();
        int swaps = d.windowSwaps();
        if (swaps) {
            GPU(cudaEventRecord(res.ready, s));
            GPU(cudaStreamWaitEvent(res.side, res.ready));
            countRecent<<<1, 256, 0, res.side>>>(packets, n, reinterpret_cast<int *>(scores));
            GPU(cudaMemcpyAsync(d.plan->recent, scores, sizeof(d.plan->recent), cudaMemcpyDeviceToHost, res.side));
            GPU(cudaMemcpyAsync(d.plan->counts, l.counts, sizeof(d.plan->counts),
                                cudaMemcpyDeviceToHost, res.side));
            GPU(cudaMemsetAsync(l.counts, 0, sizeof(d.plan->counts), res.side));
            GPU(cudaLaunchHostFunc(res.side, [](void *ctx) {
                auto &d = *static_cast<Dispatch *>(ctx);
                d.store->promote(d.layer, d.rows, nullptr, d.windowSwaps(), *d.plan, true);
            }, &d));
        }
        // cpuOut has just been released by the router. Borrow it
        // while the shared FFN and resident partitions run.
        mm.transient = nullptr;
        auto local = windowShard(l, n, 0);
        auto peer = windowShard(l, n, 1);
        GPU(cudaEventRecord(res.ready, s));
        GPU(cudaStreamWaitEvent(res.upload, res.ready));
        GPU(cudaMemcpyAsync(cpuOut, l.cold.down, (local.part.end - l.resident) * (Matrix / 2),
                            cudaMemcpyHostToDevice, res.upload));
        GPU(cudaEventRecord(res.uploaded, res.upload));
        dense(l, n);
        expertGPU<Format::Int4>(l, n, true);
        GPU(cudaStreamWaitEvent(r.stream, r.uploaded));
        if (swaps) {
            GPU(cudaEventRecord(res.ready, s));
            GPU(cudaStreamWaitEvent(res.side, res.ready));
            GPU(cudaStreamWaitEvent(res.side, r.uploaded));
            GPU(cudaStreamWaitEvent(res.side, res.uploaded));
            GPU(cudaEventRecord(res.finished, res.side));
            for (int rank : {1, 0}) {
                auto &shard = l.ranks[rank];
                auto p = shard.part;
                GPU(cudaSetDevice(rank));
                if (p.begin == p.end || !p.width)
                    continue;
                auto stream = rank ? r.upload : res.side;
                if (rank)
                    GPU(cudaStreamWaitEvent(stream, res.finished));
                promoteInt4<<<24, 256, 0, stream>>>(shard.weights, p, local.weights, l.cold, d.plan,
                                                    true, peer.weights, local.part.end - l.resident, swaps);
                if (rank)
                    GPU(cudaEventRecord(r.uploaded, stream));
            }
            GPU(cudaStreamWaitEvent(res.side, r.uploaded));
            GPU(cudaMemcpyAsync(const_cast<int *>(l.map), d.plan->map, sizeof(d.plan->map),
                                cudaMemcpyHostToDevice, res.side));
            GPU(cudaEventRecord(res.finished, res.side));
        }
        GPU(cudaSetDevice(r.device));
        for (bool gate : {true, false})
            r.group.shard(r.stream, n, peer, r.packets, r.mid, gpuOut, gate, true);
        GPU(cudaEventRecord(r.ready, r.stream));
        GPU(cudaSetDevice(device));
        GPU(cudaStreamWaitEvent(s, res.uploaded));
        for (bool gate : {true, false})
            group.shard(s, n, local, packets, mid, gpuOut, gate, true);
        GPU(cudaStreamWaitEvent(s, r.ready));
        if (swaps)
            GPU(cudaStreamWaitEvent(s, res.finished));
        combine<<<dim3(Width / 256, n), 256, 0, s>>>(gpuOut, nullptr, packets, Experts, routed);
    }
    void dispatchExperts(const Layer &l, int i, int n, Lookahead *ahead, bool fuse, bool mapped) {
        auto &d = dispatch[i];
        int kstage = d.staged(n);
        int promotions = d.swaps(n);
        int peerSlots = d.peerCount(n);
        auto map = kstage ? reinterpret_cast<int *>(cpuOut) : nullptr;
        size_t upload = kstage ? d.layout.bytes(kstage) : 0;
        bool sharedScratch = d.layout.scale && (!d.direct || n < 1024 || !mm.legacy);
        size_t outputBytes = size_t(opts.chunk) * Routes * Width * sizeof(B);
        size_t firstBytes = sharedScratch ? std::min(upload, outputBytes) : upload;
        bool hostSum = d.compact(n);
        bool hostRows = stripes.mappedResults && n >= 32 && opts.fastPrefill && !kstage &&
                        l.resident && l.resident < Experts;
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
                if (promotions) {
                    GPU(cudaMemcpyAsync(d.plan->counts, l.counts, sizeof(d.plan->counts),
                                        cudaMemcpyDeviceToHost, res.side));
                    GPU(cudaMemsetAsync(l.counts, 0, sizeof(d.plan->counts), res.side));
                }
                GPU(cudaLaunchHostFunc(res.side, Dispatch::pack, &d));
                GPU(cudaEventRecord(res.packed, res.side));
                if (d.direct) {
                    mm.transient = nullptr;
                    dense(l, n);
                    GPU(cudaEventSynchronize(res.packed));
                    GPU(cudaLaunchHostFunc(res.side, Dispatch::run, &d));
                }
                if (d.direct && peerSlots) {
                    auto &r = *stripes.ranks.front();
                    GPU(cudaSetDevice(r.device));
                    GPU(cudaStreamWaitEvent(r.upload, res.packed));
                    uploadSelected(r.upload, d, r.out, peerSlots, true, kstage);
                    GPU(cudaEventRecord(r.uploaded, r.upload));
                    GPU(cudaSetDevice(device));
                }
                GPU(cudaStreamWaitEvent(res.upload, res.packed));
                if (d.direct) {
                    if (firstBytes == upload)
                        uploadSelected(res.upload, d, cpuOut, kstage, false, 0);
                } else
                    GPU(cudaMemcpyAsync(cpuOut, d.stage, firstBytes, cudaMemcpyHostToDevice, res.upload));
                if (firstBytes == upload)
                    GPU(cudaEventRecord(res.uploaded, res.upload));
            }
            if (!d.direct || !kstage)
                GPU(cudaLaunchHostFunc(res.side, Dispatch::run, &d));
            if (!kstage && !hostRows)
                GPU(cudaMemcpyAsync(cpuOut, hostSum ? d.sum : hostOut,
                                    n * (hostSum ? 1 : Routes) * Width * sizeof(B), cudaMemcpyHostToDevice,
                                    res.side));
            GPU(cudaEventRecord(res.finished, res.side));
        }
        // The side stream may already be uploading staged experts into the
        // host result window. Only the dedicated projection scratch is free.
        mm.transient = nullptr;
        // For short graph replays the shared branch only uses GEMVs and
        // its own gu/up/shared buffers. Route to both ranks concurrently.
        const bool overlap = mapped && res.upload && n <= MaxVerifyRows && l.resident &&
                             stripes.duplex && !kstage && l.tensors.empty();
        if (overlap) {
            GPU(cudaEventRecord(res.ready, s));
            GPU(cudaStreamWaitEvent(res.upload, res.ready));
            dense(l, n, res.upload);
            GPU(cudaEventRecord(res.uploaded, res.upload));
        } else if (!fuse && (!d.direct || !kstage))
            dense(l, n);
        if (upload > firstBytes) {
            // The shared FFN has now released mm.scratch. Overlap the
            // second segment with the resident experts, never the FFN.
            GPU(cudaEventRecord(res.ready, s));
            GPU(cudaStreamWaitEvent(res.upload, res.ready));
            if (d.direct)
                uploadSelected(res.upload, d, cpuOut, kstage, false, 0);
            else
                GPU(cudaMemcpyAsync(mm.scratch, d.stage + firstBytes, upload - firstBytes,
                                    cudaMemcpyHostToDevice, res.upload));
            GPU(cudaEventRecord(res.uploaded, res.upload));
        }
        if (l.resident) {
            switch (store->model.format) {
            case Format::Int4:
                expertGPU<Format::Int4>(l, n, d.direct && peerSlots, hostRows);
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
        if (peerSlots) {
            // The resident W2 has already gathered its result. Borrow the peer
            // output buffer for a second window and write these disjoint W2
            // slots to the original route positions through the peer mapping.
            auto &r = *stripes.ranks.front();
            GPU(cudaSetDevice(r.device));
            GPU(cudaStreamWaitEvent(r.stream, res.packed));
            if (d.direct)
                GPU(cudaStreamWaitEvent(r.stream, r.uploaded));
            else
                GPU(cudaMemcpyAsync(r.out, d.stage + upload, d.layout.bytes(peerSlots), cudaMemcpyHostToDevice,
                                    r.stream));
            auto e = d.layout.view(reinterpret_cast<const Byte *>(r.out), peerSlots, l.cold);
            r.group.stagedInt4(r.stream, n, peerSlots, e, r.packets, r.mid, gpuOut,
                               reinterpret_cast<const int *>(r.out));
            GPU(cudaGetLastError());
            GPU(cudaEventRecord(r.ready, r.stream));
            GPU(cudaSetDevice(device));
        }
        // Reuse the resident route scratch after its W2 finishes. The
        // original slot numbers keep both writes to gpuOut disjoint.
        if (kstage) {
            GPU(cudaStreamWaitEvent(s, res.uploaded));
            auto e = d.layout.view(reinterpret_cast<const Byte *>(map), kstage, l.cold);
            if (promotions) {
                // Neither stream writes the staged device weights. Publish the
                // new owners in parallel with the final staged projections.
                GPU(cudaEventRecord(res.ready, s));
                GPU(cudaStreamWaitEvent(res.upload, res.ready));
                auto out = d.direct ? d.cold : d.layout.view(d.stage, kstage, l.cold);
                auto move = [&](Expert target, Partition p) {
                    if (p.begin < p.end) {
                        dim3 grid(p.width * (Width / 2) / (256 * sizeof(uint4)), promotions);
                        promoteInt4<<<grid, 256, 0, res.upload>>>(target, p, e, out, d.plan, d.direct);
                    }
                };
                if (l.ranks.empty())
                    move(l.experts, {});
                else
                    for (auto &r : l.ranks)
                        move(r.weights, r.part);
                GPU(cudaMemcpyAsync(const_cast<int *>(l.map), d.plan->map, sizeof(d.plan->map),
                                    cudaMemcpyHostToDevice, res.upload));
                GPU(cudaEventRecord(res.uploaded, res.upload));
            }
            if (e.guScale)
                group.stagedInt4(s, n, kstage, e, packets, mid, gpuOut, map);
            else
                group.quantized(s, n, kstage, e, packets, mid, gpuOut, map);
        }
        // Only fully host-routed layers leave gpuOut available. The next
        // chunk cannot cross the first host layer, so it cannot touch the
        // active callback, host packet, CPU results or side-stream events.
        if (ahead && !l.resident && !kstage && ahead->done < prefix) {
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
        if (peerSlots)
            GPU(cudaStreamWaitEvent(s, stripes.ranks.front()->ready));
        if (overlap)
            GPU(cudaStreamWaitEvent(s, res.uploaded));
        if (mapped)
            waitExperts<<<1, 1, 0, s>>>(signals, i);
        else if (l.resident < Experts)
            GPU(cudaStreamWaitEvent(s, res.finished));
        if (promotions) {
            GPU(cudaStreamWaitEvent(s, res.uploaded));
            if (!d.direct)
                GPU(cudaLaunchHostFunc(s, Dispatch::restore, &d));
        }
        if (!hostSum && !hostRows && (l.tensors.empty() || l.resident < Experts))
            combine<<<dim3(Width / 256, n), 256, 0, s>>>(gpuOut, (capturingDecode || kstage) ? hostOut : cpuOut,
                                                         packets, l.resident, routed, map);
    }
    void moe(const Layer &l, int i, int n, Lookahead *ahead) {
        // With mapped CPU dispatch, publish the routes before completing
        // the shared gate/up. Its down projection still runs in expertGate.
        bool fuse = n <= 8 && l.resident > 0 && opts.tp == 1;
        bool mapped = capturingDecode && l.resident < Experts;
        bool striped = (n == 1 && !stripes.staged() && !l.tensors.empty() && (mapped || l.resident == Experts)) ||
                       (stripes.mesh && mm.verify && n <= MaxVerifyRows && l.resident == Experts);
        if (mapped && res.moved[0][i]) {
            for (auto &rank : res.moved)
                GPU(cudaStreamWaitEvent(s, rank[i], cudaEventWaitExternal));
        }
        int rows = Width + Experts + (fuse && !mapped ? Width : 0);
        bool large = n >= 128 && opts.fastPrefill && !l.router.scale && !l.in.scale;
        if (large) {
            // Keep FP32 router output and write BF16 latents directly to the
            // strided dispatch packets, without a scatter or CPU repack.
            mm.multiply(CUBLAS_OP_T, Experts, n, Hidden, mm.dense(l.router), Hidden, x, Hidden, scores,
                        Experts);
            mm.multiply(CUBLAS_OP_T, Width, n, Hidden, mm.dense(l.in), Hidden, x, Hidden, packets->x,
                        sizeof(Task) / sizeof(B));
            topRoutes<<<n, 256, 0, s>>>(scores, l.bias, packets, l.map, l.counts, true);
        } else if (n >= 2 && n <= MaxVerifyRows && mm.legacy && !fuse && !striped && mm.verify && !l.router.scale &&
                   !l.in.scale) {
            constexpr int blocks = (Experts + Width) / 4;
            if (n == 2)
                projectRoutes<2><<<blocks, 128, 0, s>>>(l.router, l.in, x, scores, packets, n);
            else if (n <= 4)
                projectRoutes<4><<<blocks, 128, 0, s>>>(l.router, l.in, x, scores, packets, n);
            else
                projectRoutes<8><<<blocks, 128, 0, s>>>(l.router, l.in, x, scores, packets, n);
            topRoutes<<<n, 256, 0, s>>>(scores, l.bias, packets, l.map, l.counts, false,
                                         verifying && l.map ? candidateRoutes + i * n * Routes : nullptr);
        } else if (striped) {
            stripes.decode(mm, l, n, x, packets, mid, mapped ? cpuOut : routed, shared, scores, counters, [&] {
                if (mapped)
                    postExperts<<<1, 256, 0, s>>>(signals, i, packets, cpuPacket, 1, {}, {}, nullptr, nullptr);
            });
            if (mapped) {
                waitExperts<<<1, 1, 0, s>>>(signals, i);
                combine<<<Width / 256, 256, 0, s>>>(cpuOut, hostOut, packets, l.resident, routed);
            }
        } else
            routerIn<<<dim3(rows / 8, n), 256, 0, s>>>(
                l.router, l.in, x, scores, packets, l.gate, l.up, gu, counters, l.bias, l.map, l.counts,
                verifying && l.map ? candidateRoutes + i * n * Routes : nullptr);
        if (!striped) {
            if (windowCount(l, n))
                windowExperts(l, n, dispatch[i]);
            else
                dispatchExperts(l, i, n, ahead, fuse, mapped);
        }
        bool hostSum = dispatch[i].compact(n);
        if (!hostSum && !prefix && opts.fastPrefill && mm.legacy)
            mm.transient = cpuOut;
        ProjectionReady ready;
        if (l.tensors.empty())
            mm.run(n, {l.out, hostSum ? cpuOut : routed, y});
        else
            ready = stripes.project(mm, n, l, &TensorShard::routed, hostSum ? cpuOut : routed, y,
                                    striped && !mapped);
        if (n <= 8 && i + 1 < end && !memoryLayer(i + 1)) {
            auto &next = store->model.layers[i + 1];
            residualInput(n, l.mlp, shared, next.attn, ready, next.a.qa, next.a.kva);
        } else
            residualNorm<<<n, 768, 0, s>>>(l.mlp, h, y, shared, post, ready);
    }
    void beginChunk(int n) {
        auto &m = store->model;
        GPU(cudaMemcpyAsync(input - 2, control - 2, (n + 3) * sizeof(int), cudaMemcpyHostToDevice, s));
        if (batching)
            GPU(cudaMemcpyAsync(layout, layoutHost, n * sizeof(Placement), cudaMemcpyHostToDevice, s));
        if (!reading && !captureTables)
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
            if (i)
                fetchWindow(l, n);
            if (!prefix && opts.fastPrefill && mm.legacy)
                mm.transient = cpuOut;
            if (memoryLayer(i))
                memory(l.mem, n, i / 10);
            if (n <= 8 && i > first && !memoryLayer(i))
                mixInput(n, l.attn, l.a.kva);
            else
                hyper(l.attn, n);
            attention(l, i, n);
            if (n <= 8) {
                // Give the shared expert its input while normalizing the
                // residual. The first MoE handshake orders peer reads.
                PeerRows peers = i && (n == 1 || (mm.verify && l.resident == Experts))
                                     ? stripes.outputs() : PeerRows{};
                mixInput(n, l.mlp, l.router, peers);
            } else
                hyper(l.mlp, n);
            if (i)
                moe(l, i, n, ahead);
            else {
                dense(l, n);
                residualNorm<<<n, 768, 0, s>>>(l.mlp, h, shared, nullptr, post);
            }
        }
        mm.transient = nullptr;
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
            if (!m.vocab.empty())
                stripes.vocabulary(mm, m, x + (n - rows) * Hidden, rows, logits);
            else if (verifying || batching)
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
    void forward(int n, bool emit, bool meshGraph = false) {
        beginChunk(n);
        if (meshGraph)
            stripes.beginGraph(s);
        layers(first, end, n, nullptr);
        if (stripes.ticket) {
            stripes.join(s);
            stripes.ticket = 0;
        }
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
        correctLogits<Packed><<<Vocab / 8 + 1, 256, 0, s>>>(
            d.out, low, logits + t * Vocab, d.confidence, d.bias, x + t * Hidden, confidenceOut + t);
    }
    void propose(int n) {
        const auto &m = store->model;
        auto &d = m.draft;
        mm.verify = true;
        GPU(cudaMemcpyAsync(input - 2, control - 2, 4 * sizeof(int), cudaMemcpyHostToDevice, s));
        draftInit<<<n, 256, 0, s>>>(input, m.embed, ring, d.embedNorm, d.targetNorm, draftH, memProj);
        mm.run(1, {d.fuse, memProj, y});
        DraftFusion fusion{{d.gates[0], d.gates[1], d.gates[2]}};
        for (int j = 0; j < 5; ++j) {
            auto &l = d.layers[j];
            auto &a = l.a;
            auto &provider = providers[j];
            draftNorm<<<n, 256, 0, s>>>(draftH, l.input, x, j ? shared : y, nullptr, j ? DraftFusion{} : fusion);
            mm.run(n, {a.qa, x, qa}, {a.kva, x, kva});
            normQK<<<dim3(n, 2), 256, 0, s>>>(a, qa, kva, k);
            draftProject(mm, n, {a.qb, qa, q}, {a.gate, x, gate});
            attendDraft(mm, input, provider.cache, a, provider.selected, k, kva, q, gate, att, n);
            draftProject(mm, n, {a.out, att, y});
            draftNorm<<<n, 256, 0, s>>>(draftH, l.post, x, y, l.after);
            if (mm.imma && n >= 5 && l.gate.scale) {
                draftProject(mm, n, {l.gate, x, gu}, {l.up, x, up});
                draftActivate<<<n * l.gate.n / 256, 256, 0, s>>>(gu, up);
            } else
                projectDraftGate(s, n, l.gate, l.up, x, gu);
            draftProject(mm, n, {l.down, gu, shared});
        }
        draftNorm<<<n, 256, 0, s>>>(draftH, d.finalNorm, x, shared);
        mm.verify = false;
        if (!m.vocab.empty() && d.head.w == m.head.w)
            stripes.vocabulary(mm, m, x, n, logits);
        else if (mm.imma && n >= 5 && d.head.scale)
            draftProject(mm, n, {d.head, x, nullptr}, {}, logits);
        else
            projectHead(s, d.head, x, n, logits);
        for (int t = 0; t < n; ++t) {
            previousToken<<<2, 256, 0, s>>>(t ? result + t - 1 : input + 1, m.embed, x + t * Hidden,
                                            d.hiddenNorm, d.prevNorm, memProj);
            if (d.packed && mm.imma) {
                auto best = reinterpret_cast<DraftCandidate *>(mm.scratch);
                correctGate<true><<<Hidden / 8, 256, 0, s>>>(d.gate, d.up, memProj, gu);
                correctLow<true><<<16, 256, 0, s>>>(d.down, gu, d.slot + t, low);
                scoreDraft<<<Vocab / 128 + 1, 256, 0, s>>>(d.out, low, logits + t * Vocab, best,
                                                           d.confidence, d.bias, x + t * Hidden, confidenceOut + t);
                pickDraft<<<1, 256, 0, s>>>(best, result + t);
                continue;
            }
            if (d.packed)
                correct<true>(d, t);
            else
                correct<false>(d, t);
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
            if (opts.dfly) {
                if (opts.automatic && opts.dfly > DraftWindow::Short)
                    capture(res.draft[DraftWindow::Short], [&] { propose(DraftWindow::Short); });
                capture(res.draft[opts.dfly], [&] { propose(opts.dfly); });
            }
            capturingDecode = signals != nullptr;
            captureTables = engramReady != nullptr;
            for (int phase = 0; phase <= (opts.context > 2048); ++phase) {
                indexQueries = phase != 0;
                for (int n = 1; n <= opts.dfly + 1; ++n) {
                    verifying = mm.verify = n > 1;
                    capture(res.verify[phase * 9 + (verifying ? n : 0)], [&] {
                        forward(n, true, stripes.link.inbox[0] && (!team || (n == 1 && capturingDecode)));
                    });
                    ++store->stats.graphs;
                }
            }
            verifying = false;
            capturingDecode = captureTables = false;
            if (opts.batch > 1) {
                batching = mm.verify = true;
                for (int phase = 0; phase <= (opts.context > 2048); ++phase) {
                    indexQueries = phase != 0;
                    for (int n = 1; n <= opts.batch; ++n) {
                        capture(res.batch[phase * 9 + n], [&] { forward(n, true, stripes.link.inbox[0] && !team); });
                        ++store->stats.graphs;
                    }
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
                  const std::function<bool(int)> &mayStop, const TargetSampler &sample = {}) {
        require(!sample || targetRows, "Sampled DFly requires static expert placement");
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
        // Do not speculate across a change of expert placement.
        if (opts.exchange)
            limit = std::min(limit, store->exchangeWindow());
        if (opts.automatic)
            width = adaptive.graph(width, limit);
        else if (limit < 2)
            width = 0;
        if (width) {
            if (opts.graph)
                GPU(cudaGraphLaunch(res.draft[width], s));
            else
                propose(width);
            GPU(cudaStreamSynchronize(s));
        }
        int attempted = std::min(width, limit - 1);
        width = opts.automatic ? adaptive.prefix(opts.dfly, attempted, hostConfidence, store->stats.hostLayers)
                               : attempted;
        int block[8] = {anchor};
        proposed = 0;
        while (proposed < width && (opts.automatic || hostConfidence[proposed] >= opts.confidence) &&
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
            step(block, proposed + 1, true, sample ? targetRows : nullptr);
        } catch (...) {
            verifying = mm.verify = false;
            throw;
        }
        verifying = mm.verify = false;
        // The draft is a point prediction. Draw once from the target
        // for each reached row and stop at the first disagreement.
        int count = 0;
        do {
            int id = answer[count];
            if (sample) {
                id = sample(id, targetRows + count * Vocab);
                require(unsigned(id) < Vocab, "Sampled token outside vocabulary");
            }
            out[count++] = id;
        } while (count <= proposed && out[count - 1] == block[count]);
        if (opts.exchange && proposed)
            updateExperts(count);
        if (opts.automatic)
            adaptive.observe(attempted, proposed, count - 1,
                             std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        store->stats.draft += proposed;
        store->stats.accepted += count - 1;
        used = before + count;
        return count;
    }
    void prepare(int slot, int row, int n, const int *ids, int stride) {
        auto &z = sequences[slot];
        auto begin = z.history.data() + z.used + 2;
        std::copy_n(ids, n, begin);
        // Small eager steps still need all four tables before the bulk copy.
        if (reader && !team && n <= MaxVerifyRows && !batching) {
            reader->begin(store->model, begin, n, memStage);
            reader->wait(3);
            return;
        }
        if (reader && n >= 512) {
            reader->begin(store->model, begin, n, memStage);
            reading = true;
            return;
        }
        // The history is immutable until all reads finish.
        if (team && n < 32 && opts.engram == Engram::Disk && team->workers() > 1) {
            // Schedule individual heads to overlap disk misses, even
            // during one-row graph replay.
            auto read = [&](int job) {
                int h = job % 16;
                int t = job / 16 % n, layer = (job / 16 / n) * 10 + 1;
                if (layer >= first && layer < end)
                    gather(store->model.layers[layer].mem, layer, begin + t,
                           memStage + ((layer / 10) * stride + row + t) * Width, true, h, h + 1);
            };
            team->parallelFor(n * 64, &read, [](void *ctx, int i) { (*static_cast<decltype(read) *>(ctx))(i); });
            return;
        }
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
        indexQueries = !batching && seq().used + n > 2048;
        mm.verify = verifying || batching;
        control[-2] = control[-1] = control[0] = 0;
        const bool replay = (batching || (!current && (n == 1 || verifying))) && emit && opts.graph;
        const bool asyncTables = engramReady && replay && !batching;
        if (batching) {
            for (int t = 0; t < n; ++t) {
                auto &z = sequences[slots[t]];
                indexQueries |= z.used >= 2048;
                layoutHost[t] = {slots[t], z.used, z.highWater, std::max(z.highWater, z.used + 1)};
                prepare(slots[t], t, 1, ids + t, n);
            }
        } else {
            auto &z = seq();
            control[-2] = z.highWater;
            control[-1] = z.highWater = std::max(z.highWater, z.used + n);
            control[0] = z.used;
            if (!asyncTables)
                prepare(current, 0, n, ids, n);
        }
        // A mapped graph waits for both owners at each MoE layer.
        // Other paths need the entire exchange before launching.
        if (exchanging) {
            if (!(service && !batching && replay))
                GPU(cudaEventSynchronize(res.finished));
            exchanging = false;
        }
        std::copy_n(ids, n, control + 1);
        for (auto &d : dispatch)
            d.rows = n;
        if (replay) {
            int phase = indexQueries ? 9 : 0;
            auto &exec = batching ? res.batch[phase + n] : res.verify[phase + (verifying ? n : 0)];
            if (asyncTables) {
                auto begin = seq().history.data() + seq().used + 2;
                std::copy_n(ids, n, begin);
                reader->begin(store->model, begin, n, memStage, engramReady);
                auto launch = cudaGraphLaunch(exec, s);
                reader->drain();
                GPU(launch);
            } else if (service && !batching)
                service->run(exec, s);
            else
                GPU(cudaGraphLaunch(exec, s));
        } else if (count > n)
            n = pipeline(ids, count, n, emit);
        else if (reading) {
            try {
                forward(n, emit);
            } catch (...) {
                reader->drain();
                reading = false;
                cudaStreamSynchronize(s);
                throw;
            }
            reading = false;
        } else
            forward(n, emit);
        if (!next && emit && out) {
            size_t rows = verifying ? n : 1;
            GPU(cudaMemcpyAsync(out, logits, rows * Vocab * sizeof(float), cudaMemcpyDeviceToHost, s));
        }
        if (!next && batchLogits)
            for (int t = 0; t < n; ++t)
                if (batchLogits[t])
                    GPU(cudaMemcpyAsync(batchLogits[t], logits + t * Vocab, sizeof(float) * Vocab,
                                        cudaMemcpyDeviceToHost, s));
        GPU(cudaStreamSynchronize(s));
        if (asyncTables)
            reader->wait(3);
        if (opts.exchange && !verifying)
            updateExperts(n);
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
    require(opts.mla == Mla::Off || opts.dp == 1, "MLA requires dp=1");
    require(opts.mla != Mla::Native || opts.kvBits == 16 || opts.kvBits == 8,
            "Native MLA requires BF16 or FP8 KV");
    require(opts.mla != Mla::FlashInfer || opts.kvBits == 16, "FlashInfer MLA requires BF16 KV");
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
        stage->seq().used = length;
        stage->hasHidden = false;
        if (stage->opts.automatic)
            stage->adaptive = {};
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
int Engine::speculate(int anchor, int limit, int *out, int &proposed, double *draftSeconds,
                      const std::function<bool(int)> &mayStop, const TargetSampler &sample) {
    return p->speculate(anchor, limit, out, proposed, draftSeconds, mayStop, sample);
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
