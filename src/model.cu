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
#include "placement.h"
#include <algorithm>
#include <cstdio>
#include <chrono>

namespace hy {
namespace {
// Publish a contiguous eight-head stripe to the other NVLink pair.
// Both fields are BF16; no change to the KVB projection or softmax precision.
__global__ void relayMlaHeads(const B *q, const B *gate, int pitch, B *buf, int n) {
    int row = blockIdx.x % n;
    const B *src = blockIdx.x < n ? q : gate;
    reinterpret_cast<Vec *>(buf)[blockIdx.x * 256 + threadIdx.x] =
        vec(src + size_t(row) * pitch + threadIdx.x * 8);
}

struct PeerMla {
    // All offsets and sizes are in BF16 elements. The output buffer holds the
    // GEMM workspace, inputs, expanded KV and FP32 online softmax state.
    static constexpr size_t Weight = 8 * 448 * 512;
    static constexpr size_t Meta = 128;
    static constexpr size_t Work = (8ul << 20) / sizeof(B);
    size_t plane, params, kv, state, aux, occupied;

    explicit PeerMla(size_t rows, int step) {
        plane = rows * 8 * 256;
        params = plane * 2 + Weight + Meta;
        kv = Work + params;
        state = kv + size_t(step) * 4 * 8 * 448;
        aux = state + plane * 2;
        occupied = aux + rows * 8 * sizeof(float2) / sizeof(B);
    }

    void stageWeights(Stripes &stripes, int device, cudaStream_t s, const Layer &l, const int *input) const {
        GPU(cudaEventRecord(stripes.signal, s));
        GPU(cudaStreamWaitEvent(stripes.upload, stripes.signal));
        for (int j = 0; j < 2; ++j) {
            B *w = stripes.relay.input + j * params + 2 * plane;
            GPU(cudaMemcpyAsync(w, l.tensors[j + 2].kvb.w, Weight * sizeof(B),
                                cudaMemcpyDeviceToHost, stripes.upload));
            GPU(cudaMemcpyAsync(w + Weight, l.a.sink, 32 * sizeof(float), cudaMemcpyDeviceToHost, stripes.upload));
            GPU(cudaMemcpyAsync(w + Weight + 64, input, sizeof(int), cudaMemcpyDeviceToHost, stripes.upload));
            GPU(cudaEventRecord(stripes.stagedReady, stripes.upload));
            auto &dst = *stripes.ranks[j + 1];
            GPU(cudaSetDevice(dst.device));
            GPU(cudaStreamWaitEvent(dst.upload, stripes.stagedReady));
            GPU(cudaMemcpyAsync(dst.out + Work + 2 * plane, w, (Weight + Meta) * sizeof(B),
                                cudaMemcpyHostToDevice, dst.upload));
            GPU(cudaSetDevice(device));
        }
    }

    void stageQueries(Stripes &stripes, int device, cudaStream_t s, int n, const B *q, B *gate,
                      const B *peerQuery, size_t peerMidCap, size_t gate1Elems) const {
        auto &r = *stripes.ranks.front();
        GPU(cudaEventRecord(stripes.signal, s));
        for (int j : {1, 0}) {
            GPU(cudaSetDevice(j ? r.device : device));
            auto tx = j ? r.upload : stripes.upload;
            auto ready = j ? r.uploaded : stripes.stagedReady;
            B *buf = j ? r.mid + peerMidCap - gate1Elems * 2 : gate + n * 8192;
            B *host = stripes.relay.input + j * params;
            GPU(cudaStreamWaitEvent(tx, stripes.signal));
            relayMlaHeads<<<2 * n, 256, 0, tx>>>(j ? peerQuery + 2048 : q + 4096,
                j ? r.mid + peerMidCap - gate1Elems + 2048 : gate + 4096, j ? 4096 : 8192, buf, n);
            auto &dst = *stripes.ranks[j + 1];
            for (size_t k = 0; k < plane * 2; k += plane) {
                GPU(cudaMemcpyAsync(host + k, buf + k, plane * sizeof(B), cudaMemcpyDeviceToHost, tx));
                GPU(cudaEventRecord(ready, tx));
                GPU(cudaSetDevice(dst.device));
                GPU(cudaStreamWaitEvent(dst.upload, ready));
                GPU(cudaMemcpyAsync(dst.out + Work + k, host + k, plane * sizeof(B),
                                    cudaMemcpyHostToDevice, dst.upload));
                GPU(cudaSetDevice(j ? r.device : device));
            }
        }
    }

    // Upload a single immutable packet to both peers. Their upload streams already
    // carry the weight and query transfers. Results reuse the consumed host inputs.
    void distribute(Stripes &stripes, B *src, B *host, size_t cursor, size_t bytes, size_t peerMidCap,
                    int n, size_t pe, size_t orig, size_t mask, int segCnt, bool isFirst, bool isLast) const {
        GPU(cudaMemcpyAsync(host, src, bytes, cudaMemcpyDeviceToHost, stripes.upload));
        GPU(cudaEventRecord(stripes.stagedReady, stripes.upload));
        for (int j = 0; j < 2; ++j) {
            auto &dst = *stripes.ranks[j + 1];
            B *packet = dst.mid + cursor;
            B *out = dst.mid + peerMidCap - plane;
            GPU(cudaSetDevice(dst.device));
            GPU(cudaStreamWaitEvent(dst.upload, stripes.stagedReady));
            GPU(cudaMemcpyAsync(packet, host, bytes, cudaMemcpyHostToDevice, dst.upload));
            GPU(cudaEventRecord(dst.uploaded, dst.upload));
            GPU(cudaStreamWaitEvent(dst.stream, dst.uploaded));
            run(dst, j, n, packet, pe, orig,
                    mask, segCnt, isFirst, isLast, out);
            if (isLast) {
                auto *qp = reinterpret_cast<int8_t *>(dst.out);
                auto *sp = reinterpret_cast<float *>(qp + plane);
                quantizeGlobalAttHalf<2, true><<<n, 256, 0, dst.stream>>>(out, n, qp, sp, nullptr, nullptr);
                GPU(cudaMemcpyAsync(stripes.relay.input + j * params, qp,
                                    plane + size_t(n) * 16 * sizeof(float),
                                    cudaMemcpyDeviceToHost, dst.stream));
                GPU(cudaEventRecord(dst.ready, dst.stream));
            }
        }
    }

    void run(Rank &r, int index, int n, B *packet, size_t pe, size_t orig, size_t mask,
             int count, bool first, bool last, B *output) const {
        auto mm = r.mm;
        mm.imma = true;
        mm.transient = r.out;
        mm.transientLimit = Work * sizeof(B);
        mm.partitions = 1;
        B *q = r.out + Work;
        B *w = q + plane * 2;
        auto *sinks = reinterpret_cast<const float *>(w + Weight);
        auto *base = reinterpret_cast<const int *>(sinks + 32);
        B *chunk = r.out + kv;
        bool half = mm.expandKvb({w, nullptr, 8 * 448, 512}, packet, count * 4, chunk, 8 * 448, false, true);
        launchGlobalFlashSeg(r.stream, base, q, q + plane, sinks, n, output, chunk, packet + pe,
                             16 + 8 * index, false, count, count * 4, reinterpret_cast<int *>(packet + orig),
                             packet + mask, reinterpret_cast<float *>(r.out + state),
                             reinterpret_cast<float2 *>(r.out + aux), first, last, true, true, half, true, 8);
    }
};

struct MlaPanels {
    const B *w[4];
};
// Co-located K panels are separate allocations. Parallelize over
// tokens and heads without altering the sequential K reduction.
__global__ void absorbPanels(MlaPanels panels, const B *x, B *out) {
    int head = blockIdx.y, pos = blockIdx.z * 32 + head;
    const B *w = panels.w[head / 8] + head % 8 * 448 * 512;
    int col = blockIdx.x * 128 + threadIdx.x;
    float value = 0;
#pragma unroll 8
    for (int i = 0; i < 192; ++i)
        value = fmaf(f(w[i * 512 + col]), f(x[pos * 256 + i]), value);
    out[pos * 512 + col] = b(value);
}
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
template <int N, int Rows = 1>
__global__ void projectRoutes(MatrixView router, MatrixView in, const B *x, float *scores, Task *tasks, int n) {
    int i = ((blockIdx.x * blockDim.x + threadIdx.x) / 32) * Rows;
    bool score = i < Experts;
    auto w = score ? router : in;
    int row = score ? i : i - Experts;
    float sum[Rows][N]{};
#pragma unroll 2
    for (int col = (threadIdx.x % 32) * 8; col < Hidden; col += 256) {
        Vec a[Rows];
#pragma unroll
        for (int j = 0; j < Rows; ++j) {
            int index = (row + j) * Hidden + col;
            a[j] = w.tails ? restore(w, index) : vec(static_cast<const B *>(w.w) + index);
        }
#pragma unroll
        for (int t = 0; t < N; ++t) {
            Vec v = vec(x + min(t, n - 1) * Hidden + col);
#pragma unroll
            for (int j = 0; j < Rows; ++j)
                sum[j][t] = dot8(a[j], v, sum[j][t]);
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
#pragma unroll
        for (int j = 0; j < Rows; ++j) {
            float v = warp(sum[j][t]);
            if (threadIdx.x % 32 == 0 && t < n) {
                if (score)
                    scores[t * Experts + row + j] = sig(v);
                else
                    tasks[t].x[row + j] = b(v);
            }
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
    // Leave RAM for file pages and other processes. Pinning is optional.
    Byte *pinExpertCache(size_t bytes) {
        require(!sealed, "Attempt to grow a sealed engine workspace");
        if (!bytes || bytes > expertPinBudget())
            return nullptr;
        auto &p = host.emplace_back(nullptr);
        auto status = cudaMallocHost(&p, bytes);
        if (status == cudaSuccess)
            return static_cast<Byte *>(p);
        host.pop_back();
        if (status != cudaErrorMemoryAllocation && status != cudaErrorNotSupported)
            GPU(status);
        cudaGetLastError();
        return nullptr;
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
    int *counters, *input, *control, *result, *answer, *chosen, *hostActive;
    float *tmp, *post, *scores, *logits, *groupScores;
    unsigned *mixCounts;
    B *h, *x, *y, *qa, *kva, *k, *q, *kv, *gate, *att, *shared, *gu, *up, *mid, *gpuOut, *cpuOut, *routed;
    B *keys, *queries, *weights, *memInput, *memStage, *memProj, *memX;
    Byte *prefetch[2]{};
    int window = 0, window1 = 0;
    bool peerDownInWindow = false;
    bool windowLocalDownPreloaded = false;
    bool promotePending = false;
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
        require(o.mlaQueryBlock == 1 ||
                    (o.mlaQueryBlock >= 32 && o.mlaQueryBlock <= 256 && !(o.mlaQueryBlock & (o.mlaQueryBlock - 1))),
                "mla-query-block must be 1, 32, 64, 128 or 256");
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
            stripes.init(o.tp, n, o.deviceMB, false, res);
        for (int rank = 1; rank < o.dp; ++rank) {
            auto &worker = *stripes.ranks[rank - 1];
            require(worker.direct && tryPeerAccess(0, rank), "Attention DP needs bidirectional peer access");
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
        hostActive = res.allocate<int>(1, true);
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
                return RankLayout{streaming(), stripes.relaying()};
            bool split = tensor && cacheUnits(o, 64, false) == 448;
            stripes.init(o.tp, n, o.deviceMB, tensor, res, split);
            if (split && span && stripes.relaying())
                stripes.relay.image = res.allocate<ImageSpan>(1, true);
            if (stripes.mesh && o.graph)
                stripes.graphStorage(res.dev);
            // Smaller TP tiles can trigger split-K. Do not round partial
            // FP32 sums to BF16 before the final reduction.
            if (tensor)
                GPU(cublasSetMathMode(res.handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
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
            return RankLayout{streaming(), stripes.relaying(), stripes.twoPairs()};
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
        mm.imma = useImmaPrefill(opts, store->model.format, allSm75);
        stripes.imma = mm.imma;
        if (!device && mm.imma)
            fprintf(stderr, "PREFILL IMMA enabled (SM75, rows >= 256)\n");
        if (o.exchange && o.dfly && store->stats.hostLayers) {
            candidateRoutes = res.allocate<int>(Layers * MaxVerifyRows * Routes);
            for (int i = first; i < end; ++i)
                routeCounters.layer[i] = store->model.layers[i].counts;
        }
        if (store->stats.hostLayers) {
            size_t bytes = std::min<size_t>(size_t(o.ssdCache * 1073741824.0), store->stats.hostBytes);
            if (o.ssdCache > 0) {
                bytes -= bytes % expertBytes(store->model.format);
                require(bytes, "SSD cache must hold at least one expert");
            }
            Byte *storage = res.pinExpertCache(bytes);
            team = std::make_unique<HostTeam>(o.threads, opts.chunk, store->model.format, bytes,
                                              HostIsa::AVX512BF16, storage);
            if (team->slots())
                fprintf(stderr, "SSD expert_slots=%zu bytes=%zu pinned=%d\n", team->slots(), bytes, !!storage);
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
        int directLayers = 0;
        for (const auto &l : store->model.layers)
            directLayers += l.directCold;
        if (directLayers)
            initPrefetch(n);
        if (stageInt4 && o.tp == 2 && o.adaptiveExchange)
            fprintf(stderr, "PREFETCH mapped_layers=%d/%d expert_slots=%d,%d\n", directLayers,
                    store->stats.hostLayers, window, window1);
        // Deferred decode swaps dereference cold weights in a GPU kernel.
        // Mixed mappings must use the synchronous exchange implementation.
        if (window && directLayers == store->stats.hostLayers && stageInt4 && o.adaptiveExchange &&
            o.exchange && o.batch == 1 && owned) {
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
                d.direct = l.directCold;
                d.layout = stageLayout(l.cold);
                // INT4 uploads the tail after the shared FFN releases its scratch.
                auto plain = [](MatrixView m) { return !m.scale && !m.tails; };
                if (stageInt4 || (store->model.format == Format::GGUF && plain(l.gate) && plain(l.up) &&
                                  plain(l.down)))
                    d.spare = Matmul::ScratchElements * sizeof(B);
                d.stageLimit = d.direct ? Experts - l.resident : std::min(Experts - l.resident, stageLimit);
                int slots = d.staged(n);
                if (stageInt4 && stripes.duplex && l.resident)
                    d.peerStage = true;
                int peerSlots = d.peerCount(n);
                if (slots) {
                    size_t bytes = d.direct ? 3 * StageLayout::Header
                                            : d.layout.bytes(slots) + (peerSlots ? d.layout.bytes(peerSlots) : 0);
                    stageSize = std::max(stageSize, bytes);
                }
            }
        }
        if (stageSize) {
            res.enableUpload();
            auto stage = res.allocate<Byte>(stageSize, true);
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
        if (store->coldPinned && !res.upload)
            res.enableUpload();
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
    void hyper(HC hc, int n, int rows = 8, PeerRows peers = {}) {
        if (opts.fastPrefill && n >= 32 && rows == 8)
            hyperDotTile<<<dim3(24, (n + 7) / 8), 128, 0, s>>>(hc, h, tmp, n);
        else
            hyperDot<<<dim3(rows * 24, n), 128, 0, s>>>(hc, h, tmp, rows);
        hyperMixNorm<<<n, 768, 0, s>>>(hc, h, tmp, x, post, rows, peers);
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
    void attention(const Layer &l, int i, int n, bool earlyGate) {
        auto &a = l.a;
        auto c = caches[i];
        int heads = sparse(i) ? 32 : 64;
        bool distributed = heads == 64 && !l.tensors.empty() && c.peer[0];
        SlidingPlan sliding;
        sliding.localOutput = distributed && a.out.n == Hidden;
        sliding.earlyGate = earlyGate;
        if (earlyGate)
            stripes.startWindowGate(mm, l, n);
        if (sliding.localOutput && n >= 256) {
            bool perRowDirect = n > rewindRows && !c.image && stripes.twoPairs() && !stripes.ticket &&
                                mm.imma && mm.transient;
            stripes.publishHidden(s, x, n, y, perRowDirect);
        }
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
        bool nearMla = absorbed && l.nearMla && stripes.twoPairs();
        const int length = seq().used + n;
        const int maxGroups = (length + 3) / 4;
        const size_t kvExpElems = size_t(length) * 16 * 448;
        const size_t sparseElems = indexQueries ? (sparseBlocksBytes(n, maxGroups) + sizeof(B) - 1) / sizeof(B) : 0;
        const size_t latentElems = size_t(length) * 512;
        const size_t peElems = size_t(length) * 64;
        const size_t kvbElems = 16 * 448 * 512;
        auto align128 = [](size_t v) { return (v + 127) & ~size_t(127); };
        const size_t gap0Elems = size_t(opts.chunk) * (64 * 256 + 64 * 448) - size_t(n) * 32 * 256;
        const size_t need0 = align128(kvExpElems) + align128(sparseElems);
        const size_t need1 = align128(kvExpElems) + align128(latentElems) + align128(peElems) +
                             kvbElems + align128(sparseElems);
        const size_t peerMidCap = size_t(opts.chunk) * Routes * Width;
        const bool nearPairKvb = l.nearKvb && stripes.twoPairs();
        const bool baseExpandEligible =
            absorbed && opts.fastPrefill && packWindows && mm.legacy && n >= 256 && !c.rows &&
            c.units == LatentBF16 && !a.kvb.scale && !a.kvb.tails &&
            (nearPairKvb || l.tensors.empty());
        // Direct expansion needs a contiguous latent prefix. Once KVMem
        // wraps, only the segmented gather can resolve logical positions.
        const bool contiguous = !c.cold || seq().highWater <= c.hot;
        const bool canExpandMla = baseExpandEligible && contiguous && maxGroups <= FlashMaxSparseGroups &&
                                  need0 <= gap0Elems && (!nearPairKvb || need1 <= peerMidCap);
        const size_t gate1Elems = size_t(n) * 16 * 256;
        auto calcSegCap = [&](size_t availElems, bool needOrig) -> int {
            auto segNeed = [&](int s) -> size_t {
                size_t tok = size_t(s) * 4;
                size_t sp = (sparseBlocksBytes(n, s) + sizeof(B) - 1) / sizeof(B);
                return align128(tok * 16 * 448) + align128(tok * 512) + align128(tok * 64) +
                       (needOrig ? align128(size_t(s) * 2) : 0) + align128(sp);
            };
            int lo = 0, hi = std::min(maxGroups, FlashMaxSparseGroups);
            while (lo < hi) {
                int mid = (lo + hi + 1) / 2;
                if (segNeed(mid) <= availElems)
                    lo = mid;
                else
                    hi = mid - 1;
            }
            return lo;
        };
        const size_t fixed0Long = 2 * align128(size_t(maxGroups) * 2) + 128 +
                                  (l.tensors.empty() ? 2 : 1) * align128(size_t(n) * 64);
        const int maxSeg0 = (baseExpandEligible && !canExpandMla && gap0Elems > fixed0Long)
                                ? calcSegCap(gap0Elems - fixed0Long, false) : 0;
        const size_t stateAcc1Elems = align128(size_t(n) * 16 * 256 * 2);
        const size_t stateMS1Elems = align128(size_t(n) * 64);
        const size_t state1Elems = stateAcc1Elems + stateMS1Elems;
        constexpr size_t stateOutGuardBytes = 33ul << 20;
        const size_t peerScratchBytes = nearPairKvb
            ? size_t(stripes.ranks.front()->mm.scratch - stripes.ranks.front()->out) * sizeof(B) : 0;
        const bool stateInOut1 =
            baseExpandEligible && !canExpandMla && nearPairKvb && !stripes.coldPrefetched &&
            stripes.ranks.front()->outBytes >= stateOutGuardBytes + state1Elems * sizeof(B) &&
            peerScratchBytes >= stateOutGuardBytes + state1Elems * sizeof(B);
        const size_t stateMid1Elems = stateInOut1 ? 0 : state1Elems;
        const bool gate1FitsInput = size_t(n) * (Hidden + 1024) + gate1Elems <= peerMidCap;
        const int multiMax1Gate =
            (baseExpandEligible && !canExpandMla && nearPairKvb && nearMla && gate1FitsInput &&
             peerMidCap > gate1Elems + kvbElems + stateMid1Elems)
                ? calcSegCap(peerMidCap - gate1Elems - kvbElems - stateMid1Elems, true) : 0;
        const bool localGate1Long = multiMax1Gate >= 256;
        const size_t usedTop1 = (localGate1Long ? gate1Elems : 0) + kvbElems;
        const int singlePassMax1 = (baseExpandEligible && !canExpandMla && nearPairKvb && peerMidCap > usedTop1)
                                       ? calcSegCap(peerMidCap - usedTop1, true) : 0;
        const int multiPassMax1 =
            (baseExpandEligible && !canExpandMla && nearPairKvb && peerMidCap > usedTop1 + stateMid1Elems)
                ? calcSegCap(peerMidCap - usedTop1 - stateMid1Elems, true) : 0;
        const bool canExpandMlaLong =
            baseExpandEligible && !canExpandMla && maxSeg0 >= 64 && (!nearPairKvb || multiPassMax1 >= 64);
        const bool localGate1 =
            nearMla && gate1FitsInput &&
            (canExpandMla ? (need1 + gate1Elems <= peerMidCap) : (canExpandMlaLong && localGate1Long));
        // The absorbed queries must survive sparse selection. In a TP
        // decode graph, index scores can use the native split-K buffer
        // until the attention kernel takes it over on the same stream.
        bool indexed = indexQueries && stripes.ticket && mla.split && !mm.legacy && !ix.query.scale &&
                       groups <= MlaWorkspace::SplitFloatsPerRow;
        bool decodeRows = n == 1 || (mm.verify && n <= MaxVerifyRows);
        bool earlyKey = absorbed && !l.tensors.empty() && !stripes.relaying() &&
                        (!indexQueries || indexed) && decodeRows;
        bool gated = earlyKey && stripes.mesh && mla.split;
        bool keepQuery = absorbed && !l.nearKvb && !l.tensors.empty() && stripes.relaying() &&
                         opts.fastPrefill && n >= 32;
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
        // Copy a contiguous cold prefix while projecting and selecting on the main stream.
        // Keep the front of the transient buffer for GEMM, leaving scratch untouched.
        auto prefillMm = mm;
        B *stagedPrefix = nullptr;
        if (canExpandMlaLong && nearPairKvb && nearMla && c.cold && !c.remap && !c.image &&
            stateInOut1 && mm.imma && mm.transient && !prefix && n >= 1024 &&
            seq().highWater > c.hot && seq().highWater <= c.capacity) {
            const size_t coldElems = size_t(seq().highWater - c.hot) * c.rowUnits(32);
            const size_t bytes = coldElems * sizeof(B);
            const size_t cap = mm.transientBytes();
            // Avoid changing the space available to the GEMM path for a long
            // prefix when the inactive tail cannot hold all cold rows.
            if (bytes + stateOutGuardBytes <= cap) {
                prefillMm.transientLimit = cap - bytes;
                stagedPrefix = mm.transient + prefillMm.transientLimit / sizeof(B);
                GPU(cudaEventRecord(res.ready, s));
                GPU(cudaStreamWaitEvent(res.side, res.ready));
                GPU(cudaMemcpyAsync(stagedPrefix, c.cold, bytes, cudaMemcpyHostToDevice, res.side));
                GPU(cudaEventRecord(res.finished, res.side));
            }
        }
        // The residual and attention share these counters on one stream.
        // Each token needs two independent reductions for sliding Q and KV.
        bool publish = stripes.mesh && decodeRows && (absorbed || distributed);
        bool projectWindowInput = distributed && publish && !batching && stripes.ticket && !mm.legacy &&
                                  !a.qa.scale && !a.kva.scale;
        if (!projectWindowInput)
            prefillMm.run(n, {a.qa, x, qa}, {a.kva, x, kva}, {ix.key, x, keys}, {ix.weight, x, weights});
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
        // Only the non-distributed one-row expansion writes directly
        // into the coordinator's KV cache from its worker kernels.
        bool direct = !absorbed && n == 1 && !batching &&
                      (l.tensors.empty() || distributed || !stripes.relaying());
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
        else {
            bool compactPe = distributed && sliding.localOutput && n > rewindRows && !c.image;
            normQK<<<dim3(n, 2), 256, 0, s>>>(a, qa, kva, k, compactPe ? keys : nullptr);
            sliding.compactPe = compactPe;
            sliding.overlapInput = compactPe && n >= 256 && stripes.twoPairs();
        }
        B *expanded = c.units == 448 ? nullptr : kv;
        // The attention producer and output projection must agree on where
        // the assembled heads live. Only consecutive rows can share a base.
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
            const B *latent = (nearMla ? rank % 2 : rank) ? src + n * Hidden : qa;
            const B *key = rank ? latent + n * 1024 : k;
            if (distributed) {
                auto dst = stripes.target(att, rank);
                if (sliding.localOutput && rank)
                    dst = stripes.ranks[rank - 1]->out;
                const B *peSrc = sliding.compactPe ? keys : kva;
                if (opts.tp == 2)
                    return stripes.sliding<32>(local, rank, n, w, c, input, src, latent, key, peSrc, q, dst,
                                               rewindRows, packWindows, opts.fastPrefill, current, sliding);
                stripes.sliding<16>(local, rank, n, w, c, input, src, latent, key, peSrc, q, dst,
                                    rewindRows, packWindows, opts.fastPrefill, current, sliding);
                if (sliding.localOutput)
                    stripes.windowOutput(local, l.tensors[rank].out, n, rank, att, q);
                return;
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
                Op qb = keepQuery && rank ? Op{w.qb, latent, stripes.localQuery(rank, n)}
                                          : op(w.qb, latent, stripes.target(q, rank));
                if (nearMla)
                    qb = op(w.qb, latent, q);
                local.run(n, qb,
                          op(w.gate, src, nearMla ? gate : stripes.target(gate, rank, plane)),
                          absorbed ? Op{} : op(w.kvb, key, stripes.target(kv, rank, 2 * plane)),
                          {query, latent, queries});
                if (keepQuery && rank)
                    stripes.rotary(local.stream, n, rank, q);
            }
        };
        // A long prefix reuses Q for every segment. Leave the peer heads
        // above the online softmax state instead of streaming them over NVLink.
        B *peerQuery = nullptr;
        const size_t queryOffset = stateOutGuardBytes + state1Elems * sizeof(B);
        if (canExpandMlaLong && stateInOut1 && !c.image && !fuseValues && mm.imma && localGate1 &&
            queryOffset + gate1Elems * sizeof(B) <= peerScratchBytes)
            peerQuery = stripes.ranks.front()->out + queryOffset / sizeof(B);
        auto align256 = [](size_t v) { return (v + 255) & ~size_t(255); };
        const size_t xqBytes = align256(size_t(n) * 8192);
        const size_t xsBytes = align256(size_t(n) * 64 * sizeof(float));
        const size_t att1Off = xqBytes + xsBytes;
        const size_t att1Bytes = size_t(n) * 16 * 256 * sizeof(B);
        const size_t outRows = nearPairKvb ? l.tensors[0].out.n : 0;
        const size_t oProjWork = att1Off + align256(outRows * 8192) +
                                 align256(outRows * 64 * sizeof(float));
        const bool bidirAttImma =
            (canExpandMla || canExpandMlaLong) && nearPairKvb && nearMla && mm.imma && mm.transient &&
            mm.isImmaG128(l.tensors[0].out) &&
            att1Off + att1Bytes <= stateOutGuardBytes &&
            oProjWork <= mm.transientBytes() &&
            oProjWork <= peerScratchBytes &&
            stripes.ranks.front()->outBytes >= att1Off + att1Bytes + size_t(n) * Width * sizeof(float);
        // The far pair can consume only the compact form. Stage Q, gates and
        // projection weights while the first pair does exact index selection.
        const int peerStep = std::min(maxSeg0, multiPassMax1);
        PeerMla far(n, peerStep);
        auto packetElems = [&](int count) {
            return size_t(count) * 4 * 576 + align128(size_t(count) * 2) +
                   align128(sparseBlocksBytes(n, count) / sizeof(B));
        };
        // Peer layout in B elements: keys, raw queries and weights, packed
        // queries and FP32 factors, 512 integer results per row, then the position.
        constexpr size_t peerRowElems = 2048 + 16 + 2048 + 16 * sizeof(float) / sizeof(B) +
                                        512 * sizeof(int) / sizeof(B);
        const size_t keyElems = size_t(maxGroups) * 128;
        const size_t indexElems = keyElems + size_t(n / 2) * peerRowElems + sizeof(int) / sizeof(B);
        auto canShare = [&] {
            if (!stagedPrefix || !peerQuery || !bidirAttImma || n > 2048 || n % 64 ||
                seq().used < 12288 || indexElems + 2 * gate1Elems > peerMidCap ||
                (i && l.resident != Experts) || stripes.coldPrefetched ||
                !c.groups || !indexQueries || opts.mlaQueryBlock != 1)
                return false;
            const size_t packets = packetElems(peerStep) * (maxGroups / peerStep) +
                                   packetElems(maxGroups % peerStep);
            for (int j = 1; j < 3; ++j) {
                auto &r = *stripes.ranks[j];
                if (!r.mm.legacy || size_t(r.mm.scratch - r.out) < far.occupied)
                    return false;
            }
            const size_t ring = 2 * packetElems(peerStep);
            return size_t(peerStep) * 4 * 8 * 448 + ring + usedTop1 <= peerMidCap &&
                   fixed0Long + size_t(peerStep) * 4 * 8 * 448 + packets <= gap0Elems &&
                   packets + far.plane <= peerMidCap && packets * sizeof(B) <= stripes.relay.outputBytes &&
                   far.params * 2 * sizeof(B) <= stripes.relay.inputBytes;
        };
        // Keep the two upper stripes clear while rank 1 selects its half of the index.
        const bool shareHeads = canShare();
        if (shareHeads)
            far.stageWeights(stripes, device, s, l, input);
        if (l.tensors.empty())
            expand(mm, 0, x);
        else if (nearMla) {
            auto &r = *stripes.ranks.front();
            auto peer = r.mm;
            peer.verify = mm.verify;
            peer.imma = mm.imma;
            peer.transient = mm.transient ? r.out : nullptr;
            peer.partitions = 4;
            auto local = prefillMm;
            local.partitions = 4;
            B *g1Buf = localGate1 ? (r.mid + peerMidCap - gate1Elems) : nullptr;
            GPU(cudaEventRecord(stripes.signal, s));
            GPU(cudaSetDevice(1));
            GPU(cudaStreamWaitEvent(r.stream, stripes.signal));
            GPU(cudaMemcpyAsync(r.mid, x, size_t(n) * Hidden * sizeof(B), cudaMemcpyDeviceToDevice, r.stream));
            GPU(cudaMemcpyAsync(r.mid + size_t(n) * Hidden, qa, size_t(n) * 1024 * sizeof(B),
                                cudaMemcpyDeviceToDevice, r.stream));
            const B *pQa = r.mid + size_t(n) * Hidden;
            if (peerQuery)
                peer.transientLimit = queryOffset;
            Op qb1{l.tensors[1].qb, pQa, peerQuery ? peerQuery : q + l.tensors[1].qb.n,
                   peerQuery ? 16 * 256 : 32 * 256};
            Op qb3{l.tensors[3].qb, pQa, peerQuery ? peerQuery + 8 * 256 : q + 3 * l.tensors[3].qb.n,
                   qb1.stride};
            Op gt1 = localGate1 ? Op{l.tensors[1].gate, r.mid, g1Buf, 16 * 256}
                                : Op{l.tensors[1].gate, r.mid, gate + l.tensors[1].gate.n, 32 * 256};
            Op gt3 = localGate1 ? Op{l.tensors[3].gate, r.mid, g1Buf + 8 * 256, 16 * 256}
                                : Op{l.tensors[3].gate, r.mid, gate + 3 * l.tensors[3].gate.n, 32 * 256};
            peer.run(n, qb1, qb3, gt1, gt3);
            if (peerQuery)
                packLatentFast<8><<<n, 256, 0, r.stream>>>({}, nullptr, nullptr, peerQuery, input);
            GPU(cudaEventRecord(r.ready, r.stream));
            GPU(cudaSetDevice(0));
            Op qb0{l.tensors[0].qb, qa, q, 32 * 256};
            Op qb2{l.tensors[2].qb, qa, q + 2 * l.tensors[2].qb.n, 32 * 256};
            Op gt0{l.tensors[0].gate, x, gate, 32 * 256};
            Op gt2{l.tensors[2].gate, x, gate + 2 * l.tensors[2].gate.n, 32 * 256};
            local.run(n, qb0, qb2, {ix.query, qa, queries}, gt0, gt2);
            GPU(cudaStreamWaitEvent(s, r.ready));
        } else {
            Broadcast inputs{x, Hidden, qa, absorbed ? nullptr : k};
            if (publish)
                inputs.source = Broadcast::Mid;
            if (distributed)
                inputs.window = {input, a.sink, sliding.compactPe ? keys : kva, 64 / opts.tp, c.rows,
                                 sliding.compactPe, sliding.earlyGate};
            auto phase = sliding.inputTicket || latentTicket ? Stripes::Phase::Fused : Stripes::Phase::All;
            if (sliding.localOutput)
                phase = Stripes::Phase::PairReduce;
            stripes.parallel(mm, n, inputs, expand, distributed || fuseValues, phase, {&l, &TensorShard::gate});
            if (keepQuery)
                stripes.rotary(s, n, 0, q);
            else if (!sliding.localOutput && (!distributed || !stripes.exchangeWindow(n, opts.fastPrefill)))
                stripes.collect(s, distributed ? att : q, n, heads * 256);
            if (!distributed) {
                size_t plane = size_t(n) * heads * 256;
                stripes.collect(s, gate, n, heads * 256, plane);
                if (!absorbed)
                    stripes.collect(s, kv, n, heads * 448, 2 * plane);
            }
        }
        if (distributed) {
            if (sliding.localOutput) {
                stripes.finishPairs(s, reinterpret_cast<float *>(q), y, n, Hidden, nullptr, cpuOut);
                return attentionResidual(l, n, {});
            }
            bool exchange = stripes.exchangeWindow(n, opts.fastPrefill);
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
            } else if (peerQuery)
                packLatentFast<0><<<n, 256, 0, s>>>(c, k, kva, q, input);
            else if (!c.image && !fuseValues && n >= 32)
                packLatentFast<><<<n, 256, 0, s>>>(c, k, kva, q, input);
            else
                packLatent<<<dim3(32, n), 64, 0, s>>>(c, k, kva, q, input, ready);
        } else if (heads != 64 || n <= rewindRows)
            packKV<<<dim3(heads, n), 64, 0, s>>>(c, kv, kva, q, input, heads);
        if (shareHeads)
            far.stageQueries(stripes, device, s, n, q, gate, peerQuery, peerMidCap, gate1Elems);

        if (c.groups && !poolAside && !publishIndex) {
            dim3 normalize(indexQueries ? 17 : 1, n);
            if (n == 1 || batching)
                indexNormalize<true><<<normalize, 128, 0, s>>>(input, ix, keys, queries, c);
            else {
                if (!c.image && n >= 32)
                    indexNormalizeFast<<<n, 256, 0, s>>>(input, ix, keys, queries, c, indexQueries);
                else
                    indexNormalize<<<normalize, 128, 0, s>>>(input, ix, keys, queries, c);
                if (!c.image && n >= 32)
                    poolKeysFast<<<(n + 3) / 4, 128, 0, s>>>(input, ix, c, n);
                else
                    poolKeys<<<n, 128, 0, s>>>(input, ix, c);
            }
        }
        if (scoreInline)
            launchSelect(s, n, input, mla.split, groups, chosen);
        else if (c.groups && indexQueries && opts.mlaQueryBlock > 1 && canExpandMlaLong &&
                 !batching && !c.image && seq().used >= 4096 && n >= 256 &&
                 (n + opts.mlaQueryBlock - 1) / opts.mlaQueryBlock <= scoreRows)
            selectSharedIndex(s, input, n, seq().used, opts.mlaQueryBlock, queries, weights,
                              c.groups, groupScores, groups, att, chosen);
        else if (peerQuery && c.groups && indexQueries && opts.mlaQueryBlock == 1 && seq().used >= 8192 &&
                 n >= 1024 && n % 64 == 0 && !earlyKey && scoreRows >= 32 &&
                 indexElems + gate1Elems <= peerMidCap &&
                 size_t(groups) * 32 * sizeof(float) <= stateOutGuardBytes) {
            // Split on the original 32-query tile boundary, keeping every key and the same stable top-k.
            // The KVB buffers are unused until selection is complete. Do not touch the peer's local Q.
            auto &r = *stripes.ranks.front();
            const int split = n / 2;
            auto *peerScores = reinterpret_cast<float *>(r.out);
            B *peerQ = r.mid + keyElems;
            B *peerWeights = peerQ + size_t(split) * 2048;
            B *packed = peerWeights + size_t(split) * 16;
            auto *result = reinterpret_cast<int *>(packed + size_t(split) * (2048 + 32));
            int *peerBase = result + split * 512;
            size_t cap = size_t(peerQuery - r.out) * sizeof(B);
            int peerRows = int(std::min<size_t>(split, cap / sizeof(float) / groups)) / 32 * 32;
            GPU(cudaEventRecord(stripes.signal, s));
            GPU(cudaSetDevice(r.device));
            GPU(cudaStreamWaitEvent(r.stream, stripes.signal));
            GPU(cudaMemcpyAsync(peerBase, input, sizeof(int), cudaMemcpyDeviceToDevice, r.stream));
            GPU(cudaMemcpyAsync(r.mid, c.groups, keyElems * sizeof(B), cudaMemcpyDeviceToDevice, r.stream));
            GPU(cudaMemcpyAsync(peerQ, queries, size_t(split) * 2048 * sizeof(B),
                                cudaMemcpyDeviceToDevice, r.stream));
            GPU(cudaMemcpyAsync(peerWeights, weights, size_t(split) * 16 * sizeof(B),
                                cudaMemcpyDeviceToDevice, r.stream));
            selectTiledIndex(r.stream, peerBase, split, seq().used, 0, peerQ, peerWeights, r.mid, peerScores,
                             groups, packed, result, peerRows);
            GPU(cudaMemcpyAsync(chosen, result, size_t(split) * 512 * sizeof(int),
                                cudaMemcpyDeviceToDevice, r.stream));
            GPU(cudaEventRecord(r.ready, r.stream));
            GPU(cudaSetDevice(device));
            selectTiledIndex(s, input, split, seq().used, split, queries + split * 2048, weights + split * 16,
                             c.groups, groupScores, groups, att, chosen + split * 512, scoreRows);
            GPU(cudaStreamWaitEvent(s, r.ready));
        } else if (c.groups && indexQueries)
            selectIndex(s, c, input, n, seq().used, !batching && opts.fastPrefill, queries, weights,
                        earlyKey ? mla.split : groupScores, groups, att, chosen, scoreRows);
        // Segmented expansion fetches every active group exactly once.
        // The segmented path already resolves positions during the gather.
        if (!canExpandMlaLong)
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
        bool oProjDone = false;
        if (absorbed) {
            // Expand KV in scratch for dense or sparse tiled attention. Decode,
            // verification and DFly continue to read the original latent cache.
            if (canExpandMla) {
                B *kvChunk0 = q + size_t(n) * 32 * 256;
                void *sparseWork0 = indexQueries ? static_cast<void *>(kvChunk0 + align128(kvExpElems)) : nullptr;
                if (indexQueries)
                    launchBuildSparseBlocks(s, input, chosen, n, maxGroups, sparseWork0);
                if (nearPairKvb) {
                    auto &r = *stripes.ranks.front();
                    auto peer = r.mm;
                    peer.verify = mm.verify;
                    peer.imma = mm.imma;
                    peer.transient = r.out;
                    peer.partitions = 1;
                    B *kvChunk1 = r.mid;
                    B *latent1 = kvChunk1 + align128(kvExpElems);
                    B *pe1 = latent1 + align128(latentElems);
                    B *kvb1 = pe1 + align128(peElems);
                    B *kvb3 = kvb1 + 8 * 448 * 512;
                    void *sparseWork1 = indexQueries ? static_cast<void *>(kvb3 + 8 * 448 * 512) : nullptr;
                    const B *gate1 = localGate1 ? (r.mid + peerMidCap - gate1Elems) : gate;
                    const bool localAtt1 = bidirAttImma || (att1Bytes <= (32ul << 20));
                    B *att1 = bidirAttImma ? reinterpret_cast<B *>(reinterpret_cast<Byte *>(r.out) + att1Off)
                                           : (localAtt1 ? r.out : att);
                    const bool overlapP2p = !stripes.coldPrefetched && r.upload != nullptr;
                    GPU(cudaEventRecord(stripes.signal, s));
                    GPU(cudaSetDevice(1));
                    GPU(cudaStreamWaitEvent(r.stream, stripes.signal));
                    GPU(cudaMemcpyAsync(latent1, c.kv, latentElems * sizeof(B), cudaMemcpyDeviceToDevice, r.stream));
                    GPU(cudaMemcpyAsync(kvb1, l.tensors[1].kvb.w, size_t(8 * 448 * 512) * sizeof(B),
                                        cudaMemcpyDeviceToDevice, r.stream));
                    if (overlapP2p) {
                        GPU(cudaStreamWaitEvent(r.upload, stripes.signal));
                        GPU(cudaMemcpyAsync(kvb3, l.tensors[3].kvb.w, size_t(8 * 448 * 512) * sizeof(B),
                                            cudaMemcpyDeviceToDevice, r.upload));
                        GPU(cudaMemcpyAsync(pe1, c.pe, peElems * sizeof(B), cudaMemcpyDeviceToDevice, r.upload));
                        if (indexQueries)
                            GPU(cudaMemcpyAsync(sparseWork1, sparseWork0, sparseBlocksBytes(n, maxGroups),
                                                cudaMemcpyDeviceToDevice, r.upload));
                        GPU(cudaEventRecord(r.uploaded, r.upload));
                    } else {
                        GPU(cudaMemcpyAsync(pe1, c.pe, peElems * sizeof(B), cudaMemcpyDeviceToDevice, r.stream));
                        GPU(cudaMemcpyAsync(kvb3, l.tensors[3].kvb.w, size_t(8 * 448 * 512) * sizeof(B),
                                            cudaMemcpyDeviceToDevice, r.stream));
                        if (indexQueries)
                            GPU(cudaMemcpyAsync(sparseWork1, sparseWork0, sparseBlocksBytes(n, maxGroups),
                                                cudaMemcpyDeviceToDevice, r.stream));
                    }
                    MatrixView mvKvb1{kvb1, nullptr, 8 * 448, 512};
                    MatrixView mvKvb3{kvb3, nullptr, 8 * 448, 512};
                    bool halfKv1 = peer.expandKvb(mvKvb1, latent1, length, kvChunk1, 16 * 448, false, true);
                    if (overlapP2p)
                        GPU(cudaStreamWaitEvent(r.stream, r.uploaded));
                    peer.expandKvb(mvKvb3, latent1, length, kvChunk1 + 8 * 448, 16 * 448, true, halfKv1);
                    if (bidirAttImma)
                        GPU(cudaEventRecord(r.ready, r.stream));
                    launchGlobalFlash(r.stream, input, c, q, gate1, a.sink, n, att1, kvChunk1, pe1,
                                      8, true, indexQueries, maxGroups, sparseWork1, localGate1, localAtt1, halfKv1);
                    if (!bidirAttImma) {
                        if (localAtt1)
                            scatterGlobalAtt<<<(n * 16 * 32 + 255) / 256, 256, 0, r.stream>>>(att1, att, n);
                        GPU(cudaEventRecord(r.ready, r.stream));
                    }
                    GPU(cudaSetDevice(0));
                    auto local = mm;
                    local.partitions = 1;
                    bool halfKv0 = local.expandKvb(l.tensors[0].kvb, c.kv, length, kvChunk0, 16 * 448, false, true);
                    local.expandKvb(l.tensors[2].kvb, c.kv, length, kvChunk0 + 8 * 448, 16 * 448, true, halfKv0);
                    if (bidirAttImma)
                        GPU(cudaEventRecord(res.ready, s));
                    launchGlobalFlash(s, input, c, q, gate, a.sink, n, att, kvChunk0, c.pe,
                                      0, true, indexQueries, maxGroups, sparseWork0, false, false, halfKv0);
                    if (bidirAttImma) {
                        auto *xq0 = reinterpret_cast<int8_t *>(mm.transient);
                        auto *xs0 = reinterpret_cast<float *>(reinterpret_cast<Byte *>(mm.transient) + xqBytes);
                        auto *xq1 = reinterpret_cast<int8_t *>(r.out);
                        auto *xs1 = reinterpret_cast<float *>(reinterpret_cast<Byte *>(r.out) + xqBytes);
                        // GPU 0 quantizes its 16 heads locally + over NVLink into GPU 1 r.out (available after expansion).
                        GPU(cudaStreamWaitEvent(s, r.ready));
                        quantizeGlobalAttHalf<0><<<(n * 32 + 15) / 16, 256, 0, s>>>(att, n, xq0, xs0, xq1, xs1);
                        GPU(cudaEventRecord(stripes.signal, s));
                        // GPU 1 quantizes its 16 heads locally + over NVLink into GPU 0 mm.transient (available after expansion).
                        GPU(cudaSetDevice(1));
                        GPU(cudaStreamWaitEvent(r.stream, res.ready));
                        quantizeGlobalAttHalf<1><<<(n * 32 + 15) / 16, 256, 0, r.stream>>>(att1, n, xq0, xs0, xq1, xs1);
                        GPU(cudaEventRecord(r.ready, r.stream));
                        GPU(cudaStreamWaitEvent(r.stream, stripes.signal));
                        peer.partitions = 4;
                        int pMode = 1;
                        peer.gemm(stripes.stripe(l.tensors[1].out, 1, att, y), n, true, &pMode);
                        peer.gemm(stripes.stripe(l.tensors[3].out, 3, att, y), n, true, &pMode);
                        GPU(cudaSetDevice(0));
                        GPU(cudaStreamWaitEvent(s, r.ready));
                        local.partitions = 4;
                        int lMode = 1;
                        local.gemm(stripes.stripe(l.tensors[0].out, 0, att, y), n, true, &lMode);
                        local.gemm(stripes.stripe(l.tensors[2].out, 2, att, y), n, true, &lMode);
                        GPU(cudaSetDevice(1));
                        GPU(cudaEventRecord(r.ready, r.stream));
                        GPU(cudaSetDevice(0));
                        GPU(cudaStreamWaitEvent(s, r.ready));
                        oProjDone = true;
                    } else
                        GPU(cudaStreamWaitEvent(s, r.ready));
                } else {
                    auto local = mm;
                    local.partitions = 1;
                    const B *kvbW = static_cast<const B *>(a.kvb.w);
                    for (int half = 0; half < 2; ++half) {
                        MatrixView mvHalf{kvbW + size_t(half) * 16 * 448 * 512, nullptr, 16 * 448, 512};
                        bool halfKv = local.expandKvb(mvHalf, c.kv, length, kvChunk0, 16 * 448, half > 0, true);
                        launchGlobalFlash(s, input, c, q, gate, a.sink, n, att, kvChunk0, c.pe,
                                          half * 16, false, indexQueries, maxGroups, sparseWork0, false, false, halfKv);
                    }
                }
            } else if (canExpandMlaLong) {
                if (stagedPrefix) {
                    GPU(cudaStreamWaitEvent(s, res.finished));
                    c.cold = stagedPrefix;
                }
                B *gap0Base = q + size_t(n) * 32 * 256;
                size_t off0 = 0;
                auto *activeGroups0 = reinterpret_cast<int *>(gap0Base + off0);
                off0 += align128(size_t(maxGroups) * 2);
                auto *groupToCompact0 = reinterpret_cast<int *>(gap0Base + off0);
                off0 += align128(size_t(maxGroups) * 2);
                auto *dNumActive0 = reinterpret_cast<int *>(gap0Base + off0);
                off0 += 128;
                auto *stateMS0a = reinterpret_cast<float2 *>(gap0Base + off0);
                off0 += align128(size_t(n) * 64);
                float2 *stateMS0b = nullptr;
                if (l.tensors.empty()) {
                    stateMS0b = reinterpret_cast<float2 *>(gap0Base + off0);
                    off0 += align128(size_t(n) * 64);
                }
                B *segBuf0 = gap0Base + off0;
                // GPU 0 FP32 online-softmax accumulators reuse the unused upper halves of att (and gate for 2nd half).
                auto *stateAcc0a = reinterpret_cast<float *>(att + size_t(n) * 32 * 256);
                auto *stateAcc0b = reinterpret_cast<float *>(gate + size_t(n) * 32 * 256);

                launchCollectActiveGroups(s, input, chosen, n, maxGroups, groupToCompact0, activeGroups0, dNumActive0);
                GPU(cudaMemcpyAsync(hostActive, dNumActive0, sizeof(int), cudaMemcpyDeviceToHost, s));
                GPU(cudaEventRecord(res.ready, s));

                // Overlap GPU 1 kvb1+kvb3 NVLink copy with GPU 0 selectIndex + active-group collection.
                B *kvb1 = nullptr, *kvb3 = nullptr;
                float *stateAcc1 = nullptr;
                float2 *stateMS1 = nullptr;
                if (nearPairKvb) {
                    auto &r = *stripes.ranks.front();
                    size_t top1 = peerMidCap - (localGate1 ? gate1Elems : 0);
                    kvb1 = r.mid + top1 - kvbElems;
                    kvb3 = kvb1 + 8 * 448 * 512;
                    if (stateInOut1) {
                        auto *outState = reinterpret_cast<Byte *>(r.out) + stateOutGuardBytes;
                        stateAcc1 = reinterpret_cast<float *>(outState);
                        stateMS1 = reinterpret_cast<float2 *>(outState + stateAcc1Elems * sizeof(B));
                    } else {
                        size_t stateTop1 = top1 - kvbElems;
                        stateMS1 = reinterpret_cast<float2 *>(r.mid + stateTop1 - stateMS1Elems);
                        stateAcc1 = reinterpret_cast<float *>(r.mid + stateTop1 - stateMS1Elems - stateAcc1Elems);
                    }
                    GPU(cudaSetDevice(r.device));
                    if (shareHeads)
                        GPU(cudaStreamWaitEvent(r.stream, r.uploaded));
                    GPU(cudaMemcpyAsync(kvb1, l.tensors[1].kvb.w, size_t(8 * 448 * 512) * sizeof(B),
                                        cudaMemcpyDeviceToDevice, r.stream));
                    if (!shareHeads)
                        GPU(cudaMemcpyAsync(kvb3, l.tensors[3].kvb.w, size_t(8 * 448 * 512) * sizeof(B),
                                            cudaMemcpyDeviceToDevice, r.stream));
                    GPU(cudaSetDevice(device));
                }
                GPU(cudaEventSynchronize(res.ready));
                const int hNumActive = std::min(std::max(*hostActive, 0), maxGroups);
                if (!hNumActive && shareHeads) {
                    // Drain speculative uploads before the layer reuses the relay.
                    for (int j = 1; j < 3; ++j) {
                        auto &dst = *stripes.ranks[j];
                        GPU(cudaSetDevice(dst.device));
                        GPU(cudaEventRecord(dst.uploaded, dst.upload));
                        GPU(cudaSetDevice(device));
                        GPU(cudaStreamWaitEvent(s, dst.uploaded));
                    }
                }
                if (hNumActive > 0) {
                    const int singleCap = nearPairKvb ? std::min(maxSeg0, singlePassMax1) : maxSeg0;
                    const bool singlePass = (hNumActive <= singleCap);
                    const int segStep = singlePass ? hNumActive
                                                   : (nearPairKvb ? std::min(maxSeg0, multiPassMax1) : maxSeg0);
                    if (nearPairKvb) {
                        auto &r = *stripes.ranks.front();
                        auto peer = r.mm;
                        peer.verify = mm.verify;
                        peer.imma = mm.imma;
                        peer.transient = r.out;
                        peer.transientLimit = stateInOut1 ? stateOutGuardBytes : 0;
                        peer.partitions = 1;
                        const B *gate1 = localGate1 ? (r.mid + peerMidCap - gate1Elems) : gate;
                        const bool localAtt1 = bidirAttImma || (att1Bytes <= (32ul << 20));
                        B *att1 = bidirAttImma ? reinterpret_cast<B *>(reinterpret_cast<Byte *>(r.out) + att1Off)
                                               : (localAtt1 ? r.out : att);
                        MatrixView mvKvb1{kvb1, nullptr, 8 * 448, 512};
                        MatrixView mvKvb3{kvb3, nullptr, 8 * 448, 512};
                        auto local = prefillMm;
                        local.partitions = 1;

                        const int kvHeads = shareHeads ? 8 : 16;
                        size_t cursor = 0;
                        if (shareHeads)
                            GPU(cudaStreamWaitEvent(res.side, res.ready));

                        // Alternate between two compact inputs when the tail of
                        // the existing workspace is large enough. The remote
                        // copy and the two attention kernels then overlap the
                        // next cold gather. No extra persistent allocation.
                        const size_t nextElems = size_t(segStep) * 4 * 576;
                        const bool pipeline = !stagedPrefix && !singlePass && c.cold && !stripes.coldPrefetched &&
                            off0 + size_t(segStep) * 4 * 16 * 448 + 2 * nextElems +
                                (sparseBlocksBytes(n, segStep) + sizeof(B) - 1) / sizeof(B) <= gap0Elems;
                        B *staged = gap0Base + gap0Elems;
                        if (pipeline)
                            staged -= 2 * nextElems;
                        for (int segStart = 0; segStart < hNumActive; segStart += segStep) {
                            const int segCnt = std::min(segStep, hNumActive - segStart);
                            const int segTokens = segCnt * 4;
                            const bool isFirst = (segStart == 0);
                            const bool isLast = (segStart + segCnt >= hNumActive);
                            const size_t sKvElems = align128(size_t(segTokens) * kvHeads * 448);
                            const size_t sLatElems = align128(size_t(segTokens) * 512);
                            const size_t sPeElems = align128(size_t(segTokens) * 64);
                            const size_t sOrigElems = align128(size_t(segCnt) * 2);
                            const size_t sSpBytes = sparseBlocksBytes(n, segCnt);

                            B *kvChunk0 = segBuf0;
                            int slot = (segStart / segStep) & 1;
                            B *compactLat0 = pipeline ? staged + slot * nextElems : kvChunk0 + sKvElems;
                            B *compactPe0 = compactLat0 + sLatElems;
                            void *sparseWork0 = pipeline ? kvChunk0 + sKvElems : compactPe0 + sPeElems;

                            B *kvChunk1 = r.mid;
                            B *compactLat1 = shareHeads
                                ? kvChunk1 + size_t(segStep) * 4 * 8 * 448 + slot * packetElems(segStep)
                                : kvChunk1 + sKvElems;
                            B *compactPe1 = compactLat1 + sLatElems;
                            auto *segOrig1 = reinterpret_cast<int *>(compactPe1 + sPeElems);
                            void *sparseWork1 = static_cast<void *>(compactPe1 + sPeElems + sOrigElems);

                            if (shareHeads) {
                                // Make each packet once, at a disjoint offset. The copies run
                                // on independent streams while the previous tile is in flight.
                                const size_t bytes = packetElems(segCnt) * sizeof(B);
                                B *src = segBuf0 + size_t(segStep) * 4 * 8 * 448 + cursor;
                                B *host = stripes.relay.output + cursor;
                                compactLat0 = src;
                                compactPe0 = src + sLatElems;
                                B *orig = compactPe0 + sPeElems;
                                sparseWork0 = orig + sOrigElems;
                                launchGatherCompactKvPe(res.side, activeGroups0 + segStart, segCnt, length, c,
                                                        seq().highWater, compactLat0, compactPe0);
                                GPU(cudaMemcpyAsync(orig, activeGroups0 + segStart, segCnt * sizeof(int),
                                                    cudaMemcpyDeviceToDevice, res.side));
                                launchBuildSparseBlocksSeg(res.side, input, chosen, n, maxGroups, groupToCompact0,
                                                           segStart, segCnt, sparseWork0);
                                GPU(cudaEventRecord(stripes.signal, res.side));
                                GPU(cudaStreamWaitEvent(s, stripes.signal));
                                GPU(cudaStreamWaitEvent(stripes.upload, stripes.signal));
                                far.distribute(stripes, src, host, cursor, bytes, peerMidCap, n, sLatElems,
                                               sLatElems + sPeElems, sLatElems + sPeElems + sOrigElems,
                                               segCnt, isFirst, isLast);
                                cursor += bytes / sizeof(B);
                                GPU(cudaSetDevice(r.device));
                                GPU(cudaStreamWaitEvent(r.upload, stripes.signal));
                                if (segStart >= 2 * segStep)
                                    GPU(cudaStreamWaitEvent(r.upload, r.ready));
                                GPU(cudaMemcpyAsync(compactLat1, src, bytes, cudaMemcpyDeviceToDevice, r.upload));
                                GPU(cudaEventRecord(r.uploaded, r.upload));
                                // When staging i+2, wait for compute to release i's slot.
                                GPU(cudaEventRecord(r.ready, r.stream));
                                GPU(cudaStreamWaitEvent(r.stream, r.uploaded));
                            } else {
                                if (!isFirst)
                                    GPU(cudaStreamWaitEvent(s, r.ready));
                                if (!pipeline || isFirst)
                                    launchGatherCompactKvPe(s, activeGroups0 + segStart, segCnt, length, c,
                                                            seq().highWater, compactLat0, compactPe0);
                                else
                                    GPU(cudaStreamWaitEvent(s, res.finished));
                                launchBuildSparseBlocksSeg(s, input, chosen, n, maxGroups, groupToCompact0, segStart,
                                                           segCnt, sparseWork0);
                                GPU(cudaEventRecord(stripes.signal, s));
                                if (pipeline && !isLast) {
                                    int start = segStart + segCnt;
                                    int count = std::min(segStep, hNumActive - start);
                                    B *next = staged + (1 - slot) * nextElems;
                                    GPU(cudaStreamWaitEvent(res.side, stripes.signal));
                                    launchGatherCompactKvPe(res.side, activeGroups0 + start, count, length, c,
                                                            seq().highWater, next, next + size_t(count) * 4 * 512);
                                    GPU(cudaEventRecord(res.finished, res.side));
                                }

                                GPU(cudaSetDevice(r.device));
                                GPU(cudaStreamWaitEvent(r.stream, stripes.signal));
                                GPU(cudaMemcpyAsync(compactLat1, compactLat0, size_t(segTokens) * 512 * sizeof(B),
                                                    cudaMemcpyDeviceToDevice, r.stream));
                                GPU(cudaMemcpyAsync(compactPe1, compactPe0, size_t(segTokens) * 64 * sizeof(B),
                                                    cudaMemcpyDeviceToDevice, r.stream));
                                GPU(cudaMemcpyAsync(segOrig1, activeGroups0 + segStart, size_t(segCnt) * sizeof(int),
                                                    cudaMemcpyDeviceToDevice, r.stream));
                                GPU(cudaMemcpyAsync(sparseWork1, sparseWork0, sSpBytes,
                                                    cudaMemcpyDeviceToDevice, r.stream));
                                if (!isLast)
                                    GPU(cudaEventRecord(r.ready, r.stream)); // GPU 1 finished reading seg inputs from GPU 0.
                            }
                            bool halfKv1 = peer.expandKvb(mvKvb1, compactLat1, segTokens, kvChunk1, kvHeads * 448, false,
                                                          true);
                            if (!shareHeads)
                                peer.expandKvb(mvKvb3, compactLat1, segTokens, kvChunk1 + 8 * 448, 16 * 448, true, halfKv1);
                            if (isLast && bidirAttImma)
                                GPU(cudaEventRecord(r.ready, r.stream));
                            launchGlobalFlashSeg(r.stream, input, peerQuery ? peerQuery : q, gate1, a.sink, n,
                                                 att1, kvChunk1, compactPe1, 8, true, segCnt, segTokens,
                                                 segOrig1, sparseWork1,
                                                 singlePass ? nullptr : stateAcc1, singlePass ? nullptr : stateMS1,
                                                 isFirst, isLast, localGate1, localAtt1, halfKv1, peerQuery != nullptr, kvHeads);
                            if (isLast && !bidirAttImma) {
                                if (localAtt1)
                                    scatterGlobalAtt<<<(n * 16 * 32 + 255) / 256, 256, 0, r.stream>>>(att1, att, n);
                                GPU(cudaEventRecord(r.ready, r.stream));
                            }

                            GPU(cudaSetDevice(device));
                            bool halfKv0 = local.expandKvb(l.tensors[0].kvb, compactLat0, segTokens, kvChunk0,
                                                           kvHeads * 448, false, true);
                            if (!shareHeads)
                                local.expandKvb(l.tensors[2].kvb, compactLat0, segTokens, kvChunk0 + 8 * 448,
                                                16 * 448, true, halfKv0);
                            if (isLast && bidirAttImma)
                                GPU(cudaEventRecord(res.ready, s));
                            launchGlobalFlashSeg(s, input, q, gate, a.sink, n, att, kvChunk0, compactPe0,
                                                 0, true, segCnt, segTokens, activeGroups0 + segStart, sparseWork0,
                                                 singlePass ? nullptr : stateAcc0a, singlePass ? nullptr : stateMS0a,
                                                 isFirst, isLast, false, false, halfKv0, false, kvHeads);
                        }

                        if (bidirAttImma) {
                            auto *xq0 = reinterpret_cast<int8_t *>(mm.transient);
                            auto *xs0 = reinterpret_cast<float *>(reinterpret_cast<Byte *>(mm.transient) + xqBytes);
                            auto *xq1 = reinterpret_cast<int8_t *>(r.out);
                            auto *xs1 = reinterpret_cast<float *>(reinterpret_cast<Byte *>(r.out) + xqBytes);
                            GPU(cudaStreamWaitEvent(s, r.ready));
                            if (shareHeads) {
                                quantizeGlobalAttHalf<0, true><<<n, 256, 0, s>>>(att, n, xq0, xs0, xq1, xs1);
                                GPU(cudaStreamWaitEvent(s, stripes.ranks[1]->ready));
                                mergeMlaHeads<<<(n * 132 + 255) / 256, 256, 0, s>>>(
                                    reinterpret_cast<int8_t *>(stripes.relay.input), n, 2, xq0, xs0, xq1, xs1);
                            } else {
                                quantizeGlobalAttHalf<0><<<(n * 32 + 15) / 16, 256, 0, s>>>(att, n, xq0, xs0, xq1, xs1);
                            }
                            GPU(cudaEventRecord(stripes.signal, s));
                            GPU(cudaSetDevice(r.device));
                            GPU(cudaStreamWaitEvent(r.stream, res.ready));
                            if (shareHeads) {
                                quantizeGlobalAttHalf<1, true><<<n, 256, 0, r.stream>>>(att1, n, xq0, xs0, xq1, xs1);
                                GPU(cudaStreamWaitEvent(r.stream, stripes.ranks[2]->ready));
                                mergeMlaHeads<<<(n * 132 + 255) / 256, 256, 0, r.stream>>>(
                                    reinterpret_cast<int8_t *>(stripes.relay.input + far.params), n, 3, xq0, xs0, xq1, xs1);
                            } else {
                                quantizeGlobalAttHalf<1><<<(n * 32 + 15) / 16, 256, 0, r.stream>>>(att1, n, xq0, xs0, xq1, xs1);
                            }
                            GPU(cudaEventRecord(r.ready, r.stream));
                            GPU(cudaStreamWaitEvent(r.stream, stripes.signal));
                            peer.transientLimit = 0;
                            peer.partitions = 4;
                            int pMode = 1;
                            peer.gemm(stripes.stripe(l.tensors[1].out, 1, att, y), n, true, &pMode);
                            peer.gemm(stripes.stripe(l.tensors[3].out, 3, att, y), n, true, &pMode);
                            GPU(cudaSetDevice(device));
                            GPU(cudaStreamWaitEvent(s, r.ready));
                            local.partitions = 4;
                            int lMode = 1;
                            local.gemm(stripes.stripe(l.tensors[0].out, 0, att, y), n, true, &lMode);
                            local.gemm(stripes.stripe(l.tensors[2].out, 2, att, y), n, true, &lMode);
                            GPU(cudaSetDevice(r.device));
                            GPU(cudaEventRecord(r.ready, r.stream));
                            GPU(cudaSetDevice(device));
                            GPU(cudaStreamWaitEvent(s, r.ready));
                            oProjDone = true;
                        } else {
                            GPU(cudaStreamWaitEvent(s, r.ready));
                        }
                    } else {
                        auto local = mm;
                        local.partitions = 1;
                        const B *kvbW = static_cast<const B *>(a.kvb.w);
                        for (int segStart = 0; segStart < hNumActive; segStart += segStep) {
                            const int segCnt = std::min(segStep, hNumActive - segStart);
                            const int segTokens = segCnt * 4;
                            const bool isFirst = (segStart == 0);
                            const bool isLast = (segStart + segCnt >= hNumActive);
                            const size_t sKvElems = align128(size_t(segTokens) * 16 * 448);
                            const size_t sLatElems = align128(size_t(segTokens) * 512);
                            const size_t sPeElems = align128(size_t(segTokens) * 64);
                            B *kvChunk0 = segBuf0;
                            B *compactLat0 = kvChunk0 + sKvElems;
                            B *compactPe0 = compactLat0 + sLatElems;
                            void *sparseWork0 = static_cast<void *>(compactPe0 + sPeElems);
                            launchGatherCompactKvPe(s, activeGroups0 + segStart, segCnt, length, c, seq().highWater,
                                                    compactLat0, compactPe0);
                            launchBuildSparseBlocksSeg(s, input, chosen, n, maxGroups, groupToCompact0, segStart,
                                                       segCnt, sparseWork0);
                            for (int half = 0; half < 2; ++half) {
                                MatrixView mvHalf{kvbW + size_t(half) * 16 * 448 * 512, nullptr, 16 * 448, 512};
                                bool halfKv = local.expandKvb(mvHalf, compactLat0, segTokens, kvChunk0, 16 * 448,
                                                              half > 0, true);
                                launchGlobalFlashSeg(s, input, q, gate, a.sink, n, att, kvChunk0, compactPe0,
                                                     half * 16, false, segCnt, segTokens, activeGroups0 + segStart,
                                                     sparseWork0,
                                                     singlePass ? nullptr : (half ? stateAcc0b : stateAcc0a),
                                                     singlePass ? nullptr : (half ? stateMS0b : stateMS0a),
                                                     isFirst, isLast, false, false, halfKv);
                            }
                        }
                    }
                }
            } else {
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
                if (l.nearKvb) {
                    if (key && mm.imma && n <= MaxVerifyRows && n > 1 && stripes.twoPairs()) {
                        MlaPanels panel{};
                        for (int rank = 0; rank < 4; ++rank)
                            panel.w[rank] = static_cast<const B *>(l.tensors[rank].kvb.w);
                        absorbPanels<<<dim3(4, 32, n), 128, 0, s>>>(panel, src, dst);
                        return;
                    }
                    // Absorb and expand next to the MLA cache. Use the
                    // original per-shard head batch with full token pitch.
                    auto local = mm;
                    local.partitions = opts.tp;
                    for (int rank = 0; rank < opts.tp; ++rank) {
                        auto w = l.tensors[rank].kvb;
                        int first = rank * localHeads;
                        auto x = src + first * (key ? 256 : 512);
                        auto y = dst + first * (key ? 512 : 256);
                        if (key && !mm.legacy && n <= MaxVerifyRows)
                            absorbHeads<<<dim3(16, localHeads, n), 32, 0, s>>>(w, x, nullptr, y, 32);
                        else if (!key && (n == 1 || (!mm.legacy && n <= MaxVerifyRows)))
                            projectValues<<<dim3(stripe / 8, n), 256, 0, s>>>(w, x, y, {}, 32);
                        else
                            mla.project(local, w, key, n, 0, x, y);
                    }
                    return;
                }
                int width = localHeads * (key ? 256 : 512);
                Broadcast heads{src, width};
                heads.pitch = opts.tp * width;
                if (key && keepQuery)
                    heads.source = Broadcast::Mid;
                if (!key && owners.dst[0])
                    heads.source = Broadcast::Out;
                unsigned valueTicket = fuseValues ? stripes.ticket : 0;
                auto phase = fuseValues ? Stripes::Phase::Fused : Stripes::Phase::All;
                stripes.parallel(mm, n, heads, [&](Matmul &local, int rank, const B *part) {
                    if (key && keepQuery && rank)
                        part = stripes.localQuery(rank, n);
                    B *output = stripes.target(dst, rank);
                    // A cuBLAS GEMV can choose a different reduction when
                    // the head batch changes. Keep decode and verification
                    // independent of both TP degree and accepted length.
                    int pitch = rank ? localHeads : 32;
                    if (key && !mm.legacy && n <= MaxVerifyRows) {
                        absorbHeads<<<dim3(16, localHeads, n), 32, 0, local.stream>>>(
                            l.tensors[rank].kvb, part, nullptr, output + rank * stripe * 2, pitch);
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
                            l.tensors[rank].kvb, part, output + rank * stripe, scale, pitch,
                            stripes.link, valueTicket, rank);
                        return;
                    }
                    mla.project(local, l.tensors[rank].kvb, key, n, rank, part, output);
                }, gated, phase);
                stripes.collect(s, dst, n, 32 * (key ? 512 : 256));
            };
            mla.run(mm, a, c, input, chosen, n, q, gate, proj, proj + n * 32 * 512, scores, att,
                    seq().used, project, owners, gated);
            }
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
        if (nearMla) {
            if (!oProjDone) {
                int actMode = 0;
                size_t actBytes = mm.prepareAct(l.tensors[0].out, att, n, actMode);
                if (actBytes) {
                    auto &r = *stripes.ranks.front();
                    auto peer = r.mm;
                    peer.verify = mm.verify;
                    peer.imma = mm.imma;
                    peer.transient = r.out;
                    peer.partitions = 4;
                    GPU(cudaEventRecord(stripes.signal, s));
                    GPU(cudaSetDevice(1));
                    GPU(cudaStreamWaitEvent(r.stream, stripes.signal));
                    GPU(cudaMemcpyAsync(r.out, mm.transient, actBytes, cudaMemcpyDeviceToDevice, r.stream));
                    int pMode = actMode;
                    peer.gemm(stripes.stripe(l.tensors[1].out, 1, att, y), n, true, &pMode);
                    peer.gemm(stripes.stripe(l.tensors[3].out, 3, att, y), n, true, &pMode);
                    GPU(cudaEventRecord(r.ready, r.stream));
                    GPU(cudaSetDevice(0));
                    auto local = mm;
                    local.partitions = 4;
                    int lMode = actMode;
                    local.gemm(stripes.stripe(l.tensors[0].out, 0, att, y), n, true, &lMode);
                    local.gemm(stripes.stripe(l.tensors[2].out, 2, att, y), n, true, &lMode);
                    GPU(cudaStreamWaitEvent(s, r.ready));
                } else {
                    stripes.nearPanels(mm, n, {att, a.out.k}, [&](Matmul &part, int rank, const B *src) {
                        part.run(n, stripes.stripe(l.tensors[rank].out, rank, src, y));
                    });
                }
            }
            attentionResidual(l, n, {});
        } else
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
        attentionResidual(l, n, ready);
    }
    void attentionResidual(const Layer &l, int n, ProjectionReady ready) {
        if (n <= 8)
            residualInput(n, l.attn, nullptr, l.mlp, ready, l.in, l.router,
                          mm.verify && l.resident == Experts ? stripes.outputs() : PeerRows{});
        else
            fusedResidualHyperMixNorm<8><<<(n + 3) / 4, 768, 0, s>>>(l.attn, l.mlp, h, y, nullptr, x, post, n);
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
            mm.transientLimit = 0;
            mm.scratch = mid - Width * Hidden;
        }
        if (!l.tensors.empty())
            return stripes.dense(mm, l, n, x, gu, up, shared, reinterpret_cast<float *>(att));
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
    template <Format F>
    void expertGPU(const Layer &l, int n, bool directOut = false, bool hostRows = false,
                   CompactTask *locCompact = nullptr, bool alreadyPacked = false, const Task *published = nullptr) {
        bool tiled = n >= 32 && opts.fastPrefill;
        bool useImma = (F == Format::Int4) && tiled && mm.imma && n >= 256 && locCompact != nullptr;
        if (opts.tp > 1) {
            Stripes::Reduction sum;
            if (hostRows)
                sum = {routed, hostOut, res.finished};
            else if (stripes.localSum(l, n))
                sum.dst = routed;
            else if (!l.localExperts && !l.tensors.empty() && l.resident == Experts)
                sum.dst = routed;
            if (useImma) {
                stripes.runImma(s, l, group, packets, locCompact, mid, gpuOut, n,
                                opts.ep > 1 || l.localExperts, directOut, sum, alreadyPacked);
                return;
            }
            stripes.run<F>(s, l, group, packets, mid, gpuOut, n, tiled, opts.ep > 1 || l.localExperts,
                           directOut, sum, published);
            return;
        }
        if (useImma) {
            if (!alreadyPacked)
                packCompactTasks<<<(n * Groups + 15) / 16, 256, 0, s>>>(packets, locCompact, n);
            Shard full{{0, l.resident, 0, Width}, l.experts};
            group.shardImma(s, n, full, locCompact, mid, nullptr, true);
            group.shardImma(s, n, full, locCompact, mid, gpuOut, false);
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
        constexpr size_t fixed = Int4Window::fixed;
        constexpr size_t full = fixed + Int4Window::down;
        constexpr size_t guard = size_t(256) << 20;
        size_t space[2];
        for (int rank : {1, 0}) {
            int id = rank ? r.device : device;
            size_t free, total;
            GPU(cudaSetDevice(id));
            GPU(cudaMemGetInfo(&free, &total));
            space[rank] = free > guard ? free - guard : 0;
        }
        const int panel = Int4Window::panel(rows);
        const int local = std::min<size_t>(panel, space[0] / fixed);
        const int borrowed = std::min<size_t>(panel, space[1] / fixed);
        const int dedicated = std::min<size_t>(Experts, space[1] / full);
        // Tensor workers need their output panel for attention. EP workers
        // can borrow it unless a whole cold layer would exceed both panels.
        peerDownInWindow = !store->model.vocab.empty();
        if (!peerDownInWindow && dedicated > borrowed && opts.ep == 2)
            for (const auto &layer : store->model.layers)
                if (layer.directCold && layer.resident && Experts - layer.resident > local + borrowed &&
                    Experts - layer.resident <= local + dedicated)
                    peerDownInWindow = true;
        const int peer = peerDownInWindow ? dedicated : borrowed;
        for (int i = 1; i < Layers; ++i) {
            const auto &layer = store->model.layers[i];
            if (!layer.directCold)
                continue;
            int keep = layer.resident;
            int rem = Experts - keep;
            int n0 = keep ? Int4Window::split(rem, local, peer) : 0;
            if (!n0)
                continue;
            window = std::max(window, n0);
            window1 = std::max(window1, rem - n0);
        }
        if (!window)
            return;
        prefetch[0] = res.allocate<Byte>(window * fixed);
        GPU(cudaSetDevice(r.device));
        prefetch[1] = r.alloc<Byte>(window1 * (peerDownInWindow ? full : fixed));
        GPU(cudaSetDevice(device));
    }
    int windowCount(const Layer &l, int n) const {
        // A cached prefix can shorten a 4K chunk. The panels are sized
        // for the configured chunk, not the number of uncached tokens.
        int minimum = opts.ep == 2 ? 2048 : 4096;
        return n >= minimum && l.resident && l.directCold
                   ? Int4Window::split(Experts - l.resident, window, window1)
                   : 0;
    }
    size_t localDownOffsetBytes(const Layer &l, int n) const {
        int n0 = windowCount(l, n);
        if (!n0 || !mm.imma || !opts.fastPrefill || n < 256 || !l.tensors.empty())
            return 0;
        size_t downBytes = size_t(n0) * (Matrix / 2);
        size_t cpuOutBytes = size_t(opts.chunk) * Routes * Width * sizeof(B);
        // Reserve enough low cpuOut space for the largest IMMA GEMM (o_proj 3072x16384 G128).
        size_t minTransient = size_t(n) * (16384 + 128 * sizeof(float)) +
                              size_t(Hidden) * (16384 + 128 * sizeof(float)) + (4ul << 20);
        if (downBytes + minTransient > cpuOutBytes)
            return 0;
        return (cpuOutBytes - downBytes) & ~size_t(255);
    }
    Shard windowShard(const Layer &l, int n, int rank, size_t downOff = 0) const {
        int cut = l.resident + windowCount(l, n);
        Partition p{rank ? cut : l.resident, rank ? Experts : cut};
        auto gu = prefetch[rank];
        int count = p.end - p.begin;
        auto scales = reinterpret_cast<B *>(gu + count * Matrix);
        auto down = rank ? stripes.ranks.front()->out
                         : reinterpret_cast<B *>(reinterpret_cast<Byte *>(cpuOut) + downOff);
        if (rank && peerDownInWindow)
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
        size_t downOff = localDownOffsetBytes(l, n);
        windowLocalDownPreloaded = downOff > 0;
        mm.transientLimit = downOff;
        GPU(cudaEventRecord(res.ready, s));
        for (int rank = 0; rank < 2; ++rank) {
            auto stream = rank ? r.upload : res.upload;
            GPU(cudaSetDevice(rank ? r.device : device));
            GPU(cudaStreamWaitEvent(stream, res.ready));
            if (promotePending)
                GPU(cudaStreamWaitEvent(stream, res.finished));
            auto segment = windowShard(l, n, rank, downOff);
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
            if (rank) {
                GPU(cudaEventRecord(r.uploaded, stream));
            } else {
                if (res.packed)
                    GPU(cudaEventRecord(res.packed, stream));
                if (windowLocalDownPreloaded) {
                    send(e.down, l.cold.down, Matrix / 2);
                    GPU(cudaEventRecord(res.uploaded, stream));
                }
            }
        }
        promotePending = false;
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
        // cpuOut has just been released by the router (or local.down was preloaded into upper cpuOut).
        mm.transient = nullptr;
        size_t downOff = windowLocalDownPreloaded ? localDownOffsetBytes(l, n) : 0;
        auto local = windowShard(l, n, 0, downOff);
        auto peer = windowShard(l, n, 1, downOff);
        if (!windowLocalDownPreloaded) {
            GPU(cudaEventRecord(res.ready, s));
            GPU(cudaStreamWaitEvent(res.upload, res.ready));
            GPU(cudaMemcpyAsync(cpuOut, l.cold.down, (local.part.end - l.resident) * (Matrix / 2),
                                cudaMemcpyHostToDevice, res.upload));
            GPU(cudaEventRecord(res.uploaded, res.upload));
        }
        if (mm.imma && opts.fastPrefill && n >= 256) {
            const size_t partBytes = (size_t(n) * Width * sizeof(float) + 255) & ~size_t(255);
            const size_t compactBytes = size_t(n) * sizeof(CompactTask);
            const size_t midQBytes = immaMidQBytes(n);
            const size_t midUsed = immaMidUsedBytes(n);
            auto *partial0 = reinterpret_cast<float *>(gpuOut);
            auto *locCompact = reinterpret_cast<CompactTask *>(reinterpret_cast<Byte *>(gpuOut) + partBytes);
            auto *partial1 = reinterpret_cast<float *>(reinterpret_cast<Byte *>(r.mid) + midUsed);
            auto *rCompact = reinterpret_cast<CompactTask *>(r.packets);
            const bool ep = opts.ep > 1 || l.localExperts;
            if (ep && l.tensors.empty()) {
                // EP2: pack CompactTask once and launch GPU 1 resident + cold work immediately
                // while GPU 0 runs shared FFN + GPU 0 resident + cold work in parallel.
                packCompactTasks<<<(n * Groups + 15) / 16, 256, 0, s>>>(packets, locCompact, n);
                GPU(cudaEventRecord(stripes.signal, s));
                GPU(cudaSetDevice(r.device));
                GPU(cudaStreamWaitEvent(r.stream, stripes.signal));
                GPU(cudaMemcpyAsync(rCompact, locCompact, compactBytes, cudaMemcpyDeviceToDevice, r.stream));
                GPU(cudaMemsetAsync(partial1, 0, size_t(n) * Width * sizeof(float), r.stream));
                r.group.shardImma(r.stream, n, l.ranks[1], rCompact, r.mid, nullptr, true);
                r.group.shardImma(r.stream, n, l.ranks[1], rCompact, r.mid, nullptr, false, partial1);
                GPU(cudaEventRecord(r.ready, r.stream)); // Promotion must wait for resident reads.
                GPU(cudaStreamWaitEvent(r.stream, r.uploaded));
                r.group.shardImma(r.stream, n, peer, rCompact, r.mid, nullptr, true);
                r.group.shardImma(r.stream, n, peer, rCompact, r.mid, nullptr, false, partial1);
                GPU(cudaSetDevice(device));
                dense(l, n);
                GPU(cudaMemsetAsync(partial0, 0, size_t(n) * Width * sizeof(float), s));
                group.shardImma(s, n, l.ranks[0], locCompact, mid, nullptr, true);
                group.shardImma(s, n, l.ranks[0], locCompact, mid, nullptr, false, partial0);
            } else {
                // TP2 column-sharded resident (or shared-dense TP) + whole-expert cold window.
                dense(l, n);
                packCompactTasks<<<(n * Groups + 15) / 16, 256, 0, s>>>(packets, locCompact, n);
                GPU(cudaEventRecord(stripes.signal, s));
                GPU(cudaSetDevice(r.device));
                GPU(cudaStreamWaitEvent(r.stream, stripes.signal));
                GPU(cudaMemcpyAsync(rCompact, locCompact, compactBytes, cudaMemcpyDeviceToDevice, r.stream));
                GPU(cudaMemsetAsync(partial1, 0, size_t(n) * Width * sizeof(float), r.stream));
                r.group.shardImma(r.stream, n, l.ranks[1], rCompact, r.mid, nullptr, true);
                if (!ep) {
                    auto p1 = l.ranks[1].part;
                    int tv1 = n * Routes * (p1.width / 16);
                    if (tv1 && p1.begin < p1.end)
                        exchangeMidImma<<<(tv1 + 255) / 256, 256, 0, r.stream>>>(
                            p1, rCompact, reinterpret_cast<const Byte *>(r.mid), stripes.peers(r.device, mid),
                            midQBytes, n);
                    GPU(cudaEventRecord(r.ready, r.stream));
                }
                GPU(cudaSetDevice(device));
                GPU(cudaMemsetAsync(partial0, 0, size_t(n) * Width * sizeof(float), s));
                group.shardImma(s, n, l.ranks[0], locCompact, mid, nullptr, true);
                if (!ep) {
                    auto p0 = l.ranks[0].part;
                    int tv0 = n * Routes * (p0.width / 16);
                    if (tv0 && p0.begin < p0.end)
                        exchangeMidImma<<<(tv0 + 255) / 256, 256, 0, s>>>(
                            p0, locCompact, reinterpret_cast<const Byte *>(mid), stripes.peers(0, mid),
                            midQBytes, n);
                    GPU(cudaEventRecord(stripes.signal, s));
                    GPU(cudaStreamWaitEvent(s, r.ready));
                }
                GPU(cudaSetDevice(r.device));
                if (!ep)
                    GPU(cudaStreamWaitEvent(r.stream, stripes.signal));
                r.group.shardImma(r.stream, n, l.ranks[1], rCompact, r.mid, nullptr, false, partial1);
                GPU(cudaEventRecord(r.ready, r.stream));
                GPU(cudaStreamWaitEvent(r.stream, r.uploaded));
                r.group.shardImma(r.stream, n, peer, rCompact, r.mid, nullptr, true);
                r.group.shardImma(r.stream, n, peer, rCompact, r.mid, nullptr, false, partial1);
                GPU(cudaSetDevice(device));
                group.shardImma(s, n, l.ranks[0], locCompact, mid, nullptr, false, partial0);
            }
            if (swaps) {
                GPU(cudaEventRecord(res.ready, s));
                GPU(cudaStreamWaitEvent(res.side, res.ready));
                GPU(cudaStreamWaitEvent(res.side, r.uploaded));
                // W1 and its scales are available on both devices before the
                // coordinator finishes fetching W2. Start writing victims
                // back during that transfer. Keep both aliases until the
                // last stripe has been copied, then publish the new map.
                const bool split = res.packed && !windowLocalDownPreloaded;
                GPU(cudaStreamWaitEvent(res.side, split ? res.packed : res.uploaded));
                GPU(cudaEventRecord(res.finished, res.side));
                for (int rank : {1, 0}) {
                    auto &shard = l.ranks[rank];
                    auto p = shard.part;
                    GPU(cudaSetDevice(rank ? r.device : device));
                    if (p.begin == p.end || !p.width)
                        continue;
                    auto stream = rank ? r.upload : res.side;
                    if (rank) {
                        GPU(cudaStreamWaitEvent(stream, res.finished));
                        GPU(cudaStreamWaitEvent(stream, r.ready));
                    }
                    for (int plane = 0; plane < (split ? 2 : 1); ++plane) {
                        if (plane)
                            GPU(cudaStreamWaitEvent(stream, res.uploaded));
                        promoteInt4<<<4, 256, 0, stream>>>(shard.weights, p, local.weights, l.cold, d.plan,
                                                           true, peer.weights, local.part.end - l.resident,
                                                           swaps, split ? 1 << plane : 3);
                    }
                    if (rank)
                        GPU(cudaEventRecord(r.uploaded, stream));
                }
                GPU(cudaStreamWaitEvent(res.side, r.uploaded));
                GPU(cudaMemcpyAsync(const_cast<int *>(l.map), d.plan->map, sizeof(d.plan->map),
                                    cudaMemcpyHostToDevice, res.side));
                GPU(cudaEventRecord(res.finished, res.side));
            }
            GPU(cudaSetDevice(r.device));
            GPU(cudaEventRecord(r.ready, r.stream));
            GPU(cudaSetDevice(device));
            // Overlap GPU 0 cold W1 (reads local.gu in prefetch[0]) with remaining local.down DMA into cpuOut.
            GPU(cudaStreamWaitEvent(s, res.packed ? res.packed : res.uploaded));
            group.shardImma(s, n, local, locCompact, mid, nullptr, true);
            if (res.packed)
                GPU(cudaStreamWaitEvent(s, res.uploaded));
            group.shardImma(s, n, local, locCompact, mid, nullptr, false, partial0);
            // Bidirectional NVLink pairSum: 60/40 split equalizes remote NVLink traffic per GPU
            // (GPU 0: 3/5 * 4B = 2.4 B/elem; GPU 1: 2/5 * (4B+2B) = 2.4 B/elem).
            int nVec = n * Width / 8;
            int v0 = nVec * 3 / 5, v1 = nVec - v0;
            GPU(cudaEventRecord(stripes.signal, s));
            GPU(cudaStreamWaitEvent(s, r.ready));
            GPU(cudaSetDevice(r.device));
            GPU(cudaStreamWaitEvent(r.stream, stripes.signal));
            pairSumBF16<<<(v1 + 255) / 256, 256, 0, r.stream>>>(
                partial0 + size_t(v0) * 8, partial1 + size_t(v0) * 8, routed + size_t(v0) * 8, v1);
            GPU(cudaEventRecord(r.ready, r.stream));
            GPU(cudaSetDevice(device));
            pairSumBF16<<<(v0 + 255) / 256, 256, 0, s>>>(partial0, partial1, routed, v0);
            GPU(cudaStreamWaitEvent(s, r.ready));
            if (swaps) {
                if (windowLocalDownPreloaded)
                    promotePending = true; // Overlap promoteInt4 tail with routed_out + HC.
                else
                    GPU(cudaStreamWaitEvent(s, res.finished));
            }
            return;
        }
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
    void dispatchExperts(const Layer &l, int i, int n, Lookahead *ahead, bool fuse, bool mapped,
                         bool sharedLaunched = false, const Task *published = nullptr) {
        // Fast path for INT4 local-expert prefill on twoPairs (40 full layers + streamed tail layer).
        bool fastPairsFull = opts.tp > 1 && n >= 32 && opts.fastPrefill && store->model.format == Format::Int4 &&
                             l.localExperts && l.resident == Experts && stripes.twoPairs();
        bool fastPairsCold = opts.tp > 1 && n >= 512 && opts.fastPrefill && store->model.format == Format::Int4 &&
                             l.localExperts && l.resident < Experts && store->coldPinned && stripes.twoPairs() &&
                             !mapped && !opts.exchange;
        if (fastPairsFull || fastPairsCold) {
            mm.transient = nullptr;
            if (!sharedLaunched)
                dense(l, n);
            size_t cap0 = (size_t(opts.chunk) * Routes * Width + Matmul::ScratchElements) * sizeof(B);
            stripes.runLocalInt4Pairs(s, res.upload, res.uploaded, l, group, packets, mid, gpuOut, cpuOut,
                                      cap0, routed, n, fastPairsCold);
            return;
        }
        auto &d = dispatch[i];
        int kstage = d.staged(n);
        int promotions = d.swaps(n);
        int peerSlots = d.peerCount(n);
        auto map = kstage ? reinterpret_cast<int *>(cpuOut) : nullptr;
        size_t upload = kstage ? d.layout.bytes(kstage) : 0;
        bool sharedScratch = d.layout.scale && (!d.direct || n < 1024 || !mm.legacy || prefix);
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
                    // dense() on TP layers uses r.out as local.transient; wait for r.stream before overwriting r.out.
                    if (!l.tensors.empty())
                        GPU(cudaStreamWaitEvent(r.upload, r.ready));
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
        } else if (!sharedLaunched && !fuse && (!d.direct || !kstage))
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
        const bool useImma = store->model.format == Format::Int4 && mm.imma && opts.fastPrefill && n >= 256 &&
                             !mapped;
        CompactTask *locCompact = useImma ? reinterpret_cast<CompactTask *>(
                                                reinterpret_cast<Byte *>(mid) + immaMidUsedBytes(n))
                                          : nullptr;
        bool packedCompact = false;
        if (useImma && (l.resident || kstage || peerSlots)) {
            packCompactTasks<<<(n * Groups + 15) / 16, 256, 0, s>>>(packets, locCompact, n);
            packedCompact = true;
        }
        if (l.resident) {
            switch (store->model.format) {
            case Format::Int4:
                expertGPU<Format::Int4>(l, n, d.direct && peerSlots, hostRows, locCompact, packedCompact, published);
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
            if (useImma) {
                auto *peerMap = reinterpret_cast<const int *>(r.out);
                auto *rCompact = reinterpret_cast<const CompactTask *>(r.packets);
                Shard peerShard{{0, peerSlots, 0, Width}, e};
                r.group.shardImma(r.stream, n, peerShard, rCompact, r.mid, nullptr, true, nullptr, peerMap);
                r.group.shardImma(r.stream, n, peerShard, rCompact, r.mid, gpuOut, false, nullptr, peerMap);
            } else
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
            if (e.guScale) {
                if (useImma) {
                    Shard stageShard{{0, kstage, 0, Width}, e};
                    group.shardImma(s, n, stageShard, locCompact, mid, nullptr, true, nullptr, map);
                    group.shardImma(s, n, stageShard, locCompact, mid, gpuOut, false, nullptr, map);
                } else
                    group.stagedInt4(s, n, kstage, e, packets, mid, gpuOut, map);
            } else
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
        if (!hostSum && !hostRows && !stripes.localSum(l, n) &&
            (l.tensors.empty() || l.localExperts || l.resident < Experts))
            combine<<<dim3(Width / 256, n), 256, 0, s>>>(gpuOut, (capturingDecode || kstage) ? hostOut : cpuOut,
                                                         packets, l.resident, routed, map);
    }
    void moe(const Layer &l, int i, int n, Lookahead *ahead, bool fuseNext = false, HC nextAttn = {}) {
        // With mapped CPU dispatch, publish the routes before completing
        // the shared gate/up. Its down projection still runs in expertGate.
        bool fuse = n <= 8 && l.resident > 0 && opts.tp == 1;
        bool mapped = capturingDecode && l.resident < Experts;
        bool striped = (n == 1 && !stripes.relaying() && !l.tensors.empty() &&
                        (mapped || l.resident == Experts)) ||
                       (stripes.mesh && mm.verify && n <= MaxVerifyRows && l.resident == Experts);
        if (mapped && res.moved[0][i]) {
            for (auto &rank : res.moved)
                GPU(cudaStreamWaitEvent(s, rank[i], cudaEventWaitExternal));
        }
        int rows = Width + Experts + (fuse && !mapped ? Width : 0);
        bool large = n >= 128 && opts.fastPrefill && !l.router.scale && !l.in.scale;
        bool earlyShared = large && opts.tp > 1 && store->model.format == Format::Int4 &&
                           l.localExperts && l.pairedFFN && stripes.twoPairs() && !mapped && !windowCount(l, n) &&
                           (l.resident == Experts || (n >= 512 && store->coldPinned && !opts.exchange));
        bool sharedSide = mm.imma && mm.verify && n <= MaxVerifyRows && l.localExperts &&
                          l.pairedFFN && stripes.twoPairs() && l.resident == Experts;
        Task *published = nullptr;
        if (sharedSide)
            stripes.sharedPeer(mm, l, n, x, shared, true);
        else if (earlyShared)
            dense(l, n);
        if (large) {
            // Keep FP32 router output and write BF16 latents directly to the
            // strided dispatch packets, without a scatter or CPU repack.
            mm.runRouterIn(l.router, l.in, x, n, scores, packets->x, sizeof(Task) / sizeof(B));
            topRoutes<<<n, 256, 0, s>>>(scores, l.bias, packets, l.map, l.counts, true);
        } else if (n >= 2 && n <= MaxVerifyRows && mm.legacy && !fuse && !striped && mm.verify && !l.router.scale &&
                   !l.in.scale) {
            constexpr int blocks = (Experts + Width) / 4;
            if (n == 2)
                projectRoutes<2><<<blocks, 128, 0, s>>>(l.router, l.in, x, scores, packets, n);
            else if (n <= 4)
                projectRoutes<4><<<blocks, 128, 0, s>>>(l.router, l.in, x, scores, packets, n);
            else if (mm.imma)
                projectRoutes<8, 2><<<blocks / 2, 128, 0, s>>>(l.router, l.in, x, scores, packets, n);
            else
                projectRoutes<8><<<blocks, 128, 0, s>>>(l.router, l.in, x, scores, packets, n);
            if (sharedSide && store->model.format == Format::Int4)
                published = reinterpret_cast<Task *>(stripes.relay.input);
            topRoutes<<<n, 256, 0, s>>>(scores, l.bias, packets, l.map, l.counts, false,
                                         verifying && l.map ? candidateRoutes + i * n * Routes : nullptr, published);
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
                dispatchExperts(l, i, n, ahead, fuse, mapped, earlyShared || sharedSide, published);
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
        if (sharedSide)
            GPU(cudaStreamWaitEvent(s, stripes.ranks.front()->uploaded));
        if (n <= 8 && i + 1 < end && !memoryLayer(i + 1)) {
            auto &next = store->model.layers[i + 1];
            residualInput(n, l.mlp, shared, next.attn, ready, next.a.qa, next.a.kva);
        } else if (fuseNext)
            fusedResidualHyperMixNorm<8><<<(n + 3) / 4, 768, 0, s>>>(l.mlp, nextAttn, h, y, shared, x, post, n);
        else
            residualNorm<<<n, 768, 0, s>>>(l.mlp, h, y, shared, post, ready);
    }
    void beginChunk(int n) {
        auto &m = store->model;
        GPU(cudaMemcpyAsync(input - 2, control - 2, (n + 3) * sizeof(int), cudaMemcpyHostToDevice, s));
        if (stripes.relay.image)
            GPU(cudaMemcpyAsync(stripes.relay.image, span, sizeof(ImageSpan), cudaMemcpyDeviceToHost, s));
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
            if (promotePending && (!i || !windowCount(l, n))) {
                GPU(cudaStreamWaitEvent(s, res.finished));
                promotePending = false;
                windowLocalDownPreloaded = false;
                mm.transientLimit = 0;
            }
            if (i)
                fetchWindow(l, n);
            if (i == Layers - 1 && opts.tp > 1 && n >= 512 && opts.fastPrefill &&
                store->model.format == Format::Int4 && l.localExperts && l.resident < Experts &&
                store->coldPinned && stripes.twoPairs() && !opts.exchange && !windowCount(l, n)) {
                size_t cap0 = (size_t(opts.chunk) * Routes * Width + Matmul::ScratchElements) * sizeof(B);
                stripes.prefetchColdPair(l, n, s, res.upload, res.uploaded, cpuOut, cap0);
            }
            if (!prefix && opts.fastPrefill && mm.legacy)
                mm.transient = cpuOut;
            if (memoryLayer(i))
                memory(l.mem, n, i / 10);
            bool earlyGate = mm.imma && mm.verify && !batching && n >= 2 && n <= MaxVerifyRows &&
                             !sparse(i) && !l.tensors.empty() && caches[i].peer[0] && l.a.out.n == Hidden &&
                             stripes.twoPairs() && !stripes.ticket;
            PeerRows broadcast{};
            if (earlyGate)
                broadcast.dst[0] = stripes.relay.input;
            if (n <= 8 && i > first && !memoryLayer(i))
                mixInput(n, l.attn, l.a.kva, broadcast);
            else if (!(n > 8 && i > from && !memoryLayer(i)))
                hyper(l.attn, n, 8, broadcast);
            attention(l, i, n, earlyGate);
            if (n <= 8) {
                // Give the shared expert its input while normalizing the
                // residual. The first MoE handshake orders peer reads.
                PeerRows peers = i && (n == 1 || (mm.verify && l.resident == Experts))
                                     ? stripes.outputs() : PeerRows{};
                mixInput(n, l.mlp, l.router, peers);
            }
            bool fuseNext = n > 8 && i + 1 < to && !memoryLayer(i + 1);
            if (i)
                moe(l, i, n, ahead, fuseNext, fuseNext ? m.layers[i + 1].attn : HC{});
            else {
                dense(l, n);
                if (fuseNext)
                    fusedResidualHyperMixNorm<8><<<(n + 3) / 4, 768, 0, s>>>(
                        l.mlp, m.layers[i + 1].attn, h, shared, nullptr, x, post, n);
                else
                    residualNorm<<<n, 768, 0, s>>>(l.mlp, h, shared, nullptr, post);
            }
        }
        if (promotePending) {
            GPU(cudaStreamWaitEvent(s, res.finished));
            promotePending = false;
        }
        windowLocalDownPreloaded = false;
        mm.transientLimit = 0;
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
        // Deferred promotions are applied after the whole accepted block.
        // Only synchronous exchange needs to split at its window boundary.
        if (opts.exchange && !store->decodePlan)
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
        if (candidateRoutes && proposed) {
            // Sampling can accept a different prefix than argmax. Keep the
            // verifier graph identical for both policies and record only
            // inputs that will remain in the history, including the anchor.
            commitRoutes<<<Layers, count * Routes, 0, s>>>(routeCounters, candidateRoutes, proposed + 1);
            GPU(cudaGetLastError());
            // Only exchange boundaries read the histogram on another stream.
            if (count >= store->exchangeWindow())
                GPU(cudaStreamSynchronize(s));
            updateExperts(count);
        }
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
