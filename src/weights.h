#pragma once
#include "fasthy4flash.h"
#include <array>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

namespace hy {
inline void require(bool ok, const char *what) {
    if (!ok)
        throw std::runtime_error(what);
}
inline void require(bool ok, const std::string &what) {
    if (!ok)
        throw std::runtime_error(what);
}
using B = uint16_t;
using Byte = unsigned char;
constexpr int Groups = Width / 128;
// Workers own complete tiles. Both INT4 and BF16 tile strides are
// page-aligned so that first-touch and compute use the same NUMA node.
constexpr int HostTile = 64;
static_assert(Width % HostTile == 0 && HostTile * sizeof(B) % 64 == 0);
constexpr size_t Matrix = size_t(Width) * Width;
enum class Format { BF16, Int4, NVFP4, GGUF };
inline bool useImmaPrefill(const Options &o, Format format, bool allSm75) {
    return allSm75 && o.fastPrefill && o.immaPrefill.value_or(format == Format::Int4);
}
// Per projection: packed E2M1, E4M3 scales per 16 columns and one FP32
// multiplier. Padding keeps the next matrix aligned for vector loads.
constexpr size_t NvMatrix = Matrix / 2 + Matrix / 16 + 128;
struct MatrixView {
    const void *w = nullptr;
    const B *scale = nullptr;
    int n = 0, k = 0;
    const unsigned *tails = nullptr;
};
// NVFP4 stripes share one FP32 multiplier per projection. The packed
// E2M1 codes and block scales follow output-row ownership.
struct NvScale {
    float v[3]; // gate, up, down
};
constexpr size_t NvRowBytes = Width / 2 + Width / 16;
struct Expert {
    const void *gu = nullptr, *down = nullptr;
    const B *guScale = nullptr, *downScale = nullptr;
    // Serialized ggml IDs include F32 (0). Native matrices have no ggml type.
    int guType = -1, downType = -1;
    const NvScale *nv = nullptr;
};
struct Partition {
    int begin = 0, end = Experts, col = 0, width = Width;
};
struct Shard {
    Partition part;
    Expert weights;
};
struct alignas(16) Task {
    int id[Routes];
    float weight[Routes];
    B x[Width];
};
struct alignas(16) CompactTask {
    int id[Routes];
    float weight[Routes];
    int8_t xQ[Width];
    B xS[Groups];
    B pad[4];
};
static_assert(sizeof(CompactTask) == 1696 && sizeof(CompactTask) % 16 == 0);
static_assert(sizeof(CompactTask) <= sizeof(Task));
struct HC {
    const float *fn, *base, *scale;
    const B *gamma, *post;
};
struct Memory {
    int sizes[16], offset[16];
    const int *lookup;
    const B *embedding;
    const Byte *encoded = nullptr;
    int rowBytes = 0, tableType = 0;
    const B *rowScale = nullptr;
    Engram mode;
    int fd = -1, scaleFd = -1;
    size_t fileOffset = 0, scaleOffset = 0;
    const B *norm[16], *bias[5], *kn[4], *qn[4], *branch[4], *gamma;
    MatrixView proj[5];
};
struct Index {
    MatrixView query, key, weight;
    const B *gamma;
    const float *ape, *gate, *value, *norm;
};
struct Attn {
    MatrixView qa, kva, qb, kvb, gate, out;
    const B *qnorm, *knorm;
    const float *sink;
    Index index{};
};
// Complete output rows, except for split-K sliding O on paired links.
// Each view owns whole FP8 scale tiles, with no unsplit copy.
struct TensorShard {
    MatrixView qb, kvb, gate, out;
    MatrixView gateProj, upProj, downProj, routed;
};
inline bool tensorParallel(const Options &o) {
    return (o.tp == 2 || o.tp == 4) && o.ep == 1;
}
struct Layer {
    HC attn, mlp;
    Attn a;
    MatrixView gate, up, down, router, in, out;
    const float *bias = nullptr;
    Expert experts{}, cold{};
    std::vector<Shard> ranks;
    bool localExperts = false;
    bool directCold = false; // All four host INT4 planes of this layer are mapped.
    bool pairedFFN = false;
    bool localDown = false;
    bool nearKvb = false;
    bool nearMla = false;
    std::vector<TensorShard> tensors;
    // The shared expert assigns the coordinator's rows to rank one.
    // Prefill and decode both write panels in the original row order.
    int gateOffset(int rank) const {
        int offset = 0;
        for (int r = 0; r < rank; ++r)
            offset += tensors[r].gateProj.n;
        return offset;
    }
    int resident = 0;
    const int *map = nullptr;
    int *counts = nullptr;
    Memory mem{};
};
struct DraftLayer {
    Attn a;
    const B *input, *post, *after;
    MatrixView gate, up, down;
};
struct Draft {
    DraftLayer layers[5];
    MatrixView fuse, head, gate, up, down, out;
    const B *embedNorm, *targetNorm, *gates[3], *finalNorm, *hiddenNorm, *prevNorm, *slot;
    const B *confidence, *bias;
    bool packed;
};
struct Affine {
    MatrixView weight;
    const B *bias;
};
struct VitBlock {
    Affine q, k, v, o, up, down;
    const B *pre, *preBias, *post, *postBias;
};
struct Vision {
    Affine patches, merge, project;
    const B *pos, *norm, *newline;
    VitBlock layers[27];
};
struct Model {
    Vision vision{};
    Draft draft{};
    Format format;
    MatrixView embed, head;
    std::vector<MatrixView> vocab;
    HC final;
    Layer layers[Layers];
};
inline size_t expertBytes(Format format) {
    if (format == Format::NVFP4)
        return 3 * NvMatrix;
    return format == Format::Int4 ? Matrix * 3 / 2 + 3 * Width * Groups * sizeof(B) : Matrix * 6;
}
constexpr bool sparse(int i) {
    return i == 0 || i % 4 == 1;
}
constexpr bool memoryLayer(int i) {
    return i % 10 == 1 && i < 40;
}
// One transaction per mixed layer. Indexed by temporary (not resident) slot.
// Victims return to a mapped CPU slot or the pinned host transfer packet.
struct Promotions {
    // Halve the influence of each preceding band of prompt routes.
    static constexpr int Band = 16, Recent = 8 * Band;
    static constexpr int Newest = 1 << (Recent / Band - 1);
    static constexpr int Mass = Band * (2 * Newest - 1);
    int counts[Experts], map[Experts], hot[Experts], cold[Experts];
    int recent[Experts], moved;
};
struct RankLayout {
    bool streamExperts;
    bool relay;
    bool pairs = false;
};
size_t expertPinBudget();
struct Store {
    Model model{};
    Stats stats;
    bool projectionScalesFit = true;
    bool coldPinned = false; // Cold host INT4 experts are pinned for multi-GPU DMA streaming.
    Store(const std::string &, const Options &, int first, int end,
          const std::function<RankLayout(bool)> &prepareRanks = {});
    ~Store();
    int exchangeWindow() const;
    Promotions *decodePlan = nullptr; // Mapped per-layer storage owned by the engine.
    bool update(int rows);
    void promote(int layer, int rows, const int *staged, int limit, Promotions &plan,
                 bool useRecent = false);
    Store(const Store &) = delete;
    Store &operator=(const Store &) = delete;

  private:
    struct Allocations;
    std::unique_ptr<Allocations> mem;
};
// Reuse the normal device result buffer. Cap pinned scratch at the
// 96-expert NVFP4 budget plus any reusable projection workspace.
struct StageLayout {
    static constexpr size_t Header = Experts * sizeof(int);
    size_t gu = NvMatrix, down = NvMatrix, scale = 0;
    constexpr size_t downOffset(int count) const { return Header + 2 * count * gu; }
    // INT4 has a separate scale plane after all three code matrices.
    constexpr size_t scaleOffset(int count, bool isDown) const {
        return downOffset(count) + count * down + (isDown ? 2 * count * scale : 0);
    }
    constexpr size_t bytes(int count) const { return scaleOffset(count, true) + count * scale; }
    Expert view(const Byte *buffer, int count, const Expert &source) const {
        auto scales = [&](bool isDown) {
            return scale ? reinterpret_cast<const B *>(buffer + scaleOffset(count, isDown)) : nullptr;
        };
        return {buffer + Header, buffer + downOffset(count), scales(false), scales(true), source.guType,
                source.downType};
    }
    constexpr int slots(int rows, size_t spare = 0) const {
        if (rows < 512)
            return 0;
        size_t capacity = size_t(rows) * Routes * Width * sizeof(B);
        // Keep upload volume proportional to work in short batches.
        spare = spare < capacity ? spare : capacity;
        constexpr size_t limit = Header + 96 * 3 * NvMatrix;
        return int(((capacity < limit ? capacity : limit) + spare - Header) / (bytes(1) - Header));
    }
};
StageLayout stageLayout(Expert e);
enum class HostIsa { Generic, AVX2, AVX512BW, AVX512BF16 };
struct HostTeam {
    HostTeam(int workers, int chunk, Format type, size_t cacheBytes = 0, HostIsa ceiling = HostIsa::AVX512BF16,
             Byte *cacheStorage = nullptr);
    ~HostTeam();
    HostIsa isa() const;
    const char *backend() const;
    void run(Expert experts, int resident, int n, const Task *tasks, B *out, int layer = 0);
    void stageHot(Expert cold, int resident, int rows, Task *tasks, int count, Byte *buffer,
                  int peer = 0, bool direct = false);
    void restoreCold(Expert cold, int count, const Byte *buffer, int limit, const Promotions &plan);
    void sumRoutes(int n, const Task *tasks, const B *out, B *sum);
    // Synchronous. The caller owns the context until all workers return.
    void parallelFor(int count, void *context, void (*fn)(void *, int));
    uint64_t hits() const;
    uint64_t lookups() const;
    size_t slots() const;
    int workers() const;
    int shards() const;

  private:
    struct State;
    std::unique_ptr<State> state;
};
} // namespace hy
