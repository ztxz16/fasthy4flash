#include "weights.h"
#include "ssd.h"
#include "draft_window.h"
#include "quant_blocks.h"
#include "placement.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
using namespace hy;
int main() {
    {
        using W = Int4Window;
        const size_t stride = expertBytes(Format::Int4);
        require(W::fixed + W::down == stride, "Incorrect INT4 prefetch footprint");
        const int cap = W::panel(4096);
        require(cap == 170 && W::split(340, cap, cap) == cap && !W::split(341, cap, cap) &&
                    W::split(341, cap, 200) == 150 && !W::split(341, 0, 400),
                "Incorrect INT4 panel boundary");
        for (int rows : {4096, 6144, 8192}) {
            for (int gib = 1; gib <= 72; ++gib) {
                const size_t budget = size_t(gib) << 30;
                auto window = W::reserve(rows, budget);
                if (budget <= window[0] + window[1])
                    continue;
                const size_t available = budget - window[0] - window[1];
                const int slots = int(available / stride);
                const int cold = Experts - std::max(0, slots - 1) / (Layers - 1);
                if (cold < 2)
                    continue;
                int local = int(window[0] / W::fixed);
                int peer = std::max(std::min(W::panel(rows), int(window[1] / W::fixed)),
                                    int(window[1] / stride));
                require(local <= W::panel(rows) && W::split(cold, local, peer),
                        "Insufficient room for cold INT4 layer");
            }
        }
    }
    {
        // A long prompt must not flush earlier layers during a full scan.
        const size_t unit = expertBytes(Format::Int4);
        std::vector<Byte> backing(2 * unit);
        SsdCache cache(backing.size(), Format::Int4, backing.data());
        StageLayout layout{Matrix / 2, Matrix / 2, Width * Groups * sizeof(B)};
        std::vector<Byte> raw(layout.bytes(3));
        auto src = layout.view(raw.data(), 3, {});
        std::vector<Task> tasks(128);
        for (int i = 0; i < 128; ++i)
            tasks[i].id[0] = i ? Experts - 1 : Experts - 2;
        for (int pass = 0; pass < 2; ++pass)
            for (int layer = Layers - 2; layer < Layers; ++layer) {
                cache.prepare(layer, src, Experts - 3, tasks.data(), int(tasks.size()));
                require(cache.pending == 1 - pass && cache.resolved[Experts - 1].weight.gu != src.gu &&
                            cache.resolved[Experts - 2].weight.gu == src.gu,
                        "SSD bulk admission did not retain the hottest expert per layer");
                cache.populate(src, 0, 1);
            }
        require(cache.hits == 2 && cache.lookups == 8, "SSD bulk cache reuse mismatch");
        // Two misses precede a hit. Only one slot can be replaced.
        Task step{};
        step.id[0] = Experts - 3;
        step.id[1] = Experts - 2;
        step.id[2] = Experts - 1;
        auto saved = cache.resolved[Experts - 1].weight.gu;
        cache.prepare(Layers - 1, src, Experts - 3, &step, 1);
        require(cache.pending == 1 && cache.resolved[Experts - 1].weight.gu == saved &&
                    cache.resolved[Experts - 2].weight.gu == src.gu && cache.resolved[Experts - 2].row == Width,
                "SSD cache evicted a pinned hit or used the wrong bypass offset");
    }
    Options opt;
    require(opt.mlaQueryBlock == 1, "MLA index sharing must be opt-in");
    require(useImmaPrefill(opt, Format::Int4, true), "Missing SM75 INT4 default");
    for (auto format : {Format::BF16, Format::GGUF, Format::NVFP4})
        require(!useImmaPrefill(opt, format, true), "Unexpected IMMA default");
    opt.immaPrefill = false;
    require(!useImmaPrefill(opt, Format::Int4, true), "Ignored IMMA opt-out");
    opt.immaPrefill = true;
    require(!useImmaPrefill(opt, Format::Int4, false), "IMMA enabled on unsupported ranks");
    opt.fastPrefill = false;
    require(!useImmaPrefill(opt, Format::Int4, true), "IMMA overrode --no-fast-prefill");
    DraftWindow draft;
    float peaks[] = {1.f, .99f, .96f, .99f, 1.f, .95f, .96f};
    require(draft.graph(7, 8) == 7 && draft.graph(7, 4) == 3 && draft.graph(7, 1) == 0,
            "DFly graph choice ignored remaining rows");
    require(draft.prefix(7, 7, peaks, true) == 7, "DFly shortened a confident draft");
    draft.observe(7, 7, 0, 25);
    draft.observe(7, 7, 0, 25);
    require(draft.graph(7, 8) == 3, "DFly missed repeated rejection");
    draft.observe(3, 3, 0, 14);
    draft.observe(3, 3, 0, 14);
    require(!draft.graph(7, 8) && !draft.graph(7, 8) && draft.graph(7, 8) == 3,
            "DFly ordinary decoding did not expire");
    draft.observe(3, 3, 3, 14);
    require(draft.graph(7, 8) == 7 && draft.graph(2, 8) == 2, "DFly failed to restore depth");
    peaks[2] = .2f;
    require(draft.prefix(7, 7, peaks, true) == 2 && !draft.prefix(7, 0, nullptr, true),
            "DFly ignored a confidence or exchange boundary");
    // NVFP4 uses raw E4M3 scales. Only GGUF F8 weights reserve +/-0x7f for NaN.
    for (int i = 0; i < 256; ++i) {
        Byte code = Byte(i);
        int e = (i >> 3) & 15;
        float expected = std::ldexp(float((e ? 8 : 0) + (i & 7)), (e ? e : 1) - 10);
        if (i & 128)
            expected = -expected;
        float scale = gg::e4m3(i);
        float weight = gg::weight(&code, 43, 0);
        if (scale != expected || std::signbit(scale) != std::signbit(expected) ||
            ((i & 127) == 127 ? !std::isnan(weight) : weight != expected))
            return 20;
    }
    constexpr int twice[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    for (int i = 0; i < 16; ++i)
        if (gg::e2m1x2(i) != (i & 8 ? -1 : 1) * twice[i & 7])
            return 21;
    {
        constexpr int rows = 17;
        HostTeam team(4, rows, Format::Int4);
        std::vector<Task> tasks(rows);
        std::vector<B> input(rows * Routes * Width), result(rows * Width);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < Routes; ++j)
                tasks[i].weight[j] = (j + i + 1) / 37.f;
        for (size_t i = 0; i < input.size(); ++i)
            input[i] = B(0x3c00 + (i * 317) % 1431 + ((i / Width + i) % 3 == 0 ? 0x8000 : 0));
        team.sumRoutes(rows, tasks.data(), input.data(), result.data());
        for (int i = 0; i < rows; ++i)
            for (int k = 0; k < Width; ++k) {
                float s = 0;
                for (int j = 0; j < Routes; ++j) {
                    auto bits = uint32_t(input[(i * Routes + j) * Width + k]) << 16;
                    float x;
                    std::memcpy(&x, &bits, sizeof(x));
                    s = std::fma(tasks[i].weight[j], x, s);
                }
                uint32_t bits;
                std::memcpy(&bits, &s, sizeof(s));
                if (result[i * Width + k] != B((bits + 0x7fff + ((bits >> 16) & 1)) >> 16))
                    return 10;
            }
    }
    for (bool ep : {false, true}) {
        auto stride = expertBytes(Format::Int4);
        PlacementPlan plan{2, ep, stride};
        plan.free[0] = stride * 200;
        plan.free[1] = stride * 600;
        std::vector<Shard> ranks;
        int n = plan.split(512, ranks);
        if (n != 512 || ranks[1].part.col + ranks[1].part.width != Width || ranks[1].part.end != 512)
            return 3;
        if (plan.used[0] + plan.used[1] != 512 * stride || plan.used[0] > stride * 200)
            return 4;
        int tail = plan.split(288, ranks);
        if (tail != 288 || plan.free[0] || plan.free[1])
            return 5;
    }
    // A full expert layer must leave room for the same partial TP tail.
    for (int ranks : {2, 4}) {
        size_t stride = expertBytes(Format::Int4);
        PlacementPlan base{ranks, false, stride};
        base.free[0] = 200 * stride;
        base.free[1] = 600 * stride;
        auto local = base;
        require(local.reserveStripes(2) == 1, "Missing whole expert layer");
        std::vector<Shard> shards;
        require(local.split(Experts, shards) == Experts, "Insufficient local experts");
        int next = 0;
        for (int r = 0; r < ranks; ++r) {
            auto p = shards[r].part;
            require(p.begin == next && p.width == Width && p.col == 0, "Incomplete expert partition");
            require(local.used[r] == size_t(p.end - p.begin) * stride && local.used[r] <= base.free[r],
                    "Expert allocation exceeds rank budget");
            next = p.end;
            base.free[r] -= local.used[r];
        }
        require(next == Experts && base.split(Experts, shards) == 288, "Reduced partial TP tail");
    }
    // Last expert only. Border checks exercise the nonzero cold-slice offset.
    Task request{};
    request.id[0] = 511;
    request.x[0] = 0x3f80;
    std::vector<B> out(Width * Routes, 0x1234);
    for (auto f : {Format::Int4, Format::BF16}) {
        std::vector<B> scales(3 * Width * Groups, 0x3f80), weights(3 * Matrix, 0);
        if (f == Format::Int4) {
            std::fill_n(weights.data(), 3 * Matrix / 4, 0x8888);
            for (int row = 0; row < 3 * Width; ++row)
                weights[row * Width / 4] = 0x8889;
        } else
            for (int row = 0; row < 3 * Width; ++row)
                weights[row * Width] = 0x3f80;
        Expert expert{weights.data(), weights.data() + (f == Format::Int4 ? Matrix / 2 : 2 * Matrix),
                      scales.data(), scales.data() + 2 * Width * Groups};
        HostTeam team(4, 1, f);
        // File-backed reads can fail. Propagate on the caller, then prove
        // that the same workers still process every item and expert.
        try {
            team.parallelFor(64, nullptr, [](void *, int i) {
                if (i == 3)
                    throw std::runtime_error("failed read");
            });
            return 8;
        } catch (const std::runtime_error &) {
        }
        int values[65] = {};
        team.parallelFor(65, values, [](void *p, int i) { static_cast<int *>(p)[i] = i + 1; });
        for (int i = 0; i < 65; ++i)
            if (values[i] != i + 1)
                return 9;
        for (int n = 0; n < 3; ++n)
            team.run(expert, 511, 1, &request, out.data());
        for (int i = 0; i < Width; ++i)
            if (out[i] != 0x3f3b)
                return 1;
        if (out[Width] != 0x1234)
            return 2;
        HostTeam cached(4, 1, f, expertBytes(f));
        for (int layer : {1, 1, 2}) {
            auto ref = out;
            std::fill_n(out.data(), Width, 0);
            cached.run(expert, 511, 1, &request, out.data(), layer);
            if (out != ref)
                return 6;
        }
        if (cached.slots() != 1 || cached.hits() != 1 || cached.lookups() != 3)
            return 7;
    }
    // A single nonzero input and unit first column in all three projections
    // must reproduce the BF16 result. Exercise mixed GGUF up/down strides.
    for (auto format : {Format::GGUF, Format::NVFP4}) {
        bool nv = format == Format::NVFP4;
        auto unit = [&](int type) { return nv ? NvMatrix : Matrix / 256 * gg::blockBytes(type); };
        std::vector<Byte> gu(2 * unit(12)), down(unit(13));
        auto fill = [&](Byte *p, int type) {
            if (nv) {
                float multiplier = 2.f;
                std::memcpy(p + Matrix / 2 + Matrix / 16, &multiplier, 4);
                for (int row = 0; row < Width; ++row) {
                    p[row * Width / 2] = 1;                  // first nibble 0.5
                    p[Matrix / 2 + row * Width / 16] = 0x38; // E4M3 1
                }
            } else {
                for (int row = 0; row < Width; ++row) {
                    Byte *b = p + row * (Width / 256) * gg::blockBytes(type);
                    b[1] = 0x3c; // half 1
                    b[4] = 1;
                    b[type == 12 ? 16 : 48] = 1;
                }
            }
        };
        fill(gu.data(), 12);
        fill(gu.data() + unit(12), 12);
        fill(down.data(), 13);
        Expert expert{gu.data(), down.data(), nullptr, nullptr, 12, 13};
        HostTeam team(4, 1, format);
        std::fill_n(out.data(), Width, 0);
        team.run(expert, 511, 1, &request, out.data());
        for (int i = 0; i < Width; ++i)
            if (out[i] != 0x3f3b)
                return 11;
    }
    Byte q6[210]{}, iq[136]{};
    q6[209] = iq[1] = 0x3c;
    q6[192] = 1;
    q6[128] = 2;
    q6[0] = 1;
    iq[2] = 2;
    iq[4] = 1;
    iq[8] = 8;
    if (gg::weight(q6, 14, 0) != 1.f || gg::weight(iq, 23, 0) != 1.f)
        return 12;
    // The most-used suffix expert is sent first, then the lower ID
    // wins a tie. Do not mutate input activations or resident routes.
    auto checkStage = [](Format format, int type = -1) {
        bool int4 = format == Format::Int4;
        Expert e;
        e.guType = type;
        constexpr size_t plane = Width * Groups;
        std::vector<B> scales(int4 ? 9 * plane : 0);
        if (int4) {
            e.guScale = scales.data();
            e.downScale = e.guScale + 6 * plane;
            for (int m = 0; m < 9; ++m)
                std::fill_n(scales.data() + m * plane, plane, B(40 + m));
        }
        e.downType = type < 0 ? -1 : 14;
        auto layout = stageLayout(e);
        if (layout.slots(511) != 0 || layout.bytes(layout.slots(512)) > 512 * Routes * Width * sizeof(B) ||
            layout.bytes(layout.slots(16384)) > StageLayout{}.bytes(96))
            return 15;
        constexpr size_t spare = 96u << 20;
        for (int rows : {512, 2048, 4096, 16384}) {
            size_t capacity = size_t(rows) * Routes * Width * sizeof(B);
            int count = layout.slots(rows, spare);
            if (count < layout.slots(rows) || layout.bytes(count) > capacity + std::min(capacity, spare) ||
                layout.bytes(count) > StageLayout{}.bytes(96) + spare)
                return 15;
        }
        std::vector<Byte> raw(3 * (layout.gu * 2 + layout.down)), stage(layout.bytes(2));
        e.gu = raw.data();
        e.down = raw.data() + 6 * layout.gu;
        for (int m = 0; m < 9; ++m) {
            size_t start = m < 6 ? m * layout.gu : 6 * layout.gu + (m - 6) * layout.down;
            raw[start] = Byte(10 + m);
            raw[start + (m < 6 ? layout.gu : layout.down) - 1] = Byte(20 + m);
        }
        Task tasks[3]{};
        for (int i = 0; i < 3; ++i) {
            tasks[i].id[0] = Experts - 1;
            tasks[i].id[1] = i == 1 ? Experts - 2 : i == 2 ? Experts - 3 : 1;
        }
        HostTeam team(8, 3, format);
        team.stageHot(e, Experts - 3, 3, tasks, 2, stage.data());
        auto map = reinterpret_cast<const int *>(stage.data());
        if (map[Experts - 1] != 0 || map[Experts - 3] != 1 || map[Experts - 2] != -1 || map[1] != -1 ||
            tasks[0].id[1] != 1 || tasks[1].id[1] != Experts - 2 || tasks[2].id[1] != -1 ||
            tasks[0].id[0] != -1)
            return 13;
        int source[] = {4, 5, 0, 1, 8, 6};
        auto packed = layout.view(stage.data(), 2, e);
        for (int m = 0; m < 6; ++m) {
            auto w = m < 4 ? static_cast<const Byte *>(packed.gu) + m * layout.gu
                           : static_cast<const Byte *>(packed.down) + (m - 4) * layout.down;
            if (int4) {
                auto s = m < 4 ? packed.guScale + m * plane : packed.downScale + (m - 4) * plane;
                if (!std::all_of(s, s + plane, [&](B v) { return v == 40 + source[m]; }))
                    return 16;
            }
            if (w[0] != 10 + source[m] || w[(m < 4 ? layout.gu : layout.down) - 1] != 20 + source[m])
                return 14;
        }
        return 0;
    };
    for (auto format : {Format::Int4, Format::NVFP4})
        if (int error = checkStage(format))
            return error;
    for (int type : {12, 23, 40, 0})
        if (int error = checkStage(Format::GGUF, type))
            return error;
    std::cout << "host expert BF16/INT4/NVFP4/GGUF OK\n";
}
