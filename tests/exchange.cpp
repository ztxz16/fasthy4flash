#include "check.h"
#include "weights.h"
#include <array>
#include <cstring>
#include <iostream>
#include <utility>

using namespace hy;
namespace {
// Compare every physical slot against the original checkpoint. Exercise
// both W1 projections independently, including block scales and NVFP4 multipliers.
void verify(const Store &store, const Expert &ref) {
    const auto &l = store.model.layers[2];
    std::array<int, Experts> map{}, seen{};
    GPU(cudaMemcpy(map.data(), l.map, sizeof(map), cudaMemcpyDeviceToHost));
    std::vector<Byte> scratch;
    std::vector<NvScale> scales(l.resident);
    if (l.experts.nv)
        GPU(cudaMemcpy(scales.data(), l.experts.nv, scales.size() * sizeof(NvScale), cudaMemcpyDeviceToHost));
    for (int id = 0; id < Experts; ++id) {
        int slot = map[id];
        require(slot >= 0 && slot < Experts && !seen[slot]++, "Invalid expert permutation");
        auto check = [&](const Expert &e, Partition part, bool device) {
            auto rows = [&](const void *src, const void *expected, size_t row, int planes) {
                size_t pitch = Width * row, stripe = part.width * row;
                auto p = static_cast<const Byte *>(src) + (slot - part.begin) * planes * stripe;
                auto q = static_cast<const Byte *>(expected) + id * planes * pitch + row * part.col;
                if (device) {
                    scratch.resize(planes * stripe);
                    GPU(cudaMemcpy(scratch.data(), p, scratch.size(), cudaMemcpyDeviceToHost));
                    p = scratch.data();
                }
                for (int i = 0; i < planes; ++i)
                    require(!std::memcmp(p + i * stripe, q + i * pitch, stripe),
                            "Expert stripe content changed");
            };
            if (store.model.format == Format::GGUF) {
                require(e.guType == ref.guType && e.downType == ref.downType, "GGUF projection type changed");
                auto layout = stageLayout(ref);
                rows(e.gu, ref.gu, layout.gu / Width, 2);
                rows(e.down, ref.down, layout.down / Width, 1);
                return;
            }
            if (store.model.format == Format::NVFP4) {
                for (int j = 0; j < 3; ++j) {
                    size_t plane = j == 2 ? slot - part.begin : 2 * (slot - part.begin) + j;
                    size_t pitch = e.nv ? part.width * NvRowBytes : NvMatrix;
                    auto p = static_cast<const Byte *>(j == 2 ? e.down : e.gu) + plane * pitch;
                    auto q = static_cast<const Byte *>(j == 2 ? ref.down : ref.gu) +
                             (j == 2 ? id : 2 * id + j) * NvMatrix;
                    if (device) {
                        scratch.resize(pitch);
                        GPU(cudaMemcpy(scratch.data(), p, pitch, cudaMemcpyDeviceToHost));
                        p = scratch.data();
                    }
                    require(!std::memcmp(p, q + part.col * (Width / 2), part.width * (Width / 2)),
                            "E2M1 bytes changed");
                    require(!std::memcmp(p + part.width * (Width / 2), q + Matrix / 2 + part.col * (Width / 16),
                                         part.width * (Width / 16)),
                            "E4M3 scales changed");
                    const void *v =
                        e.nv ? static_cast<const void *>(&scales[slot].v[j]) : p + Width * NvRowBytes;
                    require(!std::memcmp(v, q + Width * NvRowBytes, sizeof(float)), "NVFP4 multiplier changed");
                }
                return;
            }
            bool packed = store.model.format == Format::Int4;
            size_t row = packed ? Width / 2 : Width * sizeof(B);
            rows(e.gu, ref.gu, row, 2);
            rows(e.down, ref.down, row, 1);
            if (packed) {
                rows(e.guScale, ref.guScale, Groups * sizeof(B), 2);
                rows(e.downScale, ref.downScale, Groups * sizeof(B), 1);
            }
        };
        if (slot >= l.resident) {
            check(l.cold, {l.resident, Experts}, false);
            continue;
        }
        if (l.ranks.empty()) {
            check(l.experts, {}, true);
            continue;
        }
        int width = 0;
        for (size_t r = 0; r < l.ranks.size(); ++r) {
            auto &shard = l.ranks[r];
            auto p = shard.part;
            if (slot < p.begin || slot >= p.end)
                continue;
            require(p.col == width, "Gap or overlap in expert");
            width += p.width;
            GPU(cudaSetDevice(r));
            check(shard.weights, p, true);
        }
        GPU(cudaSetDevice(0));
        require(width == Width, "Incomplete expert");
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        bool four = argc == 3 && !std::strcmp(argv[2], "--tp4");
        require(argc == 2 || four, "Usage: exchange_test CHECKPOINT [--tp4]");
        Options o;
        o.cache = 0;
        Store source(argv[1], o, 2, 3);
        auto &ref = source.model.layers[2].cold;
        o.exchange = 8;
        // Keep exactly 24 experts. In TP this places seven 64-row
        // stripes on GPU 0 and seventeen on GPU 1.
        double unit = double(source.stats.hostBytes / Experts) / (1ull << 30);
        o.cache = 24 * unit;
        for (auto [tp, ep] : {std::pair{1, 1}, std::pair{2, 1}, std::pair{2, 2}, std::pair{4, 1}}) {
            if (tp == 4 && !four)
                continue;
            o.tp = tp;
            o.ep = ep;
            if (tp == 2)
                o.deviceCache = {7 * unit, 17 * unit};
            if (tp == 4)
                o.deviceCache = {0, 5 * unit, 8 * unit, 11 * unit};
            Store store(argv[1], o, 2, 3);
            auto &l = store.model.layers[2];
            require(l.resident == 24 && l.map && l.counts, "Invalid mixed placement");
            verify(store, ref);
            for (int step = 0; step < 4; ++step) {
                std::array<int, Experts> counts{};
                for (int j = 0; j < Routes; ++j)
                    counts[Experts - 1 - step * Routes - j] = 128;
                GPU(cudaMemcpy(l.counts, counts.data(), sizeof(counts), cudaMemcpyHostToDevice));
                auto before = store.stats.exchanged;
                store.update(127);
                require(store.exchangeWindow() == 1 && store.stats.exchanged == before,
                        "Unexpected early exchange");
                store.update(1);
                require(store.exchangeWindow() == 128 && store.stats.exchanged == before + o.exchange,
                        "Expected full exchange window");
                verify(store, ref);
            }
            std::cout << "TP=" << tp << " EP=" << ep << " exact swaps=" << store.stats.exchanged << '\n';
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
