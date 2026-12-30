#pragma once
#include "weights.h"
#include <algorithm>

namespace hy {
// INT4 prefetch borrows the two route output panels for Down. When a
// short chunk leaves too little space, the peer can stage Down together
// with Gate/Up. The coordinator also drives attention and both uploads.
struct Int4Window {
    static constexpr size_t down = Matrix / 2;
    static constexpr size_t fixed = Matrix + 3 * Width * Groups * sizeof(B);
    static constexpr int panel(size_t rows) {
        return int(rows * Routes * Width * sizeof(B) / down);
    }
    static int split(int count, int local, int peer) {
        if (count < 2 || !local || !peer || count > local + peer)
            return 0;
        return std::clamp(count * 44 / 100, std::max(1, count - peer), std::min(local, count - 1));
    }
    // Bound cold experts using the worst case of staging a whole layer.
    // The final split may use fewer slots, but must fit both allocations.
    static std::array<size_t, 2> reserve(int rows, size_t bytes) {
        if (rows < 4096)
            return {};
        const int cap = panel(rows);
        const size_t worst = Experts * fixed + (2 * cap < Experts ? (Experts - cap) * down : 0);
        const size_t slots = bytes > worst ? (bytes - worst) / (fixed + down) : 0;
        const int keep = int((slots > 1 ? slots - 1 : 0) / (Layers - 1));
        const int cold = std::max(0, Experts - keep);
        const bool extra = cold > 2 * cap;
        const int local = split(cold, cap, extra ? Experts : cap);
        return {local * fixed, (cold - local) * (fixed + (extra ? down : 0))};
    }
};

// One placement unit is a complete expert for EP or 64 output channels
// of every resident expert for TP. Unused capacity rolls into the next
// layer. Never silently charge a shard to another rank.
struct PlacementPlan {
    int ranks;
    bool ep;
    size_t stride;
    std::array<size_t, 8> free{}, used{};
    // Keep the original per-rank allowance for the partially resident
    // tail. Whole experts need coarser alignment than 64-column stripes.
    int reserveStripes(int layers) {
        PlacementPlan probe = *this;
        std::vector<Shard> tmp;
        int full = 0;
        auto limit = free;
        for (int i = 0; i < layers; ++i) {
            const auto before = probe.free;
            int want = probe.split(Experts, tmp);
            if (want == Experts) {
                ++full;
                for (int r = 0; r < ranks; ++r) {
                    size_t bytes = probe.used[r];
                    limit[r] = ((bytes + stride - 1) / stride) * stride;
                }
            } else {
                if (!want)
                    break;
                for (int r = 0; r < ranks; ++r)
                    free[r] -= before[r] - probe.free[r];
            }
        }
        size_t slots = 0;
        for (int r = 0; r < ranks; ++r) {
            free[r] = std::min(free[r], limit[r]);
            slots += free[r] / stride;
        }
        ep = true;
        return slots >= size_t(full) * Experts ? full : 0;
    }
    int split(int want, std::vector<Shard> &dest) {
        constexpr int tiles = Width / 64;
        dest.resize(ranks);
        while (want) {
            size_t unit = ep ? stride : (stride / tiles) * want;
            int count = ep ? want : tiles;
            std::array<int, 8> grant{};
            int n = 0;
            for (; n < count; ++n) {
                int best = -1;
                for (int rank = 0; rank < ranks; ++rank) {
                    if (free[rank] < unit * (grant[rank] + 1))
                        continue;
                    if (best < 0 || free[rank] * (grant[best] + 1) > free[best] * (grant[rank] + 1))
                        best = rank;
                }
                if (best < 0)
                    break;
                ++grant[best];
            }
            if (n != count) {
                --want;
                continue;
            }
            int offset = 0;
            for (int rank = 0; rank < ranks; ++rank) {
                int amount = grant[rank];
                free[rank] -= unit * amount;
                used[rank] += unit * amount;
                dest[rank].part = ep ? Partition{offset, offset + amount, 0, Width}
                                     : Partition{0, amount ? want : 0, offset * 64, amount * 64};
                offset += amount;
            }
            return want;
        }
        for (auto &d : dest)
            d.part.end = 0;
        return 0;
    }
};
} // namespace hy
