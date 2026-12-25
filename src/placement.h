#pragma once
#include "weights.h"
#include <algorithm>

namespace hy {
// One placement unit is a complete expert for EP or 64 output channels
// of every resident expert for TP. Unused capacity rolls into the next
// layer. Never silently charge a shard to another rank.
struct PlacementPlan {
    int ranks;
    bool ep;
    size_t stride;
    std::array<size_t, 8> free{}, used{};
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
