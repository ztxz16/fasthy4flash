#include "weights.h"
#include "placement.h"
#include <cmath>
#include <cstring>
#include <iostream>
using namespace hy;
int main() {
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
    std::cout << "host expert BF16/INT4 OK\n";
}
