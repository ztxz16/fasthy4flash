#include "host_kernels.h"
#include "quant_blocks.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <random>

using namespace hy;
namespace {
B rounded(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return B((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

// Test one output tile of W2. The same worker visits the first tile of
// each token whether the inputs are handled individually or as a group.
// Dyadic input values and small integer scales keep the reference exact.
void checkProjection(const host::Kernels &kernel, Format format, int type = -1) {
    constexpr int rows = 8;
    host::Work work(Width / HostTile, 1, format, kernel);
    Task task{};
    work.tasks = &task;
    std::vector<B> out(rows * Width);
    work.out = out.data();
    std::mt19937 random(225);
    std::vector<float> reference(HostTile * Width);
    std::vector<Byte> packed;
    std::vector<B> words;
    if (format == Format::GGUF) {
        const int bytes = gg::blockBytes(type);
        packed.resize(reference.size() / gg::blockSize(type) * bytes);
        for (size_t i = 0; i < packed.size(); i += bytes) {
            auto p = packed.data() + i;
            for (int k = 0; k < bytes; ++k)
                p[k] = Byte(random());
            int offset = type == 14 ? 208 : 0;
            p[offset] = 0;
            p[offset + 1] = 0x20; // 2^-7
            if (type == 12 || type == 13) {
                p[2] = 0;
                p[3] = 0x1c;
            }
        }
        work.source.down = packed.data();
        work.source.downType = type;
        for (size_t i = 0; i < reference.size(); ++i)
            reference[i] = gg::element(packed.data(), type, i);
    } else if (format == Format::BF16) {
        for (auto &v : reference) {
            v = float(int(random() % 65) - 32) / 32;
            words.push_back(rounded(v));
        }
        work.source.down = words.data();
    } else {
        bool nv = format == Format::NVFP4;
        packed.resize(nv ? NvMatrix : reference.size() / 2);
        for (size_t i = 0; i < reference.size() / 2; ++i)
            packed[i] = Byte(random());
        if (nv) {
            for (size_t i = 0; i < reference.size() / 16; ++i)
                packed[Matrix / 2 + i] = Byte(0x28 + random() % 24);
            float global = 0.125f;
            std::memcpy(packed.data() + Matrix / 2 + Matrix / 16, &global, 4);
        } else {
            for (size_t i = 0; i < reference.size() / 128; ++i)
                words.push_back(rounded((i % 4 + 1) * 0.125f));
            work.source.downScale = words.data();
        }
        work.source.down = packed.data();
        for (size_t i = 0; i < reference.size(); ++i) {
            int q = (packed[i / 2] >> (4 * (i % 2))) & 15;
            reference[i] = nv ? gg::e2m1x2(q) * 0.0625f * gg::e4m3(packed[Matrix / 2 + i / 16])
                              : float(q - 8) * (i / 128 % 4 + 1) * 0.125f;
        }
    }
    std::vector<B> expected(rows * HostTile);
    for (int r = 0; r < rows; ++r) {
        work.jobs[r] = r;
        if (work.batchLimit > 1)
            work.ordered[r] = r;
        float x[Width];
        for (int i = 0; i < Width; ++i) {
            x[i] = float(int(random() % 3) - 1);
            work.mid[r].data[i] = rounded(x[i]);
        }
        for (int j = 0; j < HostTile; ++j) {
            float v = 0;
            for (int i = 0; i < Width; ++i)
                v += reference[j * Width + i] * x[i];
            expected[r * HostTile + j] = rounded(v);
        }
    }
    // AVX2 INT4 verification accepts odd widths and extends the prefill limit to eight.
    const bool verifyInt4 = kernel.isa == HostIsa::AVX2 && format == Format::Int4;
    for (int n = 1; n <= rows; ++n) {
        if (!verifyInt4 && (n > work.batchLimit || (n > 1 && n % 2)))
            continue;
        work.count = n;
        if (n > 1)
            work.batches = {{0, n}};
        std::fill(out.begin(), out.end(), 0xffff);
        work.kernels.compute(work, 0, false);
        for (int r = 0; r < n; ++r) {
            auto begin = expected.begin() + r * HostTile;
            require(std::equal(begin, begin + HostTile, out.begin() + r * Width),
                    std::string(kernel.name) + " W2 mismatch, type " + std::to_string(type) + ", rows " +
                        std::to_string(n));
            require(out[r * Width + HostTile] == 0xffff, "W2 wrote outside the assigned tile");
        }
    }
}
} // namespace
int main() {
    std::cout << "auto=" << host::select(HostIsa::AVX512BF16).name << std::endl;
    const host::Kernels *previous = nullptr;
    for (auto ceiling : {HostIsa::Generic, HostIsa::AVX2, HostIsa::AVX512BW, HostIsa::AVX512BF16}) {
        const auto &kernel = host::select(ceiling);
        if (previous == &kernel)
            continue;
        previous = &kernel;
        if (ceiling == HostIsa::Generic)
            require(&kernel == &host::generic, "generic ceiling ignored");
        HostTeam team(2, 1, Format::Int4, 0, ceiling);
        require(team.isa() == ceiling && std::strcmp(team.backend(), kernel.name) == 0,
                "worker dispatch mismatch");
        checkProjection(kernel, Format::Int4);
        checkProjection(kernel, Format::BF16);
        checkProjection(kernel, Format::NVFP4);
        for (int type : {8, 12, 13, 14, 23})
            checkProjection(kernel, Format::GGUF, type);
        std::cout << kernel.name << " OK" << std::endl;
    }
}
