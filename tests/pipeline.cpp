// Optional integration test using a real checkpoint. A single append can
// interleave multiple chunks. Separate appends force the same chunk shapes
// through the serial path, including the same fast GEMMs and attention.
#include "fasthy4flash.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace hy;

// A second rewind must still be bounded by the furthest write, even if
// the current length has already moved back to the retention boundary.
static void checkRewind(Engine &engine, const int *tokens, int retained) {
    int start = engine.size();
    std::vector<float> before(Vocab), after(Vocab);
    engine.append(tokens, retained, before.data());
    engine.rewind(start);
    bool refused = false;
    try {
        engine.rewind(start - 1);
    } catch (const std::runtime_error &) {
        refused = true;
    }
    if (!refused || engine.size() != start)
        throw std::runtime_error("Compact rewind crossed the retention boundary");
    engine.append(tokens, retained, after.data());
    if (engine.size() != start + retained ||
        !std::all_of(after.begin(), after.end(), [](float x) { return std::isfinite(x); }) ||
        std::memcmp(before.data(), after.data(), Vocab * sizeof(float)))
        throw std::runtime_error("Compact rewind changed the replayed logits");
}

int main(int argc, char **argv) {
    try {
        if (argc != 5 && (argc != 6 || std::string_view(argv[5]) != "compact"))
            throw std::invalid_argument("Usage: pipeline_test MODEL CACHE_GIB THREADS KVMEM [compact]");
        Options o;
        o.engram = Engram::Mmap;
        o.cache = std::stod(argv[2]);
        o.threads = std::stoi(argv[3]);
        o.kvmem = std::stoi(argv[4]);
        o.batch = 2;
        o.context = 3072;
        o.chunk = 512;
        if (argc == 6) {
            o.context = 10240;
            o.compactSliding = true;
            o.compactRewind = 32;
            o.mla = Mla::Native;
        }
        Engine engine(argv[1], o);
        auto layers = engine.stats().hostLayers;
        if (layers < 2 || layers >= Layers - 1)
            throw std::runtime_error("Use a budget with a GPU prefix and a CPU suffix");
        std::vector<int> ids(o.context);
        unsigned seed = 1;
        for (auto &id : ids) {
            seed = 1664525u * seed + 1013904223u;
            id = 1 + seed % 119998;
        }
        ids[0] = 120000;
        // The longest case crosses 8192 cold rows with a 512-row KV hot tier.
        for (int length : {639, 640, 1023, 1024, 1536, 2048, 2303, 2581, 2945, 9728}) {
            if (length >= o.context)
                continue;
            const int slot = length == 1536 || length == 2581 || length == 2303 || length == 1023;
            const int start = slot ? 37 : 0;
            engine.select(slot);
            auto run = [&](bool serial) {
                engine.reset();
                if (start)
                    engine.append(ids.data(), start);
                std::vector<float> logits(2 * Vocab);
                int next = -1;
                for (int t = 0; t < length;) {
                    int n = serial ? std::min(o.chunk, length - t) : length;
                    next = engine.append(ids.data() + start + t, n, t + n == length ? logits.data() : nullptr);
                    t += n;
                }
                engine.append(&next, 1, logits.data() + Vocab);
                if (engine.size() != start + length + 1 ||
                    !std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }))
                    throw std::runtime_error("Invalid pipeline state");
                return logits;
            };
            auto expected = run(true);
            auto actual = run(false);
            if (std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)))
                throw std::runtime_error("Pipeline changed prefill or first decode logits");
            if (o.compactSliding)
                checkRewind(engine, ids.data() + engine.size(), o.compactRewind);
            std::printf("slot=%d start=%d length=%d prefill+decode%s exact\n", slot, start, length,
                        o.compactSliding ? "+rewind" : "");
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
