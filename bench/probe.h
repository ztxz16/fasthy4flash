#pragma once
#include "fasthy4flash.h"
#include "check.h"
#include <cuda_profiler_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <numeric>

namespace hy {
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

inline void benchmark(Engine &e, Clock::time_point start, int length, int steps, int runs, const char *dump,
                      const int *ids = nullptr) {
    std::vector<int> prompt;
    if (!ids) {
        prompt.resize(length);
        // Reproducible prompt with varying vocabulary and expert routes.
        uint32_t v = 1;
        for (int &t : prompt) {
            v = v * 1664525u + 1013904223u;
            t = 1 + int(v % 119998);
        }
        prompt[0] = 120000;
        ids = prompt.data();
    }
    std::vector<float> logits(dump != nullptr ? Vocab : 0);
    std::ofstream file;
    if (dump != nullptr) {
        file.open(dump, std::ios::binary);
        if (!file)
            throw std::runtime_error("Cannot open logits file");
    }
    auto save = [&] {
        if (!logits.empty()) {
            for (float x : logits)
                if (!std::isfinite(x))
                    throw std::runtime_error("Invalid logits");
            if (!file.write(reinterpret_cast<const char *>(logits.data()), sizeof(float) * Vocab))
                throw std::runtime_error("Logit write failed");
        }
    };
    e.append(ids, 1);
    std::printf("ready_s=%.3f\n", elapsed(start));
    for (int i = 0; i < runs; ++i) {
        e.reset();
        start = Clock::now();
        int next = e.append(ids, length, logits.empty() ? nullptr : logits.data());
        const double ttft = elapsed(start);
        save();
        if (steps && i == runs - 1)
            GPU(cudaProfilerStart());
        std::vector<double> samples;
        samples.reserve(steps);
        uint64_t checksum = next;
        for (int j = 0; j < steps; ++j) {
            start = Clock::now();
            next = e.append(&next, 1, logits.empty() ? nullptr : logits.data());
            samples.push_back(elapsed(start) * 1000);
            checksum = checksum * 1000003 + next;
            save();
        }
        if (steps && i == runs - 1)
            GPU(cudaProfilerStop());
        if (steps == 0) {
            std::printf("run=%d in=%d steps=0 ttft_ms=%.3f prefill_tps=%.2f checksum=%016llx\n", i, length,
                        ttft * 1000, length / ttft, (unsigned long long)checksum);
            fflush(stdout);
            continue;
        }
        std::sort(samples.begin(), samples.end());
        double ms = std::accumulate(samples.begin(), samples.end(), 0.) / steps;
        std::printf("run=%d in=%d steps=%d ttft_ms=%.3f prefill_tps=%.2f tps=%.3f mean_ms=%.4f "
                    "median_ms=%.4f p95_ms=%.4f checksum=%016llx\n",
                    i, length, steps, ttft * 1000, length / ttft, 1000 / ms, ms, samples[steps / 2],
                    samples[steps * 95 / 100], (unsigned long long)checksum);
        fflush(stdout);
    }
}
} // namespace hy
