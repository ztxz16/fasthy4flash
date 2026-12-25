#include "experts.cuh"
#include "grouped.cuh"
#include "engram.cuh"
#include "kernel_support.cuh"

namespace {
void checkResidualDot() {
    constexpr int rows = 8, size = rows * 4 * Hidden;
    Buffer<B> y(rows * Hidden), shared(rows * Hidden), a(size), b(size), gamma(Hidden);
    Buffer<float> weights(8 * 4 * Hidden), post(rows * 4), ref(rows * 216), tmp(rows * 216);
    std::mt19937 rng(127);
    auto sample = [&] { return (int(rng() % 4096) - 2048) / 1775.f; };
    for (int i = 0; i < 8 * 4 * Hidden; ++i)
        weights[i] = sample();
    for (int i = 0; i < rows * 4; ++i)
        post[i] = sample();
    for (int i = 0; i < rows * Hidden; ++i) {
        y[i] = encodeB(sample());
        shared[i] = encodeB(sample());
    }
    for (int i = 0; i < Hidden; ++i)
        gamma[i] = encodeB(sample());
    HC hc{};
    hc.fn = weights.ptr;
    hc.post = gamma.ptr;
    for (bool routed : {false, true}) {
        for (int i = 0; i < size; ++i)
            a[i] = b[i] = encodeB(sample());
        auto add = routed ? shared.ptr : nullptr;
        residualNorm<<<rows, 768>>>(hc, a.ptr, y.ptr, add, post.ptr);
        hyperDot<<<dim3(24 * 8, rows), 128>>>(hc, a.ptr, ref.ptr, 8);
        residualDot<<<dim3(24, rows), 768>>>(hc, b.ptr, y.ptr, add, post.ptr, weights.ptr, tmp.ptr);
        GPU(cudaDeviceSynchronize());
        require(std::equal(a.ptr, a.ptr + size, b.ptr), "Residual output changed");
        require(std::equal(tmp.ptr, tmp.ptr + rows * 216, ref.ptr), "Fused iHC reduction changed");
    }
}

void checkHyperDot() {
    constexpr int n = 37;
    Buffer<B> h(n * 4 * Hidden);
    Buffer<float> weights(8 * 4 * Hidden), reference(n * 216), actual(n * 216);
    std::mt19937 gen(720);
    for (int i = 0; i < n * 4 * Hidden; ++i)
        h[i] = encodeB((int(gen() % 4096) - 2048) / 754.f);
    for (int i = 0; i < 8 * 4 * Hidden; ++i)
        weights[i] = (int(gen() % 2048) - 1024) / 1339.f;
    HC hc{};
    hc.fn = weights.ptr;
    hyperDot<<<dim3(24 * 8, n), 128>>>(hc, h.ptr, reference.ptr, 8);
    hyperDotTile<<<dim3(24, (n + 7) / 8), 128>>>(hc, h.ptr, actual.ptr, n);
    GPU(cudaDeviceSynchronize());
    require(std::equal(reference.ptr, reference.ptr + n * 216, actual.ptr), "iHC projection order changed");
}
void checkExperts() {
    constexpr int count = 3, rows = 2;
    Buffer<Byte> data(count * 3 * Matrix / 2);
    Buffer<B> scales(count * 3 * Width * Groups), tmp(rows * Routes * Width), y(rows * Routes * Width);
    Buffer<Task> tasks(rows);
    std::mt19937 g(312);
    for (size_t j = 0; j < count * 3 * Matrix / 2; ++j)
        data[j] = Byte(g());
    for (int j = 0; j < count * 3 * Width * Groups; ++j)
        scales[j] = encodeB((1 + g() % 7) / 512.f);
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < Routes; ++j)
            tasks[r].id[j] = (j + r) % count;
        for (int i = 0; i < Width; ++i)
            tasks[r].x[i] = encodeB((int(g() % 65) - 32) / 32.f);
    }
    Expert e{data.ptr, data.ptr + count * Matrix, scales.ptr, scales.ptr + 2 * count * Width * Groups};
    auto grid = dim3(Width / 8, Routes, rows);
    expertGate<true><<<grid, 256>>>(e, count, tasks.ptr, tmp.ptr);
    expertDown<true><<<grid, 256>>>(e, count, tasks.ptr, tmp.ptr, y.ptr);
    GPU(cudaDeviceSynchronize());
    auto scalar = [&](int row, const B *x) {
        float dot = 0;
        for (int k = 0; k < Width; ++k) {
            Byte q = data[size_t(row) * Width / 2 + k / 2];
            dot += (int((q >> (4 * (k % 2))) & 15) - 8) * readB(x[k]) * readB(scales[row * Groups + k / 128]);
        }
        return readB(encodeB(dot));
    };
    std::vector<B> cpu(rows * Routes * Width);
    HostTeam team(4, rows, Format::Int4);
    team.run(e, 0, rows, tasks.ptr, cpu.data());
    // A slot that has been pinned cannot be evicted for the two other
    // cold experts used by this dispatch. Overflow stays directly mapped.
    HostTeam cached(4, rows, Format::Int4, expertBytes(Format::Int4));
    std::vector<B> cold(cpu.size());
    for (int it = 0; it < 2; ++it) {
        cached.run(e, 0, rows, tasks.ptr, cold.data(), 17);
        require(cpu == cold, "SSD overflow changed expert results");
    }
    require(cached.lookups() == 6 && cached.hits() == 1, "SSD lookup accounting mismatch");
    int mismatch = 0;
    double err = 0, ref = 0;
    for (int block = 0; block < rows * Routes; ++block) {
        int id = tasks[block / Routes].id[block % Routes];
        auto x = tasks[block / Routes].x;
        for (int j = 0; j < Width; ++j) {
            int index = block * Width + j;
            float a = readB(y[index]), v = readB(cpu[index]);
            err += (a - v) * (a - v);
            ref += a * a;
            mismatch += a != v;
            if (j % 47)
                continue;
            float gate = std::min(10.f, scalar(2 * id * Width + j, x));
            float up = std::clamp(scalar((2 * id + 1) * Width + j, x), -10.f, 10.f);
            float mid = readB(encodeB(readB(encodeB(gate / (1 + std::exp(-gate)))) * up));
            require(std::abs(mid - readB(tmp[index])) < 0.007, "Gate projection mismatch");
            float expected = scalar((count * 2 + id) * Width + j, tmp.ptr + block * Width);
            require(std::abs(expected - a) <= 0.008, "Down projection mismatch");
        }
    }
    double rel = std::sqrt(err / ref);
    std::printf("INT4 CPU/CUDA rows=%d changed=%d rel_l2=%.8f\n", rows, mismatch, rel);
    require(rel < 0.002, "Host/device difference too large");
    constexpr int batch = 65;
    Buffer<Task> batchTasks(batch);
    Buffer<B> reference(batch * Routes * Width), intermediate(batch * Routes * Width),
        grouped(batch * Routes * Width);
    Buffer<int> slots(batch * Experts), total(1);
    Buffer<Tile> tiles(batch * Routes / 8 + Experts);
    for (int t = 0; t < batch; ++t) {
        batchTasks[t] = tasks[t % rows];
        for (int j = 0; j < Routes; ++j)
            batchTasks[t].id[j] = (j + t) % Routes;
    }
    auto batches = dim3(Width / 8, Routes, batch);
    expertGate<true><<<batches, 256>>>(e, count, batchTasks.ptr, intermediate.ptr);
    expertDown<true><<<batches, 256>>>(e, count, batchTasks.ptr, intermediate.ptr, reference.ptr);
    Grouped{slots.ptr, tiles.ptr, total.ptr}.launch<true, 1>(nullptr, batch, count, e, batchTasks.ptr,
                                                             intermediate.ptr, grouped.ptr);
    GPU(cudaDeviceSynchronize());
    Buffer<B> wide(batch * Routes * Width), wideMid(batch * Routes * Width);
    Grouped{slots.ptr, tiles.ptr, total.ptr}.launch(nullptr, batch, count, e, batchTasks.ptr, wideMid.ptr,
                                                    wide.ptr);
    GPU(cudaDeviceSynchronize());
    // Exercise two complete 32-token tiles and a one-token tail.
    // Compare CPU coalescing too, without dereferencing masked GPU slots.
    HostTeam clustered(4, batch, Format::Int4);
    std::vector<B> host(batch * Routes * Width);
    for (int t = 0; t < batch; t++)
        for (int j = 0; j < Routes; j++)
            if (batchTasks[t].id[j] >= count)
                batchTasks[t].id[j] = 0;
    clustered.run(e, 0, batch, batchTasks.ptr, host.data());
    for (int t = 0; t < batch; t++) {
        for (int j = 0; j < Routes; j++) {
            int expert = (j + t) % Routes;
            if (expert < count) {
                int offset = (t * Routes + j) * Width;
                require(
                    std::equal(wideMid.ptr + offset, wideMid.ptr + offset + Width, intermediate.ptr + offset),
                    "Packed tile changed intermediate");
                require(std::equal(wide.ptr + offset, wide.ptr + offset + Width, grouped.ptr + offset),
                        "Packed tile changed projection");
            }
        }
        team.run(e, 0, 1, batchTasks.ptr + t, cpu.data());
        require(std::equal(cpu.begin(), cpu.begin() + Routes * Width, host.data() + t * Routes * Width),
                "Host grouping changed expert output");
        for (int j = 0; j < Routes; j++)
            batchTasks[t].id[j] = (j + t) % Routes;
    }
    err = ref = 0;
    for (int t = 0; t < batch * Routes; ++t)
        if (batchTasks[t / Routes].id[t % Routes] < count) {
            for (int k = t * Width; k < (t + 1) * Width; ++k) {
                float a = readB(reference[k]), v = readB(grouped[k]);
                ref += a * a;
                err += (a - v) * (a - v);
            }
        }
    std::printf("INT4 grouped rows=%d rel_l2=%.8f\n", batch, std::sqrt(err / ref));
    require(std::sqrt(err / ref) < 0.002, "Grouped projection mismatch");
    // Give both kernels the same narrow, nonzero expert and column
    // offsets. The other columns remain live as inputs to W2.
    Partition part{1, count, 64, 256};
    Grouped work{slots.ptr, tiles.ptr, total.ptr};
    size_t bytes = batch * Routes * Width * sizeof(B);
    GPU(cudaMemcpy(wideMid.ptr, intermediate.ptr, bytes, cudaMemcpyDeviceToDevice));
    GPU(cudaMemset(grouped.ptr, 0, bytes));
    GPU(cudaMemset(wide.ptr, 0, bytes));
    work.project<true, true, 2, true>(nullptr, batch, part, e, batchTasks.ptr, intermediate.ptr, grouped.ptr);
    work.project<false, true, 2, true>(nullptr, batch, part, e, batchTasks.ptr, intermediate.ptr, grouped.ptr);
    work.project<true, true, 4, true>(nullptr, batch, part, e, batchTasks.ptr, wideMid.ptr, wide.ptr);
    work.project<false, true, 4, true>(nullptr, batch, part, e, batchTasks.ptr, wideMid.ptr, wide.ptr);
    GPU(cudaDeviceSynchronize());
    require(std::equal(grouped.ptr, grouped.ptr + batch * Routes * Width, wide.ptr), "W2 shard mismatch");
    require(std::equal(intermediate.ptr, intermediate.ptr + batch * Routes * Width, wideMid.ptr),
            "W1 shard mismatch");
}
void checkEngram() {
    constexpr int n = 3;
    Memory mem{};
    Buffer<B> table(n * Width), ids(n * Width), expanded(n * Width), norm(16 * 96), a(n * Width), z(n * Width);
    std::mt19937 rng(12);
    mem.embedding = table.ptr;
    for (int i = 0; i < n * Width; ++i)
        table[i] = encodeB((int(rng() % 501) - 250) / 192.f);
    for (int h = 0; h < 16; ++h) {
        mem.norm[h] = norm.ptr + h * 96;
        for (int c = 0; c < 96; ++c)
            norm[h * 96 + c] = encodeB(1.f + h * 0.03f);
        for (int r = 0; r < n; ++r) {
            uint32_t index = rng() % (n * 16);
            std::memcpy(ids.ptr + r * Width + 2 * h, &index, sizeof(index));
            std::copy_n(table.ptr + index * 96, 96, expanded.ptr + r * Width + h * 96);
        }
    }
    memoryNorm<<<dim3(16, n), 128>>>(mem, expanded.ptr, a.ptr);
    mem.mode = Engram::Cuda;
    memoryNorm<<<dim3(16, n), 128>>>(mem, ids.ptr, z.ptr);
    GPU(cudaDeviceSynchronize());
    require(std::equal(a.ptr, a.ptr + n * Width, z.ptr), "Engram placement mismatch");
}
void checkRouter() {
    Buffer<float> scores(Experts), bias(Experts);
    Buffer<Task> tasks(1);
    for (int i = 0; i < Experts; ++i) {
        scores[i] = (i + 1) / 512.f;
        bias[i] = i == 20 ? 1.1f : 0.f;
    }
    topRoutes<<<1, 256>>>(scores.ptr, bias.ptr, tasks.ptr);
    GPU(cudaDeviceSynchronize());
    float total = 0;
    for (int i = 0; i < Routes; ++i) {
        require(tasks[0].id[i] == (i == 0 ? 20 : 512 - i), "Incorrect bias-corrected selection");
        total += tasks[0].weight[i];
    }
    require(std::abs(total - 3.998f) < 1e-5, "Router scale");
    std::fill_n(scores.ptr, Experts, NAN);
    topRoutes<<<1, 256>>>(scores.ptr, bias.ptr, tasks.ptr);
    GPU(cudaDeviceSynchronize());
    for (int i = 0; i < Routes; ++i)
        require(tasks[0].id[i] == i, "Invalid route for non-finite input");
}
} // namespace

void testExperts() {
    checkHyperDot();
    checkResidualDot();
    checkExperts();
    checkEngram();
    checkRouter();
}
void testProjection();
void testAttention();
void testIndex();
void testMla();

int main(int argc, char **argv) {
    try {
        const struct {
            const char *name;
            void (*run)();
        } tests[] = {{"mla", testMla},
                     {"projection", testProjection},
                     {"index", testIndex},
                     {"experts", testExperts},
                     {"attention", testAttention}};
        bool matched = false;
        for (auto &test : tests)
            if (argc == 1 || (argc == 2 && std::string(argv[1]) == test.name)) {
                matched = true;
                test.run();
            }
        require(matched, "Expected mla, projection, index, experts or attention");
        return 0;
    } catch (std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
