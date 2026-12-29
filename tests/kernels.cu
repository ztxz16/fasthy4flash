#include "decode_dispatch.cuh"
#include "grouped.cuh"
#include "engram.cuh"
#include "kernel_support.cuh"
#include "matmul.h"

namespace {
void checkCommittedRoutes() {
    constexpr int n = 5;
    Buffer<int> counts(Experts), routes(Layers * n * Routes), tokens(n), pred(n);
    RouteCounters c{};
    c.layer[7] = counts.ptr;
    for (int row = 0; row < n; ++row) {
        tokens[row] = row;
        for (int j = 0; j < Routes; ++j)
            routes[(7 * n + row) * Routes + j] = row * Routes + j;
    }
    for (int accepted = 1; accepted <= n; ++accepted) {
        for (int row = 0; row < n; ++row)
            pred[row] = row == accepted - 1 ? -1 : row + 1;
        GPU(cudaMemset(counts.ptr, 0, Experts * sizeof(int)));
        commitRoutes<<<Layers, n * Routes>>>(c, routes.ptr, tokens.ptr, pred.ptr);
        GPU(cudaDeviceSynchronize());
        for (int i = 0; i < Experts; ++i)
            require(counts[i] == int(i < accepted * Routes), "Rejected route affected exchange");
    }
}
void checkResidualDot() {
    constexpr int rows = 8, size = rows * 4 * Hidden;
    Buffer<B> y(rows * Hidden), shared(rows * Hidden), a(size), b(size), gamma(Hidden);
    Buffer<float> weights(8 * 4 * Hidden), post(rows * 4), ref(rows * 216), tmp(rows * 216);
    Buffer<Byte> panel(rows * 768 * WeightLine);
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
    hc.base = weights.ptr;
    hc.scale = weights.ptr + 8;
    hc.gamma = gamma.ptr;
    Buffer<unsigned> counts(rows);
    GPU(cudaMemset(counts.ptr, 0, rows * sizeof(unsigned)));
    Buffer<B> fused(size), expected(rows * Hidden), out(rows * Hidden);
    Buffer<float> gates(rows * 4);
    for (bool routed : {false, true}) {
        for (int i = 0; i < size; ++i)
            a[i] = b[i] = fused[i] = encodeB(sample());
        std::copy_n(post.ptr, rows * 4, gates.ptr);
        auto add = routed ? shared.ptr : nullptr;
        residualNorm<<<rows, 768>>>(hc, a.ptr, y.ptr, add, post.ptr);
        hyperDot<<<dim3(24 * 8, rows), 128>>>(hc, a.ptr, ref.ptr, 8);
        residualDot<<<dim3(24 + int(routed), rows), 768>>>(hc, b.ptr, y.ptr, add, post.ptr, weights.ptr,
                                                         tmp.ptr, {}, routed ? panel.ptr : nullptr);
        GPU(cudaDeviceSynchronize());
        require(std::equal(a.ptr, a.ptr + size, b.ptr), "Residual output changed");
        require(std::equal(tmp.ptr, tmp.ptr + rows * 216, ref.ptr), "Fused iHC reduction changed");
        hyperMixNorm<<<rows, 768>>>(hc, a.ptr, ref.ptr, expected.ptr, post.ptr, 8);
        MixOutput mix{hc, out.ptr, counts.ptr, {}, panel.ptr, 25};
        residualDot<true><<<dim3(26, rows), 768>>>(hc, fused.ptr, y.ptr, add, gates.ptr, weights.ptr,
                                                   tmp.ptr, {}, panel.ptr, mix);
        GPU(cudaDeviceSynchronize());
        require(std::equal(a.ptr, a.ptr + size, fused.ptr), "Fused mix changed residuals");
        require(std::equal(post.ptr, post.ptr + rows * 4, gates.ptr), "Fused mix changed gates");
        require(std::equal(expected.ptr, expected.ptr + rows * Hidden, out.ptr), "Fused mix changed output");
        require(std::all_of(counts.ptr, counts.ptr + rows, [](unsigned n) { return !n; }), "Stale mix counters");
    }
    // Keep the eight gate reductions distinct from the number of tokens
    // and the number of independent weight blocks.
    constexpr int tokens = 3;
    Buffer<float> actual(tokens * 4);
    hyperMixNorm<<<tokens, 768>>>(hc, a.ptr, ref.ptr, y.ptr, post.ptr, 8);
    hyperMixNorm<<<tokens + rows, 768>>>(hc, b.ptr, tmp.ptr, shared.ptr, actual.ptr, 8, {}, panel.ptr, tokens);
    GPU(cudaDeviceSynchronize());
    require(std::equal(post.ptr, post.ptr + tokens * 4, actual.ptr), "TP prefetch changed iHC gates");
    require(std::equal(y.ptr, y.ptr + tokens * Hidden, shared.ptr), "TP prefetch changed iHC output");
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
// Compare the grouped prefill path with scalar decode for a partial last
// tile, interleaved expert IDs and a mixture of resident and cold routes.
// Large batches scatter in parallel, so order within a tile is unspecified.
void checkParallelRoutes() {
    constexpr int n = 4099;
    Buffer<Task> tasks(n);
    Buffer<int> slots(n * Experts), total(Grouped::Counts), map(Experts);
    Buffer<Tile> tiles(Experts + n * Routes / 8);
    Grouped group{slots.ptr, tiles.ptr, total.ptr};
    std::fill_n(map.ptr, Experts, -1);
    map[37] = 0;
    map[38] = 1;
    for (int r = 0; r < n; ++r)
        for (int j = 0; j < Routes; ++j)
            tasks[r].id[j] = 37 + (r + j) % Routes;
    group.route<8>(nullptr, n, {0, 2}, tasks.ptr, map.ptr);
    GPU(cudaDeviceSynchronize());
    auto tail = group.tails(n);
    require(*group.total == 128 && *tail.total == 2, "Incorrect parallel tile count");
    std::vector<bool> seen(2 * n);
    for (auto set : {group, tail}) {
        for (int i = 0; i < *set.total; ++i) {
            auto tile = set.tiles[i];
            require(tile.expert >= 0 && tile.expert < 2 && tile.valid == (set.tiles == group.tiles ? 64 : 3),
                    "Incorrect parallel route tile");
            for (int j = 0; j < tile.valid; ++j) {
                int id = slots[tile.first + j];
                require(id >= 0 && id < n * Routes && map[tasks[id / Routes].id[id % Routes]] == tile.expert,
                        "Incorrect parallel route");
                int key = tile.expert * n + id / Routes;
                require(!seen[key], "Repeated parallel route");
                seen[key] = true;
            }
        }
    }
}

__global__ void checkQ4Dot(const Byte *matrix, const Task *tasks, int *mismatch) {
    int row = blockIdx.x;
    const B *x = tasks[row % 3].x;
    unsigned offset = row * Width;
    float ref = 0;
    for (int j = threadIdx.x; j < Width; j += 32)
        ref = fmaf(gg::element(matrix, 12, offset + j), f(x[j]), ref);
    ref = warp(ref);
    float actual = ggDotGPU<12>(matrix, x, row);
    if (!threadIdx.x && __float_as_uint(ref) != __float_as_uint(actual))
        atomicAdd(mismatch, 1);
}
void checkQuantizedExperts(int n, std::initializer_list<int> types) {
    constexpr int keep = 2;
    const int elems = n * Routes * Width;
    Buffer<Task> tasks(n);
    Buffer<int> slots(n * Experts), total(Grouped::Counts);
    Buffer<Tile> tiles(Experts + n * Routes / 8);
    Buffer<B> mid(elems), out(elems), ref(elems), refDown(elems);
    Grouped group{slots.ptr, tiles.ptr, total.ptr};
    std::mt19937 rng(522);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < Routes; ++j)
            tasks[i].id[j] = (i + j) % Routes;
        // Exercise BF16 inputs below the FP16 range in a full tile and its tail.
        float scale = n == 67 && (i == 0 || i == n - 1) ? 0x1p-32f : 1.f;
        for (auto &v : tasks[i].x)
            v = encodeB((int(rng() % 257) - 128) * (scale / 128.f));
    }
    for (int type : types) {
        int bytes = gg::blockBytes(type);
        size_t size = type >= 0 ? Matrix / gg::blockSize(type) * bytes : NvMatrix;
        Buffer<Byte> data(3 * keep * size);
        for (size_t j = 0; j < 3 * keep * size; ++j)
            data[j] = Byte(rng());
        for (int m = 0; m < 3 * keep; ++m) {
            auto w = data.ptr + m * size;
            if (type < 0) {
                for (size_t j = 0; j < Matrix / 16; ++j)
                    w[Matrix / 2 + j] = Byte(1 + rng() % 76);
                float global = 0.002f * (1 + m);
                std::memcpy(w + Matrix / 2 + Matrix / 16, &global, sizeof(global));
            } else
                for (size_t b = 0; b < size / bytes; ++b) {
                    auto p = w + b * bytes;
                    auto setHalf = [&](int i, int exp) {
                        p[i] = Byte(rng());
                        p[i + 1] = Byte(exp + (rng() % 4));
                    };
                    // Force finite, nonzero scales without restricting the codebook bits.
                    if (type == 0 || type == 1 || type == 30) {
                        float v = (int(*p) - 128) * 0x1p-15f;
                        if (type == 0)
                            std::memcpy(p, &v, 4);
                        if (type == 30) {
                            auto w = encodeB(v);
                            std::memcpy(p, &w, 2);
                        }
                        if (type == 1)
                            setHalf(0, 0x14);
                    } else if (type == 43)
                        *p = Byte((*p & 128) + 1 + *p % 6);
                    else if (type == 39)
                        *p = Byte(115 + *p % 3);
                    else if (type == 40)
                        for (int k = 0; k < 4; ++k)
                            p[k] = Byte(1 + p[k] % 5);
                    else if (type == 15) {
                        float d = 0.00005f;
                        std::memcpy(p, &d, 4);
                    } else if (type == 29) {
                        for (int k = 0; k < 4; ++k)
                            p[49 + k * 2] &= 15;
                        p[53] |= 0x80;
                    } else if (type == 11)
                        setHalf(108, 0x00);
                    else if (type == 10) {
                        setHalf(80, 0x04);
                        setHalf(82, 0x08);
                    } else if (type == 34 || type == 35 || type == 143)
                        setHalf(bytes - 2, 0x14);
                    else {
                        setHalf(type == 14 ? 208 : 0, type == 41 || type == 42 ? 0x14 : 0x01);
                        if (type == 12 || type == 13 || type == 3 || type == 7)
                            setHalf(2, 0x08);
                    }
                }
        }
        if (type == 12) {
            Buffer<int> mismatch(1);
            mismatch[0] = 0;
            checkQ4Dot<<<Width, 32>>>(data.ptr, tasks.ptr, mismatch.ptr);
            GPU(cudaDeviceSynchronize());
            require(!mismatch[0], "Q4_K decode changed the scalar dot product");
        }
        Expert e{data.ptr, data.ptr + 2 * keep * size, nullptr, nullptr, type, type};
        GPU(cudaMemset(mid.ptr, 0, elems * 2));
        GPU(cudaMemset(ref.ptr, 0, elems * 2));
        GPU(cudaMemset(out.ptr, 0, elems * 2));
        GPU(cudaMemset(refDown.ptr, 0, elems * 2));
        dim3 grid(Width / 8, Routes, n);
        if (type >= 0)
            expertGate<Format::GGUF><<<grid, 256>>>(e, keep, tasks.ptr, ref.ptr);
        else
            expertGate<Format::NVFP4><<<grid, 256>>>(e, keep, tasks.ptr, ref.ptr);
        group.quantized(nullptr, n, keep, e, tasks.ptr, mid.ptr, out.ptr);
        // The same W1 output feeds both W2 implementations.
        if (type >= 0)
            expertDown<Format::GGUF><<<grid, 256>>>(e, keep, tasks.ptr, mid.ptr, refDown.ptr);
        else
            expertDown<Format::NVFP4><<<grid, 256>>>(e, keep, tasks.ptr, mid.ptr, refDown.ptr);
        GPU(cudaDeviceSynchronize());
        // Keep only expert 1 and three 64-row stripes starting at a nonzero
        // column. Exercise the partial paired W2 tile and both gate planes.
        {
            constexpr Partition part{1, 2, 64, 192};
            const size_t pitch = type < 0 ? NvRowBytes * part.width : size / Width * part.width;
            Buffer<Byte> stripe(3 * pitch);
            Buffer<NvScale> scales(1);
            for (int j = 0; j < 3; ++j) {
                const Byte *src = data.ptr + (j == 2 ? 2 * keep + 1 : 2 + j) * size;
                Byte *dst = stripe.ptr + j * pitch;
                if (type < 0) {
                    std::memcpy(dst, src + part.col * (Width / 2), part.width * (Width / 2));
                    std::memcpy(dst + part.width * (Width / 2), src + Matrix / 2 + part.col * (Width / 16),
                                part.width * (Width / 16));
                    std::memcpy(&scales[0].v[j], src + Width * NvRowBytes, sizeof(float));
                } else
                    std::memcpy(dst, src + part.col * (size / Width), pitch);
            }
            Expert slice{stripe.ptr, stripe.ptr + 2 * pitch,         nullptr, nullptr, type,
                         type,       type < 0 ? scales.ptr : nullptr};
            Buffer<B> test(elems);
            Buffer<int> identity(Experts);
            for (int j = 0; j < Experts; ++j)
                identity[j] = j;
            auto check = [&](const B *expected) {
                GPU(cudaDeviceSynchronize());
                for (int i = 0; i < n * Routes; ++i) {
                    bool live = tasks[i / Routes].id[i % Routes] == 1;
                    for (int j = 0; j < Width; ++j) {
                        int index = i * Width + j;
                        bool active = live && j >= part.col && j < part.col + part.width;
                        require(test[index] == (active ? expected[index] : B(0xabab)),
                                "Quantized shard changed output");
                    }
                }
            };
            dim3 shardGrid(part.width / 8, Routes, n);
            for (bool gatePhase : {true, false}) {
                GPU(cudaMemset(test.ptr, 0xab, elems * sizeof(B)));
                group.quantizedPhase(nullptr, n, part, slice, tasks.ptr, gatePhase ? test.ptr : mid.ptr,
                                     test.ptr, gatePhase, identity.ptr);
                check(gatePhase ? mid.ptr : out.ptr);
                GPU(cudaMemset(test.ptr, 0xab, elems * sizeof(B)));
                auto decode = [&](auto tag) {
                    constexpr Format format = decltype(tag)::value;
                    if (gatePhase)
                        expertGate<format, true><<<shardGrid, 256>>>(slice, part.end, tasks.ptr, test.ptr, {},
                                                                     nullptr, nullptr, part);
                    else
                        expertDown<format, true>
                            <<<shardGrid, 256>>>(slice, part.end, tasks.ptr, mid.ptr, test.ptr, part);
                };
                if (type < 0)
                    decode(std::integral_constant<Format, Format::NVFP4>{});
                else
                    decode(std::integral_constant<Format, Format::GGUF>{});
                check(gatePhase ? ref.ptr : refDown.ptr);
            }
        }
        auto compare = [&](Buffer<B> &v, Buffer<B> &expected, int row = -1) {
            double error = 0, norm = 0;
            int first = row < 0 ? 0 : row * Routes * Width;
            int end = row < 0 ? elems : first + Routes * Width;
            for (int i = first; i < end; ++i) {
                double value = readB(expected[i]), diff = readB(v[i]) - value;
                error += diff * diff;
                norm += value * value;
            }
            return std::sqrt(error / norm);
        };
        double gate = compare(mid, ref), down = compare(out, refDown);
        // A global norm is insensitive to losing the two smallest rows.
        if (n == 67) {
            for (int row : {0, n - 1})
                require(compare(mid, ref, row) < 0.001 && compare(out, refDown, row) < 0.001,
                        "Quantized projection lost small BF16 inputs");
        }
        {
            // Remapping cold IDs must preserve the route slots across W1
            // and W2, including launches with more padding than live rows.
            Buffer<int> map(Experts);
            std::fill_n(map.ptr, Experts, -1);
            map[Experts - 2] = 0;
            map[Experts - 1] = 1;
            for (int r = 0; r < n; ++r)
                for (int &id : tasks[r].id)
                    if (id < 2)
                        id += Experts - 2;
            GPU(cudaMemset(ref.ptr, 0, elems * 2));
            GPU(cudaMemset(refDown.ptr, 0, elems * 2));
            group.quantized(nullptr, n, keep, e, tasks.ptr, ref.ptr, refDown.ptr, map.ptr);
            GPU(cudaDeviceSynchronize());
            if (n == 67) {
                auto tail = group.tails(n);
                require(*group.total == keep && *tail.total == keep,
                        "Expected a wide tile and a short tail per expert");
                for (int j = 0; j < keep; ++j)
                    require(group.tiles[j].valid == 64 && tail.tiles[j].valid == 3, "Invalid tail partition");
            }
            if (n == 67) {
                // Unmapped 32-row blocks and staged 64-row blocks must
                // agree through the final three-row tail, including paired W2.
                require(std::equal(ref.ptr, ref.ptr + elems, mid.ptr) &&
                            std::equal(refDown.ptr, refDown.ptr + elems, out.ptr),
                        "Expert tile width changed BF16 output");
            } else
                require(compare(ref, mid) < 0.001 && compare(refDown, out) < 0.001,
                        "Staged route changed output");
            for (int r = 0; r < n; ++r)
                for (int &id : tasks[r].id)
                    if (id >= Experts - 2)
                        id -= Experts - 2;
        }
        // Shift the same IDs into a two-expert host suffix. Exercise all
        // host batch widths and compare the combined W1/SwiGLU/W2 result.
        std::vector<Task> hostTasks(tasks.ptr, tasks.ptr + n);
        for (auto &task : hostTasks)
            for (int &id : task.id)
                id = (id + Experts - keep) % Experts;
        HostTeam host(4, n, type >= 0 ? Format::GGUF : Format::NVFP4);
        std::vector<B> cpu(elems);
        host.run(e, Experts - keep, n, hostTasks.data(), cpu.data());
        if ((type == 12 || type == -1) && n >= 14) {
            // Compare 8 + 6 NVFP4 rows and 6 + 4 Q4_K rows against GEMV.
            int sample = type == -1 ? 14 : 10;
            constexpr int stride = Routes * Width;
            std::vector<B> paired(sample * stride), single(sample * stride);
            host.run(e, Experts - keep, sample, hostTasks.data(), paired.data());
            for (int k = 0; k < sample; ++k)
                host.run(e, Experts - keep, 1, hostTasks.data() + k, single.data() + k * stride);
            require(paired == single, "Paired host projection changed BF16 output");
        }
        double err = 0, norm = 0;
        for (int i = 0; i < elems; ++i) {
            double y = readB(out[i]), diff = y - readB(cpu[i]);
            err += diff * diff;
            norm += y * y;
        }
        double hostError = std::sqrt(err / norm);
        std::printf("Expert type %d relative L2 W1 %.8g W2 %.8g host %.8g\n", type, gate, down, hostError);
        require(gate < 0.001 && down < 0.001 && hostError < 0.002, "Quantized expert projection mismatch");
    }
}

void checkTensorExperts(int parts, Expert weights, int count) {
    int columns = Width / parts, outputs = Hidden / parts;
    constexpr int rows = 5, stride = (Routes + 1) * Width;
    Buffer<Task> tasks(rows);
    Task *task = tasks.ptr;
    Buffer<B> w(3 * columns * Hidden), x(rows * Hidden), ref(rows * stride), mid(rows * stride);
    Buffer<B> down(rows * Routes * Width), sum(rows * Width), routed(rows * Width), striped(rows * Width);
    Buffer<B> shared(rows * Hidden), expected(rows * Hidden);
    std::mt19937 rng(517);
    auto sample = [&] { return encodeB((int(rng() % 257) - 128) / 1024.f); };
    std::generate_n(w.ptr, 3 * columns * Hidden, sample);
    std::generate_n(x.ptr, rows * Hidden, sample);
    for (int i = 0; i < rows; ++i) {
        std::generate_n(task[i].x, Width, sample);
        for (int k = 0; k < Routes; ++k) {
            task[i].id[k] = (i + k) % count;
            task[i].weight[k] = (1 + (i + 7 * k) % Routes) / 37.f;
        }
    }
    MatrixView gate{w.ptr, nullptr, columns, Hidden}, up{w.ptr + columns * Hidden, nullptr, columns, Hidden};
    MatrixView out{w.ptr + 2 * columns * Hidden, nullptr, outputs, Width};
    // Independent, materialized W1 and W2 for each row of the reference.
    Matmul mm{};
    dim3 grid(columns / 8, Routes);
    for (int r = 0; r < parts; ++r) {
        Partition p{0, count, r * columns, columns};
        for (int t = 0; t < rows; ++t) {
            auto row = ref.ptr + t * stride;
            expertGate<Format::Int4, true><<<grid, 256>>>(weights, count, task + t, row, {}, nullptr, nullptr, p);
            sharedFFN<<<columns / 8, 256>>>(gate, up, x.ptr + t * Hidden, row + Routes * Width + p.col);
        }
        int hints = parts == 4 ? columns * Hidden * sizeof(B) / (256 * WeightLine * rows) : 0;
        tensorShared<<<dim3(columns / 8 + hints, rows), 256>>>(gate, up, x.ptr, p.col, mid.ptr);
        tensorGate<<<dim3(columns / 8, Routes, rows), 256>>>({p, weights}, task, mid.ptr);
    }
    for (int r = 0; r < parts; ++r) {
        Partition p{0, count, r * columns, columns};
        for (int t = 0; t < rows; ++t) {
            auto row = ref.ptr + t * stride;
            expertDown<Format::Int4, true><<<grid, 256>>>(
                weights, count, task + t, row, down.ptr + t * Routes * Width, p);
            mm.run(1, {out, row + Routes * Width, expected.ptr + t * Hidden + r * outputs});
        }
        combine<<<dim3(columns / 128, rows), 128>>>(down.ptr, nullptr, task, count, striped.ptr, nullptr, p.col);
        tensorDown<<<dim3(columns + outputs / Routes, rows), Routes * 32>>>(
            {p, weights}, out, task, mid.ptr, routed.ptr, shared.ptr, r * outputs);
    }
    combine<<<dim3(Width / 256, rows), 256>>>(down.ptr, nullptr, task, count, sum.ptr);
    GPU(cudaDeviceSynchronize());
    require(std::equal(ref.ptr, ref.ptr + rows * stride, mid.ptr), "TP fused gate mismatch");
    require(std::equal(sum.ptr, sum.ptr + rows * Width, routed.ptr), "TP routed sum mismatch");
    require(std::equal(sum.ptr, sum.ptr + rows * Width, striped.ptr), "TP local W2 reduction mismatch");
    require(std::equal(expected.ptr, expected.ptr + rows * Hidden, shared.ptr), "TP shared projection mismatch");
    for (int t = 0; t < rows; ++t)
        GPU(cudaMemset(mid.ptr + t * stride, 0xff, Routes * Width * sizeof(B)));
    for (int r = 0; r < parts; ++r) {
        Partition p{0, count, r * columns, columns};
        tensorGate<true><<<dim3(columns / 16, Routes, rows), 256>>>({p, weights}, task, mid.ptr);
    }
    GPU(cudaDeviceSynchronize());
    require(std::equal(ref.ptr, ref.ptr + rows * stride, mid.ptr), "TP wide W1 mismatch");
    GPU(cudaMemset(routed.ptr, 0xff, rows * Width * sizeof(B)));
    GPU(cudaMemset(shared.ptr, 0xff, rows * Hidden * sizeof(B)));
    for (int r = 0; r < parts; ++r) {
        Partition p{0, count, r * columns, columns};
        tensorDown<false, 4><<<dim3(columns / 4 + outputs / Routes, rows), Routes * 32>>>(
            {p, weights}, out, task, mid.ptr, routed.ptr, shared.ptr, r * outputs);
    }
    GPU(cudaDeviceSynchronize());
    require(std::equal(sum.ptr, sum.ptr + rows * Width, routed.ptr), "TP four-column W2 mismatch");
    require(std::equal(expected.ptr, expected.ptr + rows * Hidden, shared.ptr), "TP wide shared mismatch");
    GPU(cudaMemset(routed.ptr, 0xff, Width * sizeof(B)));
    GPU(cudaMemset(shared.ptr, 0xff, Hidden * sizeof(B)));
    StripeBarrier ready{};
    if (parts == 4)
        ready.blocks = outputs * Width * sizeof(B) / (Routes * 32 * WeightLine);
    for (int r = 0; r < parts; ++r) {
        Partition p{0, count, r * columns, columns};
        tensorDown<false, 2><<<ready.blocks + columns / 2 + outputs / Routes, Routes * 32>>>(
            {p, weights}, out, task, mid.ptr, routed.ptr, shared.ptr, r * outputs, {}, ready);
    }
    GPU(cudaDeviceSynchronize());
    require(std::equal(sum.ptr, sum.ptr + Width, routed.ptr), "TP two-column W2 mismatch");
    require(std::equal(expected.ptr, expected.ptr + Hidden, shared.ptr), "TP single-row shared mismatch");
    // Leave other ranks' activations intact. Poison this rank's W1
    // stripe so a missing write or a premature W2 cannot pass by reuse.
    int coop = 0, device = 0;
    GPU(cudaGetDevice(&device));
    GPU(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, device));
    if (parts == 4 && coop) {
        int sm = 0, blocks = 0;
        GPU(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device));
        GPU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, expertGrid, 512, 0));
        require(blocks > 0, "Cannot schedule cooperative expert grid");
        for (int n : {1, rows}) {
            GPU(cudaMemset(routed.ptr, 0xff, rows * Width * sizeof(B)));
            GPU(cudaMemset(shared.ptr, 0xff, rows * Hidden * sizeof(B)));
            for (int r = 0; r < parts; ++r) {
                Partition p{0, count, r * columns, columns};
                ready.rank = r;
                for (int t = 0; t < n; ++t)
                    GPU(cudaMemset2D(mid.ptr + t * stride + p.col, Width * sizeof(B), 0xff,
                                     columns * sizeof(B), Routes));
                MoeGrid args{{p, weights}, out, task, mid.ptr, mid.ptr, routed.ptr, shared.ptr, {}, {}, ready, n};
                void *params[] = {&args};
                // Force repeated use of shared storage and a partial final wave.
                GPU(cudaLaunchCooperativeKernel(expertGrid, std::min(47, sm * blocks), 512, params));
            }
            GPU(cudaDeviceSynchronize());
            require(std::equal(ref.ptr, ref.ptr + n * stride, mid.ptr), "Cooperative W1 mismatch");
            require(std::equal(sum.ptr, sum.ptr + n * Width, routed.ptr), "Cooperative W2 mismatch");
            require(std::equal(expected.ptr, expected.ptr + n * Hidden, shared.ptr), "Cooperative shared mismatch");
            if (n < rows)
                require(routed[n * Width] == B(0xffff) && shared[n * Hidden] == B(0xffff),
                        "Cooperative experts overwrote an inactive row");
        }
    }
    Buffer<B> mixed(Routes * Width);
    GPU(cudaMemset(mixed.ptr, 0xff, Routes * Width * sizeof(B)));
    for (int r = 0; r < parts; ++r) {
        Partition p{0, count - 1, r * columns, columns};
        tensorDown<true><<<columns + outputs / Routes, Routes * 32>>>(
            {p, weights}, out, task, mid.ptr, mixed.ptr, shared.ptr, r * outputs);
    }
    GPU(cudaDeviceSynchronize());
    for (int slot = 0; slot < Routes; ++slot)
        for (int col = 0; col < Width; ++col) {
            int idx = slot * Width + col;
            require(mixed[idx] == (task->id[slot] < count - 1 ? down[idx] : B(0xffff)),
                    "Mixed W2 wrote an incorrect route slot");
        }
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
        for (int j = 0; j < Routes; ++j) {
            tasks[r].id[j] = (j + r) % count;
            tasks[r].weight[j] = (1 + (j * 7 + r) % Routes) / 37.f;
        }
        for (int i = 0; i < Width; ++i)
            tasks[r].x[i] = encodeB((int(g() % 65) - 32) / 32.f);
    }
    Expert e{data.ptr, data.ptr + count * Matrix, scales.ptr, scales.ptr + 2 * count * Width * Groups};
    for (int parts : {2, 4})
        checkTensorExperts(parts, e, count);
    auto grid = dim3(Width / 8, Routes, rows);
    expertGate<Format::Int4><<<grid, 256>>>(e, count, tasks.ptr, tmp.ptr);
    expertDown<Format::Int4><<<grid, 256>>>(e, count, tasks.ptr, tmp.ptr, y.ptr);
    GPU(cudaDeviceSynchronize());
    {
        Buffer<B> gate(rows * Routes * Width), down(rows * Routes * Width);
        Buffer<int> indices(1 + rows * Routes);
        Partition p{0, count, 0, Width};
        compactLocalRoutes<<<1, RouteRows>>>(tasks.ptr, p, rows, indices.ptr);
        localExpertRows<true><<<dim3(Width / 4 * LocalWays, 3), 128>>>(e, p, tasks.ptr, indices.ptr, gate.ptr, down.ptr);
        localExpertRows<false><<<dim3(Width / 8 * LocalWays, 3), 128>>>(e, p, tasks.ptr, indices.ptr, gate.ptr, down.ptr);
        GPU(cudaDeviceSynchronize());
        int pairs = 0;
        for (int id = 0; id < count; ++id) {
            int hits = 0;
            for (int t = 0; t < rows; ++t)
                for (int j = 0; j < Routes; ++j)
                    hits += tasks[t].id[j] == id;
            pairs += (hits + 1) / 2;
        }
        require(indices[0] == pairs &&
                std::equal(tmp.ptr, tmp.ptr + rows * Routes * Width, gate.ptr) &&
                std::equal(y.ptr, y.ptr + rows * Routes * Width, down.ptr), "Local expert row mismatch");
        std::fill_n(down.ptr, rows * Routes * Width, B(0x7fc0));
        exportExpertRows<<<dim3(Width / 16 * ExportWays, 1), 256>>>(
            e, p, tasks.ptr, indices.ptr, gate.ptr, down.ptr);
        GPU(cudaDeviceSynchronize());
        require(std::equal(y.ptr, y.ptr + rows * Routes * Width, down.ptr), "Exported expert row mismatch");
    }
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
    Buffer<int> slots(batch * Experts), total(Grouped::Counts);
    Buffer<Tile> tiles(batch * Routes / 8 + Experts);
    for (int t = 0; t < batch; ++t) {
        batchTasks[t] = tasks[t % rows];
        for (int j = 0; j < Routes; ++j)
            batchTasks[t].id[j] = (j + t) % Routes;
    }
    auto batches = dim3(Width / 8, Routes, batch);
    expertGate<Format::Int4><<<batches, 256>>>(e, count, batchTasks.ptr, intermediate.ptr);
    expertDown<Format::Int4><<<batches, 256>>>(e, count, batchTasks.ptr, intermediate.ptr, reference.ptr);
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
    Grouped work{slots.ptr, tiles.ptr, total.ptr};
    size_t bytes = batch * Routes * Width * sizeof(B);
    for (int width : {64, 256, 448, 1088}) {
        Partition part{1, count, 64, width};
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

    // Stage two of three cold experts in a different order. Both have
    // eight complete tiles and a tail. Leave all other route slots intact.
    constexpr int resident = Experts - count, staged = 2;
    Dispatch dispatch{};
    dispatch.layout = stageLayout(e);
    dispatch.stageLimit = staged;
    dispatch.sum = grouped.ptr;
    require(dispatch.staged(2047) == 0 && dispatch.compact(2047) && dispatch.staged(2048) == staged &&
                !dispatch.compact(2048),
            "Invalid staging boundary for a host-resident layer");
    dispatch.keep = resident;
    dispatch.sum = nullptr;
    require(dispatch.staged(511) == 0 && dispatch.staged(512) == staged,
            "Invalid staging boundary for a mixed layer");
    HostTeam avx(8, batch, Format::Int4, 0, HostIsa::AVX2);
    if (avx.isa() == HostIsa::AVX2) {
        for (int t = 0; t < batch; ++t)
            for (int &id : batchTasks[t].id)
                if (id < count && (t != 0 || id != 0))
                    id += resident;
        std::vector<Task> copy(batchTasks.ptr, batchTasks.ptr + batch);
        std::fill(host.begin(), host.end(), 0);
        avx.run(e, resident, batch, batchTasks.ptr, host.data());
        auto layout = dispatch.layout;
        Buffer<Byte> window(layout.bytes(staged));
        avx.stageHot(e, resident, batch, copy.data(), staged, window.ptr);
        auto map = reinterpret_cast<const int *>(window.ptr);
        require(map[resident] == -1 && map[resident + 1] == 0 && map[resident + 2] == 1,
                "INT4 hot expert order");
        // Two maps plus the physical source order suffice for direct DMA.
        std::vector<Task> split(batchTasks.ptr, batchTasks.ptr + batch);
        std::vector<int> header(3 * Experts);
        avx.stageHot(e, resident, batch, split.data(), 1, reinterpret_cast<Byte *>(header.data()), 1, true);
        require(header[resident] == -1 && header[resident + 1] == 0 && header[resident + 2] == -2 &&
                    header[Experts + resident + 1] == -1 && header[Experts + resident + 2] == 0 &&
                    header[2 * Experts] == resident + 1 && header[2 * Experts + 1] == resident + 2,
                "INT4 peer stage mapping");
        for (int i = 0; i < batch; ++i)
            require(std::equal(split[i].id, split[i].id + Routes, copy[i].id), "Staged route left on CPU");
        std::fill_n(grouped.ptr, host.size(), 0);
        avx.run(e, resident, batch, copy.data(), grouped.ptr);
        work.stagedInt4(nullptr, batch, staged, layout.view(window.ptr, staged, e), batchTasks.ptr,
                        intermediate.ptr, grouped.ptr, map);
        GPU(cudaDeviceSynchronize());
        require(std::equal(host.begin(), host.end(), grouped.ptr), "INT4 staging changed BF16 output");

        // Cross the 512-row transition with a partial final tile. The
        // reference uses compact IDs, the staging kernel sees physical IDs.
        constexpr int large = 513, elements = large * Routes * Width;
        Buffer<Task> src(large), compact(large);
        Buffer<int> index(large * Experts);
        Buffer<Tile> routes(large * Routes / 8 + Experts);
        Buffer<B> tmp(elements), ref(elements), result(elements);
        Grouped g{index.ptr, routes.ptr, total.ptr};
        for (int i = 0; i < large; ++i) {
            src[i] = compact[i] = batchTasks[i % batch];
            for (int &id : compact[i].id)
                id = map[id] >= 0 ? map[id] : Experts - 1;
        }
        auto expert = layout.view(window.ptr, staged, e);
        GPU(cudaMemset(ref.ptr, 0x28, elements * sizeof(B)));
        GPU(cudaMemset(result.ptr, 0x28, elements * sizeof(B)));
        g.launch(nullptr, large, staged, expert, compact.ptr, tmp.ptr, ref.ptr);
        g.stagedInt4(nullptr, large, staged, expert, src.ptr, tmp.ptr, result.ptr, map);
        GPU(cudaDeviceSynchronize());
        require(std::equal(ref.ptr, ref.ptr + elements, result.ptr), "Large INT4 staging changed output");
    }
}
void checkPromotions() {
    // A split at 7/24 of an expert exercises nontrivial gate/up pitches,
    // both scale planes, reordered victims, and a rejected admission.
    constexpr int count = 3;
    StageLayout layout{Matrix / 2, Matrix / 2, Width * Groups * sizeof(B)};
    size_t bytes = layout.bytes(count);
    Buffer<Byte> staged(bytes), returned(bytes), cold(bytes);
    Buffer<Promotions> plan(1);
    std::mt19937 rng(75);
    for (size_t i = 0; i < bytes; ++i) {
        staged[i] = Byte(rng());
        returned[i] = 0;
        cold[i] = 1;
    }
    for (int i = 0; i < count; ++i) {
        plan[0].hot[i] = i == 1 ? -1 : 2 - i;
        plan[0].cold[i] = i;
    }
    auto in = layout.view(staged.ptr, count, {});
    auto out = layout.view(returned.ptr, count, {});
    auto dst = layout.view(cold.ptr, count, {});
    Buffer<Byte> direct(bytes);
    std::fill_n(direct.ptr, bytes, 1);
    auto victims = layout.view(direct.ptr, count, {});
    std::vector<Byte> expected(bytes, 1);
    auto ref = layout.view(expected.data(), count, {});
    for (auto p : {Partition{0, count, 0, 448}, Partition{0, count, 448, Width - 448}}) {
        StageLayout shard{size_t(p.width) * Width / 2, size_t(p.width) * Width / 2,
                          size_t(p.width) * Groups * sizeof(B)};
        Buffer<Byte> data(shard.bytes(count));
        for (size_t i = 0; i < shard.bytes(count); ++i)
            data[i] = Byte(rng());
        auto gpu = shard.view(data.ptr, count, {});
        std::vector<Byte> copy(data.ptr, data.ptr + shard.bytes(count));
        Buffer<Byte> streamed(copy.size());
        std::copy(copy.begin(), copy.end(), streamed.ptr);
        auto check = shard.view(copy.data(), count, {});
        for (int j : {0, 2}) {
            auto swap = [&](const void *device, const void *src, const void *target, int planes, int stride) {
                size_t width = p.width * stride;
                for (int k = 0; k < planes; ++k) {
                    auto to = (planes * j + k) * Width * stride + p.col * stride;
                    auto row = static_cast<Byte *>(const_cast<void *>(device)) +
                               (planes * plan[0].hot[j] + k) * width;
                    std::copy_n(row, width, static_cast<Byte *>(const_cast<void *>(target)) + to);
                    std::copy_n(static_cast<const Byte *>(src) + to, width, row);
                }
            };
            swap(check.gu, in.gu, ref.gu, 2, Width / 2);
            swap(check.down, in.down, ref.down, 1, Width / 2);
            swap(check.guScale, in.guScale, ref.guScale, 2, Groups * sizeof(B));
            swap(check.downScale, in.downScale, ref.downScale, 1, Groups * sizeof(B));
        }
        dim3 grid(p.width * (Width / 2) / (256 * sizeof(uint4)), count);
        promoteInt4<<<grid, 256>>>(gpu, p, in, out, plan.ptr);
        GPU(cudaDeviceSynchronize());
        require(std::equal(copy.begin(), copy.end(), data.ptr), "Promoted INT4 stripe changed");

        // Cold slot zero is local, the other two belong to the peer. Reverse
        // the list so the input and victim must use physical, not plan, IDs.
        auto gu = static_cast<const Byte *>(in.gu) + Matrix;
        auto down = static_cast<const Byte *>(in.down) + Matrix / 2;
        Expert peer{gu, down, in.guScale + 2 * Width * Groups, in.downScale + Width * Groups};
        auto reverse = [&] {
            std::swap(plan[0].hot[0], plan[0].hot[2]);
            std::swap(plan[0].cold[0], plan[0].cold[2]);
        };
        reverse();
        auto weights = shard.view(streamed.ptr, count, {});
        promoteInt4<<<16, 256>>>(weights, p, in, victims, plan.ptr, true, peer, 1, count);
        GPU(cudaDeviceSynchronize());
        reverse();
        require(std::equal(copy.begin(), copy.end(), streamed.ptr), "Dual-window INT4 promotion changed");
    }
    HostTeam team(4, 1, Format::Int4);
    team.restoreCold(dst, count, returned.ptr, count, plan[0]);
    require(std::equal(expected.begin(), expected.end(), cold.ptr), "Evicted INT4 stripe changed");
    require(std::equal(expected.begin(), expected.end(), direct.ptr), "Direct INT4 eviction changed");
}
void checkDecodeDispatch() {
    constexpr int maxRows = 8;
    Buffer<DecodeSignals> signals(1);
    Buffer<Task> packets(maxRows), host(maxRows);
    Buffer<B> gate(Width * Hidden), up(Width * Hidden), x(maxRows * Hidden);
    Buffer<B> expected(maxRows * Width), hidden(maxRows * Width);
    MatrixView g{gate.ptr, nullptr, Width, Hidden}, u{up.ptr, nullptr, Width, Hidden};
    std::mt19937 rng(23);
    auto value = [&] { return encodeB((int(rng() % 257) - 128) / 512.f); };
    for (int j = 0; j < Width * Hidden; ++j) {
        gate[j] = value();
        up[j] = value();
    }
    for (int j = 0; j < maxRows * Hidden; ++j)
        x[j] = value();
    for (int i = 0; i < maxRows; ++i) {
        for (int j = 0; j < Routes; ++j) {
            packets[i].id[j] = i * Routes + j;
            packets[i].weight[j] = float(i * Routes + j + 1);
        }
        std::copy_n(x.ptr + i * Hidden, Width, packets[i].x);
    }
    for (int n : {1, 5, 8}) {
        sharedFFN<<<dim3(Width / 8, n), 256>>>(g, u, x.ptr, expected.ptr);
        GPU(cudaDeviceSynchronize());
        for (bool fuse : {false, true}) {
            signals[0].request = 0;
            GPU(cudaMemset(host.ptr, 0, maxRows * sizeof(Task)));
            GPU(cudaMemset(hidden.ptr, 0, maxRows * Width * sizeof(B)));
            postExperts<<<fuse ? 1 + n * Width / 8 : 1, fuse ? 256 : 512>>>(
                signals.ptr, 3, packets.ptr, host.ptr, n, g, u, x.ptr, hidden.ptr);
            GPU(cudaDeviceSynchronize());
            require(signals[0].request == 3 && !std::memcmp(host.ptr, packets.ptr, n * sizeof(Task)),
                    "Invalid decode packet");
            if (fuse)
                require(std::equal(expected.ptr, expected.ptr + n * Width, hidden.ptr),
                        "Decode shared activation mismatch");
            else
                require(std::all_of(hidden.ptr, hidden.ptr + n * Width, [](B v) { return v == 0; }),
                        "Unexpected shared projection");
        }
    }
}

// Repeated bigrams with different leading tokens must only share the
// first half. Include the two tokens before a chunk boundary.
void checkReadAhead() {
    constexpr int n = 513;
    Model model{};
    std::vector<int> vocab(120819), ids(n + 2);
    std::vector<B> table(16 * 7 * 96), out(n * 4 * Width);
    for (int i = 0; i < int(table.size()); ++i)
        table[i] = B(i + 1);
    for (int i = 0; i < int(vocab.size()); ++i)
        vocab[i] = i % 11;
    for (int i = 0; i < int(ids.size()); ++i)
        ids[i] = i % 3 == 0 ? (i % 5) : (i % 3 == 1 ? 125000 : 8);
    for (int j = 0; j < 4; ++j) {
        auto &m = model.layers[1 + 10 * j].mem;
        m.mode = Engram::Disk;
        m.lookup = vocab.data();
        for (int h = 0; h < 16; ++h) {
            m.sizes[h] = 7;
            m.offset[h] = 7 * h;
        }
        m.embedding = table.data();
    }
    EngramReader reader(4, n);
    int ready[4]{};
    for (int rows : {n, 8}) {
        std::fill(out.begin(), out.end(), B(1));
        reader.begin(model, ids.data() + 2, rows, out.data(), rows <= 8 ? ready : nullptr);
        bool failed = false;
        try {
            reader.wait(3);
        } catch (const std::runtime_error &) {
            failed = true;
        }
        reader.drain();
        require(failed, "Bad Engram descriptor was ignored");
        if (rows <= 8) {
            for (int flag : ready)
                require(flag == 1, "Failed Engram lookup left a waiting consumer");
            require(std::all_of(out.begin(), out.begin() + rows * 4 * Width, [](B v) { return !v; }),
                    "Failed Engram lookup published stale data");
        }
    }
    for (int j = 0; j < 4; ++j)
        model.layers[1 + 10 * j].mem.mode = Engram::Mmap;
    for (int rows : {n, 8, 1, n - 11}) {
        reader.begin(model, ids.data() + 2, rows, out.data(), rows <= 8 ? ready : nullptr);
        for (int j = 0; j < 4; ++j) {
            reader.wait(j);
            if (rows <= 8)
                require(ready[j] == 1, "Engram table was not published");
            for (int i = 0; i < rows; ++i) {
                B gold[Width];
                int layer = 1 + 10 * j;
                gather(model.layers[layer].mem, layer, ids.data() + 2 + i, gold);
                require(std::equal(gold, gold + Width, out.data() + (j * rows + i) * Width),
                        "Pipelined Engram lookup changed table contents");
            }
        }
        std::reverse(ids.begin(), ids.end());
    }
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
    GPU(cudaDeviceSynchronize());
    int mapped = 0;
    GPU(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, 0));
    if (mapped) {
        int *ready;
        B *stage;
        GPU(cudaMallocHost(&ready, sizeof(int)));
        GPU(cudaMallocHost(&stage, n * Width * sizeof(B)));
        cuda::atomic_ref<int, cuda::thread_scope_system> published(*ready);
        published.store(0, cuda::memory_order_relaxed);
        std::copy_n(expanded.ptr, n * Width, stage);
        published.store(1, cuda::memory_order_release);
        waitEngram<<<1, 1>>>(ready);
        memoryNorm<<<dim3(16, n), 128>>>(mem, stage, z.ptr);
        GPU(cudaDeviceSynchronize());
        require(std::equal(a.ptr, a.ptr + n * Width, z.ptr), "Mapped Engram table mismatch");
        GPU(cudaFreeHost(ready));
        GPU(cudaFreeHost(stage));
    }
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
    // Mix tied scores across warp boundaries, including candidates from
    // both halves of the projection. Bias affects ordering only.
    std::mt19937 rng(840);
    for (int trial = 0; trial < 8; ++trial) {
        std::array<int, Experts> order;
        for (int i = 0; i < Experts; ++i) {
            scores[i] = (1 + rng() % 32) / 32.f;
            bias[i] = (int(rng() % 13) - 6) / 32.f;
            order[i] = i;
        }
        std::stable_sort(order.begin(), order.end(), [&](int i, int j) {
            return scores[i] + bias[i] > scores[j] + bias[j];
        });
        float sum = 0;
        for (int i = 0; i < Routes; ++i)
            sum += scores[order[i]];
        topRoutes<<<1, 256>>>(scores.ptr, bias.ptr, tasks.ptr);
        GPU(cudaDeviceSynchronize());
        for (int i = 0; i < Routes; ++i) {
            require(tasks[0].id[i] == order[i], "Unstable router tie break");
            require(std::abs(tasks[0].weight[i] - scores[order[i]] * (3.998f / sum)) < 1e-6f,
                    "Incorrect router weight");
        }
    }
}
} // namespace

void testExperts() {
    checkCommittedRoutes();
    checkHyperDot();
    checkResidualDot();
    checkParallelRoutes();
    checkDecodeDispatch();
    checkPromotions();
    checkExperts();
    // Compare full and partial 64-token staged tiles against the
    // 32-token resident path, including both sides of the tile boundary.
    checkQuantizedExperts(67, {-1, 12, 13, 14, 23});
    checkQuantizedExperts(3, {0,  1,  2,  3,  6,  7,  8,  9,  10, 11, 15, 16, 17,  18, 19,
                              20, 21, 22, 29, 30, 34, 35, 39, 40, 41, 42, 43, 133, 143});
    checkEngram();
    checkReadAhead();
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
