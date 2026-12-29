#include "mla_mma.cuh"
#include "mla.cuh"
#include "kernel_support.cuh"

namespace {
// Exercise the distributed merge with disjoint local buffers. Check the
// value projection against the legacy 32-lane FMA tree and separate gate.
void checkValueStripes(int parts, int n, const float *partials, const Placement *row, const B *latent,
                       const float *lse) {
    int heads = 32 / parts, stripe = heads * 256, total = n * stripe * parts, panel = n * heads * 512;
    Buffer<B> weights(heads * 448 * 512), gates(total), packed(total);
    Buffer<B> remote((parts - 1) * (panel + 2 * n * heads)), local(n * 32 * 512);
    Buffer<B> output(total), copies(total * 3), ref(total);
    Buffer<float> sink(32), scale(n * heads);
    std::mt19937 rng(1228);
    auto value = [&] { return (int(rng() % 257) - 128) / 256.f; };
    for (int i = 0; i < heads * 448 * 512; ++i)
        weights[i] = encodeB(value());
    for (int i = 0; i < 32; ++i)
        sink[i] = value() + lse[i];
    for (int i = 0; i < total; ++i) {
        gates[i] = encodeB(value());
        int rank = (i / stripe) % parts, token = i / (32 * 256);
        packed[(rank * n + token) * stripe + i % stripe] = gates[i];
        float sum[32]{};
        int offset = ((i / 256 % heads) * 448 + 192 + i % 256) * 512;
        for (int j = 0; j < 512; ++j)
            sum[j % 32] = std::fma(readB(weights[offset + j]), readB(latent[i / 256 * 512 + j]), sum[j % 32]);
        for (int step = 16; step; step /= 2)
            for (int j = 0; j < step; ++j)
                sum[j] += sum[j + step];
        ref[i] = encodeB(sum[0]);
    }
    PeerRows owners;
    for (int j = 0; j < parts - 1; ++j)
        owners.dst[j] = remote.ptr + j * (panel + 2 * n * heads);
    mlaGate<<<n * 32, 256>>>(ref.ptr, gates.ptr, lse, sink.ptr);
    mlaMerge<<<dim3(32, n), 256>>>(nullptr, row, MlaDecodeSplits, partials, local.ptr, scale.ptr, owners, sink.ptr);
    for (int i = 0; i < parts; ++i) {
        auto part = i ? owners.dst[i - 1] : local.ptr;
        auto gain = i ? reinterpret_cast<float *>(part + panel) : scale.ptr;
        PeerRows targets;
        for (int j = 0; j < parts - 1; ++j)
            targets.dst[j] = copies.ptr + j * total + i * stripe;
        projectValues<<<dim3(stripe / 8, n), 256>>>({weights.ptr, nullptr, heads * 448, 512}, part,
                                                    output.ptr + i * stripe, {packed.ptr + i * n * stripe, gain, targets},
                                                    i ? heads : 32);
    }
    GPU(cudaDeviceSynchronize());
    require(std::equal(ref.ptr, ref.ptr + total, output.ptr), "TP MLA value or gate changed");
    for (int j = 0; j < parts - 1; ++j)
        require(std::equal(ref.ptr, ref.ptr + total, copies.ptr + j * total), "TP MLA stripe mismatch");
}

// A peer keeps heads 8..15 and 24..31 packed across sparse segments.
// Check the split RoPE and the coordinator's wrapped KV stores bit for bit.
void checkSegmentedQueries() {
    constexpr int n = 35, pitch = 32 * 256, offset = 8191, hot = 64;
    Buffer<B> q(n * pitch), root(n * pitch), peer(n * pitch / 2), k(n * 512), kva(n * 576);
    Buffer<B> kv(hot * 512), kv0(hot * 512), pe((offset + n) * 64), pe0((offset + n) * 64);
    Buffer<int> base(1);
    base[0] = offset;
    std::mt19937 rng(444);
    auto value = [&] { return encodeB((int(rng() % 511) - 255) / 27.f); };
    auto split = [&](int i) -> B & {
        int h = (i / 256) % 32;
        return (h & 8) ? peer[(i / pitch * 16 + h % 8 + h / 16 * 8) * 256 + i % 256] : root[i];
    };
    for (int i = 0; i < n * pitch; ++i)
        split(i) = q[i] = value();
    std::generate_n(k.ptr, n * 512, value);
    std::generate_n(kva.ptr, n * 576, value);
    Cache a{}, z{};
    a.hot = z.hot = hot;
    a.capacity = z.capacity = offset + n;
    a.units = z.units = LatentBF16;
    a.kv = kv.ptr;
    z.kv = kv0.ptr;
    a.pe = pe.ptr;
    z.pe = pe0.ptr;
    packLatentFast<><<<n, 256>>>(a, k.ptr, kva.ptr, q.ptr, base.ptr);
    packLatentFast<0><<<n, 256>>>(z, k.ptr, kva.ptr, root.ptr, base.ptr);
    packLatentFast<8><<<n, 256>>>({}, nullptr, nullptr, peer.ptr, base.ptr);
    GPU(cudaDeviceSynchronize());
    for (int i = 0; i < n * pitch; ++i)
        require(split(i) == q[i], "Segmented query changed");
    for (int i = 0; i < n * 512; ++i) {
        int j = (offset * 512 + i) % (hot * 512);
        require(kv[j] == kv0[j], "Segmented latent changed");
    }
    require(std::equal(pe.ptr + offset * 64, pe.ptr + (offset + n) * 64, pe0.ptr + offset * 64),
            "Segmented rotary key changed");
}

// Compare the fused MMA and split-KV paths against independent full-softmax
// attention on a discontiguous batch straddling the sparse-selection boundary.
void checkMla(bool fp8) {
    constexpr int positions[] = {0, 32, 2047, 2048, 2110, 2111};
    constexpr int n = 6, capacity = 2112, heads = n * 32;
    Buffer<B> keys(capacity * 2 * 512), pe(capacity * 2 * 64), a(heads * 512), q(heads * 256), out(heads * 512);
    Buffer<float> lse(heads), scratch(64 * heads * 514);
    Buffer<Placement> slots(n);
    Buffer<int> selected(n * 512);
    Cache c{};
    c.kv = keys.ptr;
    c.pe = pe.ptr;
    c.capacity = c.hot = capacity;
    c.units = latentUnits(fp8 ? 8 : 16);
    c.rows = slots.ptr;
    std::mt19937 rng(722);
    auto randomize = [&](B *dst, int count) {
        for (int i = 0; i < count; i++)
            dst[i] = encodeB((int(rng() % 257) - 128) / 80.f);
    };
    randomize(a.ptr, heads * 512);
    randomize(q.ptr, heads * 256);
    randomize(keys.ptr, capacity * 2 * 512);
    randomize(pe.ptr, capacity * 2 * 64);
    // Use the production writer and independently decode its bytes for
    // the reference. Each slot has a separate set of latent rows.
    Buffer<B> packed(2 * capacity * LatentFP8);
    if (fp8) {
        c.kv = packed.ptr;
        Buffer<int> base(1);
        Buffer<B> kv(capacity * 576), queries(capacity * 32 * 256);
        randomize(kv.ptr, capacity * 576);
        GPU(cudaMemset(queries.ptr, 0, size_t(capacity) * 32 * 256 * sizeof(B)));
        GPU(cudaDeviceSynchronize());
        base[0] = 0;
        std::fill_n(keys.ptr, 32, B(0));
        for (int id = 0; id < 2; ++id) {
            auto slot = c.slot(id, 32);
            slot.rows = nullptr;
            packLatent<<<dim3(32, capacity), 64>>>(slot, keys.ptr + id * capacity * 512, kv.ptr,
                                                   queries.ptr, base.ptr);
        }
        GPU(cudaDeviceSynchronize());
        double error = 0, energy = 0;
        for (int r = 0; r < 2 * capacity; ++r) {
            auto src = packed.ptr + r * LatentFP8;
            for (int i = 0; i < 512; ++i) {
                __nv_fp8_e4m3 v;
                v.__x = reinterpret_cast<const Byte *>(src)[i];
                B &k = keys[r * 512 + i];
                float x = readB(k);
                k = encodeB(float(v) * readB(src[256 + i / 32]));
                double diff = readB(k) - x;
                error += diff * diff;
                energy += x * x;
            }
        }
        std::printf("FP8 MLA roundtrip rel_l2=%.8f\n", std::sqrt(error / energy));
        require(std::sqrt(error / energy) < 0.04, "FP8 latent error too large");
    }
    for (int r = 0; r < n; r++) {
        int pos = positions[r];
        slots[r] = {r % 2, pos, pos, pos + 1};
        for (int j = 0; j < 512; j++)
            selected[r * 512 + j] = j == 511 ? pos / 4 : pos / 4 - 1 - j;
    }
    std::vector<float> ref(heads * 512), logSum(heads);
    for (int r = 0; r < n; r++) {
        int pos = positions[r], len = pos < 2048 ? pos + 1 : 511 * 4 + pos % 4 + 1;
        for (int h = 0; h < 32; h += 5) {
            int head = r * 32 + h;
            double sum = 0;
            for (int j = 0; j < len; j++) {
                int k = (r % 2) * capacity + (pos < 2048 ? j : selected[r * 512 + j / 4] * 4 + j % 4);
                float v = 0;
                for (int i = 0; i < 512; i++)
                    v += readB(a[head * 512 + i]) * readB(keys[k * 512 + i]);
                for (int i = 0; i < 64; i++)
                    v += readB(q[head * 256 + 192 + i]) * readB(pe[k * 64 + i]);
                float p = std::exp(v / 16.f);
                sum += p;
                for (int i = 0; i < 512; i++)
                    ref[head * 512 + i] += p * readB(keys[k * 512 + i]);
            }
            logSum[head] = std::log(sum);
            for (int i = 0; i < 512; i++)
                ref[head * 512 + i] /= sum;
        }
    }
    auto plan = prepareMla(0, fp8);
    cudaFuncAttributes attr{};
    GPU(cudaFuncGetAttributes(&attr, plan.kernel));
    std::printf("MLA shared static=%zu dynamic=%d compact=%d\n", attr.sharedSizeBytes, plan.bytes,
                int(plan.kernel == (fp8 ? mlaMma<true, false, true> : mlaMma<true>)));
    for (int split : {1, mlaSplits(n), 64}) {
        plan.kernel<<<dim3(split, n), 256, plan.bytes>>>(c, nullptr, selected.ptr, a.ptr, q.ptr, out.ptr,
                                                         lse.ptr, scratch.ptr, nullptr);
        if (split > 1)
            mlaMerge<<<dim3(32, n), 256>>>(nullptr, c.rows, split, scratch.ptr, out.ptr, lse.ptr);
        GPU(cudaDeviceSynchronize());
        if (!fp8 && split == MlaDecodeSplits)
            for (int parts : {2, 4})
                checkValueStripes(parts, n, scratch.ptr, c.rows, out.ptr, lse.ptr);
        for (int mode = 0; plan.packed && split == MlaDecodeSplits && mode < (fp8 ? 1 : 2); ++mode) {
            Buffer<float> partials(split * heads * 514);
            auto verify = fp8 ? mlaVerify<true> : mlaVerify<false>;
            if (!mode)
                verify<<<dim3(split, n), 256>>>(c, nullptr, selected.ptr, a.ptr, q.ptr, partials.ptr);
            else
                mlaVerify<false, 1><<<dim3(split, n, 4), 256>>>(c, nullptr, selected.ptr, a.ptr, q.ptr,
                                                               partials.ptr);
            GPU(cudaDeviceSynchronize());
            for (int r = 0; r < n; ++r) {
                int keys = positions[r] < 2048 ? positions[r] + 1 : 2045 + positions[r] % 4;
                int size = ((keys + 31) / 32) * 32 * 514;
                int start = r * split * 32 * 514;
                require(std::equal(scratch.ptr + start, scratch.ptr + start + size, partials.ptr + start),
                        "Decode MLA partials changed");
            }
        }
        double worst = 0;
        for (int r = 0; r < n; r++)
            for (int h = 0; h < 32; h += 5) {
                int head = r * 32 + h;
                require(std::abs(lse[head] - logSum[head]) < 0.0001f, "MLA logsumexp mismatch");
                double error = 0, energy = 0;
                for (int i = head * 512; i < (head + 1) * 512; i++) {
                    float x = ref[i], diff = x - readB(out[i]);
                    error += diff * diff;
                    energy += x * x;
                }
                require(std::sqrt(error / energy) < 0.006, "MLA latent mismatch");
                worst = std::max(worst, std::sqrt(error / energy));
            }
        std::printf("MLA splits=%d worst_rel_l2=%.8f\n", split, worst);
    }
}
} // namespace

void testMla() {
    checkSegmentedQueries();
    checkMla(false);
    checkMla(true);
    int device;
    GPU(cudaGetDevice(&device));
    auto plan = prepareMla(device);
    if (!plan.packed)
        return;
    constexpr int n = 257, history = 2045, length = n + history, heads = n * 32;
    Buffer<B> kv(length * 512), pe(length * 64), a(heads * 512), q(heads * 256);
    Buffer<B> x(heads * 576), keys(length * 576), z(heads * 512), gold(heads * 512);
    Buffer<int> selection(n * 512), flags(n + 1), pos(3);
    Buffer<float> lse(heads), ref(heads);
    pos[0] = history;
    pos[1] = length;
    pos[2] = history;
    auto init = [](B *dst, int size) {
        for (int i = 0; i < size; ++i)
            dst[i] = encodeB(((int((unsigned(i) * 2654435769u) >> 22) - 512) / 768.f));
    };
    init(q.ptr, heads * 256);
    init(a.ptr, heads * 512);
    init(kv.ptr, length * 512);
    init(pe.ptr, length * 64);
    for (int i = 0; i < n * 512; ++i)
        selection[i] = i % 512 + (history + i / 512 + 1) / 4 - 512;
    int wide = 39;
    q[wide * 32 * 256 + 192] = encodeB(100.f);
    Cache c{kv.ptr, pe.ptr, nullptr, nullptr, length, length, nullptr};
    c.units = LatentBF16;
    dim3 grid(1, n);
    plan.kernel<<<grid, 256, plan.bytes>>>(c, pos.ptr + 2, selection.ptr, a.ptr, q.ptr, gold.ptr, ref.ptr,
                                          nullptr, nullptr);
    GPU(cudaMemset(flags.ptr, 0, sizeof(int) * (n + 1)));
    packMla<true><<<(heads * 72 + 255) / 256, 256>>>(a.ptr, q.ptr, x.ptr, heads, flags.ptr);
    packMla<false><<<(length * 72 + 255) / 256, 256>>>(kv.ptr, pe.ptr, keys.ptr, length, flags.ptr);
    plan.packed<<<grid, 256, plan.bytes>>>(c, pos.ptr + 2, selection.ptr, x.ptr, keys.ptr, z.ptr, lse.ptr,
                                          nullptr, flags.ptr);
    plan.kernel<<<grid, 256, plan.bytes>>>(c, pos.ptr + 2, selection.ptr, a.ptr, q.ptr, z.ptr, lse.ptr,
                                          nullptr, flags.ptr);
    GPU(cudaDeviceSynchronize());
    require(flags[wide + 1] != 0, "MLA wide query flag missing");
    double error = 0, norm = 0;
    for (int i = 0; i < heads * 512; ++i) {
        if (i / (32 * 512) == wide)
            require(z[i] == gold[i], "MLA wide query mismatch");
        double y = readB(gold[i]), d = readB(z[i]) - y;
        error += d * d;
        norm += y * y;
    }
    std::printf("Packed MLA relative L2 %.8g\n", std::sqrt(error / norm));
    require(std::sqrt(error / norm) < 0.002, "Packed MLA mismatch");
    kv[0] = encodeB(256.f);
    packMla<false><<<(length * 72 + 255) / 256, 256>>>(kv.ptr, pe.ptr, keys.ptr, length, flags.ptr);
    GPU(cudaDeviceSynchronize());
    require(flags[0] != 0, "MLA wide KV flag missing");
}
