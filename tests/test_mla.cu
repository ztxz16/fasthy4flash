#include "mla_mma.cuh"
#include "kernel_support.cuh"

namespace {
// Compare the fused MMA and split-KV paths against independent full-softmax
// attention on a discontiguous batch straddling the sparse-selection boundary.
void checkMla() {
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
    c.units = 16;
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
    auto plan = prepareMla(0);
    cudaFuncAttributes attr{};
    GPU(cudaFuncGetAttributes(&attr, plan.kernel));
    std::printf("MLA shared static=%zu dynamic=%d compact=%d\n", attr.sharedSizeBytes, plan.bytes,
                int(plan.kernel == mlaMma<true>));
    for (int split : {1, mlaSplits(n), 64}) {
        plan.kernel<<<dim3(split, n), 256, plan.bytes>>>(c, nullptr, selected.ptr, a.ptr, q.ptr, out.ptr,
                                                         lse.ptr, scratch.ptr, nullptr);
        if (split > 1)
            mlaMerge<<<dim3(32, n), 256>>>(nullptr, c.rows, split, scratch.ptr, out.ptr, lse.ptr);
        GPU(cudaDeviceSynchronize());
        if (plan.packed && split == MlaDecodeSplits) {
            Buffer<float> partials(split * heads * 514);
            mlaVerify<<<dim3(split, n), 256>>>(c, nullptr, selected.ptr, a.ptr, q.ptr, partials.ptr);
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
    checkMla();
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
    c.units = 16;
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
