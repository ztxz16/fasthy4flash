#include "draft_attention.cuh"
#include "draft.cuh"
#include "draft_mma.cuh"
#include "prefill.cuh"
#include "staging.cuh"
#include "matmul.h"
#include "kernel_support.cuh"

namespace {
void checkImmaReuse() {
    if (!turingAttention(0))
        return;
    // Same activation pointer and K, different scale layouts. Include a
    // partial row tile and use exactly representable one-hot dot products.
    constexpr int n = 257, k = Width, pitch = Hidden + 8;
    Buffer<B> x(n * k), w(Hidden * k), out(n * pitch), work(4 << 20);
    std::fill_n(x.ptr, n * k, B{});
    std::fill_n(w.ptr, Hidden * k, B{});
    for (int i = 0; i < n; ++i)
        x[i * k + (i * 127) % k] = encodeB(i & 1 ? 2.f : -1.f);
    for (int i = 0; i < Hidden; ++i)
        w[i * k + i % k] = encodeB(1.f);
    Matmul mm{};
    mm.imma = true;
    mm.transient = work.ptr;
    mm.scratch = work.ptr + (4 << 20);
    int mode = -1;
    for (int m : {128, Hidden, Hidden, 128}) {
        MatrixView mat{w.ptr, nullptr, m, k};
        GPU(cudaMemset(out.ptr, 0, n * pitch * sizeof(B)));
        require(mm.gemm({mat, x.ptr, out.ptr, pitch}, n, true, &mode), "Expected IMMA projection");
        require(mode == (m == Hidden), "Incorrect IMMA scale layout");
        GPU(cudaDeviceSynchronize());
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < pitch; ++j)
                require(readB(out[i * pitch + j]) == (j < m ? readB(x[i * k + j % k]) : 0.f),
                        "IMMA activation reuse or output stride mismatch");
    }
}

__global__ void windowReference(MatrixView w, const B *x, float *out) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    float v = dotRow<true>(w, x + blockIdx.y * (64 * 256), row);
    if (threadIdx.x % 32 == 0)
        out[blockIdx.y * Hidden + row] = v;
}
void checkWindowOutputRows() {
    constexpr int k = 4096, pitch = 64 * 256, rows = 8;
    Buffer<Byte> w(Hidden * k);
    Buffer<B> scale(Hidden * k / 16384), x(rows * pitch);
    Buffer<float> y(rows * Hidden), ref(rows * Hidden);
    std::mt19937 g(619);
    for (int i = 0; i < Hidden * k; ++i)
        w[i] = Byte(g() & 0xfe);
    for (int i = 0; i < Hidden * k / 16384; ++i)
        scale[i] = encodeB(.003f * (1 + g() % 6));
    for (int i = 0; i < rows * pitch; ++i)
        x[i] = encodeB((int(g() % 2001) - 1000) * .001f);
    MatrixView m{w.ptr, scale.ptr, Hidden, k};
    windowReference<<<dim3(Hidden / 4, rows), 128>>>(m, x.ptr, ref.ptr);
    GPU(cudaDeviceSynchronize());
    for (int n : {4, 6, 7, 8}) {
        std::fill_n(y.ptr, rows * Hidden, -1e10f);
        projectWindowRows(nullptr, m, x.ptr, y.ptr, n);
        GPU(cudaDeviceSynchronize());
        for (int i = 0; i < rows * Hidden; ++i)
            require(y[i] == (i < n * Hidden ? ref[i] : -1e10f), "Window projection mismatch");
    }
}
void checkDraftCorrection() {
    Buffer<B> codes(Vocab * 32), scale(Vocab), x(128);
    Buffer<float> logits(Vocab);
    Buffer<DraftCandidate> best(Vocab / 128);
    std::mt19937 gen(711);
    for (int i = 0; i < Vocab * 32; ++i)
        codes[i] = B(gen());
    for (int i = 0; i < Vocab; ++i) {
        scale[i] = encodeB((1 + gen() % 17) * .001f);
        logits[i] = float(int(gen() % 11) - 5) * .01f;
    }
    for (int i = 0; i < 128; ++i)
        x[i] = encodeB((int(gen() % 2001) - 1000) * .001f);
    MatrixView proj{codes.ptr, scale.ptr, Vocab, 128};
    // Omit the separate confidence CTA in both grids.
    scoreDraft<<<Vocab / 128, 256>>>(proj, x.ptr, logits.ptr, best.ptr, nullptr, nullptr, nullptr, nullptr);
    correctLogits<true><<<Vocab / 8, 256>>>(proj, x.ptr, logits.ptr, nullptr, nullptr, nullptr, nullptr);
    GPU(cudaDeviceSynchronize());
    for (int i = 0; i < Vocab; i += 128) {
        float *top = std::max_element(logits.ptr + i, logits.ptr + i + 128);
        require(best[i / 128].id == top - logits.ptr && best[i / 128].logit == *top,
                "DFly corrected candidate mismatch");
    }
}
void checkDraftProjection() {
    if (!turingAttention(0))
        return;
    constexpr int rows = 256, k = 1536;
    Buffer<Byte> w(rows * k);
    Buffer<B> scale(rows * k / 16384), x(k * 7), ref(rows * 7), y(rows * 7), scratch(16 * k);
    std::mt19937 g(94);
    for (int i = 0; i < rows * k; ++i)
        w[i] = Byte((g() & 128) | (g() % 113)); // finite E4M3, both signs
    for (int i = 0; i < rows * k / 16384; ++i)
        scale[i] = encodeB(.003f * (1 + g() % 6));
    for (int i = 0; i < k * 7; ++i)
        x[i] = encodeB(.001f * (int(g() % 2020) - 1010));
    Matmul mm{nullptr, nullptr, scratch.ptr};
    mm.imma = mm.verify = true;
    MatrixView weight{w.ptr, scale.ptr, rows, k};
    for (int n : {5, 6, 7}) {
        mm.run(n, {weight, x.ptr, ref.ptr});
        draftProject(mm, n, {weight, x.ptr, y.ptr});
        GPU(cudaDeviceSynchronize());
        double err = 0, energy = 0;
        for (int j = 0; j < rows * n; ++j) {
            double v = readB(ref[j]), diff = readB(y[j]) - v;
            err += diff * diff;
            energy += v * v;
        }
        require(std::sqrt(err / energy) < .001, "Draft FP8 projection mismatch");
    }
}

// Compare against a separately expanded BF16 provider, including a
// partially accepted tail, sparse selection, hot-ring wrap and rewind.
void checkDraftAttention() {
    constexpr int cap = 2112, hot = 512, entry = 32 * 448, row = 32 * 256;
    Buffer<B> source((cap + 7) * 512), live(hot * 512), pe(cap * 64), kva(7 * 576), q(7 * row), gate(7 * row);
    Buffer<B> w(entry * 512), expanded((cap + 8) * entry), suffix(7 * entry), refPe(cap * 64);
    Buffer<B> expected(7 * row), actual(7 * row), refQ(7 * row), scratch(5 << 20);
    Buffer<float> sink(32);
    Buffer<int> positions(3), selected(8 * 512), chosen(8 * 512);
    std::mt19937 rng(554);
    auto fill = [&](B *p, int count, float scale = 1.f) {
        for (int i = 0; i < count; ++i)
            p[i] = encodeB((int(rng() % 1025) - 512) * scale / 512.f);
    };
    fill(source.ptr, (cap + 7) * 512);
    fill(pe.ptr, cap * 64);
    fill(q.ptr, 7 * row);
    fill(gate.ptr, 7 * row);
    fill(kva.ptr, 7 * 576);
    fill(w.ptr, entry * 512, .08f);
    std::fill_n(sink.ptr, 32, -1.f);
    cublasHandle_t handle;
    GPU(cublasCreate(&handle));
    Matmul mm{nullptr, handle, scratch.ptr};
    mm.configure(0, false, false);
    mm.imma = turingAttention(0);
    Attn a{};
    a.kvb = {w.ptr, nullptr, entry, 512};
    a.sink = sink.ptr;
    mm.gemm({a.kvb, source.ptr, expanded.ptr}, cap);
    mm.run(7, {a.kvb, source.ptr + cap * 512, suffix.ptr});
    Cache ref{expanded.ptr, refPe.ptr, nullptr, nullptr, cap, cap, nullptr};
    Cache future = ref;
    future.kv += cap * entry;
    future.hot = 8;
    int *base = positions.ptr + 2;
    GPU(cudaDeviceSynchronize());
    double worst = 0;
    for (int used : {17, 511, 2047, 2048, 2049, 2052, 2055, 2081, 2050}) {
        base[0] = used;
        base[-1] = used + 2;
        Cache history{live.ptr, pe.ptr, nullptr, nullptr, cap, hot, source.ptr};
        history.units = LatentBF16;
        for (int i = std::max(0, base[-1] - hot); i < base[-1]; ++i)
            std::copy_n(source.ptr + i * 512, 512, live.ptr + (i % hot) * 512);
        for (int j = 0; j < 8; ++j)
            for (int i = 0; i < 512; ++i)
                chosen[j * 512 + i] = i == 511 ? (used - 6 + j) / 4 : (i * 37) % 511;
        base[0] -= 6;
        rememberSelection<<<8, 256>>>(base, selected.ptr, chosen.ptr, 8);
        GPU(cudaDeviceSynchronize());
        base[0] = used;
        if (used > 2048)
            require(std::equal(chosen.ptr + 5 * 512, chosen.ptr + 6 * 512,
                               selected.ptr + ((used - 1) % 8) * 512), "Wrong draft rollback row");
        for (int n : {1, 2, 3, 4, 5, 6, 7}) {
            std::copy_n(pe.ptr, cap * 64, refPe.ptr);
            std::copy_n(q.ptr, n * row, refQ.ptr);
            packKV<<<dim3(32, n), 64>>>(future, suffix.ptr, kva.ptr, refQ.ptr, base, 32);
            attend<32, true>
                <<<dim3(32, n), 256>>>(base, ref, refQ.ptr, gate.ptr, sink.ptr, selected.ptr, expected.ptr);
            GPU(cudaMemcpy(refQ.ptr, q.ptr, n * row * sizeof(B), cudaMemcpyDefault));
            attendDraft(mm, base, history, a, selected.ptr, source.ptr + cap * 512, kva.ptr, refQ.ptr,
                        gate.ptr, actual.ptr, n);
            GPU(cudaDeviceSynchronize());
            double err = 0, energy = 0;
            for (int i = 0; i < n * row; ++i) {
                double value = readB(expected[i]), diff = value - readB(actual[i]);
                err += diff * diff;
                energy += value * value;
            }
            double rel = std::sqrt(err / energy);
            require(rel < .012, "Draft latent mismatch against expanded BF16");
            worst = std::max(worst, rel);
        }
    }
    GPU(cublasDestroy(handle));
    std::printf("Draft MLA vs expanded worst_rel_l2=%.8f\n", worst);
}

// A rejected four-row tail has already spilled five rows. Rewriting it
// must preserve those rows, including the partial last four-token page.
void checkLatentSpill() {
    constexpr int hot = 8, high = 13, used = 9, stride = LatentFP8;
    Buffer<B> ring(hot * stride), cold((high - hot) * stride), staged(8 * stride);
    Buffer<B> pe(high * 64), rows((used + 1) * 512), rope((used + 1) * 64), next(512), kva(576), q(32 * 256);
    Buffer<int> map(2), pages(2), count(1), pos(3);
    int *base = pos.ptr + 2;
    Cache c{ring.ptr, pe.ptr, nullptr, nullptr, high, hot, cold.ptr};
    c.units = stride;
    for (int i = 0; i < hot; ++i) {
        std::fill_n(reinterpret_cast<Byte *>(ring.ptr + i * stride), 512, Byte(0x38)); // E4M3 1
        std::fill_n(ring.ptr + i * stride + 256, 16, encodeB(i + 1));
    }
    base[-2] = hot;
    base[-1] = high;
    base[0] = hot;
    spill<<<dim3(1, high - hot), 256>>>(c, base);
    GPU(cudaDeviceSynchronize());
    for (int i = hot; i < high; ++i)
        std::fill_n(ring.ptr + (i % hot) * stride + 256, 16, encodeB(i + 1));
    base[-2] = high;
    base[0] = used;
    spill<<<dim3(1, high - used), 256>>>(c, base);
    GPU(cudaDeviceSynchronize());
    pages[0] = 1;
    pages[1] = 0;
    map[0] = 1;
    map[1] = 0;
    count[0] = 2;
    std::fill_n(pe.ptr, high * 64, encodeB(3));
    std::fill_n(next.ptr, 512, encodeB(17));
    std::fill_n(kva.ptr, 576, B(0));
    std::fill_n(q.ptr, 32 * 256, B(0));
    gatherPages<<<8, 256>>>(base, c, 2, pages.ptr, count.ptr, staged.ptr);
    for (bool remap : {false, true}) {
        if (remap) {
            c.staged = staged.ptr;
            c.remap = map.ptr;
        }
        draftRows<<<used + 1, 64>>>(c, base, nullptr, next.ptr, kva.ptr, q.ptr, rows.ptr, rope.ptr, 1);
        GPU(cudaDeviceSynchronize());
        for (int i = 0; i <= used; ++i) {
            B value = encodeB(i == used ? 17 : i + 1);
            for (int j = 0; j < 512; ++j)
                require(rows[i * 512 + j] == value, "FP8 draft history changed on rewind");
            if (i < used)
                for (int j = 0; j < 64; ++j)
                    require(rope[i * 64 + j] == encodeB(3), "Draft rotary key changed");
        }
    }
}

__global__ void roundtrip(const B *src, B *tmp, B *decoded, int units) {
    int t = threadIdx.x;
    if (t < 56)
        quantStore(tmp, units, t, vec(src + t * 8));
    __syncthreads();
    if (t < 56)
        reinterpret_cast<Vec *>(decoded)[t] = quantLoad(tmp, units, t);
}
void checkKV() {
    Buffer<B> src(448), tmp(448), out(448);
    std::mt19937 rng(12);
    for (int k = 0; k < 448; ++k)
        src[k] = encodeB(k < 32 ? 0.f : (int(rng() % 2049) - 1024) / 128.f);
    for (int bits : {4, 8}) {
        roundtrip<<<1, 64>>>(src.ptr, tmp.ptr, out.ptr, kvUnits(bits));
        GPU(cudaDeviceSynchronize());
        double err = 0, ref = 0;
        for (int i = 0; i < 448; ++i) {
            float x = readB(src[i]), y = readB(out[i]);
            if (i < 32)
                require(y == 0, "Quantized zero block changed");
            err += (x - y) * (x - y);
            ref += x * x;
        }
        std::printf("FP%d KV rel_l2=%.8f\n", bits, std::sqrt(err / ref));
        require(std::sqrt(err / ref) < (bits == 8 ? 0.04 : 0.13), "KV roundtrip error too large");
    }
}
__global__ void publishTestGroup(int start, Index ix, Cache c, const B *keys) {
    publishIndexKeys(start + blockIdx.y, ix, c, keys);
}
void checkIndexRing() {
    constexpr int n = 32, chunk = 9, rows = Cache::poolRows(chunk);
    static_assert(rows == 12);
    Buffer<B> input(n * 128), gamma(128), full(n * 128), ring(rows * 128);
    Buffer<B> actual(n / 4 * 128), ref(n / 4 * 128);
    Buffer<float> matrix(128 * 128), ape(4 * 128), norm(128);
    Buffer<int> pos(1);
    std::mt19937 rng(92);
    for (int i = 0; i < n * 128; ++i)
        input[i] = encodeB((int(rng() % 257) - 128) / 256.f);
    for (int i = 0; i < 128 * 128; ++i)
        matrix[i] = (int(rng() % 257) - 128) / 1024.f;
    std::fill_n(gamma.ptr, 128, encodeB(1));
    std::fill_n(ape.ptr, 4 * 128, 0.f);
    std::fill_n(norm.ptr, 128, 1.f);
    Index ix{{}, {}, {}, gamma.ptr, ape.ptr, matrix.ptr, matrix.ptr, norm.ptr};
    auto run = [&](Cache c, int start, int count) {
        pos[0] = start;
        indexNormalize<<<dim3(1, count), 128>>>(pos.ptr, ix, input.ptr + start * 128, nullptr, c);
        poolKeys<<<count, 128>>>(pos.ptr, ix, c);
        GPU(cudaDeviceSynchronize());
    };
    Cache c{};
    c.tokens = full.ptr;
    c.tokenRows = n;
    c.groups = ref.ptr;
    run(c, 0, n);
    c.tokens = ring.ptr;
    c.tokenRows = rows;
    c.groups = actual.ptr;
    run(c, 0, 3);
    run(c, 3, chunk);
    run(c, 12, 4);
    run(c, 16, 8);
    // Rewind a whole chunk to position 15, which still needs keys 12..14.
    run(c, 15, chunk);
    run(c, 24, 8);
    require(std::equal(ref.ptr, ref.ptr + n / 4 * 128, actual.ptr), "Index ring lost a partial group");
    std::fill_n(actual.ptr, n / 4 * 128, encodeB(0));
    std::fill_n(ring.ptr, rows * 128, encodeB(0));
    auto publish = [&](int start, int count) {
        publishTestGroup<<<dim3(1, count), 128>>>(start, ix, c, input.ptr + start * 128);
        GPU(cudaDeviceSynchronize());
    };
    publish(0, 3);
    publish(3, 8);
    publish(11, 5);
    publish(16, 7);
    publish(15, 8);
    publish(23, 1);
    publish(24, 8);
    require(std::equal(ref.ptr, ref.ptr + n / 4 * 128, actual.ptr), "Fused index update changed a group");
}
void checkWindowInput() {
    constexpr int tail = Hidden + 1024 + 512, words = tail + 576;
    constexpr int rows = MaxVerifyRows;
    Buffer<B> w(1600 * Hidden), x(rows * Hidden), normWeights(1536);
    Buffer<B> q(rows * 1024), raw(rows * 576), k(rows * 512), pe(64), packet(rows * words);
    Buffer<B> refQ(rows * 1024), refRaw(rows * 576), refK(rows * 512), refPe(64);
    Buffer<unsigned> counts(2 * rows);
    Buffer<int> pos(1);
    std::mt19937 rng(420);
    auto fill = [&](B *p, int n) {
        for (int i = 0; i < n; ++i)
            p[i] = encodeB((int(rng() % 257) - 128) / 256.f);
    };
    fill(w.ptr, 1600 * Hidden);
    fill(normWeights.ptr, 1536);
    Attn a{};
    a.qa = {w.ptr, nullptr, 1024, Hidden};
    a.kva = {w.ptr + 1024 * Hidden, nullptr, 576, Hidden};
    a.qnorm = normWeights.ptr;
    a.knorm = normWeights.ptr + 1024;
    Cache c{}, ref{};
    c.capacity = ref.capacity = 1;
    c.pe = pe.ptr;
    ref.pe = refPe.ptr;
    AttentionPeers peers{};
    peers.rows.dst[0] = packet.ptr;
    peers.hidden = x.ptr;
    std::fill_n(counts.ptr, 2 * rows, 0);
    Matmul mm{nullptr, nullptr, nullptr, true};
    for (int start : {0, 512, 2049}) {
        pos[0] = start;
        fill(x.ptr, Hidden);
        mm.run(1, {a.qa, x.ptr, refQ.ptr}, {a.kva, x.ptr, refRaw.ptr});
        latentNormalize<<<2, 256>>>(pos.ptr, ref, a, refQ.ptr, refRaw.ptr, refK.ptr, 64);
        latentNormalize<true, true><<<AttentionPeers::Blocks + AttentionPeers::Extra, 256>>>(
            pos.ptr, c, a, q.ptr, raw.ptr, k.ptr, 64, peers, counts.ptr);
        GPU(cudaDeviceSynchronize());
        require(!counts[0] && !counts[1], "Window input counters did not reset");
        require(std::equal(refQ.ptr, refQ.ptr + 1024, q.ptr) && std::equal(refK.ptr, refK.ptr + 512, k.ptr) &&
                    std::equal(refPe.ptr, refPe.ptr + 64, pe.ptr), "Fused window normalization changed");
        require(std::equal(x.ptr, x.ptr + Hidden, packet.ptr) &&
                    std::equal(refQ.ptr, refQ.ptr + 1024, packet.ptr + Hidden) &&
                    std::equal(refK.ptr, refK.ptr + 512, packet.ptr + Hidden + 1024) &&
                    std::equal(refRaw.ptr + 512, refRaw.ptr + 576, packet.ptr + tail + 512),
                "Window peer input or positional key changed");
    }
    for (int n : {8, 2, 7, 3, 6, 4, 5}) {
        fill(x.ptr, n * Hidden);
        mm.run(n, {a.qa, x.ptr, refQ.ptr}, {a.kva, x.ptr, refRaw.ptr});
        normQK<<<dim3(n, 2), 256>>>(a, refQ.ptr, refRaw.ptr, refK.ptr);
        latentNormalize<true, true><<<dim3(AttentionPeers::Blocks + AttentionPeers::Extra, n), 256>>>(
            pos.ptr, c, a, q.ptr, raw.ptr, k.ptr, 64, peers, counts.ptr);
        GPU(cudaDeviceSynchronize());
        require(std::all_of(counts.ptr, counts.ptr + 2 * rows, [](unsigned v) { return !v; }),
                "Window tile count leaked across verification rows");
        require(std::equal(refQ.ptr, refQ.ptr + n * 1024, q.ptr) && std::equal(refK.ptr, refK.ptr + n * 512, k.ptr),
                "Verification changed a normalized input");
        require(std::equal(x.ptr, x.ptr + n * Hidden, packet.ptr) &&
                    std::equal(refQ.ptr, refQ.ptr + n * 1024, packet.ptr + n * Hidden) &&
                    std::equal(refK.ptr, refK.ptr + n * 512, packet.ptr + n * (Hidden + 1024)),
                "Verification peer inputs changed");
        for (int r = 0; r < n; ++r) {
            auto src = refRaw.ptr + r * 576 + 512;
            require(std::equal(src, src + 64, packet.ptr + n * tail + r * 576 + 512),
                    "Verification peer positional key changed");
        }
    }
}
// Force early, interleaved, and late consumer arrivals without relying
// on which order the GPU happens to schedule the projection CTAs.
__global__ void checkHandoff(unsigned *counter, unsigned *visits) {
    for (int early : {16, 5, 0}) {
        for (int i = 0; i < 48; ++i) {
            bool producer = i >= early && i < early + 32;
            auto jobs = handoff(*counter, producer, 32, 16);
            if (threadIdx.x == 0)
                for (int j = jobs.first; j < jobs.end; ++j)
                    ++visits[j];
        }
        visits += 16;
    }
}
__global__ void rotateTestQuery(const int *base, B *index) {
    int t = threadIdx.x;
    B *x = index + blockIdx.x * 128 + 64;
    B v = rope(x, t, *base + blockIdx.x, 1e7f);
    __syncthreads();
    x[t] = v;
}
void checkWindowProjection() {
    // Compare the fused write with projection + packKV across a wrap.
    // Advance by just one row after each round to overwrite rejected tails.
    constexpr int heads = 2, width = heads * 256, entry = heads * 448, cap = 11;
    constexpr int rows = MaxVerifyRows;
    Buffer<Byte> weights(width * (1024 + Hidden));
    Buffer<B> scale(width * (1024 + Hidden) / (128 * 128)), wk(entry * 512);
    Buffer<B> x(rows * Hidden), qa(rows * 1024), key(rows * 512), kva(rows * 576);
    Buffer<B> q(rows * width), gate(rows * width), refQ(rows * width), refGate(rows * width);
    Buffer<B> latent(rows * width * 2), index(rows * 128), refIndex(rows * 128);
    Buffer<B> rotary(rows * 32 * 256), absorbed(rows * 32 * 512);
    Buffer<StripeFlags> flags(1);
    GPU(cudaMemset(flags.ptr, 0, sizeof(StripeFlags)));
    Buffer<unsigned> visits(3 * 16);
    GPU(cudaMemset(visits.ptr, 0, 3 * 16 * sizeof(unsigned)));
    checkHandoff<<<1, 256>>>(flags.ptr->absorb, visits.ptr);
    GPU(cudaDeviceSynchronize());
    require(!flags[0].absorb[0] && std::all_of(visits.ptr, visits.ptr + 3 * 16, [](unsigned v) { return v == 1; }),
            "Tile handoff lost or repeated a consumer");
    StripeBarrier ready{};
    ready.link.inbox[0] = flags.ptr;
    ready.blocks = 2;
    Buffer<B> expanded(rows * entry), kv(cap * entry), pe(cap * 64), refKV(cap * entry), refPE(cap * 64);
    Buffer<int> base(1);
    std::mt19937 rng(616);
    for (int i = 0; i < width * (1024 + Hidden); ++i)
        weights[i] = Byte(rng() % 127 + (rng() & 128));
    for (int i = 0; i < width * (1024 + Hidden) / (128 * 128); ++i)
        scale[i] = encodeB((1 + rng() % 500) / 16384.f);
    auto fill = [&](B *p, int size) {
        for (int i = 0; i < size; ++i)
            p[i] = encodeB((int(rng() % 1024) - 512) / 1024.f);
    };
    fill(wk.ptr, entry * 512);
    fill(kv.ptr, cap * entry);
    fill(pe.ptr, cap * 64);
    std::copy_n(kv.ptr, cap * entry, refKV.ptr);
    std::copy_n(pe.ptr, cap * 64, refPE.ptr);
    Cache c{kv.ptr, pe.ptr, nullptr, nullptr, cap, cap, nullptr};
    Cache ref{refKV.ptr, refPE.ptr, nullptr, nullptr, cap, cap, nullptr};
    MatrixView qb{weights.ptr, scale.ptr, width, 1024};
    MatrixView g{weights.ptr + width * 1024, scale.ptr + width * 1024 / (128 * 128), width, Hidden};
    MatrixView kb{wk.ptr, nullptr, entry, 512};
    MatrixView ib{wk.ptr, nullptr, 128, 1024};
    Matmul mm{nullptr, nullptr, nullptr, true};
    base[0] = cap * 97 - 3;
    for (int n : {8, 2, 7, 3, 6, 4, 5, 1}) {
        fill(x.ptr, n * Hidden);
        fill(qa.ptr, n * 1024);
        fill(key.ptr, n * 512);
        fill(kva.ptr, n * 576);
        mm.run(n, {qb, qa.ptr, refQ.ptr}, {g, x.ptr, refGate.ptr}, {kb, key.ptr, expanded.ptr},
               {ib, qa.ptr, refIndex.ptr});
        projectLatent(nullptr, n, {qb, qa.ptr, latent.ptr, 2 * width}, {g, x.ptr, gate.ptr},
                      {{}, 0, 0, 2});
        GPU(cudaDeviceSynchronize());
        for (int j = 0; j < n; ++j)
            require(std::equal(refQ.ptr + j * width, refQ.ptr + (j + 1) * width, latent.ptr + j * 2 * width),
                    "Latent query changed");
        require(std::equal(refGate.ptr, refGate.ptr + n * width, gate.ptr), "Latent gate changed");
        GPU(cudaMemset(absorbed.ptr, 0xff, rows * 32 * 512 * sizeof(B)));
        GPU(cudaMemset(rotary.ptr, 0xff, rows * 32 * 256 * sizeof(B)));
        rotateTestQuery<<<n, 64>>>(base.ptr, refIndex.ptr);
        projectLatent(nullptr, n, {qb, qa.ptr, latent.ptr, 2 * width}, {g, x.ptr, gate.ptr},
                      ready, {ib, qa.ptr, index.ptr}, {kb, rotary.ptr, absorbed.ptr, base.ptr});
        GPU(cudaDeviceSynchronize());
        require(std::equal(refIndex.ptr, refIndex.ptr + n * 128, index.ptr), "Index query changed");
        for (int h = 0; h < heads; ++h) {
            require(!flags[0].absorb[h], "Absorption counter did not reset");
            for (int r = 0; r < n; ++r) {
                auto src = refQ.ptr + r * width + h * 256;
                auto dst = rotary.ptr + (r * 32 + h) * 256;
                require(dst[191] == 0xffff && std::equal(src + 192, src + 256, dst + 192),
                        "Absorption changed rotary columns");
                for (int col = 0; col < 512; ++col) {
                    float v = 0;
                    for (int j = 0; j < 192; ++j)
                        v = std::fma(readB(wk[(h * 448 + j) * 512 + col]), readB(src[j]), v);
                    require(absorbed[(r * 32 + h) * 512 + col] == encodeB(v), "Absorbed query changed");
                }
                require(absorbed[(r * 32 + heads) * 512] == 0xffff, "Absorption crossed its head stripe");
            }
        }
        packKV<<<dim3(heads, n), 64>>>(ref, expanded.ptr, kva.ptr, refQ.ptr, base.ptr, heads, 0, true);
        projectWindow(nullptr, n, c, base.ptr, kva.ptr, {qb, qa.ptr, q.ptr}, {g, x.ptr, gate.ptr}, kb, key.ptr);
        GPU(cudaDeviceSynchronize());
        require(std::equal(refQ.ptr, refQ.ptr + n * width, q.ptr), "Window query changed");
        require(std::equal(refGate.ptr, refGate.ptr + n * width, gate.ptr), "Window gate changed");
        require(std::equal(refKV.ptr, refKV.ptr + cap * entry, kv.ptr), "Window KV ring changed");
        require(std::equal(refPE.ptr, refPE.ptr + cap * 64, pe.ptr), "Window rotary keys changed");
        ++base[0];
    }
}
void checkSlidingRing() {
    constexpr int first = 513, n = 1037, heads = 64, cap = first + n, ring = 1024;
    constexpr int width = heads * 256, entry = heads * 448;
    Buffer<int> base(3);
    base[0] = first;
    base[1] = cap;
    base[2] = first;
    Buffer<B> keys(n * entry), latent(n * 576), q(n * width), rotated(n * width), gate(n * width);
    Buffer<B> kv(cap * entry), pe(cap * 64), small(ring * entry), smallPe(ring * 64);
    Buffer<B> ref(n * width), actual(n * width);
    Buffer<float> sinks(heads);
    for (int i = 0; i < heads; i++)
        sinks[i] = 0;
    auto init = [](B *p, int len) {
        for (int i = 0; i < len; i++)
            p[i] = encodeB((int((unsigned(i) * 1664525u + 1013904223u) >> 22) - 512) / 450.f);
    };
    init(keys.ptr, n * entry);
    init(latent.ptr, n * 576);
    init(q.ptr, n * width);
    init(gate.ptr, n * width);
    init(kv.ptr, first * entry);
    init(pe.ptr, first * 64);
    std::copy_n(kv.ptr, first * entry, small.ptr);
    std::copy_n(pe.ptr, first * 64, smallPe.ptr);
    std::copy_n(q.ptr, n * width, rotated.ptr);
    Cache full{kv.ptr, pe.ptr, nullptr, nullptr, cap, cap, nullptr};
    Cache compact{small.ptr, smallPe.ptr, nullptr, nullptr, ring, ring, nullptr};
    auto step = [&](Cache c, int offset, int count, B *query, B *out) {
        packKV<<<dim3(heads, count), 64>>>(c, keys.ptr + offset * entry, latent.ptr + offset * 576,
                                           query + offset * width, base.ptr + 2, heads, offset);
        tiledAttention<64, 528><<<dim3(heads, (count + 15) / 16), 256>>>(
            base.ptr + 2, c, query + offset * width, gate.ptr + offset * width, sinks.ptr, count,
            out + offset * width, nullptr, offset);
    };
    step(full, 0, n, q.ptr, ref.ptr);
    for (int off = 0; off < n; off += 512)
        step(compact, off, std::min(n - off, 512), rotated.ptr, actual.ptr);
    GPU(cudaDeviceSynchronize());
    require(std::equal(ref.ptr, ref.ptr + n * width, actual.ptr), "Sliding ring wrap changed attention");
    Buffer<B> newPe(n * 64);
    std::copy_n(kv.ptr, first * entry, small.ptr);
    std::copy_n(pe.ptr, first * 64, smallPe.ptr);
    init(rotated.ptr, n * width);
    rotateSliding<<<dim3(16, n), 256>>>(compact, base.ptr + 2, rotated.ptr, latent.ptr, newPe.ptr);
    int device;
    GPU(cudaGetDevice(&device));
    if (turingAttention(device)) {
        Buffer<B> work(n * Routes * Width);
        // One head outside the exact half range must use the original
        // computation while the other heads can still use Tensor Cores.
        rotated[(575 * heads + 7) * 256] = encodeB(128.f);
        tiledAttention<64, 528, true><<<dim3(heads, (n + 15) / 16), 256>>>(
            base.ptr + 2, compact, rotated.ptr, gate.ptr, sinks.ptr, n, actual.ptr, nullptr, 0, keys.ptr,
            newPe.ptr);
        Buffer<B> packed(n * width);
        slidingTiles(nullptr, compact, base.ptr + 2, n, rotated.ptr, keys.ptr, newPe.ptr, gate.ptr, sinks.ptr,
                     packed.ptr, false, work.ptr);
        GPU(cudaDeviceSynchronize());
        double err = 0, norm = 0;
        for (int i = 0; i < n * width; ++i) {
            if ((i / 256) % heads == 7)
                require(packed[i] == actual[i], "Sliding wide head must use original operands");
            double x = readB(actual[i]), d = x - readB(packed[i]);
            err += d * d;
            norm += x * x;
        }
        std::printf("Packed sliding relative L2 %.8g\n", std::sqrt(err / norm));
        require(std::sqrt(err / norm) < 0.002, "Packed sliding mismatch");
        init(rotated.ptr, n * width);
        rotateSliding<<<dim3(16, n), 256>>>(compact, base.ptr + 2, rotated.ptr, latent.ptr, newPe.ptr);
    }
    if (prepareSliding(device)) {
        slidingTiles(nullptr, compact, base.ptr + 2, n, rotated.ptr, keys.ptr, newPe.ptr, gate.ptr, sinks.ptr,
                     actual.ptr, true);
        GPU(cudaDeviceSynchronize());
        require(std::equal(ref.ptr, ref.ptr + n * width, actual.ptr), "Paired sliding output changed");
    }
    tiledAttention<64, 528, true><<<dim3(heads, (n + 15) / 16), 256>>>(base.ptr + 2, compact, rotated.ptr,
                                                                       gate.ptr, sinks.ptr, n, actual.ptr,
                                                                       nullptr, 0, keys.ptr, newPe.ptr);
    commitSliding<<<dim3(14, ring), 256>>>(compact, base.ptr + 2, keys.ptr, newPe.ptr, n);
    GPU(cudaDeviceSynchronize());
    require(std::equal(ref.ptr, ref.ptr + n * width, actual.ptr), "Direct sliding output changed");
    auto checkRing = [&](auto count) {
        constexpr int parts = decltype(count)::value;
        // Reassemble the local rings into the full output on one GPU. This
        // also exercises the last partial tile and a wrap after the first chunk.
        constexpr int local = 64 / parts, cols = local * 256, per = local * 448;
        Buffer<B> partQ(n * cols), partGate(n * cols), partKV(n * per), history(ring * per);
        Buffer<B> historyPe(ring * 64);
        Cache shard{history.ptr, historyPe.ptr, nullptr, nullptr, ring, ring, nullptr};
        std::fill_n(actual.ptr, n * width, B{});
        bool pair = prepareSliding<local>(device);
        for (int rank = 0; rank < parts; ++rank) {
            auto split = [&](B *dst, const B *src, int rows, int stride) {
                for (int i = 0; i < rows; ++i)
                    std::copy_n(src + (parts * i + rank) * stride, stride, dst + i * stride);
            };
            split(partQ.ptr, rotated.ptr, n, cols);
            split(partGate.ptr, gate.ptr, n, cols);
            split(partKV.ptr, keys.ptr, n, per);
            split(history.ptr, kv.ptr, first, per);
            std::copy_n(pe.ptr, first * 64, historyPe.ptr);
            slidingTiles<local>(nullptr, shard, base.ptr + 2, n, partQ.ptr, partKV.ptr, newPe.ptr, partGate.ptr,
                                sinks.ptr + rank * local, actual.ptr + rank * cols, pair);
            commitSliding<<<dim3(per / (8 * 128), ring), 128>>>(shard, base.ptr + 2, partKV.ptr, newPe.ptr, n);
            GPU(cudaDeviceSynchronize());
            for (int row = cap - ring; row < cap; ++row) {
                auto src = kv.ptr + row * entry + rank * per;
                require(std::equal(src, src + per, history.ptr + row % ring * per), "TP sliding ring changed");
            }
        }
        require(std::equal(ref.ptr, ref.ptr + n * width, actual.ptr), "TP sliding prefill changed");
    };
    checkRing(std::integral_constant<int, 2>{});
    checkRing(std::integral_constant<int, 4>{});
    for (int row = cap - ring; row < cap; ++row) {
        require(std::equal(kv.ptr + row * entry, kv.ptr + (row + 1) * entry, small.ptr + row % ring * entry),
                "Direct sliding KV changed");
        require(std::equal(pe.ptr + row * 64, pe.ptr + (row + 1) * 64, smallPe.ptr + row % ring * 64),
                "Direct sliding RoPE changed");
    }
}
template <int Heads, int Length> void checkAttention(int first) {
    constexpr int n = 37;
    int cap = Heads == 64 ? 512 + n : first + n;
    int total = Heads * 256 * n;
    Buffer<B> q(total), gate(total), a(total), z(total), kv(cap * Heads * 448), pe(cap * 64);
    Buffer<float> sink(Heads), work(48 * Heads * Length);
    Buffer<int> base(3);
    base[0] = first;
    base[1] = first + n;
    base[2] = first;
    std::mt19937 gen(123);
    auto init = [&](Buffer<B> &v, int size) {
        for (int i = 0; i < size; ++i)
            v[i] = encodeB((int(gen() % 999) - 499) / 350.f);
    };
    init(q, total);
    init(gate, total);
    init(kv, cap * Heads * 448);
    init(pe, cap * 64);
    for (int i = 0; i < Heads; ++i)
        sink[i] = 2.f;
    Cache c{kv.ptr, pe.ptr, nullptr, nullptr, cap, cap, nullptr};
    if constexpr (Heads == 32) {
        if (first + n > 2048) {
            Buffer<int> choices(n * 512);
            for (int t = 0; t < n; ++t) {
                int own = (first + t) / 4;
                for (int j = 0; j < 511; ++j)
                    choices[t * 512 + j] = own - 1 - j;
                choices[t * 512 + 511] = own;
            }
            attend<32><<<dim3(32, n), 256>>>(base.ptr + 2, c, q.ptr, gate.ptr, sink.ptr, choices.ptr, a.ptr);
            attend<32, false, false, 8, true>
                <<<dim3(n, 32), 256>>>(base.ptr + 2, c, q.ptr, gate.ptr, sink.ptr, choices.ptr, z.ptr);
            GPU(cudaDeviceSynchronize());
            require(std::equal(a.ptr, a.ptr + total, z.ptr), "Resident sparse prefill changed output");
            return;
        }
    }
    attend<Heads><<<dim3(Heads, n), 256>>>(base.ptr + 2, c, q.ptr, gate.ptr, sink.ptr, nullptr, a.ptr);
    attend<Heads, false, false, 32>
        <<<dim3(Heads, n), 1024>>>(base.ptr + 2, c, q.ptr, gate.ptr, sink.ptr, nullptr, z.ptr);
    GPU(cudaDeviceSynchronize());
    require(std::equal(a.ptr, a.ptr + total, z.ptr), "Parallel attention reduction mismatch");
    if constexpr (Heads == 64) {
        attendWindow<<<dim3((n + 1) / 2, Heads), 512>>>(base.ptr + 2, c, n, q.ptr, gate.ptr, sink.ptr, z.ptr);
        GPU(cudaDeviceSynchronize());
        require(std::equal(a.ptr, a.ptr + total, z.ptr), "Paired verification changed sliding attention");
        auto checkWindow = [&](auto count) {
            constexpr int parts = decltype(count)::value;
            constexpr int h = Heads / parts, cols = h * 256;
            Buffer<B> partQ(n * cols), partGate(n * cols), partKV(cap * h * 448);
            auto shard = c;
            shard.kv = partKV.ptr;
            for (int rank = 0; rank < parts; ++rank) {
                for (int i = 0; i < cap; ++i)
                    std::copy_n(kv.ptr + (parts * i + rank) * h * 448, h * 448, partKV.ptr + i * h * 448);
                for (int i = 0; i < n; ++i) {
                    std::copy_n(q.ptr + (parts * i + rank) * cols, cols, partQ.ptr + i * cols);
                    std::copy_n(gate.ptr + (parts * i + rank) * cols, cols, partGate.ptr + i * cols);
                }
                for (bool paired : {false, true}) {
                    std::fill_n(z.ptr, total, B{});
                    if (paired)
                        attendWindow<<<dim3((n + 1) / 2, h), 512>>>(base.ptr + 2, shard, n, partQ.ptr,
                                                                     partGate.ptr, sink.ptr + rank * h,
                                                                     z.ptr + rank * cols);
                    else
                        attend<h, false, false, 32, false, true><<<dim3(h, n), 1024>>>(
                            base.ptr + 2, shard, partQ.ptr, partGate.ptr, sink.ptr + rank * h, nullptr,
                            z.ptr + rank * cols);
                    GPU(cudaDeviceSynchronize());
                    for (int t = 0; t < n; ++t) {
                        auto off = (t * parts + rank) * cols;
                        require(std::equal(a.ptr + off, a.ptr + off + cols, z.ptr + off), "TP attention changed");
                    }
                }
            }
            // Two non-adjacent positions on different rings, in reverse
            // slot order. Compare both the coordinator and peer copies
            // against two independent single-row launches.
            Buffer<Placement> slots(2);
            slots[0] = {1, first, first, first + 1};
            slots[1] = {0, 17, 17, 18};
            Buffer<B> rings(2 * cap * h * 448), keys(2 * cap * 64), peer(2 * Heads * 256);
            init(rings, 2 * cap * h * 448);
            init(keys, 2 * cap * 64);
            shard.kv = rings.ptr;
            shard.pe = keys.ptr;
            Buffer<int> pos(2);
            pos[0] = first;
            pos[1] = 17;
            Buffer<B> ref(2 * Heads * 256);
            for (int t = 0; t < 2; ++t)
                attend<h, false, false, 32, false, true><<<h, 1024>>>(
                    pos.ptr + t, shard.slot(1 - t, h), partQ.ptr + t * cols, partGate.ptr + t * cols,
                    sink.ptr, nullptr, ref.ptr + t * Heads * 256);
            shard.rows = slots.ptr;
            PeerRows peers{};
            peers.dst[0] = peer.ptr;
            attend<h, false, false, 8, false, true><<<dim3(h, 2), 256>>>(
                base.ptr + 2, shard, partQ.ptr, partGate.ptr, sink.ptr, nullptr, z.ptr, peers);
            GPU(cudaDeviceSynchronize());
            for (int t = 0; t < 2; ++t) {
                int i = t * Heads * 256;
                for (auto dst : {z.ptr, peer.ptr})
                    require(std::equal(ref.ptr + i, ref.ptr + i + cols, dst + i), "TP batch slot mismatch");
            }
        };
        checkWindow(std::integral_constant<int, 2>{});
        checkWindow(std::integral_constant<int, 4>{});
    }
    tiledAttention<Heads, Length>
        <<<dim3(Heads, (n + 15) / 16), 256>>>(base.ptr + 2, c, q.ptr, gate.ptr, sink.ptr, n, z.ptr, work.ptr);
    GPU(cudaDeviceSynchronize());
    double err = 0, ref = 0;
    for (int i = 0; i < total; ++i) {
        float x = readB(a[i]), y = readB(z[i]);
        err += (x - y) * (x - y);
        ref += x * x;
    }
    std::printf("attention heads=%d first=%d rel_l2=%.8f\n", Heads, first, std::sqrt(err / ref));
    require(std::sqrt(err / ref) < 0.002, "Tiled attention mismatch");
}
} // namespace

void testAttention() {
    checkImmaReuse();
    checkWindowOutputRows();
    checkDraftCorrection();
    checkDraftProjection();
    checkDraftAttention();
    checkLatentSpill();
    checkKV();
    checkIndexRing();
    checkWindowInput();
    checkWindowProjection();
    checkSlidingRing();
    checkAttention<64, 528>(1000);
    checkAttention<32, 528>(0);
    checkAttention<32, 2048>(2011);
    checkAttention<32, 2048>(2031);
}
