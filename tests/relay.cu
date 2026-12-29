// Run with CUDA_VISIBLE_DEVICES selecting a direct pair, a disconnected
// pair or a mixed four-GPU topology. No model or peer-access override.
#include "parallel.cuh"
#include "kernel_support.cuh"

using namespace hy;
namespace {
struct Pinned {
    void *ptr = nullptr;
    template <class T> T *allocate(size_t n, bool pinned) {
        require(pinned && !ptr, "Unexpected relay allocation");
        GPU(cudaMallocHost(&ptr, n * sizeof(T)));
        return static_cast<T *>(ptr);
    }
    ~Pinned() {
        if (ptr)
            cudaFreeHost(ptr);
    }
};
__global__ void copyPanel(const B *in, int stride, int col, B *out, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = i / width, x = i % width;
    out[row * Hidden + col + x] = in[row * stride + (stride == width ? 0 : col) + x];
}
void checkRows(Stripes &tp, cudaStream_t stream, int n, bool pitched) {
    int width = Hidden / int(tp.ranks.size() + 1);
    int count = n * Hidden;
    Workspace memory;
    auto x = memory.allocate<B>(count);
    auto y = memory.allocate<B>(2 * count);
    Matmul root{};
    root.stream = stream;
    Broadcast input{x, pitched ? width : Hidden};
    if (pitched)
        input.pitch = Hidden;
    GPU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    tp.parallel(root, n, input, [&](Matmul &local, int rank, const B *src) {
        auto dst = tp.target(y + count, rank, count);
        copyPanel<<<n * width / 128, 128, 0, local.stream>>>(
            src, rank ? input.width : Hidden, rank * width, dst, width);
    });
    tp.collect(stream, y + count, n, Hidden, count);
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    GPU(cudaStreamEndCapture(stream, &graph));
    GPU(cudaGraphInstantiate(&exec, graph, 0));
    GPU(cudaGraphDestroy(graph));
    std::vector<B> inputRows(count), actual(2 * count);
    for (int pass = 1; pass <= 3; ++pass) {
        for (int i = 0; i < count; ++i)
            inputRows[i] = B(i + pass);
        GPU(cudaMemcpyAsync(x, inputRows.data(), count * sizeof(B), cudaMemcpyHostToDevice, stream));
        GPU(cudaMemsetAsync(y, 0, 2 * count * sizeof(B), stream));
        GPU(cudaGraphLaunch(exec, stream));
        GPU(cudaMemcpyAsync(actual.data(), y, 2 * count * sizeof(B), cudaMemcpyDeviceToHost, stream));
        GPU(cudaStreamSynchronize(stream));
        require(std::all_of(actual.begin(), actual.begin() + count, [](B v) { return v == 0; }),
                "Overwrote another plane");
        require(std::equal(inputRows.begin(), inputRows.end(), actual.begin() + count),
                "Missing or stale TP stripe");
    }
    GPU(cudaGraphExecDestroy(exec));
}
// The remote pair exchanges hidden halves before the Q and KV rows
// arrive. Use an odd row count so the split falls inside a token.
void checkPublished(Stripes &tp, cudaStream_t stream) {
    if (!tp.twoPairs())
        return;
    constexpr int n = 257, count = n * (Hidden + 1024 + 512);
    Workspace memory;
    auto x = memory.allocate<B>(count);
    Matmul root{stream};
    std::vector<B> input(count), actual(count);
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < count; ++i)
            input[i] = B(i * 13 + i / 65536 + pass);
        GPU(cudaMemcpyAsync(x, input.data(), count * sizeof(B), cudaMemcpyHostToDevice, stream));
        tp.publishHidden(stream, x, n);
        Broadcast rows{x, Hidden, x + n * Hidden, x + n * (Hidden + 1024)};
        tp.parallel(root, n, rows, [](Matmul &, int, const B *) {}, false, Stripes::Phase::PairReduce);
        tp.join(stream);
        GPU(cudaStreamSynchronize(stream));
        for (auto &r : tp.ranks) {
            GPU(cudaSetDevice(r->device));
            GPU(cudaMemcpy(actual.data(), r->mid, count * sizeof(B), cudaMemcpyDeviceToHost));
            require(input == actual, "Stale or missing window input");
        }
        GPU(cudaSetDevice(0));
    }
}
void checkHeads(Stripes &tp, cudaStream_t stream, int n) {
    if (!tp.exchangeWindow(n, true))
        return;
    constexpr int pitch = 64 * 256;
    int heads = 64 / int(tp.ranks.size() + 1);
    Workspace memory;
    auto root = memory.allocate<B>(n * pitch);
    std::vector<B> input(n * pitch), got(n * pitch);
    for (int i = 0; i < n * pitch; ++i)
        input[i] = B(i * 37 + i / 65536);
    Matmul mm{};
    mm.stream = stream;
    auto panel = [&](int rank) { return rank ? tp.ranks[rank - 1]->mid : root; };
    for (int r = 0; r <= int(tp.ranks.size()); ++r) {
        GPU(cudaSetDevice(r));
        auto stage = r ? tp.ranks[r - 1]->out + n * heads * 512 : root;
        int off = r * heads * 256;
        GPU(cudaMemset(panel(r), 0, input.size() * sizeof(B)));
        GPU(cudaMemcpy2D(stage, pitch * sizeof(B), input.data() + off, pitch * sizeof(B),
                         heads * 256 * sizeof(B), n, cudaMemcpyHostToDevice));
        GPU(cudaDeviceSynchronize());
    }
    GPU(cudaSetDevice(0));
    tp.exchangeHeads(mm, n, root);
    GPU(cudaStreamSynchronize(stream));
    for (int r = 0; r <= int(tp.ranks.size()); ++r) {
        GPU(cudaSetDevice(r));
        GPU(cudaMemcpy(got.data(), panel(r), got.size() * sizeof(B), cudaMemcpyDeviceToHost));
        require(input == got, "Missing or stale attention heads");
    }
    GPU(cudaSetDevice(0));
}
__global__ void fillPartial(float *dst, int rank) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = float((rank + 1) * (1 + i % 19));
}
void checkPairs(Stripes &tp, cudaStream_t stream, int rows, int columns) {
    if (!tp.twoPairs())
        return;
    int count = rows * columns;
    Workspace memory;
    auto partial = memory.allocate<float>(count);
    auto output = memory.allocate<B>(count);
    std::vector<B> actual(count);
    Matmul mm{};
    mm.stream = stream;
    Broadcast local{nullptr, 0};
    local.source = Broadcast::Mid;
    GPU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int step = 0; step <= 1; ++step) {
        tp.parallel(mm, 1, local, [&](Matmul &part, int rank, const B *) {
            auto dst = rank ? reinterpret_cast<float *>(tp.ranks[rank - 1]->mid) : partial;
            fillPartial<<<count / 256, 256, 0, part.stream>>>(dst, rank + step);
        });
        tp.finishPairs(stream, partial, output, rows, columns);
    }
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    GPU(cudaStreamEndCapture(stream, &graph));
    GPU(cudaGraphInstantiate(&exec, graph, 0));
    GPU(cudaGraphDestroy(graph));
    for (int i = 0; i < 3; ++i)
        GPU(cudaGraphLaunch(exec, stream));
    GPU(cudaMemcpyAsync(actual.data(), output, count * sizeof(B), cudaMemcpyDeviceToHost, stream));
    GPU(cudaStreamSynchronize(stream));
    for (int i = 0; i < count; ++i)
        require(actual[i] == __bfloat16_as_ushort(__float2bfloat16(14.f * (1 + i % 19))),
                "Wrong pair reduction or stale graph result");
    GPU(cudaGraphExecDestroy(exec));
}
// Group 2 straddles the cold/ring boundary. Rewind by one token,
// then gather out of order, including an incomplete final group.
// The final projection consumes G128 activations. Splitting 16 heads into
// two groups of eight must preserve every byte and the group-major scales.
void checkMlaStripes(cudaStream_t stream) {
    constexpr int n = 67, width = 8192;
    Buffer<B> input(n * width), local(n * 4096), stripe(n * 2048);
    Buffer<int8_t> ref(n * width), tmp(n * width), packet(n * 2112), a(n * width), b(n * width);
    Buffer<float> refS(n * 64), tmpS(n * 64), sa(n * 64), sb(n * 64);
    std::mt19937 gen(19);
    for (int i = 0; i < n * width; ++i)
        input[i] = encodeB(i / 128 % 13 == 0 ? 0.f : (int(gen() % 8193) - 4096) * 0.003f);
    for (int row = 0; row < n; ++row)
        for (int part : {0, 1})
            std::copy_n(input.ptr + row * width + (2 * part + 1) * 2048, 2048,
                        local.ptr + row * 4096 + part * 2048);
    quantizeGlobalAttHalf<0><<<n * 2, 256, 0, stream>>>(input.ptr, n, ref.ptr, refS.ptr, tmp.ptr, tmpS.ptr);
    quantizeGlobalAttHalf<1><<<n * 2, 256, 0, stream>>>(local.ptr, n, ref.ptr, refS.ptr, tmp.ptr, tmpS.ptr);
    quantizeGlobalAttHalf<0, true><<<n, 256, 0, stream>>>(input.ptr, n, a.ptr, sa.ptr, b.ptr, sb.ptr);
    quantizeGlobalAttHalf<1, true><<<n, 256, 0, stream>>>(local.ptr, n, a.ptr, sa.ptr, b.ptr, sb.ptr);
    for (int part : {2, 3}) {
        GPU(cudaMemcpy2DAsync(stripe.ptr, 2048 * sizeof(B), input.ptr + part * 2048, width * sizeof(B),
                              2048 * sizeof(B), n, cudaMemcpyDeviceToDevice, stream));
        auto scales = reinterpret_cast<float *>(packet.ptr + n * 2048);
        quantizeGlobalAttHalf<2, true><<<n, 256, 0, stream>>>(stripe.ptr, n, packet.ptr, scales, nullptr, nullptr);
        mergeMlaHeads<<<(n * 132 + 255) / 256, 256, 0, stream>>>(packet.ptr, n, part, a.ptr, sa.ptr, b.ptr, sb.ptr);
    }
    GPU(cudaStreamSynchronize(stream));
    for (int i = 0; i < n * width; ++i)
        require(a[i] == ref[i] && b[i] == ref[i], "MLA head byte mismatch");
    for (int i = 0; i < n * 64; ++i)
        require(sa[i] == refS[i] && sb[i] == refS[i], "MLA group scale mismatch");
}


void checkCompactKv(cudaStream_t stream) {
    constexpr int hot = 7, high = 18, length = 17;
    constexpr int order[] = {4, 0, 2, 3};
    Workspace memory;
    Pinned pin;
    Cache c{};
    c.units = LatentBF16;
    c.hot = hot;
    c.capacity = high;
    c.cold = pin.allocate<B>((high - hot) * 512, true);
    c.kv = memory.allocate<B>(hot * 512);
    c.pe = memory.allocate<B>(high * 64);
    auto groups = memory.allocate<int>(4);
    auto latent = memory.allocate<B>(16 * 512);
    auto pe = memory.allocate<B>(16 * 64);
    std::vector<B> ring(hot * 512), positions(high * 64), result(16 * 512), keys(16 * 64);
    for (int p = 0; p < high; ++p) {
        auto row = p < high - hot ? c.cold + p * 512 : ring.data() + (p % hot) * 512;
        for (int j = 0; j < 512; ++j)
            row[j] = B(p * 512 + j);
        for (int j = 0; j < 64; ++j)
            positions[p * 64 + j] = B(13 + p * 64 + j);
    }
    GPU(cudaMemcpyAsync(c.kv, ring.data(), ring.size() * sizeof(B), cudaMemcpyHostToDevice, stream));
    GPU(cudaMemcpyAsync(c.pe, positions.data(), positions.size() * sizeof(B), cudaMemcpyHostToDevice, stream));
    GPU(cudaMemcpyAsync(groups, order, sizeof(order), cudaMemcpyHostToDevice, stream));
    launchGatherCompactKvPe(stream, groups, 4, length, c, high, latent, pe);
    GPU(cudaMemcpyAsync(result.data(), latent, result.size() * sizeof(B), cudaMemcpyDeviceToHost, stream));
    GPU(cudaMemcpyAsync(keys.data(), pe, keys.size() * sizeof(B), cudaMemcpyDeviceToHost, stream));
    GPU(cudaStreamSynchronize(stream));
    for (int t = 0; t < 16; ++t) {
        int p = std::min(order[t / 4] * 4 + t % 4, length - 1);
        for (int j = 0; j < 512; ++j)
            require(result[t * 512 + j] == p * 512 + j, "Compact KV mismatch");
        for (int j = 0; j < 64; ++j)
            require(keys[t * 64 + j] == positions[p * 64 + j], "Compact PE mismatch");
    }
}
void checkRoutes(cudaStream_t stream) {
    constexpr int n = 3;
    Workspace memory;
    auto tasks = memory.allocate<Task>(n);
    auto rows = memory.allocate<B>(n * Routes * Width);
    auto sums = memory.allocate<float>(n * Width);
    std::vector<Task> input(n);
    std::vector<B> values(n * Routes * Width);
    std::vector<float> expected(n * Width), actual(n * Width);
    for (int t = 0; t < n; ++t)
        for (int r = 0; r < Routes; ++r) {
            int id = (t * 19 + r * 7) % Experts;
            input[t].id[r] = id;
            input[t].weight[r] = (r - 3) / 32.f;
            for (int c = 0; c < Width; ++c) {
                bool mine = id >= 19 && id < 80;
                float v = float((r * 7 + c * 5 + t) % 37 - 16);
                values[(t * Routes + r) * Width + c] = mine ? __bfloat16_as_ushort(__float2bfloat16(v)) : 0x7fc0;
                if (mine)
                    expected[t * Width + c] += input[t].weight[r] * v;
            }
        }
    GPU(cudaMemcpyAsync(tasks, input.data(), n * sizeof(Task), cudaMemcpyHostToDevice, stream));
    GPU(cudaMemcpyAsync(rows, values.data(), values.size() * sizeof(B), cudaMemcpyHostToDevice, stream));
    sumRoutes<<<dim3(Width / 256, n), 256, 0, stream>>>({19, 80, 0, Width}, tasks, rows, sums);
    GPU(cudaMemcpyAsync(actual.data(), sums, actual.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    GPU(cudaStreamSynchronize(stream));
    require(expected == actual, "Local reduction included unowned expert rows");
}
// One-hot input with different scale groups on each device. The source
// keeps the padded sliding pitch. Include both verification and GEMM.
void checkOutput(Stripes &tp, cudaStream_t stream) {
    if (!tp.twoPairs())
        return;
    constexpr int k = 4096, pitch = 4 * k, rows = 65;
    Workspace memory;
    Matmul mm{stream};
    mm.configure(0, false, false);
    GPU(cublasCreate(&mm.handle));
    GPU(cublasSetStream(mm.handle, stream));
    mm.scratch = memory.allocate<B>(size_t(Hidden) * k);
    auto root = memory.allocate<B>(rows * pitch);
    auto partial = memory.allocate<float>(rows * Hidden);
    auto output = memory.allocate<B>(rows * Hidden);
    std::vector<B> x(rows * pitch), actual(rows * Hidden), scales(Hidden / 128 * (k / 128));
    std::vector<Byte> weights(size_t(Hidden) * k, 0x38); // E4M3 1.0
    for (int i = 0; i < rows; ++i)
        x[i * pitch + (i * 127) % k] = 0x3f80;
    auto scale = [](int rank, int row, int col) { return float(1 + ((rank * 3 + row * 7 + col) % 19)); };
    MatrixView panel[4];
    Workspace scratch[4];
    for (int r = 0; r < 4; ++r) {
        GPU(cudaSetDevice(r));
        scratch[r].init(r, 0);
        auto w = scratch[r].allocate<Byte>(weights.size());
        auto s = scratch[r].allocate<B>(scales.size());
        for (int i = 0; i < int(scales.size()); ++i)
            scales[i] = __bfloat16_as_ushort(__float2bfloat16(scale(r, i / 32, i % 32)));
        GPU(cudaMemcpy(w, weights.data(), weights.size(), cudaMemcpyHostToDevice));
        GPU(cudaMemcpy(s, scales.data(), scales.size() * sizeof(B), cudaMemcpyHostToDevice));
        panel[r] = {w, s, Hidden, k};
    }
    for (int n : {1, 7, 9, 32, rows}) {
        for (int r = 0; r < 4; ++r) {
            GPU(cudaSetDevice(r));
            auto dst = r ? tp.ranks[r - 1]->out + (n >= 32 ? 8192 * n : 0) : root;
            GPU(cudaMemcpy(dst, x.data(), n * pitch * sizeof(B), cudaMemcpyHostToDevice));
            GPU(cudaDeviceSynchronize());
        }
        GPU(cudaSetDevice(0));
        Broadcast local{root, 0};
        local.source = Broadcast::Mid;
        tp.parallel(mm, n, local, [&](Matmul &part, int rank, const B *) {
            tp.windowOutput(part, panel[rank], n, rank, root, reinterpret_cast<B *>(partial));
        }, false, Stripes::Phase::PairReduce);
        tp.finishPairs(stream, partial, output, n, Hidden);
        GPU(cudaMemcpyAsync(actual.data(), output, n * Hidden * sizeof(B), cudaMemcpyDeviceToHost, stream));
        GPU(cudaStreamSynchronize(stream));
        for (int i = 0; i < n * Hidden; ++i) {
            float ref = 0;
            for (int r = 0; r < 4; ++r)
                ref += scale(r, i % Hidden / 128, ((i / Hidden * 127) % k) / 128);
            require(actual[i] == __bfloat16_as_ushort(__float2bfloat16(ref)), "Wrong sliding output panel");
        }
    }
    GPU(cublasDestroy(mm.handle));
}
void checkQuantizedRelay(cudaStream_t stream) {
    // Uneven group count, alternating scales and an all-zero group.
    constexpr int groups = 17, count = 128 * groups;
    Buffer<B> input(count), scales(groups), local(count), peer(count);
    Buffer<int8_t> packed(count);
    for (int i = 0; i < count; ++i)
        input[i] = encodeB(float(i % 128 - 127) * (i / 128 % 3) * (i & 1 ? 1 : -1));
    quantizeBfInt8G128<<<2, 256, 0, stream>>>(input.ptr, packed.ptr, scales.ptr, groups);
    deqBfInt8G128<<<2, 256, 0, stream>>>(packed.ptr, scales.ptr, local.ptr, groups, peer.ptr);
    GPU(cudaStreamSynchronize(stream));
    // INT8 has one zero code, so compare values, including signed BF16 zeros.
    for (int i = 0; i < count; ++i)
        require(readB(local[i]) == readB(input[i]) && readB(peer[i]) == readB(input[i]),
                "INT8 relay changed exact values");
}

void checkRotary(Stripes &tp, cudaStream_t stream, int n) {
    if (!tp.relaying())
        return;
    constexpr int pitch = 32 * 256;
    int width = pitch / int(tp.ranks.size() + 1);
    Workspace memory;
    auto root = memory.allocate<B>(n * pitch);
    std::vector<B> input(n * pitch), got(n * pitch), expected(n * pitch);
    for (int i = 0; i < n * pitch; ++i) {
        input[i] = B(i * 17 + i / 65536);
        if (i % pitch >= width && i % 256 >= 192)
            expected[i] = input[i];
    }
    GPU(cudaMemsetAsync(root, 0, input.size() * sizeof(B), stream));
    GPU(cudaStreamSynchronize(stream));
    for (auto &r : tp.ranks) {
        GPU(cudaSetDevice(r->device));
        GPU(cudaMemcpy2DAsync(tp.localQuery(r->device, n), width * sizeof(B), input.data() + r->device * width,
                              pitch * sizeof(B), width * sizeof(B), n, cudaMemcpyHostToDevice, r->stream));
        tp.rotary(r->stream, n, r->device, root);
        GPU(cudaStreamSynchronize(r->stream));
    }
    GPU(cudaSetDevice(0));
    tp.rotary(stream, n, 0, root);
    GPU(cudaMemcpyAsync(got.data(), root, got.size() * sizeof(B), cudaMemcpyDeviceToHost, stream));
    GPU(cudaStreamSynchronize(stream));
    require(expected == got, "Incorrect MLA query channels");
}
} // namespace

int main() {
    try {
        int size = 0;
        GPU(cudaGetDeviceCount(&size));
        require(size == 2 || size == 4, "Select two or four devices with CUDA_VISIBLE_DEVICES");
        GPU(cudaSetDevice(0));
        Pinned pool;
        Stripes tp;
        tp.init(size, 257, 0, true, pool, true);
        cudaStream_t stream{};
        GPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        for (int n : {1, 3, 8, 32, 65})
            for (bool pitched : {false, true})
                checkRows(tp, stream, n, pitched);
        for (int n : {32, 65}) {
            checkHeads(tp, stream, n);
            checkRotary(tp, stream, n);
        }
        checkPublished(tp, stream);
        checkPairs(tp, stream, 1, Hidden);
        checkPairs(tp, stream, 65, Width);
        tp.imma = true;
        checkPairs(tp, stream, 16, Hidden);
        checkPairs(tp, stream, 255, Width);
        tp.imma = false;
        checkQuantizedRelay(stream);
        checkMlaStripes(stream);
        checkCompactKv(stream);
        checkRoutes(stream);
        checkOutput(tp, stream);
        GPU(cudaStreamDestroy(stream));
        std::printf("TP%d relay=%d OK\n", size, int(tp.relaying()));
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
