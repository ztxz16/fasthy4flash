#include "dense_encoder.h"
#include "matmul.h"
#include "projection.cuh"
#include "kernel_support.cuh"

namespace {
__global__ void checkE4M3Pairs(int *mismatches) {
    unsigned lo = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned bits = lo | ((65535u - lo) << 16);
    float values[4];
    unpack4(bits, values);
    for (int i = 0; i < 2; ++i) {
        auto ref = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(bits >> (16 * i), __NV_E4M3)));
        if (__float_as_uint(ref.x) != __float_as_uint(values[2 * i]) ||
            __float_as_uint(ref.y) != __float_as_uint(values[2 * i + 1]))
            atomicAdd(mismatches, 1);
    }
}
void checkLosslessProjection() {
    // Round-trip every possible BF16 bit pattern in an exceptional lane.
    // Encode ranges out of order, as parallel readers do during loading.
    constexpr int rows = 2048, k = 512, count = rows * k;
    Buffer<B> raw(count), scratch(count);
    for (int i = 0; i < count; ++i)
        raw[i] = i % 16 ? B(0x3800u | ((i * 173u) & 0x87ffu)) : B(i / 16);
    DenseEncoder encoder(count * sizeof(B));
    const auto data = reinterpret_cast<const Byte *>(raw.ptr);
    encoder.append(data + count, count, count);
    encoder.append(data, 0, count);
    require(encoder.size() < count * sizeof(B), "Unexpected expansion");
    Buffer<unsigned> encoded(encoder.size() / sizeof(unsigned));
    std::memcpy(encoded.ptr, encoder.data(), encoder.size());
    Matmul mm{nullptr, nullptr, scratch.ptr};
    auto w = encoder.view(encoded.ptr, rows, k);
    require(mm.dense(w) == scratch.ptr, "Expected unpack into GEMM scratch");
    GPU(cudaDeviceSynchronize());
    require(std::equal(raw.ptr, raw.ptr + count, scratch.ptr), "BF16 encoding changed bits");

    // A completely exceptional tensor must be rejected, without overflowing
    // the fixed-size encoder buffer.
    DenseEncoder invalid(DenseEncoder::Tile);
    Byte zeros[DenseEncoder::Tile]{};
    invalid.append(zeros, 0, sizeof(zeros));
    require(invalid.size() >= sizeof(zeros), "Uncompressible tensor should use raw storage");
}

void checkBlockProjection() {
    int limit = 0;
    GPU(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    if (limit < ProjectionBytes)
        return;
    // One-hot rows exercise all finite signed E4M3 codes and the four
    // scale blocks independently of the GEMM reduction algorithm.
    constexpr int n = 256;
    Buffer<Byte> weights(n * n);
    Buffer<B> scale(4), x(n * n), expected(n * n), actual(n * n);
    for (int j = 0; j < 4; ++j)
        scale[j] = encodeB((j + 1) * .0001273f);
    for (int i = 0; i < n * n; ++i) {
        int code = (i + 11 * (i / n)) % 254;
        weights[i] = Byte((code % 127) | (code >= 127 ? 128 : 0));
        x[i] = encodeB(i / n == i % n ? 1.f : 0.f);
    }
    expand<<<n * n / 2048, 256>>>({weights.ptr, scale.ptr, n, n}, expected.ptr);
    GPU(cudaFuncSetAttribute(projectW8<n, n>, cudaFuncAttributeMaxDynamicSharedMemorySize, ProjectionBytes));
    projectW8<n, n><<<dim3(2, 1), 256, ProjectionBytes>>>(x.ptr, weights.ptr, scale.ptr, actual.ptr);
    GPU(cudaDeviceSynchronize());
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            require(readB(expected[j * n + i]) == readB(actual[i * n + j]), "Block FP8 weight mismatch");
}
void checkSlidingKV() {
    int major = 0;
    GPU(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
    if (major != 12)
        return;
    // Select distinct columns at the start and end of an odd-length
    // chunk. Check both sides of the 32-head boundary and token stride.
    constexpr int rows = 8193, cols = 64 * 448, k = 512;
    Buffer<B> weights(cols * k), input(rows * k), output(rows * cols);
    std::fill_n(input.ptr, rows * k, B{});
    for (int i = 0; i < rows; ++i)
        input[i * k + (i * 3 + 7) % k] = encodeB(1.f);
    for (int j = 0; j < cols; ++j)
        for (int c = 0; c < k; ++c)
            weights[j * k + c] = encodeB(float((j * 17 + c * 11 + j / (cols / 2)) % 251 - 125));
    cublasHandle_t handle{};
    GPU(cublasCreate(&handle));
    Matmul mm{nullptr, handle, nullptr};
    mm.splitKV = true;
    mm.run(rows, {{weights.ptr, nullptr, cols, k}, input.ptr, output.ptr});
    GPU(cudaDeviceSynchronize());
    GPU(cublasDestroy(handle));
    for (int i : {0, 1, rows / 2, rows - 2, rows - 1})
        for (int j : {0, 1, cols / 2 - 1, cols / 2, cols / 2 + 1, cols - 1})
            require(output[i * cols + j] == weights[j * k + (i * 3 + 7) % k],
                    "Sliding KV head or token stride mismatch");
}
#ifdef HY4_LEGACY_GEMM
void checkLegacyPacked() {
    // Include padding, a short tail, individual outliers, coincident
    // outliers and a row requiring the full-width fallback.
    constexpr int m = 256, n = 379, k = 128, ld = m + 1, batch = 2, stride = m * k;
    constexpr int work = 430000;
    Buffer<B> w(batch * stride), x(n * k), window(work + 1);
    Buffer<float> y(batch * n * ld);
    cublasHandle_t handle;
    GPU(cublasCreate(&handle));
    Matmul mm{nullptr, handle, window.ptr + work};
    mm.legacy = true;
    mm.transient = window.ptr;
    for (auto op : {CUBLAS_OP_T, CUBLAS_OP_N}) {
        int lda = op == CUBLAS_OP_T ? k : m;
        auto at = [&](int i, int r, int j) -> B & {
            return w[i * stride + (op == CUBLAS_OP_T ? r * k + j : j * m + r)];
        };
        for (int i = 0; i < batch; ++i)
            for (int r = 0; r < m; ++r)
                for (int j = 0; j < k; ++j) {
                    int exp = j == 2 ? 40 : j == 9 ? -40 : r % 17 == 0 && j > 118 ? 12 : 0;
                    at(i, r, j) = encodeB(std::ldexp(float((r + i + j) % 5 - 2), exp));
                }
        for (int c = 0; c < n; ++c)
            for (int j = 0; j < k; ++j)
                x[c * k + j] = encodeB(std::ldexp(float((c + 3 * j) % 7 - 3),
                                                 j == 2 ? -40 : j == 9 ? 40 : j == 12 ? 12 : 0));
        window[work] = 0x2abc;
        std::fill_n(y.ptr, batch * n * ld, -10000.f);
        require(mm.accelerated(op, m, n, k, w.ptr, lda, x.ptr, k, y.ptr, ld, batch, stride, 0, n * ld, 0.5f),
                "Expected accelerated legacy GEMM");
        GPU(cudaDeviceSynchronize());
        require(window[work] == 0x2abc, "Legacy GEMM exceeded borrowed workspace");
        for (int i = 0; i < batch; ++i)
            for (int c = 0; c < n; ++c) {
                auto out = y.ptr + (i * n + c) * ld;
                for (int r = 0; r < m; ++r) {
                    float ref = 0;
                    for (int j = 0; j < k; ++j)
                        ref += readB(at(i, r, j)) * readB(x[c * k + j]);
                    require(out[r] == ref * 0.5f, "Packed legacy GEMM changed an exact product");
                }
                require(out[m] == -10000.f, "Packed legacy GEMM wrote output padding");
            }
    }
    GPU(cublasDestroy(handle));
}
void checkLegacyTiles() {
    // Cross a 32-tile token group with a partial second group and padded
    // output rows. Two consecutive FP32 slices sit between WMMA slices.
    constexpr int m = 133, n = 2048 + 91, k = 80, ld = m + 3;
    Buffer<B> w(m * k), x(n * k);
    Buffer<float> y(n * ld);
    for (int i = 0; i < k; ++i) {
        int shift = i / 16 == 1 ? 40 : (i / 16 == 2 ? -40 : 0);
        for (int r = 0; r < m; ++r)
            w[r * k + i] = encodeB(std::ldexp(float((r + 3 * i) % 7 - 3), shift));
        for (int c = 0; c < n; ++c)
            x[c * k + i] = encodeB(std::ldexp(float((3 * c + i) % 11 - 5), -shift));
    }
    std::fill_n(y.ptr, n * ld, -10000.f);
    Matmul mm{nullptr, nullptr, nullptr};
    mm.legacy = true;
    mm.multiply(CUBLAS_OP_T, m, n, k, w.ptr, k, x.ptr, k, y.ptr, ld);
    GPU(cudaDeviceSynchronize());
    // Integer products and sums are exact on both paths.
    for (int c = 0; c < n; ++c) {
        for (int r = 0; r < m; ++r) {
            int ref = 0;
            for (int i = 0; i < k; ++i)
                ref += ((r + 3 * i) % 7 - 3) * ((3 * c + i) % 11 - 5);
            require(y[c * ld + r] == ref, "Legacy GEMM lost a mixed-range tile");
        }
        for (int r = m; r < ld; ++r)
            require(y[c * ld + r] == -10000.f, "Legacy GEMM wrote output padding");
    }
}

template <int k, int ldx> void checkLegacyGemm() {
    // Include padded rows, odd K, both WMMA and GEMV, shared X, and
    // BF16 values that would underflow or overflow a half operand.
    constexpr int m = 67, ld = 72, n = 65, stride = m * ld, batch = 2;
    Buffer<B> w(batch * stride), x(n * ldx), y(batch * n * ld);
    Buffer<float> z(batch * n * ld);
    Matmul mm{nullptr, nullptr, nullptr};
    mm.legacy = true;
    for (auto op : {CUBLAS_OP_T, CUBLAS_OP_N}) {
        auto at = [&](int t, int r, int i) -> B & {
            return w[t * stride + (op == CUBLAS_OP_T ? r * ld + i : i * ld + r)];
        };
        for (int t = 0; t < batch; ++t)
            for (int r = 0; r < m; ++r)
                for (int i = 0; i < k; ++i)
                    at(t, r, i) =
                        encodeB(i == 18 ? 0x1p-32f : (i == 34 ? 0x1p120f : float((r + i + t) % 13 - 6)));
        for (int c = 0; c < n; ++c)
            for (int i = 0; i < k; ++i)
                x[c * ldx + i] = encodeB(c % k == i ? (c == 0 ? 0x1p-31f : 1.f) : 0.f);
        for (int cols : {1, 8, 9, n}) {
            mm.multiply(op, m, cols, k, w.ptr, ld, x.ptr, ldx, y.ptr, ld, batch, stride, 0, n * ld);
            mm.multiply(op, m, cols, k, w.ptr, ld, x.ptr, ldx, z.ptr, ld, batch, stride, 0, n * ld, 0.5f);
            GPU(cudaDeviceSynchronize());
            for (int t = 0; t < batch; ++t)
                for (int c = 0; c < cols; ++c)
                    for (int r = 0; r < m; ++r) {
                        int dst = (n * t + c) * ld + r;
                        float ref = readB(at(t, r, c % k)) * readB(x[c * ldx + c % k]);
                        require(readB(y[dst]) == ref && z[dst] == 0.5f * ref,
                                "Legacy GEMM changed a one-hot dot");
                    }
        }
    }
}
#endif
__global__ void gateReference(const B *gate, const B *up, B *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = silu(f(gate[i]), f(up[i]), false);
}
void checkProjections() {
    // An FP8 query and a BF16 KV projection in one launch. Include padded
    // widths and require exact agreement with separate one-row kernels.
    constexpr int rows = 128, k = 512;
    Buffer<Byte> weights(2 * rows * k);
    Buffer<B> bf16(2 * rows * k), scale(k / 128), input(k * 8), output(rows * 16), ref(rows * 16);
    std::mt19937 rng(33);
    for (int i = 0; i < 2 * rows * k; ++i) {
        weights[i] = Byte((rng() % 126) | (rng() & 128));
        bf16[i] = encodeB((int(rng() % 257) - 128) / 256.f);
    }
    for (int i = 0; i < k / 128; ++i)
        scale[i] = encodeB((i + 1) / 512.f);
    for (int i = 0; i < k * 8; ++i)
        input[i] = encodeB((int(rng() % 257) - 128) / 256.f);
    MatrixView a{weights.ptr, scale.ptr, rows, k}, b{bf16.ptr, nullptr, rows, k};
    Matmul mm{nullptr, nullptr, nullptr, true};
    for (int i = 0; i < 8; ++i) {
        mm.run(1, {a, input.ptr + i * k, ref.ptr + i * rows});
        mm.run(1, {b, input.ptr + i * k, ref.ptr + (8 + i) * rows});
    }
    for (int n = 1; n <= 8; ++n) {
        GPU(cudaMemset(output.ptr, 0xff, rows * 16 * sizeof(B)));
        mm.run(n, {a, input.ptr, output.ptr}, {b, input.ptr, output.ptr + 8 * rows});
        GPU(cudaDeviceSynchronize());
        for (int off : {0, 8 * rows}) {
            require(std::equal(ref.ptr + off, ref.ptr + off + rows * n, output.ptr + off),
                    "Mixed projection mismatch");
            if (n < 8)
                require(output[off + n * rows] == 0xffff, "Projection wrote padded row");
        }
    }
    Buffer<B> expected(rows * 8);
    for (auto gate : {a, b}) {
        MatrixView up = gate;
        if (gate.scale)
            up.w = weights.ptr + rows * k;
        else
            up.w = bf16.ptr + rows * k;
        for (int n = 1; n <= 8; ++n) {
            mm.run(n, {gate, input.ptr, ref.ptr}, {up, input.ptr, ref.ptr + 8 * rows});
            gateReference<<<n, rows>>>(ref.ptr, ref.ptr + 8 * rows, expected.ptr);
            GPU(cudaMemset(output.ptr, 0xff, rows * 16 * sizeof(B)));
            projectDraftGate(nullptr, n, gate, up, input.ptr, output.ptr);
            GPU(cudaDeviceSynchronize());
            require(std::equal(expected.ptr, expected.ptr + n * rows, output.ptr), "Draft gate changed");
            require(output[n * rows] == 0xffff, "Draft gate wrote padded row");
        }
    }
}
void checkTensorOutput() {
    std::mt19937 rng(4321);
    Matmul mm{nullptr, nullptr, nullptr, true};
    for (int k : {8192, 16384}) {
        Buffer<Byte> w(Hidden * k);
        Buffer<B> scales(Hidden * k / (128 * 128)), x(k * 8), ref(Hidden * 8), out(Hidden * 8);
        for (int i = 0; i < Hidden * k; ++i) {
            unsigned code = rng() % 254;
            w[i] = Byte(code % 127 + (code >= 127 ? 128 : 0));
        }
        for (int i = 0; i < Hidden * k / (128 * 128); ++i)
            scales[i] = encodeB((1 + rng() % 500) / 16384.f);
        for (int i = 0; i < 8 * k; ++i)
            x[i] = encodeB((int(rng() % 1024) - 512) / 1024.f);
        for (int n = 1; n <= 8; ++n) {
            mm.run(n, {{w.ptr, scales.ptr, Hidden, k}, x.ptr, ref.ptr});
            for (auto config : {std::pair{2, false}, std::pair{4, false}, std::pair{4, true}}) {
                int parts = config.first;
                mm.legacy = config.second;
                int rows = Hidden / parts;
                auto check = [&](bool fused) {
                    GPU(cudaMemset(out.ptr, 0xff, 8 * Hidden * sizeof(B)));
                    for (int rank = 0; rank < parts; ++rank) {
                        int offset = rank * rows * k;
                        MatrixView part{w.ptr + offset, scales.ptr + offset / (128 * 128), rows, k};
                        Op op{part, x.ptr, out.ptr + rank * rows, Hidden};
                        if (fused)
                            projectPeer(nullptr, n, op, {});
                        else
                            mm.run(n, op);
                    }
                    GPU(cudaDeviceSynchronize());
                    require(std::equal(ref.ptr, ref.ptr + n * Hidden, out.ptr), "TP FP8 projection changed");
                    require(std::all_of(out.ptr + n * Hidden, out.ptr + 8 * Hidden,
                                        [](B v) { return v == 0xffff; }), "TP FP8 wrote padded rows");
                };
                check(false);
                if (!mm.legacy && (n == 2 || (parts == 4 && n >= 3)))
                    check(true);
            }
        }
    }
}
} // namespace

void testProjection() {
    Buffer<int> mismatches(1);
    mismatches[0] = 0;
    checkE4M3Pairs<<<256, 256>>>(mismatches.ptr);
    GPU(cudaDeviceSynchronize());
    require(!mismatches[0], "FP8 pair conversion changed bits");
    checkLosslessProjection();
    checkBlockProjection();
    checkSlidingKV();
    checkProjections();
    checkTensorOutput();
#ifdef HY4_LEGACY_GEMM
    checkLegacyGemm<35, 38>();
    checkLegacyGemm<48, 48>();
    checkLegacyTiles();
    checkLegacyPacked();
#endif
}
