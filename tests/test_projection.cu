#include "dense_encoder.h"
#include "matmul.h"
#include "projection.cuh"
#include "kernel_support.cuh"

namespace {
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
void checkProjections() {
    // An FP8 query and a BF16 KV projection in one launch. Include padded
    // widths and require exact agreement with separate one-row kernels.
    constexpr int rows = 128, k = 512;
    Buffer<Byte> weights(rows * k);
    Buffer<B> bf16(rows * k), scale(k / 128), input(k * 8), output(rows * 16), ref(rows * 16);
    std::mt19937 rng(33);
    for (int i = 0; i < rows * k; ++i) {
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
}
} // namespace

void testProjection() {
    checkLosslessProjection();
    checkBlockProjection();
    checkSlidingKV();
    checkProjections();
}
