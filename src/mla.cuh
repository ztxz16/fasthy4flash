#pragma once
#include "attention_launch.cuh"
#include "kv.cuh"
#include "matmul.h"
#include "stripe_sync.cuh"
#ifdef HY4_FLASHINFER
#include <flashinfer/attention/scheduler.cuh>
#include <flashinfer/attention/mla.cuh>
#endif

namespace hy {
// Decode and verification K absorption. Consume a local Q stripe
// before the ranks join. Only the 64 rotary columns and the absorbed
// queries are needed by the shared latent attention kernel.
__global__ void absorbHeads(MatrixView kvb, const B *local, B *q, B *absorbed, int pitch = 0) {
    Absorption{kvb, q, absorbed}.run(local, pitch * 256, blockIdx.z, blockIdx.y,
                                    blockIdx.x * blockDim.x + threadIdx.x);
}
// One warp per value. Keep the legacy GEMV lane order and coalesce
// the eight results of each block before writing the coordinator.
struct ValueGate {
    const B *values;
    const float *factor;
    PeerRows rows;
};
__global__ void projectValues(MatrixView kvb, const B *latent, B *output, ValueGate gate, int pitch = 0,
                              const __grid_constant__ StripeLink link = {}, unsigned ticket = 0, int rank = 0) {
    if (rank && gridDim.y == 1)
        link.direct<false>(rank, ticket);
    else if (rank)
        link.acquire(rank, ticket);
    else
        link.release(ticket);
    latent += blockIdx.y * pitch * 512;
    output += blockIdx.y * 32 * 256;
    int t = threadIdx.x, lane = t % 32, row = blockIdx.x * 8 + t / 32;
    int h = row / 256;
    int localRow = blockIdx.y * gridDim.x * 8;
    float scale = gate.values ? gate.factor[localRow / 256 + h] : 0.f;
    auto w = static_cast<const B *>(kvb.w) + (h * 448 + 192 + row % 256) * 512;
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 512; i += 32)
        sum = fmaf(f(w[i + lane]), f(latent[h * 512 + i + lane]), sum);
    sum = warp(sum);
    __shared__ Vec tile;
    if (!lane) {
        B value = b(sum);
        if (gate.values)
            value = b(roundB(f(value) * scale) * roundB(sig(f(gate.values[localRow + row]))));
        tile.x[t / 32] = value;
    }
    __syncthreads();
    if (!t) {
        reinterpret_cast<Vec *>(output)[blockIdx.x] = tile;
        gate.rows.store(blockIdx.y * (32 * 256 / 8) + blockIdx.x, tile);
    }
}
// Global KV consists of one normalized 512-vector plus a shared rotary key.
// The original [32,448,512] KV projection stays in checkpoint order.
__device__ inline void packLatentHead(Cache c, const B *k, const B *kva, B *q, int pos, int head) {
    int row = blockIdx.y, t = threadIdx.x % 64;
    int phase = c.rotary(pos, t);
    B *x = q + (row * 32 + head) * 256 + 192;
    B v = rope(x, t, phase, 1e7f);
    if (!head) {
        B *dst = c.write(pos, 32);
        Vec value = vec(k + row * 512 + t * 8);
        if (c.units == LatentFP8)
            quantStore(dst, LatentFP8, t, value);
        else
            reinterpret_cast<Vec *>(dst)[t] = value;
        c.pe[pos * 64 + t] = rope(kva + row * 576 + 512, t, phase, 1e7f);
    }
    __syncthreads();
    x[t] = v;
}
__global__ void packLatent(Cache c, const B *k, const B *kva, B *q, const int *base, ProjectionReady ready = {}) {
    int pos = c.bind(base, blockIdx.y, 32);
    ready.wait();
    packLatentHead(c, k, kva, q, pos, blockIdx.x);
}
// One CTA per token computes cos/sin once and uses 32-bit
// pair loads/stores. Used when M-RoPE (image) and graph barrier are inactive.
// The segmented TP path rotates 0..7,16..23 in place on the coordinator.
// The other rank keeps 8..15,24..31 packed and never touches the cache.
template <int StartHead = -1>
__global__ void packLatentFast(Cache c, const B *k, const B *kva, B *q, const int *base) {
    int row = blockIdx.x, t = threadIdx.x;
    static_assert(StartHead == -1 || StartHead == 0 || StartHead == 8);
    int pos = StartHead == 8 ? *base + row : c.bind(base, row, 32);
    __shared__ float cs[32], sn[32];
    if (t < 32) {
        float angle = pos * __powf(1e7f, -float(t) / 32.f);
        __sincosf(angle, &sn[t], &cs[t]);
    }
    __syncthreads();
    if constexpr (StartHead != 8) {
        if (t < 64) {
            B *dst = c.write(pos, 32);
            Vec value = vec(k + row * 512 + t * 8);
            if (c.units == LatentFP8)
                quantStore(dst, LatentFP8, t, value);
            else
                reinterpret_cast<Vec *>(dst)[t] = value;
        }
        if (t < 32) {
            unsigned u = reinterpret_cast<const unsigned *>(kva + row * 576 + 512)[t];
            float x0 = f(B(u)), x1 = f(B(u >> 16));
            reinterpret_cast<unsigned *>(c.pe + pos * 64)[t] =
                bits(b(x0 * cs[t] - x1 * sn[t]), b(x1 * cs[t] + x0 * sn[t]));
        }
    }
    constexpr int heads = StartHead < 0 ? 32 : 16;
    constexpr int pitch = StartHead == 8 ? 16 : 32;
#pragma unroll
    for (int idx = t; idx < heads * 32; idx += 256) {
        int head = idx / 32, pair = idx % 32;
        if constexpr (StartHead == 0)
            head += (head / 8) * 8;
        auto *ptr = reinterpret_cast<unsigned *>(q + (row * pitch + head) * 256 + 192) + pair;
        unsigned u = *ptr;
        float x0 = f(B(u)), x1 = f(B(u >> 16));
        *ptr = bits(b(x0 * cs[pair] - x1 * sn[pair]), b(x1 * cs[pair] + x0 * sn[pair]));
    }
}
__global__ void mlaGate(B *output, const B *gate, const float *lse, const float *sink) {
    int h = blockIdx.x, i = h * 256 + threadIdx.x;
    output[i] = b(roundB(f(output[i]) * sig(lse[h] - sink[h % 32])) * roundB(sig(f(gate[i]))));
}
#ifdef HY4_FLASHINFER
struct MlaToken {
    const B *latent, *rope;
};
// All rows in a tile share one launch, including disjoint serving slots.
__global__ void mlaRows(Cache c, const int *base, const int *chosen, int offset, MlaToken *tokens,
                        int *lengths) {
    int row = offset + blockIdx.y, pos = c.bind(base, row, 32);
    int count = visibleKeys(pos);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!i)
        lengths[blockIdx.y] = count;
    if (i >= count)
        return;
    int index = pos >= 2048 ? chosen[row * 512 + i / 4] * 4 + i % 4 : i;
    int high = c.rows ? c.rows[row].high : base[-1];
    tokens[blockIdx.y * 2048 + i] = {c.read(index, 32, high), c.pe + index * 64};
}
// Token-row plan binding adapted from FastLLM fastllm-mla-paged.cu.
template <class Params>
static void bindMlaPlan(Params &params, const flashinfer::MLAPlanInfo &plan_info, void *int_plan,
                        void *partials) {
    params.q_indptr = (int32_t *)((uint8_t *)int_plan + plan_info.q_indptr_offset);
    params.kv_indptr = (int32_t *)((uint8_t *)int_plan + plan_info.kv_indptr_offset);
    params.partial_indptr = (int32_t *)((uint8_t *)int_plan + plan_info.partial_indptr_offset);
    params.q_len = (int32_t *)((uint8_t *)int_plan + plan_info.q_len_offset);
    params.kv_len = (int32_t *)((uint8_t *)int_plan + plan_info.kv_len_offset);
    params.q_start = (int32_t *)((uint8_t *)int_plan + plan_info.q_start_offset);
    params.kv_start = (int32_t *)((uint8_t *)int_plan + plan_info.kv_start_offset);
    params.kv_end = (int32_t *)((uint8_t *)int_plan + plan_info.kv_end_offset);
    params.work_indptr = (int32_t *)((uint8_t *)int_plan + plan_info.work_indptr_offset);
    params.merge_packed_offset_start =
        (int32_t *)((uint8_t *)int_plan + plan_info.merge_packed_offset_start_offset);
    params.merge_packed_offset_end =
        (int32_t *)((uint8_t *)int_plan + plan_info.merge_packed_offset_end_offset);
    params.merge_partial_packed_offset_start =
        (int32_t *)((uint8_t *)int_plan + plan_info.merge_partial_packed_offset_start_offset);
    params.merge_partial_packed_offset_end =
        (int32_t *)((uint8_t *)int_plan + plan_info.merge_partial_packed_offset_end_offset);
    params.merge_partial_stride = (int32_t *)((uint8_t *)int_plan + plan_info.merge_partial_stride_offset);
    params.partial_o = (typename Params::DTypeO *)((uint8_t *)partials + plan_info.partial_o_offset);
    params.partial_lse = (float *)((uint8_t *)partials + plan_info.partial_lse_offset);
}

struct MlaParams : flashinfer::MLAParams<BF, BF, BF, int32_t> {
    const MlaToken *token_rows;
    const int *row_lengths;
};
struct MlaPlan {
    int rows;
    flashinfer::MLAPlanInfo info{};
    Byte *metadata;
};
#endif

struct MlaWorkspace {
    static constexpr int SplitFloatsPerRow = MlaDecodeSplits * 32 * (512 + 2);
    NativeMla native{};
    float *split = nullptr;
#ifdef HY4_FLASHINFER
    MlaToken *tokens;
    int *lengths;
    std::vector<MlaPlan> plans;
    Byte *partials;
#endif
    template <class Pool> void init(Pool &r, [[maybe_unused]] int n, Mla backend, bool fp8) {
        if (backend == Mla::Native) {
            native = initNativeMla(r.device, fp8);
            split = r.template allocate<float>(MaxVerifyRows * SplitFloatsPerRow);
            return;
        }
#ifdef HY4_FLASHINFER
        cudaDeviceProp prop{};
        GPU(cudaGetDeviceProperties(&prop, r.device));
        require(prop.major >= 8 && prop.cooperativeLaunch && prop.sharedMemPerMultiprocessor >= 92672,
                "FlashInfer MLA requires SM80+, cooperative launch and 92672 bytes of shared memory");
        size_t bytes = 0;
        for (int rows = 1; rows <= std::min(n, 256); rows = rows < 8 ? rows + 1 : rows * 2) {
            MlaPlan plan{};
            plan.rows = rows;
            std::vector<int> q(rows + 1), kv(rows + 1), lens(rows, 2048);
            for (int i = 0; i <= rows; i++) {
                q[i] = i;
                kv[i] = i * 2048;
            }
            flashinfer::MLAHostWorkspace storage;
            GPU(flashinfer::MLAPlan<int>(nullptr, 0, nullptr, nullptr, 0, plan.info, q.data(), kv.data(),
                                         lens.data(), rows, 32, 512, false, r.stream, true, &storage));
            plan.metadata = r.template allocate<Byte>(storage.metadata.size());
            GPU(cudaMemcpy(plan.metadata, storage.metadata.data(), storage.metadata.size(),
                           cudaMemcpyHostToDevice));
            bytes = std::max<size_t>(bytes, storage.partial_bytes);
            plans.push_back(plan);
        }
        partials = r.template allocate<Byte>(std::max<size_t>(bytes, 1));
        tokens = r.template allocate<MlaToken>(plans.back().rows * 2048);
        lengths = r.template allocate<int>(plans.back().rows);
#else
        require(false, "Rebuild with HY4_FLASHINFER_DIR pointing to FastLLM third_party");
#endif
    }
    static void project(Matmul &mm, MatrixView kvb, bool key, int n, int rank, const B *src, B *dst) {
        // cuBLAS may change the reduction tree when the column count
        // changes. Verify with exactly the two single-row GEMVs used by
        // ordinary decoding, including for the last partial draft.
        int columns = n <= MaxVerifyRows && !mm.legacy ? 1 : n;
        int heads = kvb.n / 448;
        int in = key ? 256 : 512, out = key ? 512 : 256;
        int pitch = (rank ? heads : 32) * in;
        auto w = static_cast<const B *>(kvb.w) + (key ? 0 : 192 * 512);
        for (int row = 0; row < n; row += columns)
            mm.multiply(key ? CUBLAS_OP_N : CUBLAS_OP_T, out, columns, key ? 192 : 512, w, 512,
                        src + row * pitch, pitch, dst + (row * 32 + rank * heads) * out, 32 * out,
                        heads, 448 * 512, in, out);
    }
    template <class Project>
    void run(Matmul &mm, Attn a, Cache c, const int *base, const int *chosen, int n, B *q, const B *gate,
             B *absorbed, B *latent, float *lse, B *output, int history, Project projection,
             PeerRows owners = {}, bool gated = false) {
        projection(true, q, absorbed);
        if (split) {
            launchMla(mm.stream, c, base, chosen, n, absorbed, q, latent, lse, split, native,
                      mm.transient, history, owners, gated ? a.sink : nullptr, mm.transientBytes());
        }
#ifdef HY4_FLASHINFER
        else {
            int offset = 0;
            for (auto it = plans.rbegin(); it != plans.rend(); ++it) {
                const auto &plan = *it;
                while (offset + plan.rows <= n) {
                    mlaRows<<<dim3(8, plan.rows), 256, 0, mm.stream>>>(c, base, chosen, offset, tokens,
                                                                       lengths);
                    MlaParams p{};
                    bindMlaPlan(p, plan.info, plan.metadata, partials);
                    p.q_nope = (BF *)(absorbed + offset * 32 * 512);
                    p.q_pe = (BF *)(q + offset * 32 * 256 + 192);
                    p.final_o = (BF *)(latent + offset * 32 * 512);
                    p.final_lse = lse + offset * 32;
                    p.return_lse_base_on_e = true;
                    p.sm_scale = 0.0625f;
                    p.num_heads = flashinfer::uint_fastdiv(32);
                    p.block_size = flashinfer::uint_fastdiv(1);
                    p.q_nope_stride_n = p.o_stride_n = 32 * 512;
                    p.q_nope_stride_h = p.o_stride_h = 512;
                    p.q_pe_stride_n = 32 * 256;
                    p.q_pe_stride_h = 256;
                    p.token_rows = tokens;
                    p.row_lengths = lengths;
                    GPU((flashinfer::mla::BatchMLAPagedAttention<flashinfer::MaskMode::kNone, 512, 64>(
                        p, plan.info.num_blks_x, plan.info.num_blks_y, mm.stream)));
                    offset += plan.rows;
                }
            }
        }
#endif
        projection(false, latent, output);
        if (!gated)
            mlaGate<<<n * 32, 256, 0, mm.stream>>>(output, gate, lse, a.sink);
    }
};
} // namespace hy
