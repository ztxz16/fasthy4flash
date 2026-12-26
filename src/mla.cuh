#pragma once
#include "attention_launch.cuh"
#include "matmul.h"
#ifdef HY4_FLASHINFER
#include <flashinfer/attention/scheduler.cuh>
#include <flashinfer/attention/mla.cuh>
#endif

namespace hy {
// Global KV consists of one normalized 512-vector plus a shared rotary key.
// The original [32,448,512] KV projection stays in checkpoint order.
__global__ void packLatent(Cache c, const B *k, const B *kva, B *q, const int *base) {
    int row = blockIdx.y, t = threadIdx.x, pos = c.bind(base, row, 32);
    int phase = c.rotary(pos, t);
    B *x = q + (row * 32 + blockIdx.x) * 256 + 192;
    B v = rope(x, t, phase, 1e7f);
    if (!blockIdx.x) {
        reinterpret_cast<Vec *>(c.write(pos, 32))[t] = vec(k + row * 512 + t * 8);
        c.pe[pos * 64 + t] = rope(kva + row * 576 + 512, t, phase, 1e7f);
    }
    __syncthreads();
    x[t] = v;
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
    float *split = nullptr;
#ifdef HY4_FLASHINFER
    MlaToken *tokens;
    int *lengths;
    std::vector<MlaPlan> plans;
    Byte *partials;
#endif
    template <class Pool> void init(Pool &r, [[maybe_unused]] int n, Mla backend) {
        if (backend == Mla::Native) {
            initNativeMla();
            split = r.template allocate<float>(MaxVerifyRows * MlaDecodeSplits * 32 * 514);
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
    void run(Matmul &mm, Attn a, Cache c, const int *base, const int *chosen, int n, B *q, const B *gate,
             B *absorbed, B *latent, float *lse, B *output) {
        const float one = 1, zero = 0;
        // cuBLAS may change the reduction tree when the column count
        // changes. Verify with exactly the two single-row GEMVs used by
        // ordinary decoding, including for the last partial draft.
        int columns = n <= MaxVerifyRows ? 1 : n;
        auto w = static_cast<const B *>(a.kvb.w);
        for (int row = 0; row < n; row += columns)
            GPU(cublasGemmStridedBatchedEx(mm.handle, CUBLAS_OP_N, CUBLAS_OP_N, 512, columns, 192, &one, w,
                                           CUDA_R_16BF, 512, 448 * 512, q + row * 32 * 256, CUDA_R_16BF,
                                           32 * 256, 256, &zero, absorbed + row * 32 * 512, CUDA_R_16BF,
                                           32 * 512, 512, 32, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        if (split) {
            launchMla(mm.stream, c, base, chosen, n, absorbed, q, latent, lse, split);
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
        for (int row = 0; row < n; row += columns)
            GPU(cublasGemmStridedBatchedEx(
                mm.handle, CUBLAS_OP_T, CUBLAS_OP_N, 256, columns, 512, &one, w + 192 * 512, CUDA_R_16BF, 512,
                448 * 512, latent + row * 32 * 512, CUDA_R_16BF, 32 * 512, 512, &zero, output + row * 32 * 256,
                CUDA_R_16BF, 32 * 256, 256, 32, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        mlaGate<<<n * 32, 256, 0, mm.stream>>>(output, gate, lse, a.sink);
    }
};
} // namespace hy
