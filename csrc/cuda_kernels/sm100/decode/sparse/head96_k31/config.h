#pragma once
#include "kernel.h"

#include <math_constants.h>
#include <cute/tensor.hpp>
#include <kerutils/kerutils.cuh>

#include "cuda_kernels/defines.h"
#include "params.h"
#include "cuda_kernels/kv_cache_format.h"
#include "cuda_kernels/sm100/dequant_utils.cuh"
#include "cuda_kernels/sm100/kv_cache_utils.cuh"

namespace sm100::decode::sparse::head96_k31 {

using namespace cute;

template<SparseAttnFwdMode FWD_MODE, ModelType MODEL_TYPE>
struct KernelTemplate {

static_assert(is_decode_v<FWD_MODE>);

struct TmaParams {
    CUtensorMap tensor_map_q;       // NoPE part of Q
    CUtensorMap tensor_map_q_rope;  // RoPE part of Q
    CUtensorMap tensor_map_o;
    CUtensorMap tensor_map_o_accum;
    CUtensorMap tensor_map_kv_quant_part[2];        // One map per CTA: each CTA of the pair gathers its half of the token's NoPE part
    CUtensorMap tensor_map_kv_rope;  // The bf16 RoPE part of the tokens, read by both CTAs
};

using KVFormat = KVCacheFormat<MODEL_TYPE>;         // Format of `kv`

// Q and K are [NoPE (fp8 in KV cache, dequantized to bf16), RoPE (bf16 in KV cache)]; V is the NoPE part
static constexpr int D_Q = KVFormat::D_QK;
static constexpr int D_NOPE = KVFormat::D_FP8;
static constexpr int D_ROPE = KVFormat::D_ROPE;
static constexpr int D_V = 512;
static_assert(D_NOPE + D_ROPE == D_Q && D_NOPE == D_V);
static constexpr float MAX_INIT_VAL = -1e30;    // We use this number as the initial value for mi (max logits) to avoid -inf - (-inf) = nan

static constexpr int H_Q = 128;    // For 2 CTAs
static constexpr int B_TOPK = 64; // For 2 CTAs
static constexpr int NUM_THREADS = 128*4;
static constexpr int NUM_WORKER_THREADS = (128 + 128 + 1 + 32 + 32 + 1 + 128)*2 - 1;

// 2 (half-)KV buffers with two raw KV buffers
static constexpr int NUM_K_BUFS = 2;
static constexpr int NUM_RAW_K_BUFS = 2;
// The RoPE part has its own buffers: QK^T is its only reader, so it is refilled without waiting for SV
static constexpr int NUM_ROPE_BUFS = 2;
static constexpr int NUM_INDEX_BUFS = 4;

// CTA0 gathers raw and stages scales separately; CTA1 gathers raw + trailing scales.
template<int CTA> using KVPart = KVCachePart<KVFormat, 2, CTA>;
static constexpr int RAW_TOKEN_SMEM_STRIDE = KVFormat::QUANT_BYTES/2 + 32;
// One tma_gather4 writes its 4 rows RAW_TOKEN_SMEM_STRIDE apart, and its destination must be 128 B aligned
static_assert(4 * RAW_TOKEN_SMEM_STRIDE % 128 == 0);
static constexpr int SCALE_STAGE_ROW_BYTES = KVPart<0>::NUM_SCALES;
// The scale stage follows the entire TMA tile, including its zero-filled padding.
static constexpr int SCALE_STAGE_OFFSET = B_TOPK * RAW_TOKEN_SMEM_STRIDE;
static constexpr int RAW_BUFFER_BYTES = SCALE_STAGE_OFFSET + B_TOPK * SCALE_STAGE_ROW_BYTES;
using Dequantizer = KVBlockDequantizer<KVFormat, D_NOPE/2, B_TOPK, RAW_TOKEN_SMEM_STRIDE, RAW_TOKEN_SMEM_STRIDE>;

static constexpr int B_EPI = 64;                // Epilogue block size for non-splitkv decoding
static constexpr int B_EPI_SPLITKV = 32;        // Epilogue block size for splitkv decoding
static constexpr int NUM_EPI_SPLITKV_BUFS = 4;  // The number of epilogue buffers for splitkv decoding
static_assert((H_Q/2)*D_NOPE*sizeof(bf16) >= NUM_EPI_SPLITKV_BUFS*(H_Q/2)*(B_EPI_SPLITKV*2)*sizeof(float));

// Dual GEMM splits the QK^T reduction dimension between the two CTAs. CTA i holds NoPE[256*i : 256*(i+1)] and
// RoPE[32*i : 32*(i+1)] of every token in the block, and TMEM rows 64*i ~ 64*(i+1) of Q hold the same dims
// (for this CTA's 64 heads). The RoPE part is a separate K32 GEMM since it is stored in SW64 instead of SW128.

// Tensor memory columns
struct tmem_cols {
    //   0 ~ 256: Output accumulator
    // 256 ~ 384: Q (NoPE)
    // 384 ~ 400: Q (RoPE)
    // 400 ~ 464: P
    static constexpr int O = 0;
    static constexpr int Q = 256;
    static constexpr int Q_ROPE = Q + D_NOPE/2/2;
    static constexpr int P = Q_ROPE + D_ROPE/2/2;
};

struct SharedMemoryPlan {
    array_aligned<bf16, B_TOPK*(D_NOPE/2)> K[NUM_K_BUFS];               // NoPE, dequantized by the dequant warpgroup, SW128
    array_aligned<bf16, B_TOPK*(D_ROPE/2)> K_rope[NUM_ROPE_BUFS];       // RoPE, copied from the KV cache by TMA, SW64
    array_aligned<bf16, (H_Q/2)*B_TOPK> S;
    array_aligned<bf16, (H_Q/2)*D_NOPE> Q; // Will be output for epilogue
    array_aligned<bf16, (H_Q/2)*D_ROPE> Q_rope;
    array_aligned<uint8_t, RAW_BUFFER_BYTES, 128> K_raw[NUM_RAW_K_BUFS];
    float P_exchange[4][(H_Q/2/2)*(B_TOPK/2)];
    float rowwise_max_buf[128], rowwise_li_buf[128];

    CUTE_ALIGNAS(16) char is_k_valid[NUM_INDEX_BUFS][B_TOPK/8];
    CUTE_ALIGNAS(16) int tma_coord[NUM_INDEX_BUFS][B_TOPK];
    
    transac_bar_t bar_sQ_full, bar_tQ_empty, bar_tQ_full;
    transac_bar_t bar_tOut_full, bar_tOut_empty;
    transac_bar_t bar_KV_full[NUM_K_BUFS], bar_KV_empty[NUM_K_BUFS];
    transac_bar_t bar_rope_full[NUM_ROPE_BUFS], bar_rope_empty[NUM_ROPE_BUFS];
    transac_bar_t bar_P_empty;
    transac_bar_t bar_QK_done, bar_SV_done;
    transac_bar_t bar_S_O_full;
    transac_bar_t bar_li_full, bar_li_empty;

    // The following barriers are only used without splitKV
    transac_bar_t bar_clc_full, bar_clc_empty;

    transac_bar_t bar_raw_KV_full[NUM_RAW_K_BUFS], bar_raw_KV_empty[NUM_RAW_K_BUFS];
    transac_bar_t bar_valid_coord_full[NUM_INDEX_BUFS], bar_valid_coord_empty[NUM_INDEX_BUFS];

    ku::CLCResponseObj clc_response_obj;
    array_aligned<uint32_t, 1> tmem_start_addr;
};

using TiledMMA_P = decltype(make_tiled_mma(
    SM100_MMA_F16BF16_2x1SM_TS_NOELECT<bf16, bf16, float, H_Q, B_TOPK*2, UMMA::Major::K, UMMA::Major::K>{}
)); // *2 for dual gemm

using TiledMMA_O = decltype(make_tiled_mma(
    SM100_MMA_F16BF16_2x1SM_SS_NOELECT<bf16, bf16, float, H_Q, 256, UMMA::Major::K, UMMA::Major::MN>{},
    Layout<Shape<_1, _1, _1>>{},
    Tile<Int<128>, Layout<Shape<_128, _2, _2>, Stride<_1, _256, _128>>, _16>{}  // We use this permutation layout to let CTA0 takes V[:, 0:256] and CTA1 takes V[:, 256:512]
));

struct barrier_ids {
    static constexpr int WG0_SYNC = 0;
    static constexpr int WG4_SYNC = 1;
    static constexpr int WG4_WARP02_SYNC = 2;
    static constexpr int WG4_WARP13_SYNC = 3;
};

static __device__ void
sparse_attn_fwd_kernel_devfunc(const SparseAttnDecodeParams &params, const TmaParams &tma_params);

static void run(const SparseAttnDecodeParams& params);

};

}
