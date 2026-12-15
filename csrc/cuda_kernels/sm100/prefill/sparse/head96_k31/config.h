#pragma once
#include "kernel.h"

#include <math_constants.h>
#include <cute/tensor.hpp>
#include <kerutils/kerutils.cuh>

#include "cuda_kernels/defines.h"
#include "params.h"

namespace sm100::prefill::sparse::head96_k31 {

using namespace cute;

struct KernelTemplate {

struct TmaParams {
    CUtensorMap tensor_map_q;       // NoPE part of Q
    CUtensorMap tensor_map_o;
    CUtensorMap tensor_map_kv_nope; // NoPE part of the bf16 KV rows: CTA i gathers columns [256*i, 256*(i+1))
    CUtensorMap tensor_map_kv_rope; // RoPE part of the bf16 KV rows: CTA i gathers columns [32*i, 32*(i+1))
};

// Q and K are [NoPE (512), RoPE (64)], both bf16; V is the NoPE part
static constexpr int D_NOPE = 512;
static constexpr int D_ROPE = 64;
static constexpr int D_Q = D_NOPE + D_ROPE;
static constexpr int D_V = 512;
static constexpr float MAX_INIT_VAL = -1e30;    // We use this number as the initial value for mi (max logits) to avoid -inf - (-inf) = nan

static constexpr int H_Q = 128;    // For 2 CTAs
static constexpr int B_TOPK = 64; // For 2 CTAs
static constexpr int NUM_THREADS = 128*4;
// Threads that arrive on bar_clc_empty: in each CTA, warpgroup 0, the 4 KV gather leaders, the 8 valid-mask lanes,
// the CLC thread and the softmax warpgroup; plus CTA0's UMMA thread
static constexpr int NUM_WORKER_THREADS = (128 + 4 + B_TOPK/8 + 1 + 128)*2 + 1;

// 4 K buffers, as in the bf16 head128 prefill. They fit because Q RoPE skips shared memory: it goes global -> registers
// -> TMEM (tcgen05.st), while Q NoPE goes TMA -> SMEM -> UTCCP. With Q RoPE staged in SMEM only 3 would fit.
static constexpr int NUM_K_BUFS = 4;
// The RoPE part has its own buffers: QK^T is its only reader, so it is refilled without waiting for SV
static constexpr int NUM_ROPE_BUFS = 2;
static constexpr int NUM_INDEX_BUFS = 4;

static constexpr int B_EPI = 64;                // Epilogue block size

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
    array_aligned<bf16, B_TOPK*(D_NOPE/2)> K[NUM_K_BUFS];               // NoPE, gathered by TMA, SW128
    array_aligned<bf16, B_TOPK*(D_ROPE/2)> K_rope[NUM_ROPE_BUFS];       // RoPE, gathered by TMA, SW64
    array_aligned<bf16, (H_Q/2)*B_TOPK> S;
    array_aligned<bf16, (H_Q/2)*D_NOPE> Q; // Will be output for epilogue
    float P_exchange[4][(H_Q/2/2)*(B_TOPK/2)];
    float rowwise_max_buf[128], rowwise_li_buf[128];

    CUTE_ALIGNAS(16) char is_k_valid[NUM_INDEX_BUFS][B_TOPK/8];

    transac_bar_t bar_sQ_full, bar_tQ_empty, bar_tQ_full;
    transac_bar_t bar_tQ_rope_full;    // Both CTAs' tcgen05.st of Q RoPE are done
    transac_bar_t bar_tOut_full, bar_tOut_empty;
    transac_bar_t bar_KV_full[NUM_K_BUFS], bar_KV_empty[NUM_K_BUFS];
    transac_bar_t bar_rope_full[NUM_ROPE_BUFS], bar_rope_empty[NUM_ROPE_BUFS];
    transac_bar_t bar_P_empty;
    transac_bar_t bar_QK_done, bar_SV_done;
    transac_bar_t bar_S_O_full;
    transac_bar_t bar_li_full, bar_li_empty;
    transac_bar_t bar_clc_full, bar_clc_empty;
    transac_bar_t bar_valid_full[NUM_INDEX_BUFS], bar_valid_empty[NUM_INDEX_BUFS];

    ku::CLCResponseObj clc_response_obj;
    array_aligned<uint32_t, 1> tmem_start_addr;
};
static_assert(sizeof(SharedMemoryPlan) <= 232448);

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
sparse_attn_fwd_kernel_devfunc(const SparseAttnFwdParams &params, const TmaParams &tma_params);

static void run(const SparseAttnFwdParams& params);

};

}
