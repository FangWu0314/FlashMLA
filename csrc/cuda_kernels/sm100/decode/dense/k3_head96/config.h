#pragma once
#include "kernel.h"

#include <cute/tensor.hpp>
#include <kerutils/kerutils.cuh>

#include "params.h"
#include "cuda_kernels/defines.h"
#include "cuda_kernels/kv_cache_format.h"

namespace sm100::decode::dense::k3_head96 {

using namespace cute;

// A work item: split `split_idx` of a tile
struct WorkItem {
    int req_idx;
    int q_tok_base;         // The first query token of the tile's request
    int lin_base, lin_end;  // The tile's rows are lin_base ~ lin_base+127 (up to lin_end) of the request, row = token*h_q + head
    int split_idx;
    int start_kv, kv_end;   // The keys of this split
    int num_blocks;
};

// Warp roles; each runs its own copy of the work-item loop
enum class Role {
    Softmax, Correction, QKMma, KTma, VTma, SVMma
};

template<bool IS_SPLIT_KV>
struct KernelTemplate {

struct TmaParams {
    CUtensorMap tensor_map_kv;  // The KV pool as [num_kv_slots, 640] bytes, boxes of 64 tokens x 128 B
};

using KVFormat = KVCacheFormat<ModelType::K3>;

static constexpr int D_NOPE = KVFormat::D_NOPE;
static constexpr int D_ROPE = KVFormat::D_ROPE;
static constexpr int D_V = D_NOPE;
static constexpr int MX_GROUP = KVFormat::QUANT_TILE_SIZE;   // Channels of Q / K / V, or keys of P, sharing a ue8m0 scale
static_assert(D_NOPE == 512 && D_ROPE == 64 && MX_GROUP == 32);

// A cluster computes 128 query rows ((token, head) pairs of one request), 64 per CTA, against blocks of 128 keys
// (2 pages). In QK^T, CTA i holds page i of the block; in SV, CTA i holds latent chunks 2p+i (p = 0, 1) of both pages.
static constexpr int M_CTA = 64;
static constexpr int M_CLUSTER = 2*M_CTA;
static constexpr int PAGE_SIZE = 64;
static constexpr int B_KV = 2*PAGE_SIZE;
static constexpr int D_CHUNK = 128;                     // Channels of a latent chunk: one 128 B row of e4m3
static constexpr int NUM_CHUNKS = D_NOPE / D_CHUNK;
static constexpr int SLOT_BYTES = PAGE_SIZE*D_CHUNK;    // One TMA box: 64 tokens x 128 B, SW128
static constexpr int SLOT_ROPE = NUM_CHUNKS;            // Slot 4 of a K stage holds the bf16 RoPE dims (128 B)
static_assert(D_ROPE*sizeof(bf16) == D_CHUNK);

static constexpr int NUM_K_STAGES = 2;
static constexpr int NUM_V_STAGES = 2;
static constexpr int NUM_S_STAGES = 2;      // S in TMEM: QK^T runs up to 2 blocks ahead of softmax
static constexpr int NUM_P_BUFS = 2;        // P (e4m3) in SMEM: softmax(k+1) writes while SV(k) reads
// Two softmax warpgroups take the even / odd blocks and hand the running (m, l) to each other in block order
static constexpr int NUM_SOFTMAX_GROUPS = 2;
static_assert(NUM_S_STAGES == NUM_SOFTMAX_GROUPS && NUM_P_BUFS == NUM_SOFTMAX_GROUPS);

// A K stage (5 slots: 4 latent chunks + RoPE) is loaded and released in 2 parts, in QK^T issue order:
// (RoPE, chunk 0, chunk 1) then (chunk 2, chunk 3), so the loads of K(k+2) start before QK^T(k) is done.
// The RoPE MMAs go first: they initialize S.
static constexpr int NUM_K_PARTS = 2;
static constexpr int K_STAGE_BYTES = (NUM_CHUNKS+1)*SLOT_BYTES;
static constexpr int V_STAGE_BYTES = NUM_CHUNKS*SLOT_BYTES;    // Slot 2p+j: page j of the block, chunk 2p+cta_idx
static constexpr int k_part_num_slots(int part) { return part == 0 ? 3 : 2; }
static constexpr int k_part_slot(int part, int i) { return part == 0 ? (i == 0 ? SLOT_ROPE : i-1) : 2+i; }
// TMA bytes per block, both CTAs (both complete on CTA0's barriers)
static constexpr int k_part_tma_bytes(int part) { return 2*k_part_num_slots(part)*SLOT_BYTES; }
static constexpr int V_TMA_BYTES = 2*V_STAGE_BYTES;

// The running max m moves to the block max only if m is -inf or the block max exceeds it by more than this (log2
// units), so O and l are rescaled only then. Shared by every static-MX softmax of Kimi K3 (prefill and decode).
static constexpr float MAX_STALENESS_LOG2 = 8.0f;

// 16 warps. Softmax: warpgroups 0 (even blocks) and 3 (odd blocks); correction: warpgroup 1. A warp reaches the TMEM
// lanes 32*(warp%4) ~ 32*(warp%4)+31, so each of these warpgroups covers all 128 lanes.
static constexpr int NUM_THREADS = 128*4;
static constexpr int QK_MMA_WARP = 8;   // CTA0 issues QK^T
static constexpr int K_TMA_WARP = 9;    // Also waits for the last tcgen05 commits of a work item
static constexpr int V_TMA_WARP = 10;   // Also allocates TMEM and initializes the barriers
static constexpr int SV_MMA_WARP = 11;  // CTA0 issues SV; in the prologue, builds the scale factor images
// The Q tile is loaded by the softmax warps: the 32-register warps have no room for Q RoPE loads in flight
static constexpr int NUM_PROLOGUE_THREADS = 8*32 + 32;  // Softmax warps (Q tile) + the SV warp
static constexpr int NUM_GROUP_ARRIVES = 2*4;           // One elected arrive per warp of a warpgroup, both CTAs

// setmaxnreg budgets: the 12 softmax / correction warps take more than the 128 average, the other 4 give theirs up
static constexpr int NUM_REGS_SOFTMAX = 160;
static constexpr int NUM_REGS_CORRECTION = 160;
static constexpr int NUM_REGS_OTHER = 32;
static_assert(32*(8*NUM_REGS_SOFTMAX + 4*NUM_REGS_CORRECTION + 4*NUM_REGS_OTHER) <= 65536);

// The tile schedule (int32), built by the caller: a header [num_live_tiles, 0, 0, 0], then a record
// [tile, kv_len, request, first token, first row, end row, 0, 0] per tile, live tiles (kv_len > 0) first
static constexpr int SCHED_HEADER_INTS = 4;
static constexpr int SCHED_RECORD_INTS = 8;

// Tensor memory columns. With M = 128 on 2 CTAs, a [128, N] accumulator takes N/2 columns of each CTA: lanes 0~63
// hold this CTA's 64 rows for the first N/2 columns of N, lanes 64~127 the same rows for the second N/2.
struct tmem_cols {
    //   0 ~ 128: S, 2 stages
    // 128 ~ 384: O, 2 MMAs of N = 256 (channels 0~255, 256~511)
    // 384 ~ 428: Scale factors (UTCCP images): Q and K per latent chunk, V per 256 channels, and P
    static constexpr int S = 0;
    static constexpr int O = S + NUM_S_STAGES*(B_KV/2);
    static constexpr int SFA_QK = O + D_V/2;
    static constexpr int SFB_QK = SFA_QK + NUM_CHUNKS*4;
    static constexpr int SFB_SV = SFB_QK + NUM_CHUNKS*4;
    static constexpr int SFA_SV = SFB_SV + 2*4;
    static constexpr int NUM_COLS = 512;
    static_assert(SFA_SV + 4 <= NUM_COLS);
};

// The prologue's loop-invariant scale factors. They live in P buffer 0: the QK^T warp copies them to TMEM before
// QK^T(0), and softmax writes P(0) only after QK^T(0) is done.
struct PrologueScaleFactors {
    uint32_t sfa_qk[NUM_CHUNKS][128];   // Q, 32x128b UTCCP image: word 4*(r%32) + r/32 holds row r's 4 scales
    uint32_t sfb_qk[NUM_CHUNKS][128];   // K (static, same for every key)
    uint32_t sfb_sv[2][4*128];          // V (static), 128x128b UTCCP image per 256 channels
};

struct KVRings {
    array_aligned<uint8_t, K_STAGE_BYTES, 1024> k[NUM_K_STAGES];
    array_aligned<uint8_t, V_STAGE_BYTES, 1024> v[NUM_V_STAGES];
};

struct SharedMemoryPlan {
    union {
        KVRings kv;
        // The epilogue stages this CTA's 64 output rows here once SV is done with the last block
        array_aligned<uint8_t, sizeof(KVRings), 1024> o_staging;
    };
    array_aligned<uint8_t, M_CTA*D_NOPE, 1024> q_nope;  // e4m3, [4 chunks][64 rows][128 B], SW128
    array_aligned<bf16, M_CTA*D_ROPE, 1024> q_rope;     // [64 rows][64], SW128
    union {
        array_aligned<uint8_t, M_CTA*B_KV, 1024> p[NUM_P_BUFS];    // e4m3, [64 rows][128 keys], SW128
        PrologueScaleFactors prologue_sf;
    };
    array_aligned<uint32_t, 128, 128> sfa_sv[NUM_P_BUFS];  // P's scales, 32x128b UTCCP image

    // One float per thread of a warpgroup
    float max_exchange[NUM_SOFTMAX_GROUPS][128];    // Between the 2 warps holding a row's 2 key halves
    float li_exchange[128];                         // The same, for l in the epilogue (correction warps)
    float m_handoff[NUM_SOFTMAX_GROUPS][128];       // [the group that wrote it]: m after its last block
    float l_handoff[NUM_SOFTMAX_GROUPS][128];       // [the group that wrote it]: l after its last block
    float o_scale[NUM_SOFTMAX_GROUPS][128];         // [the group that wrote it]: the O scale of its last block

    transac_bar_t bar_k_full[NUM_K_PARTS][NUM_K_STAGES], bar_k_empty[NUM_K_PARTS][NUM_K_STAGES];
    transac_bar_t bar_v_full[NUM_V_STAGES], bar_v_empty[NUM_V_STAGES];
    transac_bar_t bar_s_full[NUM_S_STAGES], bar_s_empty[NUM_S_STAGES];
    transac_bar_t bar_p_full[NUM_P_BUFS], bar_sv_done[NUM_P_BUFS];
    transac_bar_t bar_o_ready[NUM_P_BUFS];  // The correction warps released O to SV(k), k % 2
    transac_bar_t bar_o_scale_full[NUM_SOFTMAX_GROUPS], bar_o_scale_empty[NUM_SOFTMAX_GROUPS];
    transac_bar_t bar_m_ready[NUM_SOFTMAX_GROUPS], bar_l_ready[NUM_SOFTMAX_GROUPS];
    transac_bar_t bar_q_full;   // The Q tile and the prologue scale factors of both CTAs are in SMEM

    array_aligned<uint32_t, 1> tmem_start_addr;
};
static_assert(sizeof(PrologueScaleFactors) <= M_CTA*B_KV);
static_assert(M_CTA*(D_V*sizeof(float) + 16) <= sizeof(KVRings));   // The split-KV epilogue's staging

// Named barriers (CUTLASS adds 8 to these ids, so 0 ~ 7 are available)
struct barrier_ids {
    static constexpr int SOFTMAX_PAIR_SYNC = 0;     // 0 ~ 3: warps 0 <-> 2 and 1 <-> 3 of softmax group g, id 2*g + (warp%2)
    static constexpr int PROLOGUE_SYNC = 4;
    static constexpr int EPILOGUE_SYNC = 5;
    static constexpr int CORRECTION_PAIR_SYNC = 6;  // 6 ~ 7: correction warps 4 <-> 6 and 5 <-> 7
};

template<Role ROLE>
static __device__ void run_role(const DenseAttnDecodeParams &params, const TmaParams &tma_params, SharedMemoryPlan &smem);

static __device__ void
dense_attn_decode_kernel_devfunc(const DenseAttnDecodeParams &params, const TmaParams &tma_params);

static void run(const DenseAttnDecodeParams &params);

};

}
