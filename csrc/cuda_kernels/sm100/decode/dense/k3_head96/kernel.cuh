/*
Dense MLA Decoding on the Kimi K3 static-MX KV cache — SM100

Absorbed MLA attention (d_qk = 576: 512 NoPE + 64 RoPE, d_v = 512) for decoding and multi-token verification on
the paged KV cache of Kimi K3 (64 tokens per page). A token row is 640 B: the NoPE part in e4m3, with 16 static ue8m0
scales per layer (one per 32 channels) passed separately, then the RoPE part in bf16.

- Q NoPE is quantized to MXFP8 in the kernel: a ue8m0 scale per 32 channels, rounded up.
- QK^T: the NoPE part is a block-scaled MXFP8 UMMA, the RoPE part a bf16 UMMA.
- P = exp2(S - m) is quantized to e4m3 with a ue8m0 scale per 32 keys, folded into the exp2 argument. SV is a
  block-scaled MXFP8 UMMA, V being the NoPE part of the KV rows as an MN-major operand.
- The running max moves only when a block's max exceeds it by more than MAX_STALENESS_LOG2.
- Persistent clusters run the live (tile, split) items of the caller's tile schedule. A tile is 128 query rows,
  i.e. (token, head) pairs of one request; each row stops at its own kv_len (q_kv_len[token]).

Template parameters:
  IS_SPLIT_KV — The keys of each tile are split into n_split ranges, written as fp32 partials (o_accum, lse_accum)
                that the combine kernel reduces

Grid: [2*n_launch, 1, 1], Cluster: [2, 1, 1], PDL
NUM_THREADS=512 (4 warpgroups, see the warp roles in config.h)

I/O: See DenseAttnDecodeParams in csrc/params.h
*/
#pragma once
#include "kernel.h"

#include <math_constants.h>
#include <cuda_fp8.h>
#include <cute/tensor.hpp>
#include <cute/arch/copy_sm100.hpp>
#include <cute/arch/copy_sm100_tma.hpp>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/arch/arch.h>

#include "params.h"
#include "cuda_kernels/defines.h"
#include "cuda_kernels/utils.h"
#include "cuda_kernels/sm100/common_subroutine.h"

#include "config.h"

namespace sm100::decode::dense::k3_head96 {

using namespace cute;

// ===== Shared memory and synchronization =====

CUTE_DEVICE uint32_t smem_addr(const void* ptr) {
    return cute::cast_smem_ptr_to_uint(ptr);
}

CUTE_DEVICE void st_shared_u16(uint32_t addr, uint32_t val) {
    asm volatile("st.shared.u16 [%0], %1;" :: "r"(addr), "h"((uint16_t)val) : "memory");
}

CUTE_DEVICE void st_shared_u32(uint32_t addr, uint32_t val) {
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(addr), "r"(val) : "memory");
}

CUTE_DEVICE void st_shared_f32(uint32_t addr, float val) {
    asm volatile("st.shared.f32 [%0], %1;" :: "r"(addr), "f"(val) : "memory");
}

CUTE_DEVICE float ld_shared_f32(uint32_t addr) {
    float val;
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(val) : "r"(addr) : "memory");
    return val;
}

CUTE_DEVICE void st_shared_v2(uint32_t addr, uint32_t v0, uint32_t v1) {
    asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(addr), "r"(v0), "r"(v1) : "memory");
}

CUTE_DEVICE void st_shared_v4(uint32_t addr, uint4 val) {
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
}

CUTE_DEVICE uint4 ld_shared_v4(uint32_t addr) {
    uint4 val;
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w) : "r"(addr) : "memory");
    return val;
}

CUTE_DEVICE void st_global_v4(void* ptr, uint4 val) {
    asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
}

// Arrive on CTA0's copy of `bar` (CTA1 arrives remotely, as CUTLASS's 2-SM UMMA pipelines do). An explicit
// .release.cluster arrive costs a MEMBAR.ALL.GPU per arrive, on the critical path of every block.
CUTE_DEVICE void arrive_on_cta0(transac_bar_t &bar, int cta_idx) {
    if (cta_idx == 0) {
        bar.arrive();
    } else {
        bar.arrive(0u);
    }
}

// ===== UMMA =====

CUTE_DEVICE uint64_t make_smem_desc(uint32_t addr, UMMA::LayoutType layout_type, uint32_t lbo_bytes, uint32_t sbo_bytes) {
    UMMA::SmemDescriptor desc;
    desc.start_address_ = addr >> 4;
    desc.leading_byte_offset_ = lbo_bytes >> 4;
    desc.stride_byte_offset_ = sbo_bytes >> 4;
    desc.version_ = 1;
    desc.base_offset_ = 0;
    desc.lbo_mode_ = 0;
    desc.layout_type_ = (uint8_t)layout_type;
    return desc.desc_;
}

// SW128 K-major operand: 128 B rows, groups of 8 rows 1024 B apart. One MMA's K slice starts (K offset in bytes)/16 later.
CUTE_DEVICE uint64_t make_sw128_k_major_desc(uint32_t addr) {
    return make_smem_desc(addr, UMMA::LayoutType::SWIZZLE_128B, 0, 1024);
}

// SW128 MN-major operand (V): 128 B along N (channels), groups of 8 rows along K (keys) 1024 B apart
CUTE_DEVICE uint64_t make_sw128_mn_major_desc(uint32_t addr) {
    return make_smem_desc(addr, UMMA::LayoutType::SWIZZLE_128B, 128*128, 1024);
}

// UTCCP source of a scale factor image: 16 B rows, groups of 8 rows 128 B apart
CUTE_DEVICE uint64_t make_sf_desc(uint32_t addr) {
    return make_smem_desc(addr, UMMA::LayoutType::SWIZZLE_NONE, 0, 128);
}

// Instruction descriptors, with the bit fields of cute::UMMA::InstrDescriptor and InstrDescriptorBlockScaled.
// bf16 x bf16 -> fp32, both operands K-major
template<int M, int N>
CUTE_HOST_DEVICE constexpr uint32_t make_bf16_idesc() {
    return (1u << 4)                        // c_format: F32
         | (1u << 7)                        // a_format: BF16
         | (1u << 10)                       // b_format: BF16
         | ((uint32_t)(N >> 3) << 17)
         | ((uint32_t)(M >> 4) << 24);
}

// e4m3 x e4m3 -> fp32 with ue8m0 scales, A K-major. A TMEM scale word holds the scales of 4 consecutive 32-element
// K groups; sf_id picks the byte that this MMA (K = 32) uses.
template<int M, int N, bool B_MN_MAJOR>
CUTE_HOST_DEVICE constexpr uint32_t make_mxf8_idesc(int sf_id) {
    return ((uint32_t)sf_id << 4)           // b_sf_id
         | ((uint32_t)B_MN_MAJOR << 16)     // b_major
         | ((uint32_t)(N >> 3) << 17)
         | (1u << 23)                       // scale_format: UE8M0
         | ((uint32_t)(M >> 4) << 24)
         | ((uint32_t)sf_id << 29);         // a_sf_id
}

// tcgen05.mma.cta_group::2.kind::f16, both operands in SMEM
CUTE_DEVICE void utcmma_bf16_2x1sm_ss(uint64_t desc_a, uint64_t desc_b, uint32_t tmem_c, bool accumulate, uint32_t idesc) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
        "}\n"
        :: "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"((uint32_t)accumulate)
    );
}

// tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale, both operands in SMEM. cute::SM100_MMA_MXF8F6F4_2x1SM_SS
// only takes M = 256, and this kernel's MMAs have M = 128 (64 rows per CTA).
CUTE_DEVICE void utcmma_mxf8_2x1sm_ss(uint64_t desc_a, uint64_t desc_b, uint32_t tmem_c, bool accumulate, uint32_t idesc, uint32_t tmem_sfa, uint32_t tmem_sfb) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%5], [%6], p;\n\t"
        "}\n"
        :: "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"((uint32_t)accumulate), "r"(tmem_sfa), "r"(tmem_sfb)
    );
}

// ===== Numerics =====

// The ue8m0 exponent of a group with absolute max `amax`, rounded up so that the group fits e4m3 (max 448):
// clamp(ceil(log2(max(amax, 1e-10) / 448)) + 127, 1, 254), exact on the fp32 bits
CUTE_DEVICE int ue8m0_ceil_exp(float amax) {
    float x = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
    int e = ((__float_as_int(x) + 0x7FFFFF) >> 23) & 0xFF;
    return min(max(e, 1), 254);
}

// 2^(127 - e), the reciprocal of a ue8m0 scale
CUTE_DEVICE float ue8m0_rcp(int e) {
    return __int_as_float((254 - e) << 23);
}

// 2^(e - 127), a ue8m0 scale
CUTE_DEVICE float ue8m0_value(int e) {
    return __int_as_float(e << 23);
}

// cvt.rn.satfinite.e4m3x2.f32: lo in byte 0, hi in byte 1
CUTE_DEVICE uint32_t float2_to_e4m3x2(float lo, float hi) {
    return __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}

CUTE_DEVICE float bf16_lo_to_float(uint32_t bf16x2) {
    return __uint_as_float(bf16x2 << 16);
}

CUTE_DEVICE float bf16_hi_to_float(uint32_t bf16x2) {
    return __uint_as_float(bf16x2 & 0xFFFF0000u);
}

template<int N>
CUTE_DEVICE float tree_max(const float* vals) {
    float t[N/2];
    CUTE_UNROLL
    for (int i = 0; i < N/2; ++i)
        t[i] = fmaxf(vals[2*i], vals[2*i+1]);
    CUTE_UNROLL
    for (int n = N/4; n >= 1; n /= 2) {
        CUTE_UNROLL
        for (int i = 0; i < n; ++i)
            t[i] = fmaxf(t[2*i], t[2*i+1]);
    }
    return t[0];
}

// ===== Work items =====

struct SchedRecord {
    int kv_len;             // The largest kv_len of the tile's rows
    int req_idx, q_tok_base, lin_base, lin_end;
};

template<typename K>
CUTE_DEVICE SchedRecord load_sched_record(const int* sched, int logical_tile) {
    const int* rec = sched + K::SCHED_HEADER_INTS + logical_tile*K::SCHED_RECORD_INTS;
    int4 a = __ldg((const int4*)rec);
    int2 b = __ldg((const int2*)(rec + 4));
    return {a.y, a.z, a.w, b.x, b.y};
}

// Split `split_idx` takes ceil(blocks / n_split) of the tile's 128-key blocks
template<typename K, bool IS_SPLIT_KV>
CUTE_DEVICE WorkItem make_work_item(const SchedRecord &rec, int split_idx, int n_split) {
    int start_kv = 0, kv_end = rec.kv_len;
    if constexpr (IS_SPLIT_KV) {
        int num_tile_blocks = ku::ceil_div(rec.kv_len, (int)K::B_KV);
        int blocks_per_split = max(1, ku::ceil_div(num_tile_blocks, n_split));
        start_kv = split_idx*blocks_per_split*K::B_KV;
        kv_end = min(rec.kv_len, start_kv + blocks_per_split*K::B_KV);
    }
    int num_blocks = ku::ceil_div(max(0, kv_end - start_kv), (int)K::B_KV);
    return {rec.req_idx, rec.q_tok_base, rec.lin_base, rec.lin_end, split_idx, start_kv, kv_end, num_blocks};
}

// The physical page holding keys [key0, key0+64). Keys past kv_end and unmapped pages read oob_page, which lies past
// the end of the TMA tensor, so TMA fills it with zeros.
template<typename K>
CUTE_DEVICE int page_of_keys(const int* block_table_row, int oob_page, int key0, int kv_end) {
    int page = key0 < kv_end ? __ldg(block_table_row + key0/K::PAGE_SIZE) : -1;
    return page >= 0 ? page : oob_page;
}

// LSE +inf for the rows of an item without keys; without split-KV, zero output rows too (a split's partials are not
// read by the combine when its LSE is +inf). Run by warpgroup 0.
template<typename K, bool IS_SPLIT_KV>
CUTE_DEVICE void write_empty_rows(const DenseAttnDecodeParams &params, const WorkItem &item, int cta_idx, int warp_idx, int lane_idx) {
    const int cta_lin0 = item.lin_base + cta_idx*K::M_CTA;
    const int lin = cta_lin0 + (warp_idx%2)*32 + lane_idx;
    if (warp_idx/2 == 0 && lin < item.lin_end) {
        int tok = item.q_tok_base + lin/params.h_q;
        int head = lin%params.h_q;
        int64_t out_unit = IS_SPLIT_KV ? (int64_t)tok*params.n_split + item.split_idx : tok;
        (IS_SPLIT_KV ? params.lse_accum : params.lse)[out_unit*params.h_q + head] = CUDART_INF_F;
    }
    if constexpr (!IS_SPLIT_KV) {
        // The CTA's rows are contiguous output rows
        constexpr int ROW_BYTES = K::D_V*sizeof(bf16);
        int num_bytes = max(0, min(K::M_CTA, item.lin_end - cta_lin0)) * ROW_BYTES;
        char* base = (char*)(params.out + ((int64_t)item.q_tok_base*params.h_q + cta_lin0)*K::D_V);
        CUTE_NO_UNROLL
        for (int offset = (warp_idx*32 + lane_idx)*16; offset < num_bytes; offset += 128*16) {
            st_global_v4(base + offset, make_uint4(0, 0, 0, 0));
        }
    }
}

// ===== Prologue =====

// Rows 8*wq ~ 8*wq+7 of this CTA's Q (wq = 0~7 over the 8 softmax warps). Q NoPE is quantized to e4m3 with a ue8m0
// scale per 32 channels, rounded up, into the SW128 Q tile, with the 32x128b UTCCP image of the scales: lane l holds
// channels 8*l ~ 8*l+7 of each 256-channel half row, so a 32-channel group sits in 4 lanes. Q RoPE is copied as is
// (SW128, 8 lanes per row). Rows past the tile's end get zeros, with scale 1.
template<typename K>
CUTE_DEVICE void load_q_tile(typename K::SharedMemoryPlan &smem, const DenseAttnDecodeParams &params, const WorkItem &item, int cta_idx, int wq, int lane_idx) {
    const int cta_lin0 = item.lin_base + cta_idx*K::M_CTA;
    // Where (token, head) row lin of the tile starts in a [T, h_q, d] tensor; a row past the tile's end reads the
    // first token of the request, then is zeroed
    auto row_offset = [&](int lin, int stride_t, int stride_h) -> int64_t {
        const bool is_valid = lin < item.lin_end;
        int tok = item.q_tok_base + (is_valid ? lin/params.h_q : 0);
        int head = is_valid ? lin%params.h_q : 0;
        return (int64_t)tok*stride_t + (int64_t)head*stride_h;
    };

    // All loads first
    uint4 raw[8][2];
    bool is_valid[8];
    CUTE_UNROLL
    for (int i = 0; i < 8; ++i) {
        int lin = cta_lin0 + wq*8 + i;
        is_valid[i] = lin < item.lin_end;
        const bf16* src = params.q_nope + row_offset(lin, params.stride_q_nope_t, params.stride_q_nope_h) + lane_idx*8;
        raw[i][0] = __ldg((const uint4*)src);
        raw[i][1] = __ldg((const uint4*)(src + K::D_NOPE/2));
    }
    uint4 rope[2];
    bool is_rope_valid[2];
    CUTE_UNROLL
    for (int j = 0; j < 2; ++j) {
        int lin = cta_lin0 + wq*8 + 4*j + lane_idx/8;
        is_rope_valid[j] = lin < item.lin_end;
        rope[j] = __ldg((const uint4*)(params.q_rope + row_offset(lin, params.stride_q_rope_t, params.stride_q_rope_h) + (lane_idx%8)*8));
    }

    const uint32_t q_rope_addr = smem_addr(smem.q_rope.data());
    CUTE_UNROLL
    for (int j = 0; j < 2; ++j) {
        int row = wq*8 + 4*j + lane_idx/8;
        st_shared_v4(q_rope_addr + row*128 + (((lane_idx%8) ^ (row%8))*16), is_rope_valid[j] ? rope[j] : make_uint4(0, 0, 0, 0));
    }

    const uint32_t q_nope_addr = smem_addr(smem.q_nope.data());
    const int unit = (lane_idx%16) / 2;     // The 16 B unit of the 128 B row
    CUTE_UNROLL
    for (int i = 0; i < 8; ++i) {
        const int row = wq*8 + i;
        CUTE_UNROLL
        for (int half = 0; half < 2; ++half) {
            const uint4 r = raw[i][half];
            uint32_t x[4] = {r.x, r.y, r.z, r.w};
            // Integer max of the sign-cleared bf16 bits (|x| of non-NaN floats orders like them), over the group's 4 lanes
            uint32_t amax_bits = 0;
            CUTE_UNROLL
            for (int j = 0; j < 4; ++j) {
                x[j] = is_valid[i] ? x[j] : 0u;
                amax_bits = max(amax_bits, x[j] & 0x7FFF0000u);
                amax_bits = max(amax_bits, (x[j] << 16) & 0x7FFF0000u);
            }
            amax_bits = max(amax_bits, __shfl_xor_sync(0xffffffff, amax_bits, 1));
            amax_bits = max(amax_bits, __shfl_xor_sync(0xffffffff, amax_bits, 2));
            const int sf_exp = ue8m0_ceil_exp(__uint_as_float(amax_bits));
            const float2 rcp = {ue8m0_rcp(sf_exp), ue8m0_rcp(sf_exp)};

            uint32_t words[2];
            CUTE_UNROLL
            for (int j = 0; j < 2; ++j) {
                float2 a = ku::float2_mul({bf16_lo_to_float(x[2*j]), bf16_hi_to_float(x[2*j])}, rcp);
                float2 b = ku::float2_mul({bf16_lo_to_float(x[2*j+1]), bf16_hi_to_float(x[2*j+1])}, rcp);
                words[j] = float2_to_e4m3x2(a.x, a.y) | (float2_to_e4m3x2(b.x, b.y) << 16);
            }
            const int chunk = 2*half + lane_idx/16;
            st_shared_v2(
                q_nope_addr + chunk*(K::M_CTA*K::D_CHUNK) + row*K::D_CHUNK + ((unit ^ (row%8))*16) + (lane_idx%2)*8,
                words[0], words[1]
            );

            // The scale word of (row, chunk): the exponents of the chunk's 4 groups, held by lanes 0/4/8/12 of the chunk
            int e4 = __shfl_xor_sync(0xffffffff, sf_exp, 4);
            int e8 = __shfl_xor_sync(0xffffffff, sf_exp, 8);
            int e12 = __shfl_xor_sync(0xffffffff, e4, 8);
            uint32_t sf_word = is_valid[i] ? (uint32_t)(sf_exp | (e4 << 8) | (e8 << 16) | (e12 << 24)) : 0x7F7F7F7Fu;
            if (lane_idx%16 == 0) {
                st_shared_u32(smem_addr(&smem.prologue_sf.sfa_qk[chunk][(row%32)*4 + row/32]), sf_word);
            }
        }
    }
}

// The SV warp's part of the prologue: the scale factor images of the static K and V scales, the Q scales of the absent
// rows 64~127 (1.0), and zeroed P scale buffers
template<typename K>
CUTE_DEVICE void build_scale_factor_images(typename K::SharedMemoryPlan &smem, const DenseAttnDecodeParams &params, int lane_idx) {
    uint32_t kv_scale_words[4];     // Channel groups 4c ~ 4c+3 in word c
    CUTE_UNROLL
    for (int c = 0; c < 4; ++c)
        kv_scale_words[c] = __ldg((const uint32_t*)params.kv_scale + c);

    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
        int t = i*32 + lane_idx;    // A word of a 32x128b image
        CUTE_UNROLL
        for (int chunk = 0; chunk < K::NUM_CHUNKS; ++chunk) {
            st_shared_u32(smem_addr(&smem.prologue_sf.sfb_qk[chunk][t]), kv_scale_words[chunk]);
            if (t%4 >= 2) {
                st_shared_u32(smem_addr(&smem.prologue_sf.sfa_qk[chunk][t]), 0x7F7F7F7Fu);
            }
        }
        CUTE_UNROLL
        for (int b = 0; b < K::NUM_P_BUFS; ++b)
            st_shared_u32(smem_addr(&smem.sfa_sv[b][t]), 0u);
    }
    // V: per 256 channels, lane d of the 128x128b image holds the scales of channels 128*(d/64) + 32*w ~ +31 in word w,
    // the same for its 4 K groups
    CUTE_UNROLL
    for (int r = 0; r < 16; ++r) {
        int idx = r*32 + lane_idx;
        int d = idx/4, w = idx%4;
        uint32_t s0 = ((d < 64 ? kv_scale_words[0] : kv_scale_words[1]) >> (8*w)) & 0xFF;
        uint32_t s1 = ((d < 64 ? kv_scale_words[2] : kv_scale_words[3]) >> (8*w)) & 0xFF;
        st_shared_u32(smem_addr(&smem.prologue_sf.sfb_sv[0][idx]), s0*0x01010101u);
        st_shared_u32(smem_addr(&smem.prologue_sf.sfb_sv[1][idx]), s1*0x01010101u);
    }
}

// ===== TMA producers =====

template<typename K>
CUTE_DEVICE void tma_load_slot(const CUtensorMap* tensor_map, transac_bar_t &bar, uint8_t* dst, int chunk, int page) {
    // EVICT_LAST: other clusters read the same pages
    SM100_TMA_2SM_LOAD_2D::copy(
        tensor_map, (uint64_t*)&bar, (uint64_t)TMA::CacheHintSm90::EVICT_LAST,
        dst, chunk*K::D_CHUNK, page*K::PAGE_SIZE
    );
}

// K(k) into K stage k%2: this CTA's page (4 latent chunks + RoPE), each part as soon as QK^T(k-2) is done with it
template<typename K>
CUTE_DEVICE void run_k_producer(typename K::SharedMemoryPlan &smem, const DenseAttnDecodeParams &params, const CUtensorMap* tensor_map, const WorkItem &item, int cta_idx) {
    const int* block_table_row = params.block_table + (int64_t)item.req_idx*params.stride_block_table;
    const int oob_page = ku::ceil_div(params.num_kv_slots, (int)K::PAGE_SIZE) + 1;
    CUTE_NO_UNROLL
    for (int k = 0; k < item.num_blocks; ++k) {
        const int stage = k % K::NUM_K_STAGES;
        const int page = page_of_keys<K>(block_table_row, oob_page, item.start_kv + k*K::B_KV + cta_idx*K::PAGE_SIZE, item.kv_end);
        uint8_t* stage_ptr = smem.kv.k[stage].data();
        CUTE_UNROLL
        for (int part = 0; part < K::NUM_K_PARTS; ++part) {
            if (k >= K::NUM_K_STAGES) {
                smem.bar_k_empty[part][stage].wait(((k - K::NUM_K_STAGES) / K::NUM_K_STAGES) & 1);
            }
            if (cta_idx == 0) {
                smem.bar_k_full[part][stage].arrive_and_expect_tx(K::k_part_tma_bytes(part));
            }
            CUTE_UNROLL
            for (int i = 0; i < K::k_part_num_slots(part); ++i) {
                const int slot = K::k_part_slot(part, i);
                tma_load_slot<K>(tensor_map, smem.bar_k_full[part][stage], stage_ptr + slot*K::SLOT_BYTES, slot, page);
            }
        }
    }
}

// V(k) into V stage k%2 as soon as SV(k-2) is done: slot 2p+j holds page j of the block, latent chunk 2p+cta_idx
template<typename K>
CUTE_DEVICE void run_v_producer(typename K::SharedMemoryPlan &smem, const DenseAttnDecodeParams &params, const CUtensorMap* tensor_map, const WorkItem &item, int cta_idx) {
    const int* block_table_row = params.block_table + (int64_t)item.req_idx*params.stride_block_table;
    const int oob_page = ku::ceil_div(params.num_kv_slots, (int)K::PAGE_SIZE) + 1;
    CUTE_NO_UNROLL
    for (int k = 0; k < item.num_blocks; ++k) {
        const int stage = k % K::NUM_V_STAGES;
        if (k >= K::NUM_V_STAGES) {
            smem.bar_v_empty[stage].wait(((k - K::NUM_V_STAGES) / K::NUM_V_STAGES) & 1);
        }
        const int key0 = item.start_kv + k*K::B_KV;
        const int pages[2] = {
            page_of_keys<K>(block_table_row, oob_page, key0, item.kv_end),
            page_of_keys<K>(block_table_row, oob_page, key0 + K::PAGE_SIZE, item.kv_end)
        };
        if (cta_idx == 0) {
            smem.bar_v_full[stage].arrive_and_expect_tx(K::V_TMA_BYTES);
        }
        uint8_t* stage_ptr = smem.kv.v[stage].data();
        CUTE_UNROLL
        for (int pair = 0; pair < 2; ++pair) {
            CUTE_UNROLL
            for (int j = 0; j < 2; ++j) {
                tma_load_slot<K>(tensor_map, smem.bar_v_full[stage], stage_ptr + (2*pair + j)*K::SLOT_BYTES, 2*pair + cta_idx, pages[j]);
            }
        }
    }
}

// The tcgen05 commits that nobody else is sure to wait for (the last K / V releases and SV completions), so the next
// work item can initialize the barriers again
template<typename K>
CUTE_DEVICE void wait_for_last_commits(typename K::SharedMemoryPlan &smem, int num_blocks) {
    CUTE_UNROLL
    for (int part = 0; part < K::NUM_K_PARTS; ++part) {
        CUTE_NO_UNROLL
        for (int k = max(num_blocks - K::NUM_K_STAGES, 0); k < num_blocks; ++k)
            smem.bar_k_empty[part][k % K::NUM_K_STAGES].wait((k / K::NUM_K_STAGES) & 1);
    }
    CUTE_NO_UNROLL
    for (int k = max(num_blocks - K::NUM_V_STAGES, 0); k < num_blocks; ++k)
        smem.bar_v_empty[k % K::NUM_V_STAGES].wait((k / K::NUM_V_STAGES) & 1);
    CUTE_NO_UNROLL
    for (int k = max(num_blocks - K::NUM_P_BUFS, 0); k < num_blocks; ++k)
        smem.bar_sv_done[k % K::NUM_P_BUFS].wait((k / K::NUM_P_BUFS) & 1);
}

// ===== MMA issuers (CTA0, one thread) =====

// The QK^T MMAs of one K part into S; the first one (RoPE, K = 16 per MMA) initializes S
template<typename K, int PART>
CUTE_DEVICE void issue_qk_part(typename K::SharedMemoryPlan &smem, const uint8_t* k_stage, uint32_t tmem_s) {
    CUTE_UNROLL
    for (int i = 0; i < K::k_part_num_slots(PART); ++i) {
        const int slot = K::k_part_slot(PART, i);
        const uint64_t desc_k = make_sw128_k_major_desc(smem_addr(k_stage + slot*K::SLOT_BYTES));
        if (slot == K::SLOT_ROPE) {
            const uint64_t desc_q = make_sw128_k_major_desc(smem_addr(smem.q_rope.data()));
            CUTE_UNROLL
            for (int j = 0; j < 4; ++j) {
                utcmma_bf16_2x1sm_ss(desc_q + j*2, desc_k + j*2, tmem_s, !(PART == 0 && i == 0 && j == 0), make_bf16_idesc<K::M_CLUSTER, K::B_KV>());
            }
        } else {
            const uint64_t desc_q = make_sw128_k_major_desc(smem_addr(smem.q_nope.data() + slot*(K::M_CTA*K::D_CHUNK)));
            CUTE_UNROLL
            for (int j = 0; j < 4; ++j) {
                utcmma_mxf8_2x1sm_ss(
                    desc_q + j*2, desc_k + j*2, tmem_s, true,
                    make_mxf8_idesc<K::M_CLUSTER, K::B_KV, false>(j),
                    K::tmem_cols::SFA_QK + slot*4, K::tmem_cols::SFB_QK + slot*4
                );
            }
        }
    }
}

// QK^T(k) into S stage k%2 once its K stage has landed and softmax has read S(k-2); releases each K part when its
// MMAs are done
template<typename K>
CUTE_DEVICE void run_qk_mma(typename K::SharedMemoryPlan &smem, int num_blocks) {
    using tmem_cols = typename K::tmem_cols;
    smem.bar_q_full.wait(0);
    ku::tcgen05_after_thread_sync();
    // Loop-invariant scale factors (aliasing P buffer 0) to TMEM; the tensor pipe runs these copies before QK^T(0)
    CUTE_UNROLL
    for (int chunk = 0; chunk < K::NUM_CHUNKS; ++chunk) {
        SM100_UTCCP_4x32dp128bit_2cta::copy(make_sf_desc(smem_addr(smem.prologue_sf.sfa_qk[chunk])), tmem_cols::SFA_QK + chunk*4);
        SM100_UTCCP_4x32dp128bit_2cta::copy(make_sf_desc(smem_addr(smem.prologue_sf.sfb_qk[chunk])), tmem_cols::SFB_QK + chunk*4);
    }
    CUTE_UNROLL
    for (int pair = 0; pair < 2; ++pair)
        SM100_UTCCP_128dp128bit_2cta::copy(make_sf_desc(smem_addr(smem.prologue_sf.sfb_sv[pair])), tmem_cols::SFB_SV + pair*4);

    CUTE_NO_UNROLL
    for (int k = 0; k < num_blocks; ++k) {
        const int k_stage = k % K::NUM_K_STAGES;
        const int s_stage = k % K::NUM_S_STAGES;
        const uint32_t tmem_s = tmem_cols::S + s_stage*(K::B_KV/2);
        auto issue_part = [&]<int PART>() {
            smem.bar_k_full[PART][k_stage].wait((k / K::NUM_K_STAGES) & 1);
            if (PART == 0 && k >= K::NUM_S_STAGES) {
                smem.bar_s_empty[s_stage].wait(((k - K::NUM_S_STAGES) / K::NUM_S_STAGES) & 1);
            }
            ku::tcgen05_after_thread_sync();
            issue_qk_part<K, PART>(smem, smem.kv.k[k_stage].data(), tmem_s);
            if (PART == K::NUM_K_PARTS-1) {
                ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_s_full[s_stage], 1|2);
            }
            ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_k_empty[PART][k_stage], 1|2);
        };
        static_assert(K::NUM_K_PARTS == 2);
        issue_part.template operator()<0>();
        issue_part.template operator()<1>();
    }
}

// SV(k) once P(k) is in SMEM, the correction warps have released O and V(k) has landed; releases the P buffer and the
// V stage when done. O[:, 256*p ~ 256*p+255] is one MMA chain of N = 256, CTA i holding channels 256*p + 128*i ~ +127.
template<typename K>
CUTE_DEVICE void run_sv_mma(typename K::SharedMemoryPlan &smem, int num_blocks) {
    using tmem_cols = typename K::tmem_cols;
    CUTE_NO_UNROLL
    for (int k = 0; k < num_blocks; ++k) {
        const int v_stage = k % K::NUM_V_STAGES;
        const int p_buf = k % K::NUM_P_BUFS;
        smem.bar_p_full[p_buf].wait((k / K::NUM_P_BUFS) & 1);
        smem.bar_o_ready[p_buf].wait((k / K::NUM_P_BUFS) & 1);
        smem.bar_v_full[v_stage].wait((k / K::NUM_V_STAGES) & 1);
        ku::tcgen05_after_thread_sync();

        SM100_UTCCP_4x32dp128bit_2cta::copy(make_sf_desc(smem_addr(smem.sfa_sv[p_buf].data())), tmem_cols::SFA_SV);
        const uint64_t desc_p = make_sw128_k_major_desc(smem_addr(smem.p[p_buf].data()));
        const uint8_t* v_stage_ptr = smem.kv.v[v_stage].data();
        CUTE_UNROLL
        for (int pair = 0; pair < 2; ++pair) {
            // Keys 0~63 (page 0) in slot 2p, keys 64~127 (page 1) in slot 2p+1
            const uint64_t desc_v[2] = {
                make_sw128_mn_major_desc(smem_addr(v_stage_ptr + (2*pair)*K::SLOT_BYTES)),
                make_sw128_mn_major_desc(smem_addr(v_stage_ptr + (2*pair + 1)*K::SLOT_BYTES))
            };
            CUTE_UNROLL
            for (int j = 0; j < 4; ++j) {
                utcmma_mxf8_2x1sm_ss(
                    desc_p + j*2, desc_v[j/2] + (j%2)*(32*128 >> 4), tmem_cols::O + pair*(K::D_V/4),
                    j > 0 || k > 0,
                    make_mxf8_idesc<K::M_CLUSTER, 256, true>(j),
                    tmem_cols::SFA_SV, tmem_cols::SFB_SV + pair*4
                );
            }
        }
        ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_sv_done[p_buf], 1|2);
        ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_v_empty[v_stage], 1|2);
    }
}

// ===== Softmax =====

// A softmax thread: TMEM lane (warp%4)*32 + lane, i.e. row (warp%2)*32 + lane of the CTA, keys 64*(warp%4/2) ~ +63 of a block
struct SoftmaxThread {
    int group;          // 0: even blocks (warpgroup 0), 1: odd blocks (warpgroup 3)
    int idx;            // In the warpgroup
    int half;           // The key half of the block
    int local_row;
    int cta_idx;
    int kv_end;         // This row's last key in this split, 0 for a row past the tile's end
};

// Block k = 2*i + group. MASK = false: no key of the block is past the end of any valid row of this warp.
template<typename K, bool MASK>
CUTE_DEVICE void softmax_block(typename K::SharedMemoryPlan &smem, const SoftmaxThread &t, const WorkItem &item, float sm_scale_div_log2, int i, float &mi, float &li) {
    const int k = 2*i + t.group;
    const int g = t.group, other = 1 - t.group;
    const int lane_idx = t.idx % 32;

    // S(k), stage `group` of TMEM, completion i of its barrier
    smem.bar_s_full[g].wait(i & 1);
    ku::tcgen05_after_thread_sync();
    float s[K::B_KV/2];
    ku::tmem_ld_32dp32bNx<K::B_KV/2>(K::tmem_cols::S + g*(K::B_KV/2), s);
    cutlass::arch::fence_view_async_tmem_load();
    ku::tcgen05_before_thread_sync();
    __syncwarp();
    if (cute::elect_one_sync()) {
        arrive_on_cta0(smem.bar_s_empty[g], t.cta_idx);
    }

    if constexpr (MASK) {
        const int num_valid = t.kv_end - (item.start_kv + k*K::B_KV + t.half*K::PAGE_SIZE);
        CUTE_UNROLL
        for (int j = 0; j < K::B_KV/2; ++j)
            s[j] = j < num_valid ? s[j] : -CUDART_INF_F;
    }

    // Max of each 32-key group, log2 units, then of the row's whole block (the other key half is in warp (warp+2)%4)
    float max0 = tree_max<32>(s), max1 = tree_max<32>(s + 32);
    max0 = max0 != -CUDART_INF_F ? max0*sm_scale_div_log2 : -CUDART_INF_F;
    max1 = max1 != -CUDART_INF_F ? max1*sm_scale_div_log2 : -CUDART_INF_F;
    const float my_max = fmaxf(max0, max1);
    st_shared_f32(smem_addr(&smem.max_exchange[g][t.idx]), my_max);
    NamedBarrier::arrive_and_wait(64, K::barrier_ids::SOFTMAX_PAIR_SYNC + 2*g + (t.idx/32)%2);
    const float blk_max = fmaxf(my_max, ld_shared_f32(smem_addr(&smem.max_exchange[g][t.idx ^ 64])));

    // m after block k-1, from the other group
    if (k > 0) {
        smem.bar_m_ready[other].wait(((k-1)/2) & 1);
        mi = ld_shared_f32(smem_addr(&smem.m_handoff[other][t.idx]));
    }
    const bool has_old = mi != -CUDART_INF_F;
    const bool is_stale = has_old && (blk_max - mi) > K::MAX_STALENESS_LOG2;
    const bool need_update = (!has_old && blk_max != -CUDART_INF_F) || is_stale;
    const float new_m = need_update ? fmaxf(mi, blk_max) : mi;
    const float scale_for_old = is_stale ? exp2f(mi - new_m) : 1.0f;
    mi = new_m;
    st_shared_f32(smem_addr(&smem.m_handoff[g][t.idx]), mi);
    __syncwarp();
    if (cute::elect_one_sync()) {
        smem.bar_m_ready[g].arrive();
    }

    // O scale of this block for the correction warps (1.0: nothing to rescale); they read block k-2's already
    if (k >= 2) {
        smem.bar_o_scale_empty[g].wait((i-1) & 1);
    }
    st_shared_f32(smem_addr(&smem.o_scale[g][t.idx]), scale_for_old);
    __syncwarp();
    if (cute::elect_one_sync()) {
        smem.bar_o_scale_full[g].arrive();
    }

    // P's ue8m0 scale per 32-key group G, from the group's max, folded into the exp2 argument:
    // q = exp2(S*c + add_G) with add_G = (127 - e_G) - m is P / 2^(e_G - 127) before the e4m3 cvt. Masked keys
    // (S = -inf) and rows without a max (add_G = -inf) give q = 0.
    const bool has_m = new_m != -CUDART_INF_F;
    const float amax0 = has_m && max0 != -CUDART_INF_F ? exp2f(max0 - new_m) : 0.0f;
    const float amax1 = has_m && max1 != -CUDART_INF_F ? exp2f(max1 - new_m) : 0.0f;
    const int sf_exp0 = ue8m0_ceil_exp(amax0), sf_exp1 = ue8m0_ceil_exp(amax1);
    const float add0 = has_m ? (float)(127 - sf_exp0) - new_m : -CUDART_INF_F;
    const float add1 = has_m ? (float)(127 - sf_exp1) - new_m : -CUDART_INF_F;
    const float2 scale2 = {sm_scale_div_log2, sm_scale_div_log2};
    float2 sum0 = {0.0f, 0.0f}, sum1 = {0.0f, 0.0f};
    uint32_t p_words[K::B_KV/2/4];
    CUTE_UNROLL
    for (int j = 0; j < K::B_KV/2/4; ++j) {
        const float add = j < 8 ? add0 : add1;
        float2 q01 = ku::float2_fma({s[4*j], s[4*j+1]}, scale2, {add, add});
        float2 q23 = ku::float2_fma({s[4*j+2], s[4*j+3]}, scale2, {add, add});
        q01 = {exp2f(q01.x), exp2f(q01.y)};
        q23 = {exp2f(q23.x), exp2f(q23.y)};
        float2 &sum = j < 8 ? sum0 : sum1;
        sum = ku::float2_add(sum, q01);
        sum = ku::float2_add(sum, q23);
        p_words[j] = float2_to_e4m3x2(q01.x, q01.y) | (float2_to_e4m3x2(q23.x, q23.y) << 16);
    }

    // P buffer k%2 was last read by SV(k-2)
    if (k >= 2) {
        smem.bar_sv_done[g].wait((i-1) & 1);
    }
    // P's scales: the 32x128b image word of row r is 4*(r%32) + r/32, byte 2*half + G
    st_shared_u16(
        smem_addr(smem.sfa_sv[g].data()) + ((lane_idx*4 + (t.idx/32)%2)*4 + t.half*2),
        sf_exp0 | (sf_exp1 << 8)
    );
    const uint32_t p_row = smem_addr(smem.p[g].data()) + t.local_row*K::B_KV;
    CUTE_UNROLL
    for (int c = 0; c < 4; ++c) {
        st_shared_v4(
            p_row + (((t.half*4 + c) ^ (t.local_row%8))*16),
            make_uint4(p_words[4*c], p_words[4*c+1], p_words[4*c+2], p_words[4*c+3])
        );
    }
    fence_view_async_shared();
    __syncwarp();
    if (cute::elect_one_sync()) {
        arrive_on_cta0(smem.bar_p_full[g], t.cta_idx);
    }

    // l after block k-1, from the other group (after P, so the P handoff never waits for it)
    if (k > 0) {
        smem.bar_l_ready[other].wait(((k-1)/2) & 1);
        li = ld_shared_f32(smem_addr(&smem.l_handoff[other][t.idx]));
    }
    // This block's sums, unscaled by 2^(e_G - 127) exactly
    li = li*scale_for_old + ((sum0.x + sum0.y)*ue8m0_value(sf_exp0) + (sum1.x + sum1.y)*ue8m0_value(sf_exp1));
    st_shared_f32(smem_addr(&smem.l_handoff[g][t.idx]), li);
    __syncwarp();
    if (cute::elect_one_sync()) {
        smem.bar_l_ready[g].arrive();
    }
}

// Softmax group `group` takes blocks group, group+2, ... The running (m, l) of a row passes between the two groups in
// SMEM in block order, so every block applies the sequential online-softmax recurrence; the last block's (m, l) stay
// there for the epilogue.
template<typename K>
CUTE_DEVICE void run_softmax(typename K::SharedMemoryPlan &smem, const DenseAttnDecodeParams &params, const WorkItem &item, int cta_idx, int group, int idx_in_warpgroup) {
    const int warp = idx_in_warpgroup / 32;
    SoftmaxThread t;
    t.group = group;
    t.idx = idx_in_warpgroup;
    t.half = warp / 2;
    t.local_row = (warp%2)*32 + idx_in_warpgroup%32;
    t.cta_idx = cta_idx;
    const int lin = item.lin_base + cta_idx*K::M_CTA + t.local_row;
    const bool is_valid_row = lin < item.lin_end;
    t.kv_end = is_valid_row ? min(__ldg(params.q_kv_len + item.q_tok_base + lin/params.h_q), item.kv_end) : 0;

    float mi = -CUDART_INF_F, li = 0.0f;
    const int num_my_blocks = (item.num_blocks - group + 1) / 2;
    // This group's leading blocks whose keys are inside every valid row of this warp run without the key mask
    const int warp_kv_end = __reduce_min_sync(0xffffffff, is_valid_row ? t.kv_end : 0x7FFFFFFF);
    const int full_lim = warp_kv_end - item.start_kv - t.half*K::PAGE_SIZE - K::PAGE_SIZE;
    const int num_full_blocks = full_lim >= 0 ? full_lim/K::B_KV + 1 : 0;
    const int num_my_full_blocks = min(num_full_blocks > group ? (num_full_blocks - group + 1) / 2 : 0, num_my_blocks);
    CUTE_NO_UNROLL
    for (int i = 0; i < num_my_full_blocks; ++i)
        softmax_block<K, false>(smem, t, item, params.sm_scale_div_log2, i, mi, li);
    CUTE_NO_UNROLL
    for (int i = num_my_full_blocks; i < num_my_blocks; ++i)
        softmax_block<K, true>(smem, t, item, params.sm_scale_div_log2, i, mi, li);
}

// ===== Correction and epilogue =====

// O * (1/l) of this CTA's 64 rows, staged row-major in the idle K / V rings, then written with coalesced 512 B warp
// stores. Without split-KV: the bf16 output and LSE; with split-KV: the fp32 partials and LSE of the split.
template<typename K, bool IS_SPLIT_KV>
CUTE_DEVICE void write_output(typename K::SharedMemoryPlan &smem, const DenseAttnDecodeParams &params, const WorkItem &item, int cta_idx, int idx_in_warpgroup, float mi, float li) {
    const int warp = idx_in_warpgroup / 32, lane_idx = idx_in_warpgroup % 32;
    const int half = warp / 2;
    const int local_row = (warp%2)*32 + lane_idx;
    const int cta_lin0 = item.lin_base + cta_idx*K::M_CTA;
    const int lin = cta_lin0 + local_row;
    const bool is_valid_row = lin < item.lin_end;

    const int k_last = item.num_blocks - 1;
    smem.bar_sv_done[k_last % K::NUM_P_BUFS].wait((k_last / K::NUM_P_BUFS) & 1);
    ku::tcgen05_after_thread_sync();

    // l of the row: the sums of its 2 key halves
    st_shared_f32(smem_addr(&smem.li_exchange[idx_in_warpgroup]), li);
    NamedBarrier::arrive_and_wait(64, K::barrier_ids::CORRECTION_PAIR_SYNC + warp%2);
    const float total_li = li + ld_shared_f32(smem_addr(&smem.li_exchange[idx_in_warpgroup ^ 64]));
    const bool row_has_kv = is_valid_row && total_li > 0.0f && mi != -CUDART_INF_F;
    const float inv_l = row_has_kv ? __fdividef(1.0f, total_li) : 0.0f;

    if (is_valid_row && half == 0) {
        int tok = item.q_tok_base + lin/params.h_q;
        int head = lin%params.h_q;
        int64_t out_unit = IS_SPLIT_KV ? (int64_t)tok*params.n_split + item.split_idx : tok;
        float lse = row_has_kv ? fmaf(mi, CUDART_LN2_F, logf(total_li)) : CUDART_INF_F;
        (IS_SPLIT_KV ? params.lse_accum : params.lse)[out_unit*params.h_q + head] = lse;
    }

    constexpr int OUT_BYTES = IS_SPLIT_KV ? sizeof(float) : sizeof(bf16);
    constexpr int ROW_BYTES = K::D_V*OUT_BYTES;
    constexpr int STAGING_STRIDE = ROW_BYTES + 16;
    const uint32_t staging = smem_addr(smem.o_staging.data());
    const float2 inv_l2 = {inv_l, inv_l};
    CUTE_UNROLL
    for (int pair = 0; pair < 2; ++pair) {
        CUTE_UNROLL
        for (int blk = 0; blk < 4; ++blk) {
            float2 o[16];
            ku::tmem_ld_32dp32bNx<32>(K::tmem_cols::O + pair*(K::D_V/4) + blk*32, o);
            cutlass::arch::fence_view_async_tmem_load();
            CUTE_UNROLL
            for (int v = 0; v < 16; ++v)
                o[v] = ku::float2_mul(o[v], inv_l2);
            const uint32_t dst = staging + local_row*STAGING_STRIDE + (pair*256 + half*128 + blk*32)*OUT_BYTES;
            if constexpr (IS_SPLIT_KV) {
                CUTE_UNROLL
                for (int v = 0; v < 8; ++v) {
                    st_shared_v4(dst + v*16, make_uint4(
                        __float_as_uint(o[2*v].x), __float_as_uint(o[2*v].y),
                        __float_as_uint(o[2*v+1].x), __float_as_uint(o[2*v+1].y)));
                }
            } else {
                CUTE_UNROLL
                for (int v = 0; v < 4; ++v) {
                    uint32_t w[4];
                    CUTE_UNROLL
                    for (int u = 0; u < 4; ++u) {
                        __nv_bfloat162 b = __float22bfloat162_rn(o[4*v+u]);
                        w[u] = *reinterpret_cast<uint32_t*>(&b);
                    }
                    st_shared_v4(dst + v*16, make_uint4(w[0], w[1], w[2], w[3]));
                }
            }
        }
    }
    NamedBarrier::arrive_and_wait(128, K::barrier_ids::EPILOGUE_SYNC);

    // Warp w writes rows 16*w ~ 16*w+15, lane l bytes 16*l ~ 16*l+15 of each 512 B
    char* out_base = (char*)(IS_SPLIT_KV ? (void*)params.o_accum : (void*)params.out);
    CUTE_UNROLL
    for (int i = 0; i < 16; ++i) {
        const int r = warp*16 + i;
        const int row_lin = cta_lin0 + r;
        if (row_lin < item.lin_end) {
            int tok = item.q_tok_base + row_lin/params.h_q;
            int head = row_lin%params.h_q;
            int64_t out_unit = IS_SPLIT_KV ? (int64_t)tok*params.n_split + item.split_idx : tok;
            char* dst = out_base + (out_unit*params.h_q + head)*ROW_BYTES;
            CUTE_UNROLL
            for (int c = 0; c < ROW_BYTES/512; ++c) {
                const int offset = c*512 + lane_idx*16;
                st_global_v4(dst + offset, ld_shared_v4(staging + r*STAGING_STRIDE + offset));
            }
        }
    }
}

// Correction warps (thread i covers the TMEM lane and row of softmax thread i). Per block: take the O scale that
// softmax published, rescale O after SV(k-1) if a row of this warp needs it, then release O to SV(k). Then the epilogue,
// from the (m, l) that the last block's softmax group left in SMEM.
template<typename K, bool IS_SPLIT_KV>
CUTE_DEVICE void run_correction(typename K::SharedMemoryPlan &smem, const DenseAttnDecodeParams &params, const WorkItem &item, int cta_idx, int idx_in_warpgroup, bool is_last_item) {
    CUTE_NO_UNROLL
    for (int k = 0; k < item.num_blocks; ++k) {
        const int g = k % K::NUM_SOFTMAX_GROUPS;
        smem.bar_o_scale_full[g].wait((k/2) & 1);
        const float scale_for_old = ld_shared_f32(smem_addr(&smem.o_scale[g][idx_in_warpgroup]));
        __syncwarp();
        if (cute::elect_one_sync()) {
            smem.bar_o_scale_empty[g].arrive();
        }
        // bar_o_ready[k%2] may complete again only once SV(k-2) has consumed its previous completion
        if (k >= 2) {
            smem.bar_sv_done[g].wait(((k-2)/2) & 1);
        }
        if (k > 0 && __any_sync(0xffffffff, scale_for_old != 1.0f)) {
            smem.bar_sv_done[(k-1) % K::NUM_P_BUFS].wait(((k-1)/2) & 1);
            ku::tcgen05_after_thread_sync();
            rescale_O<K::D_V/2, 32, K::tmem_cols::O>(scale_for_old);
            ku::tcgen05_before_thread_sync();
        }
        __syncwarp();
        if (cute::elect_one_sync()) {
            arrive_on_cta0(smem.bar_o_ready[g], cta_idx);
        }
    }

    const int k_last = item.num_blocks - 1;
    const int g_last = k_last % K::NUM_SOFTMAX_GROUPS;
    smem.bar_m_ready[g_last].wait((k_last/2) & 1);
    smem.bar_l_ready[g_last].wait((k_last/2) & 1);
    const float mi = ld_shared_f32(smem_addr(&smem.m_handoff[g_last][idx_in_warpgroup]));
    const float li = ld_shared_f32(smem_addr(&smem.l_handoff[g_last][idx_in_warpgroup]));
    if (is_last_item) {
        // The combine kernel (split-KV) waits for this whole grid before it reads anything
        cudaTriggerProgrammaticLaunchCompletion();
    }
    write_output<K, IS_SPLIT_KV>(smem, params, item, cta_idx, idx_in_warpgroup, mi, li);
}

// ===== The work-item loop =====

template<typename K>
CUTE_DEVICE void init_barriers(typename K::SharedMemoryPlan &smem) {
    CUTE_UNROLL
    for (int part = 0; part < K::NUM_K_PARTS; ++part) {
        CUTE_UNROLL
        for (int i = 0; i < K::NUM_K_STAGES; ++i) {
            smem.bar_k_full[part][i].init(1);   // CTA0: the producer's expect_tx, plus both CTAs' TMA bytes
            smem.bar_k_empty[part][i].init(1);  // Both CTAs: the multicast commit after the part's QK^T MMAs
        }
    }
    CUTE_UNROLL
    for (int i = 0; i < K::NUM_V_STAGES; ++i) {
        smem.bar_v_full[i].init(1);
        smem.bar_v_empty[i].init(1);
    }
    CUTE_UNROLL
    for (int i = 0; i < K::NUM_SOFTMAX_GROUPS; ++i) {
        smem.bar_s_full[i].init(1);
        smem.bar_s_empty[i].init(K::NUM_GROUP_ARRIVES);
        smem.bar_p_full[i].init(K::NUM_GROUP_ARRIVES);
        smem.bar_sv_done[i].init(1);
        smem.bar_o_ready[i].init(K::NUM_GROUP_ARRIVES);
        smem.bar_o_scale_full[i].init(4);
        smem.bar_o_scale_empty[i].init(4);
        smem.bar_m_ready[i].init(4);
        smem.bar_l_ready[i].init(4);
    }
    smem.bar_q_full.init(2);    // One arrive per CTA
}

template<bool IS_SPLIT_KV>
template<Role ROLE>
__device__ void
KernelTemplate<IS_SPLIT_KV>::run_role(const DenseAttnDecodeParams &params, const TmaParams &tma_params, SharedMemoryPlan &smem) {
    using K = KernelTemplate<IS_SPLIT_KV>;
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int lane_idx = threadIdx.x % 32;
    const int idx_in_warpgroup = threadIdx.x % 128;
    const int cta_idx = cute::block_rank_in_cluster();
    const int cluster_idx = blockIdx.x / 2;
    const int num_clusters = gridDim.x / 2;
    const int n_split = IS_SPLIT_KV ? params.n_split : 1;

    // Work items (tile, split), split fastest, over the live tiles; cluster c runs items c, c+num_clusters, ...
    const int num_live_tiles = __ldg(params.sched);
    const int num_live_items = num_live_tiles * n_split;
    SchedRecord rec = load_sched_record<K>(params.sched, min(cluster_idx / n_split, params.num_tiles - 1));

    // 0: nothing set up; 1: TMEM allocated; 2: TMEM allocated, barriers fresh. A cluster without live items never allocates.
    int setup_state = 0;
    auto setup = [&]() {
        if (setup_state == 0) {
            if (cute::elect_one_sync()) {
                cute::prefetch_tma_descriptor(&tma_params.tensor_map_kv);
            }
            // All 512 columns, so they start at column 0
            cute::TMEM::Allocator2Sm().allocate(tmem_cols::NUM_COLS, smem.tmem_start_addr.data());
            cute::TMEM::Allocator2Sm().release_allocation_lock();
        }
        if (setup_state != 2) {
            if (cute::elect_one_sync()) {
                init_barriers<K>(smem);
                fence_barrier_init();
            }
        }
        __syncwarp();
    };
    if (cluster_idx < num_live_items) {
        if constexpr (ROLE == Role::VTma) {
            setup();
        }
        setup_state = 2;
    }

    CUTE_NO_UNROLL
    for (int item_idx = cluster_idx; item_idx < num_live_items; item_idx += num_clusters) {
        if (item_idx != cluster_idx) {
            rec = load_sched_record<K>(params.sched, item_idx / n_split);
        }
        const WorkItem item = make_work_item<K, IS_SPLIT_KV>(rec, IS_SPLIT_KV ? item_idx % n_split : 0, n_split);
        if (item.num_blocks <= 0) {
            if constexpr (ROLE == Role::Softmax) {
                if (warp_idx < 4) {
                    write_empty_rows<K, IS_SPLIT_KV>(params, item, cta_idx, warp_idx, lane_idx);
                }
            }
            continue;
        }

        if constexpr (ROLE == Role::VTma) {
            setup();
        }
        setup_state = 1;
        // Make the barriers visible to the cluster: every thread arrives now and waits after its prologue loads
        cute::cluster_arrive();
        if constexpr (ROLE == Role::Softmax) {
            // Warpgroup 0 loads Q rows 0~31, warpgroup 3 rows 32~63
            load_q_tile<K>(smem, params, item, cta_idx, warp_idx < 4 ? warp_idx : warp_idx - 8, lane_idx);
            fence_view_async_shared();
            NamedBarrier::arrive_and_wait(NUM_PROLOGUE_THREADS, barrier_ids::PROLOGUE_SYNC);
        }
        if constexpr (ROLE == Role::SVMma) {
            build_scale_factor_images<K>(smem, params, lane_idx);
            fence_view_async_shared();
            NamedBarrier::arrive_and_wait(NUM_PROLOGUE_THREADS, barrier_ids::PROLOGUE_SYNC);
        }
        cute::cluster_wait();
        if constexpr (ROLE == Role::SVMma) {
            if (cute::elect_one_sync()) {
                arrive_on_cta0(smem.bar_q_full, cta_idx);
            }
            __syncwarp();
        }

        if constexpr (ROLE == Role::Softmax) {
            run_softmax<K>(smem, params, item, cta_idx, warp_idx < 4 ? 0 : 1, idx_in_warpgroup);
        } else if constexpr (ROLE == Role::Correction) {
            run_correction<K, IS_SPLIT_KV>(smem, params, item, cta_idx, idx_in_warpgroup, item_idx + num_clusters >= num_live_items);
        } else if constexpr (ROLE == Role::QKMma) {
            if (cta_idx == 0 && cute::elect_one_sync()) {
                run_qk_mma<K>(smem, item.num_blocks);
            }
        } else if constexpr (ROLE == Role::KTma) {
            if (cute::elect_one_sync()) {
                run_k_producer<K>(smem, params, &tma_params.tensor_map_kv, item, cta_idx);
                wait_for_last_commits<K>(smem, item.num_blocks);
            }
        } else if constexpr (ROLE == Role::VTma) {
            if (cute::elect_one_sync()) {
                run_v_producer<K>(smem, params, &tma_params.tensor_map_kv, item, cta_idx);
            }
        } else if constexpr (ROLE == Role::SVMma) {
            if (cta_idx == 0 && cute::elect_one_sync()) {
                run_sv_mma<K>(smem, item.num_blocks);
            }
        }
        __syncwarp();

        __syncthreads();
        cute::cluster_arrive();
        cute::cluster_wait();
    }

    if constexpr (ROLE == Role::Softmax && !IS_SPLIT_KV) {
        // Zero the output rows of the tiles without keys
        if (warp_idx < 4) {
            CUTE_NO_UNROLL
            for (int tile = num_live_tiles + cluster_idx; tile < params.num_tiles; tile += num_clusters) {
                SchedRecord dead = load_sched_record<K>(params.sched, tile);
                WorkItem item = {dead.req_idx, dead.q_tok_base, dead.lin_base, dead.lin_end, 0, 0, 0, 0};
                write_empty_rows<K, IS_SPLIT_KV>(params, item, cta_idx, warp_idx, lane_idx);
            }
        }
    }
    if constexpr (ROLE == Role::VTma) {
        if (setup_state != 0) {
            cute::TMEM::Allocator2Sm().free(0, tmem_cols::NUM_COLS);
        }
    }
}

template<bool IS_SPLIT_KV>
__device__ void
KernelTemplate<IS_SPLIT_KV>::dense_attn_decode_kernel_devfunc(const DenseAttnDecodeParams &params, const TmaParams &tma_params) {
#ifdef KERUTILS_ENABLE_SM100A
    extern __shared__ char wksp_buf[];
    SharedMemoryPlan &smem = *reinterpret_cast<SharedMemoryPlan*>(wksp_buf);

    // PDL: the launch overlaps the previous kernel, and every global access waits for it
    cudaGridDependencySynchronize();

    // Each role takes its register budget, then runs its own copy of the work-item loop
    const int warpgroup_idx = cutlass::canonical_warp_group_idx();
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    if (warpgroup_idx == 0 || warpgroup_idx == 3) {
        cutlass::arch::warpgroup_reg_alloc<NUM_REGS_SOFTMAX>();
        run_role<Role::Softmax>(params, tma_params, smem);
    } else if (warpgroup_idx == 1) {
        cutlass::arch::warpgroup_reg_alloc<NUM_REGS_CORRECTION>();
        run_role<Role::Correction>(params, tma_params, smem);
    } else {
        cutlass::arch::warpgroup_reg_dealloc<NUM_REGS_OTHER>();
        if (warp_idx == QK_MMA_WARP) {
            run_role<Role::QKMma>(params, tma_params, smem);
        } else if (warp_idx == K_TMA_WARP) {
            run_role<Role::KTma>(params, tma_params, smem);
        } else if (warp_idx == V_TMA_WARP) {
            run_role<Role::VTma>(params, tma_params, smem);
        } else {
            run_role<Role::SVMma>(params, tma_params, smem);
        }
    }
#else
    if (cute::thread0()) {
        CUTE_INVALID_CONTROL_PATH("This kernel only supports sm100");
    }
#endif
}

template<typename Kernel>
static __global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 2)
flash_fwd_mla_dense_decode_kernel(__grid_constant__ const DenseAttnDecodeParams params, __grid_constant__ const typename Kernel::TmaParams tma_params) {
    Kernel::dense_attn_decode_kernel_devfunc(params, tma_params);
}

template<bool IS_SPLIT_KV>
void KernelTemplate<IS_SPLIT_KV>::run(const DenseAttnDecodeParams &params) {
    KU_ASSERT(params.h_q > 0 && params.h_q % 32 == 0);
    KU_ASSERT(params.num_kv_slots > 0 && params.n_launch > 0);
    KU_ASSERT(IS_SPLIT_KV == (params.n_split > 1));

    CUtensorMap tensor_map_kv = ku::make_tensor_map(
        {(uint64_t)KVFormat::BYTES_PER_TOKEN, (uint64_t)params.num_kv_slots},
        {(uint64_t)params.stride_kv_slot},
        {D_CHUNK, PAGE_SIZE},
        params.kv,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B
    );
    TmaParams tma_params = {tensor_map_kv};

    ku::KernelLaunchConfig launch_config = {
        dim3(2*params.n_launch, 1, 1),
        dim3(NUM_THREADS, 1, 1),
        sizeof(SharedMemoryPlan),
        params.stream,
        dim3(2, 1, 1),
        /*use_pdl=*/true
    };
    ku::launch_kernel(launch_config, &flash_fwd_mla_dense_decode_kernel<KernelTemplate>, params, tma_params);
}

template<bool IS_SPLIT_KV>
void run_flash_mla_dense_decode_kernel(const DenseAttnDecodeParams &params) {
    KernelTemplate<IS_SPLIT_KV>::run(params);
}

}
