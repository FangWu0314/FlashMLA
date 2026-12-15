/*
Sparse Attention Prefill — SM100, Kimi K3.1: d_qk = 576 (512 NoPE + 64 RoPE), bf16 KV, 64 < h_q <= 128 (K3.1: 96)

Prefill kernel on bf16 KV rows [s_kv, 1, 576], combining the prefill path of
sm100/prefill/sparse/fwd_for_small_topk/head128 (2-CTA cluster, dual GEMM, KV gathered straight into the K
buffers with tma_gather4, no dequantization) with the 576-dim handling of sm100/decode/sparse/head96_k31: each
CTA gathers its half of the NoPE part (256 dims) into the K buffers and its half of the RoPE part (32 dims) into
separate RoPE buffers, and QK^T is a NoPE GEMM plus a K32 RoPE GEMM. Q NoPE goes TMA -> SMEM -> UTCCP -> TMEM;
Q RoPE goes from global memory through registers into TMEM (tcgen05.st), which keeps it out of shared memory and leaves
room for 4 K buffers.

The kernel always computes 128 heads, 64 per CTA. With h_q < 128 the second CTA's 64-head box reaches past h_q:
the TMA loads of Q zero-fill heads [h_q, 128) in shared memory and the TMA stores of O skip them, so Q and O stay
unpadded in global memory. max_logits and lse are written for the real heads only.

Grid: [2*s_q, 1, 1], Cluster: [2, 1, 1]; CLC hands each cluster its next query token.
NUM_THREADS=512 (4 warpgroups):
  warpgroup 0   Q G->S->T copies and the O epilogue
  warpgroup 1   KV gathers: one elected thread per warp, 16 rows of every block each
  warp 8        UMMA (CTA0 only)
  warp 9        valid-key masks
  warp 10       CLC
  warpgroup 3   softmax

I/O: See SparseAttnFwdParams in csrc/params.h
*/
#pragma once
#include "kernel.h"

#include <math_constants.h>
#include <cute/tensor.hpp>
#include <cutlass/cluster_launch.hpp>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/arch/arch.h>

#include "params.h"
#include "cuda_kernels/defines.h"
#include "cuda_kernels/utils.h"
#include "cuda_kernels/sm100/common_subroutine.h"
#include "cuda_kernels/sm100/helpers.h"

#include "config.h"

namespace sm100::prefill::sparse::head96_k31 {

using namespace cute;

// NOTES. We found out that, if we use kerutils::st_shared, warpgroup 0 suffers from register spilling. However, if we change to this dump implementation with `__cvta_generic_to_shared`, there is no register spilling.
CUTE_DEVICE
void st_shared_with_cvta(void* ptr, __int128_t val) {
    asm volatile("st.shared.b128 [%0], %1;" :: "l"(__cvta_generic_to_shared(ptr)), "q"(val));
}

__device__ void
KernelTemplate::sparse_attn_fwd_kernel_devfunc(const SparseAttnFwdParams &params, const TmaParams &tma_params) {
#ifdef KERUTILS_ENABLE_SM100A
    // Grid shape: [2*s_q, 1, 1], Cluster shape: [2, 1, 1]
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int lane_idx = threadIdx.x % 32;
    const int warpgroup_idx = cutlass::canonical_warp_group_idx();
    const int idx_in_warpgroup = threadIdx.x % 128;
    int cta_idx = blockIdx.x % 2;

    extern __shared__ char wksp_buf[];
    SharedMemoryPlan &smem = *reinterpret_cast<SharedMemoryPlan*>(wksp_buf);

    ku::barrier_cluster_arrive_relaxed();
    ku::barrier_cluster_wait_acquire();

    if (warp_idx == 0 && elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tma_params.tensor_map_q);
        cute::prefetch_tma_descriptor(&tma_params.tensor_map_o);
        cute::prefetch_tma_descriptor(&tma_params.tensor_map_kv_nope);
        cute::prefetch_tma_descriptor(&tma_params.tensor_map_kv_rope);
    } else if (warp_idx == 1 && elect_one_sync()) {
        smem.bar_sQ_full.init(1);
        smem.bar_tQ_empty.init(1);
        smem.bar_tQ_full.init(1);
        smem.bar_tQ_rope_full.init(2*4);   // One elected thread of each warp of warpgroup 0, in both CTAs
        smem.bar_tOut_full.init(1);
        smem.bar_tOut_empty.init(256);
        smem.bar_P_empty.init(256);
        smem.bar_QK_done.init(1);
        smem.bar_SV_done.init(1);
        smem.bar_S_O_full.init(256);
        smem.bar_li_full.init(H_Q/2);
        smem.bar_li_empty.init(128);
        smem.bar_clc_full.init(1);
        smem.bar_clc_empty.init(NUM_WORKER_THREADS);
        fence_barrier_init();
    } else if (warp_idx == 2) {
        cute::TMEM::Allocator2Sm().allocate(512, smem.tmem_start_addr.data());
        KU_TRAP_ONLY_DEVICE_ASSERT(smem.tmem_start_addr.data()[0] == 0);
        cute::TMEM::Allocator2Sm().release_allocation_lock();
    } else if (warp_idx == 3 && elect_one_sync()) {
        CUTE_UNROLL
        for (int i = 0; i < NUM_K_BUFS; ++i) {
            smem.bar_KV_full[i].init(1);    // The UMMA thread, which expects the NoPE bytes of both CTAs
            smem.bar_KV_empty[i].init(1);
        }
        CUTE_UNROLL
        for (int i = 0; i < NUM_ROPE_BUFS; ++i) {
            smem.bar_rope_full[i].init(1);  // The UMMA thread, which expects the RoPE bytes of both CTAs
            smem.bar_rope_empty[i].init(1);
        }
        CUTE_UNROLL
        for (int i = 0; i < NUM_INDEX_BUFS; ++i) {
            smem.bar_valid_full[i].init(B_TOPK/8);
            smem.bar_valid_empty[i].init(128);
        }
        fence_barrier_init();
    }

    ku::barrier_cluster_arrive_relaxed();
    ku::barrier_cluster_wait_acquire();

    struct OuterloopArgs {
        bool outer_loop_phase;
        int s_q_idx;
        int start_block_idx, end_block_idx;
        int topk_length;
    };

    // Use CLC to allocate different query tokens to different workers
    auto run_outer_loop = [&](auto loop_body) -> bool {
        int outer_loop_phase = false;
        ku::CLCResult next_job = {true, (int)blockIdx.x, 0, 0};
        CUTE_NO_UNROLL
        while (next_job.is_valid) {
            int s_q_idx = next_job.x / 2;
            int topk_length = params.topk_length != nullptr ? min(__ldg(params.topk_length + s_q_idx), params.topk) : params.topk;
            int num_k_blocks = max(cute::ceil_div(topk_length, (int)B_TOPK), 1);  // A token without any valid index still runs one fully masked block

            OuterloopArgs args = {
                (bool)outer_loop_phase,
                s_q_idx,
                0, num_k_blocks,
                topk_length
            };
            loop_body(args);

            smem.bar_clc_full.wait(outer_loop_phase);
            next_job = ku::get_clc_query_response<true>(smem.clc_response_obj);
            smem.bar_clc_empty.arrive(0u);

            outer_loop_phase ^= 1;
        }
        return outer_loop_phase;
    };

    if (warpgroup_idx == 0) {
        // Q fetching and O writing back warpgroup
        cutlass::arch::warpgroup_reg_alloc<176>();

        bf16* sO_addrs[B_EPI/8];
        CUTE_UNROLL
        for (int i = 0; i < B_EPI/8; ++i) {
            Tensor sO = make_tensor(make_smem_ptr(smem.Q.data()), ku::make_umma_canonical_k_major_layout<H_Q/2, D_V, 128>());
            sO_addrs[i] = &sO(idx_in_warpgroup%64, (idx_in_warpgroup/64)*(D_V/2) + i*8);
        }

        auto perform_o_copy_out = [&](const OuterloopArgs &args, bool is_last_o) {
            // outer_loop_phase is the loop phase corresponding to s_q_idx

            // Get li (output_scale actually)
            smem.bar_li_full.wait(args.outer_loop_phase);
            float output_scale = smem.rowwise_li_buf[idx_in_warpgroup%64];
            float2 output_scale_float2 = float2 {output_scale, output_scale};
            smem.bar_li_empty.arrive();

            // Retrieve and store O
            smem.bar_tOut_full.wait(args.outer_loop_phase);
            if (is_last_o && elect_one_sync()) {
                cudaTriggerProgrammaticLaunchCompletion();
            }

            CUTE_UNROLL
            for (int k = 0; k < (D_V/2)/B_EPI; ++k) {
                float2 o[B_EPI/2];
                ku::tmem_ld_32dp32bNx<B_EPI>(tmem_cols::O + k*B_EPI, o);
                cutlass::arch::fence_view_async_tmem_load();
                if (k == (D_V/2)/B_EPI-1) {
                    smem.bar_tOut_empty.arrive(0u);
                }
                CUTE_UNROLL
                for (int i = 0; i < B_EPI/8; ++i) {
                    nv_bfloat162 o_bf16[4];
                    CUTE_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        o[i*4+j] = ku::float2_mul(o[i*4+j], output_scale_float2);
                        o_bf16[j] = __float22bfloat162_rn(o[i*4+j]);
                    }
                    bf16* o_addr = sO_addrs[i] + k*B_EPI*(H_Q/2);
                    if (k == 0 && i == 0) {
                        smem.bar_tQ_full.wait(args.outer_loop_phase^1^is_last_o);    // Wait for sQ's availability
                    }
                    st_shared_with_cvta(o_addr, *(__int128_t*)o_bf16);
                }
            }

            fence_view_async_shared();
            NamedBarrier::arrive_and_wait(128, barrier_ids::WG0_SYNC);
            if (warp_idx == 0 && elect_one_sync()) {
                SM90_TMA_STORE_4D::copy(
                    &tma_params.tensor_map_o,
                    smem.Q.data(),
                    0, cta_idx*(H_Q/2), 0, args.s_q_idx
                );
                cute::tma_store_arrive();
            }
        };

        OuterloopArgs last_args;
        last_args.s_q_idx = -1;

        run_outer_loop([&](const OuterloopArgs &args) {
            // Load Q RoPE into registers early. Thread l of the warpgroup owns TMEM lane l of the Q RoPE tile, in the
            // layout a UTCCP of the [half][head][32] tile would produce: RoPE half l/64 of this CTA's head l%64. Heads
            // >= h_q read as zeros.
            uint4 q_rope_regs[D_ROPE/2*sizeof(bf16)/sizeof(uint4)];
            int rope_head_idx = cta_idx*(H_Q/2) + idx_in_warpgroup%64;
            CUTE_UNROLL
            for (int i = 0; i < 4; ++i) {
                q_rope_regs[i] = make_uint4(0, 0, 0, 0);
            }
            if (rope_head_idx < params.h_q) {
                const uint4* src = (const uint4*)(params.q + (int64_t)args.s_q_idx*params.stride_q_s_q + (int64_t)rope_head_idx*params.stride_q_h_q + D_NOPE + (idx_in_warpgroup/64)*(D_ROPE/2));
                CUTE_UNROLL
                for (int i = 0; i < 4; ++i) {
                    q_rope_regs[i] = __ldg(src + i);
                }
            }

            // Copy Q for this round
            if (warp_idx == 0 && elect_one_sync()) {
                // Wait for sQ to become empty, and issue G -> S copy for Q
                cute::tma_store_wait<0>();  // This thread must be the same one as o copy out thread (since `elect_one_sync()` always returns the same thread for the same `mask`, according to PTX document)
                SM100_TMA_2SM_LOAD_5D_NOSPLIT::copy(
                    &tma_params.tensor_map_q,
                    (uint64_t*)&smem.bar_sQ_full,
                    (uint64_t)TMA::CacheHintSm90::EVICT_FIRST,
                    smem.Q.data(),
                    0, cta_idx*(H_Q/2), 0, 0, args.s_q_idx
                );

                // Wait for sQ to be ready, and issue S -> T copy for Q
                if (cta_idx == 0) {
                    smem.bar_sQ_full.arrive_and_expect_tx(H_Q*D_NOPE*sizeof(bf16));   // Q NoPE of both CTAs
                    smem.bar_sQ_full.wait(args.outer_loop_phase);

                    smem.bar_tQ_empty.wait(args.outer_loop_phase^1);
                    ku::tcgen05_after_thread_sync();
                    UMMA::SmemDescriptor sQ_desc = UMMA::make_umma_desc<UMMA::Major::K>(
                        make_tensor(
                            make_smem_ptr(smem.Q.data()),
                            ku::make_umma_canonical_k_major_layout<(H_Q/2)*2, 64, 128>()
                        )
                    );
                    // Not unrolled: with all UTCCP descriptors hoisted out of the outer loop, warpgroup 0 spills registers
                    CUTE_NO_UNROLL
                    for (int tile_idx = 0; tile_idx < D_NOPE/64/2; ++tile_idx) {
                        // A tile is 128 rows * 64 cols in UTCCP's view, or 64 rows * 128 cols in our view
                        CUTE_UNROLL
                        for (int subtile_idx = 0; subtile_idx < 4; ++subtile_idx) {
                            // A subtile is 128 rows * 16 cols (256b, 32B) (in UTCCP's view), or 64 rows * 16 cols * 2 (in our view)
                            // NOTE Using `sQ_desc+((tile_idx*((H_Q/2)*128*2) + subtile_idx*32) >> 4)` leads to IMA, doesn't know why
                            UMMA::SmemDescriptor cur_sQ_desc = sQ_desc;
                            asm volatile ("add.u32 %0, %0, %1;" : "+r"(cur_sQ_desc.lo) : "r"((tile_idx*((H_Q/2)*128*2) + subtile_idx*32) >> 4));
                            SM100_UTCCP_128dp256bit_2cta::copy(
                                cur_sQ_desc,
                                tmem_cols::Q + tile_idx*32 + subtile_idx*8
                            );
                        }
                    }
                    ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_tQ_full, 1|2);
                }
            }

            // Once the previous token's last QK^T has read Q RoPE, overwrite it and tell CTA0's UMMA thread
            __syncwarp();
            smem.bar_tQ_empty.wait(args.outer_loop_phase^1);
            ku::tcgen05_after_thread_sync();
            ku::tmem_st_32dp32bNx<16>(tmem_cols::Q_ROPE, q_rope_regs);
            cutlass::arch::fence_view_async_tmem_store();
            ku::tcgen05_before_thread_sync();
            __syncwarp();
            if (elect_one_sync()) {
                smem.bar_tQ_rope_full.arrive(0u);
            }

            if (last_args.s_q_idx != -1) {
                perform_o_copy_out(last_args, false);
            } else {
                smem.bar_tQ_full.wait(args.outer_loop_phase);   // To prevent double arrive
            }
            last_args = args;
        });
        if (last_args.s_q_idx != -1) {
            cute::tma_store_wait<0>();
            NamedBarrier::arrive_and_wait(128, barrier_ids::WG0_SYNC);
            perform_o_copy_out(last_args, true);
        }

        if (warp_idx == 0) {
            cute::TMEM::Allocator2Sm().free(0, 512);
        }
    } else if (warpgroup_idx == 1) {
        // KV gathering threads
        cutlass::arch::warpgroup_reg_dealloc<80>();
        RingBufferState rs;

        const int warp_idx = cutlass::canonical_warp_idx();    // Using `warp_idx` without `__shfl_sync` is faster
        if (elect_one_sync()) {
            run_outer_loop([&](const OuterloopArgs &args) {
                int* gIndices = params.indices + args.s_q_idx*params.stride_indices_s_q;
                int64_t cache_hint = ku::create_simple_cache_policy<ku::CacheHint::EVICT_LAST>();

                static constexpr int NUM_ROWS_PER_THREAD = B_TOPK / 4;

                CUTE_NO_UNROLL
                for (int k = args.start_block_idx; k < args.end_block_idx; ++k) {
                    auto [k_buf_idx, k_bar_phase] = rs.get<NUM_K_BUFS>();
                    auto [rope_buf_idx, rope_bar_phase] = rs.get<NUM_ROPE_BUFS>();

                    int cur_indices[NUM_ROWS_PER_THREAD];
                    CUTE_UNROLL
                    for (int local_row = 0; local_row < NUM_ROWS_PER_THREAD/8; local_row += 1) {
                        int row = local_row*(4*8) + (warp_idx-4)*8;
                        KU_LDG_256(
                            gIndices + k*B_TOPK + row,
                            cur_indices + local_row*8,
                            ".nc",
                            "no_allocate",
                            "evict_first",
                            "256B"
                        );
                    }
                    smem.bar_KV_empty[k_buf_idx].wait(k_bar_phase^1);
                    smem.bar_rope_empty[rope_buf_idx].wait(rope_bar_phase^1);

                    // Out-of-range indices (-1, or >= s_kv) gather zero rows; the valid masks keep them out of the softmax
                    CUTE_UNROLL
                    for (int local_row = 0; local_row < NUM_ROWS_PER_THREAD/4; local_row += 1) {
                        int row = (warp_idx-4)*8 + (local_row/2)*(4*8) + (local_row%2)*4;
                        int4 indices = *(int4*)(cur_indices+local_row*4);
                        CUTE_UNROLL
                        for (int local_col = 0; local_col < (D_NOPE/64)/2; ++local_col) {
                            ku::tma_gather4_cta_group_2<true>(
                                &tma_params.tensor_map_kv_nope,
                                smem.bar_KV_full[k_buf_idx],
                                smem.K[k_buf_idx].data() + row*64 + local_col*64*B_TOPK,
                                local_col*64 + cta_idx*(D_NOPE/2),
                                indices,
                                cache_hint
                            );
                        }
                        ku::tma_gather4_cta_group_2<true>(
                            &tma_params.tensor_map_kv_rope,
                            smem.bar_rope_full[rope_buf_idx],
                            smem.K_rope[rope_buf_idx].data() + row*(D_ROPE/2),
                            cta_idx*(D_ROPE/2),
                            indices,
                            cache_hint
                        );
                    }
                    rs.update();
                }
            });
        }
    } else if (warpgroup_idx == 2) {
        cutlass::arch::warpgroup_reg_dealloc<80>();

        RingBufferState rs;
        if (warp_idx == 8 && cta_idx == 0 && elect_one_sync()) {
            // UMMA thread
            TiledMMA tiled_mma_P = TiledMMA_P{};
            TiledMMA tiled_mma_O = TiledMMA_O{};
            Tensor tP = partition_fragment_C(tiled_mma_P, Shape<Int<H_Q/2>, Int<B_TOPK*2>>{});
            Tensor tO = partition_fragment_C(tiled_mma_O, Shape<Int<H_Q/2>, Int<D_V>>{});
            Tensor tQ_nope = tiled_mma_P.get_slice(_0{}).make_fragment_A(
                partition_shape_A(tiled_mma_P, Shape<Int<H_Q/2>, Int<D_NOPE/2>>{})
            );
            Tensor tQ_rope = tiled_mma_P.get_slice(_0{}).make_fragment_A(
                partition_shape_A(tiled_mma_P, Shape<Int<H_Q/2>, Int<D_ROPE/2>>{})
            );
            tP.data().get() = tmem_cols::P;
            tO.data().get() = tmem_cols::O;
            tQ_nope.data().get() = tmem_cols::Q;
            tQ_rope.data().get() = tmem_cols::Q_ROPE;

            run_outer_loop([&](const OuterloopArgs &args) {
                smem.bar_tQ_full.wait(args.outer_loop_phase);
                smem.bar_tQ_rope_full.wait(args.outer_loop_phase);

                // Issue P = Q K^T
                auto issue_P = [&](int k, int rs_offset) {
                    auto [k_buf_idx, k_bar_phase] = rs.offset_by(rs_offset).get<NUM_K_BUFS>();
                    auto [rope_buf_idx, rope_bar_phase] = rs.offset_by(rs_offset).get<NUM_ROPE_BUFS>();
                    auto [_, bar_phase] = rs.offset_by(rs_offset).get<1>();
                    smem.bar_P_empty.wait(bar_phase^1);
                    smem.bar_KV_full[k_buf_idx].arrive_and_expect_tx(B_TOPK*D_NOPE*sizeof(bf16));     // NoPE parts of both CTAs
                    smem.bar_rope_full[rope_buf_idx].arrive_and_expect_tx(B_TOPK*D_ROPE*sizeof(bf16));    // RoPE parts of both CTAs
                    smem.bar_KV_full[k_buf_idx].wait(k_bar_phase);
                    smem.bar_rope_full[rope_buf_idx].wait(rope_bar_phase);
                    ku::tcgen05_after_thread_sync();
                    Tensor sK_nope = make_tensor(
                        make_smem_ptr(smem.K[k_buf_idx].data()),
                        ku::make_umma_canonical_k_major_layout<B_TOPK, D_NOPE/2, 128>()
                    );
                    Tensor sK_rope = make_tensor(
                        make_smem_ptr(smem.K_rope[rope_buf_idx].data()),
                        ku::make_umma_canonical_k_major_layout<B_TOPK, D_ROPE/2, 64>()
                    );
                    ku::utcmma_ts(tiled_mma_P, tQ_nope, sK_nope, tP, true);
                    ku::utcmma_ts(tiled_mma_P, tQ_rope, sK_rope, tP, false);
                    ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_QK_done, 1|2);
                    ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_rope_empty[rope_buf_idx], 1|2);
                };

                // Issue O += S V
                auto issue_O = [&](int k, int rs_offset) {
                    auto [k_buf_idx, k_bar_phase] = rs.offset_by(rs_offset).get<NUM_K_BUFS>();
                    auto [_, bar_phase] = rs.offset_by(rs_offset).get<1>();
                    smem.bar_S_O_full.wait(bar_phase);
                    if (k == args.start_block_idx) {
                        smem.bar_tOut_empty.wait(args.outer_loop_phase^1);
                    }
                    ku::tcgen05_after_thread_sync();
                    Tensor sS = make_tensor(
                        make_smem_ptr(smem.S.data()),
                        ku::make_umma_canonical_k_major_layout<H_Q/2, B_TOPK, 0>()
                    );
                    Tensor sV = make_tensor(
                        make_smem_ptr(smem.K[k_buf_idx].data()),
                        ku::make_umma_canonical_mn_major_layout<D_V/2, B_TOPK, 128>()
                    );
                    ku::utcmma_ss(tiled_mma_O, sS, sV, tO, k == args.start_block_idx);
                    ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_SV_done, 1|2);
                    ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_KV_empty[k_buf_idx], 1|2);
                };

                CUTE_NO_UNROLL
                for (int k = args.start_block_idx; k < args.end_block_idx+1; ++k) {
                    if (k < args.end_block_idx) {
                        issue_P(k, 0);
                    }
                    if (k == args.end_block_idx-1) {
                        ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_tQ_empty, 1|2);    // Both CTAs store their Q RoPE
                    }

                    if (k > args.start_block_idx) {
                        issue_O(k-1, -1);
                    }

                    if (k != args.end_block_idx) {
                        rs.update();
                    }
                }
                ku::tcgen05_before_thread_sync();
                ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_tOut_full, 1|2);
            });
        } else if (warp_idx == 9) {
            // Valid masks
            if (lane_idx < B_TOPK/8) {
                run_outer_loop([&](const OuterloopArgs &args) {
                    int* gIndices = params.indices + args.s_q_idx*params.stride_indices_s_q;
                    CUTE_NO_UNROLL
                    for (int k = args.start_block_idx; k < args.end_block_idx; ++k) {
                        char k_validness_mask = load_indices_and_generate_mask(
                            lane_idx,
                            gIndices + k*B_TOPK,
                            params.s_kv,
                            k*B_TOPK,
                            args.topk_length
                        );

                        auto [indices_buf_idx, indices_bar_phase] = rs.get<NUM_INDEX_BUFS>();
                        smem.bar_valid_empty[indices_buf_idx].wait(indices_bar_phase^1);
                        smem.is_k_valid[indices_buf_idx][lane_idx] = k_validness_mask;
                        smem.bar_valid_full[indices_buf_idx].arrive();

                        rs.update();
                    }
                });
            }
        } else if (warp_idx == 10) {
            if (elect_one_sync()) {
                // CLC producer thread
                run_outer_loop([&](const OuterloopArgs &args) {
                    if (cta_idx == 0) {
                        smem.bar_clc_empty.wait(args.outer_loop_phase^1);
                        ku::issue_clc_query_multicast_cluster_all(smem.bar_clc_full, smem.clc_response_obj);
                    }
                    smem.bar_clc_full.arrive_and_expect_tx(sizeof(smem.clc_response_obj));
                });
            }
        }
    } else {
        // Scale & Exp threads
        cutlass::arch::warpgroup_reg_alloc<176>();

        int local_warp_idx = warp_idx - 12;
        bf16* sS_base = smem.S.data() + (local_warp_idx >= 2 ? (H_Q/2)*(B_TOPK/2) : 0) + (idx_in_warpgroup%64)*8;

        RingBufferState rs;
        run_outer_loop([&](const OuterloopArgs &args) {
            // For definition and consistency about `mi`, `li`, and `real_mi`, plz refer to head64 prefill
            float mi = MAX_INIT_VAL;
            float li = 0.0f;
            float real_mi = -CUDART_INF_F;
            static constexpr int NUM_ELEMS_PER_THREAD = B_TOPK / 2;

            CUTE_NO_UNROLL
            for (int k = args.start_block_idx; k < args.end_block_idx; ++k) {
                auto [indices_buf_idx, indices_bar_phase] = rs.get<NUM_INDEX_BUFS>();
                auto [_, bar_phase] = rs.get<1>();
                smem.bar_valid_full[indices_buf_idx].wait(indices_bar_phase);

                // Get P from TMEM
                float p[NUM_ELEMS_PER_THREAD];
                smem.bar_QK_done.wait(bar_phase);
                ku::tcgen05_after_thread_sync();
                retrieve_mask_and_reduce_p<
                    128/2,
                    NUM_ELEMS_PER_THREAD,
                    barrier_ids::WG4_WARP02_SYNC,
                    barrier_ids::WG4_WARP13_SYNC
                >(
                    tmem_cols::P,
                    smem.is_k_valid[indices_buf_idx],
                    local_warp_idx,
                    lane_idx,
                    [&]() {smem.bar_P_empty.arrive(0u);},
                    smem.P_exchange,
                    p
                );

                // Get rowwise max of P
                float cur_pi_max = get_max<NUM_ELEMS_PER_THREAD>(p);
                cur_pi_max *= params.sm_scale_div_log2;

                smem.rowwise_max_buf[idx_in_warpgroup] = cur_pi_max;
                NamedBarrier::arrive_and_wait(64, barrier_ids::WG4_WARP02_SYNC + (local_warp_idx&1));
                cur_pi_max = max(cur_pi_max, smem.rowwise_max_buf[idx_in_warpgroup^64]);
                real_mi = max(real_mi, cur_pi_max);
                bool should_scale_o = __any_sync(0xffffffff, cur_pi_max - mi > 6.0f);

                // Calc scale factor, and scale li
                float new_max, scale_for_old;
                if (!should_scale_o) {
                    // Don't scale O
                    scale_for_old = 1.0f;
                    new_max = mi;
                } else {
                    new_max = max(cur_pi_max, mi);
                    scale_for_old = exp2f(mi - new_max);
                }
                mi = new_max;   // mi is still identical within each row

                // Calculate S
                nv_bfloat162 s[NUM_ELEMS_PER_THREAD/2];
                float cur_sum = get_s_from_p<NUM_ELEMS_PER_THREAD>(s, p, params.sm_scale_div_log2, new_max);
                li = fmaf(li, scale_for_old, cur_sum);

                // Store S
                smem.bar_SV_done.wait(bar_phase^1);
                CUTE_UNROLL
                for (int i = 0; i < NUM_ELEMS_PER_THREAD/8; ++i) {
                    ku::st_shared(sS_base + i*8*(H_Q/2), *(__int128_t*)(s + i*4));
                }

                // Rescale O
                if (k > 0 && should_scale_o) {
                    ku::tcgen05_after_thread_sync();
                    rescale_O<D_V/2, 32, tmem_cols::O>(scale_for_old);
                    ku::tcgen05_before_thread_sync();
                }

                fence_view_async_shared();
                smem.bar_S_O_full.arrive(0u);
                smem.bar_valid_empty[indices_buf_idx].arrive();

                rs.update();
            }

            if (real_mi == -CUDART_INF_F) {
                // real_mi == -CUDART_INF_F <=> No valid TopK indices
                // We set li to 0 to fit the definition that li := exp(x[i] - mi)
                li = 0.0f;
                mi = -CUDART_INF_F;
            }

            // Reduce li
            smem.bar_li_empty.wait(args.outer_loop_phase^1);
            smem.rowwise_li_buf[idx_in_warpgroup^64] = li;
            NamedBarrier::arrive_and_wait(128, barrier_ids::WG4_SYNC);
            li += smem.rowwise_li_buf[idx_in_warpgroup];

            if (idx_in_warpgroup < H_Q/2) {
                // Calculate output_scale and save
                int head_idx = cta_idx*(H_Q/2) + idx_in_warpgroup;
                bool is_real_head = head_idx < params.h_q;  // Heads [h_q, H_Q) are the zero-filled padding of Q
                float attn_sink = params.attn_sink == nullptr || !is_real_head ? -CUDART_INF_F : __ldg(params.attn_sink + head_idx);
                float output_scale = __fdividef(1.0f, li + exp2f(fmaf(attn_sink, CUDART_L2E_F, -mi)));
                smem.rowwise_li_buf[idx_in_warpgroup] = li == 0.0f ? 0.0f : output_scale;
                smem.bar_li_full.arrive();

                float cur_lse = fmaf(mi, CUDART_LN2_F, logf(li));
                cur_lse = cur_lse == -CUDART_INF_F ? +CUDART_INF_F : cur_lse;
                if (is_real_head) {
                    int global_index = args.s_q_idx*params.h_q + head_idx;
                    params.max_logits[global_index] = real_mi*CUDART_LN2_F;
                    params.lse[global_index] = cur_lse;
                }
            }
        });
    }

    ku::barrier_cluster_arrive_relaxed();
    ku::barrier_cluster_wait_acquire();

#else
    if (cute::thread0()) {
        CUTE_INVALID_CONTROL_PATH("This kernel only supports sm100");
    }
#endif
}

template<typename Kernel>
static __global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 2)
k31_sparse_prefill_kernel(__grid_constant__ const SparseAttnFwdParams params, __grid_constant__ const typename Kernel::TmaParams tma_params) {
    Kernel::sparse_attn_fwd_kernel_devfunc(params, tma_params);
}

void KernelTemplate::run(const SparseAttnFwdParams& params) {
    KU_ASSERT(params.h_kv == 1);
    KU_ASSERT(params.topk % B_TOPK == 0);   // To save some boundry checkings
    // The first CTA's heads must all be real; the second CTA's box is clipped to h_q by the tensor maps below
    KU_ASSERT(params.h_q > H_Q/2 && params.h_q <= H_Q);
    KU_ASSERT(params.d_qk == D_Q && params.d_v == D_V);
    if (params.s_q == 0) {
        return;
    }

    // The Q NoPE and O maps span the h_q real heads only. A 64-head box at head 64 then reaches past h_q when h_q < 128:
    // TMA loads zero-fill the out-of-bound heads (still counting them in the transaction bytes) and TMA stores skip
    // them.
    const unsigned long h_q = params.h_q, s_q = params.s_q;
    CUtensorMap tensor_map_q = ku::make_tensor_map(
        {64ul, h_q, 2ul, (D_NOPE/64ul)/2ul, s_q},
        ku::make_stride_helper<int>({params.stride_q_h_q, D_NOPE/2, 64, params.stride_q_s_q}, sizeof(bf16)),
        {64, H_Q/2, 2, (D_NOPE/64)/2, 1},
        params.q,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B
    );  // We use this layout to group Q[0:64] and Q[256:256+64] together, for UTCCP for dual gemm
    // Gathered 4 rows at a time; out-of-range row indices (-1, or >= s_kv) read as zeros
    CUtensorMap tensor_map_kv_nope = ku::make_tensor_map(
        {(uint64_t)D_NOPE, (uint64_t)params.s_kv},
        {(uint64_t)params.stride_kv_s_kv*sizeof(bf16)},
        {64, 1},
        params.kv,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B
    );
    CUtensorMap tensor_map_kv_rope = ku::make_tensor_map(
        {(uint64_t)D_ROPE, (uint64_t)params.s_kv},
        {(uint64_t)params.stride_kv_s_kv*sizeof(bf16)},
        {D_ROPE/2, 1},
        params.kv + D_NOPE,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        CU_TENSOR_MAP_SWIZZLE_64B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B
    );

    // `out` is a contiguous [s_q, h_q, d_v]
    CUtensorMap tensor_map_o = ku::make_tensor_map(
        {64ul, h_q, D_V/64ul, s_q},
        ku::make_stride_helper<int>({D_V, 64, params.h_q*D_V}, sizeof(bf16)),
        {64, H_Q/2, D_V/64, 1},
        params.out,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B
    );

    TmaParams tma_params = {
        tensor_map_q,
        tensor_map_o,
        tensor_map_kv_nope,
        tensor_map_kv_rope
    };

    auto kernel = &k31_sparse_prefill_kernel<KernelTemplate>;
    constexpr size_t smem_size = sizeof(SharedMemoryPlan);
    KU_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

    cutlass::ClusterLaunchParams launch_params = {
        dim3(2*params.s_q, 1, 1),
        dim3(NUM_THREADS, 1, 1),
        dim3(2, 1, 1),
        smem_size,
        params.stream
    };
    KU_CUTLASS_CHECK(cutlass::launch_kernel_on_cluster(
        launch_params, (void*)kernel, params, tma_params
    ));
}

void run_k31_sparse_prefill_kernel(const SparseAttnFwdParams& params) {
    KernelTemplate::run(params);
}

}
