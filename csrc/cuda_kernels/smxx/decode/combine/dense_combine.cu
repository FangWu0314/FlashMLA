/*
Dense Attention Decoding — Split-KV Combine Kernel (GPU Architecture-Independent)

Combines the partial outputs of the dense decoding kernel with split-KV (decode/dense/k3_head96). Every token has
n_split partials: unit t*n_split + split of o_accum ([T*n_split, h_q, d_v], each normalized by its own l) and of
lse_accum ([T*n_split, h_q], natural log). A split without keys for a row has LSE +inf and weight 0, and its partial
is not read. A token with q_kv_len <= 0 gets zero output and LSE +inf without reading anything: the decoding kernel
skips the tiles whose rows have no keys. Uses PDL to overlap with the decoding kernel.

Template parameters:
  MAX_SPLITS   — Maximum number of splits
  BLOCK_SIZE_M — Number of heads processed per CTA, one warp each
  NUM_D_SLICES — CTAs sharing the d_v channels of a head, when T is too small to fill the GPU. A lane holds
                 VECS = 4 / NUM_D_SLICES float4s per split and loads 16 / VECS splits at a time, so the latency
                 chain is ceil(n_split / SPLITS_PER_ITER) loads long

Grid: [T, ceil(h_q / BLOCK_SIZE_M), NUM_D_SLICES]
Block: [BLOCK_SIZE_M * 32, 1, 1]

I/O: See DenseAttnDecodeParams in csrc/params.h
*/
#include "dense_combine.h"

#include <math_constants.h>
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <kerutils/kerutils.cuh>

namespace smxx::decode {

static constexpr int HEAD_DIM_V = 512;

template<int MAX_SPLITS, int BLOCK_SIZE_M, int NUM_D_SLICES>
__global__ void __launch_bounds__(BLOCK_SIZE_M*32)
flash_fwd_mla_dense_combine_kernel(__grid_constant__ const DenseAttnDecodeParams params) {
    const int token_idx = blockIdx.x;
    const int warp_idx = threadIdx.x / 32;
    const int lane_idx = threadIdx.x % 32;
    const int head_idx = blockIdx.y*BLOCK_SIZE_M + warp_idx;
    const int d_slice = blockIdx.z;
    // Each warp processes one head independently, so warps past h_q can exit as a whole
    if (head_idx >= params.h_q) {
        return;
    }
    const int n_split = params.n_split;
    KU_TRAP_ONLY_DEVICE_ASSERT(n_split <= MAX_SPLITS);

    __shared__ float smem_scales[BLOCK_SIZE_M][MAX_SPLITS];

    // A lane holds VECS float4s of this CTA's slice of the channels
    constexpr int D_PER_SLICE = HEAD_DIM_V / NUM_D_SLICES;
    static_assert(D_PER_SLICE % (32*4) == 0);
    constexpr int VECS = D_PER_SLICE / (32*4);
    const int d_offset = d_slice*D_PER_SLICE + lane_idx*4;

    const int kv_len = __ldg(params.q_kv_len + token_idx);     // An input of the decoding kernel, not its output
    bf16* o_ptr = params.out + ((int64_t)token_idx*params.h_q + head_idx)*HEAD_DIM_V + d_offset;
    float* lse_ptr = params.lse + (int64_t)token_idx*params.h_q + head_idx;

    // Wait for the previous kernel (the decoding kernel) to finish
    cudaGridDependencySynchronize();

    // The first SPLITS_PER_ITER partials load together with the LSEs. They are read before the weights are known, so
    // an empty split may give garbage, which the accumulation selects away.
    constexpr int SPLITS_PER_ITER = 16 / VECS;
    const int64_t first_unit = (int64_t)token_idx*n_split;
    const float* oaccum_ptr = params.o_accum + (first_unit*params.h_q + head_idx)*HEAD_DIM_V + d_offset;
    const int64_t stride_split = (int64_t)params.h_q*HEAD_DIM_V;
    float4 datas[SPLITS_PER_ITER][VECS];
    if (kv_len > 0) {
        CUTLASS_PRAGMA_UNROLL
        for (int u = 0; u < SPLITS_PER_ITER; ++u) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < VECS; ++i)
                datas[u][i] = u < n_split ? *(const float4*)(oaccum_ptr + u*stride_split + i*128) : float4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    if (kv_len <= 0) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < VECS; ++i)
            *reinterpret_cast<uint2*>(o_ptr + i*128) = make_uint2(0, 0);
        if (lane_idx == 0 && d_slice == 0)
            *lse_ptr = CUDART_INF_F;
        return;
    }

    // Weights of the splits: exp(lse_split - lse), lse = log(sum of exp(lse_split))
    {
        constexpr int NUM_LSE_PER_THREAD = cute::ceil_div(MAX_SPLITS, 32);
        float local_lse[NUM_LSE_PER_THREAD];
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < NUM_LSE_PER_THREAD; ++i) {
            const int split_idx = i*32 + lane_idx;
            // NOTE We don't use __ldg here since it is incompatible with PDL
            float lse = split_idx < n_split ? params.lse_accum[(first_unit + split_idx)*params.h_q + head_idx] : CUDART_INF_F;
            // +inf (and NaN, which cannot arise) marks a split without keys
            local_lse[i] = (lse == CUDART_INF_F || lse != lse) ? -CUDART_INF_F : lse;
        }

        float max_lse = -CUDART_INF_F;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < NUM_LSE_PER_THREAD; ++i)
            max_lse = max(max_lse, local_lse[i]);
        CUTLASS_PRAGMA_UNROLL
        for (int offset = 16; offset >= 1; offset /= 2)
            max_lse = max(max_lse, __shfl_xor_sync(uint32_t(-1), max_lse, offset));
        const float max_lse_safe = max_lse == -CUDART_INF_F ? 0.0f : max_lse;   // In case every split is empty

        float weights[NUM_LSE_PER_THREAD];
        float sum_weights = 0.0f;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < NUM_LSE_PER_THREAD; ++i) {
            weights[i] = local_lse[i] == -CUDART_INF_F ? 0.0f : exp2f((local_lse[i] - max_lse_safe) * CUDART_L2E_F);
            sum_weights += weights[i];
        }
        CUTLASS_PRAGMA_UNROLL
        for (int offset = 16; offset >= 1; offset /= 2)
            sum_weights += __shfl_xor_sync(uint32_t(-1), sum_weights, offset);

        const float inv_sum = sum_weights > 0.0f ? __fdividef(1.0f, sum_weights) : 0.0f;
        if (lane_idx == 0 && d_slice == 0)
            *lse_ptr = sum_weights > 0.0f ? max_lse + logf(sum_weights) : CUDART_INF_F;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < NUM_LSE_PER_THREAD; ++i) {
            const int split_idx = i*32 + lane_idx;
            if (split_idx < MAX_SPLITS)
                smem_scales[warp_idx][split_idx] = weights[i] * inv_sum;
        }
    }
    __syncwarp();

    // Warp #i accumulates the partials of head #i
    float4 result[VECS];
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < VECS; ++i)
        result[i] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int split0 = 0; split0 < n_split; split0 += SPLITS_PER_ITER) {
        if (split0 > 0) {
            CUTLASS_PRAGMA_UNROLL
            for (int u = 0; u < SPLITS_PER_ITER; ++u) {
                const int split = split0 + u;
                // A split without keys may have unwritten partials; it is not read
                const bool is_live = split < n_split && smem_scales[warp_idx][split] != 0.0f;
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < VECS; ++i)
                    datas[u][i] = is_live ? *(const float4*)(oaccum_ptr + split*stride_split + i*128) : float4{0.0f, 0.0f, 0.0f, 0.0f};
            }
        }
        CUTLASS_PRAGMA_UNROLL
        for (int u = 0; u < SPLITS_PER_ITER; ++u) {
            const int split = split0 + u;
            const float scale = split < n_split ? smem_scales[warp_idx][split] : 0.0f;
            if (scale != 0.0f) {
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < VECS; ++i) {
                    result[i].x += scale * datas[u][i].x;
                    result[i].y += scale * datas[u][i].y;
                    result[i].z += scale * datas[u][i].z;
                    result[i].w += scale * datas[u][i].w;
                }
            }
        }
    }

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < VECS; ++i) {
        __nv_bfloat162 lo = __float22bfloat162_rn({result[i].x, result[i].y});
        __nv_bfloat162 hi = __float22bfloat162_rn({result[i].z, result[i].w});
        *reinterpret_cast<uint2*>(o_ptr + i*128) = make_uint2(
            *reinterpret_cast<uint32_t*>(&lo), *reinterpret_cast<uint32_t*>(&hi));
    }
}


#define MLA_DENSE_NUM_SPLITS_SWITCH(NUM_SPLITS, NAME, ...) \
    [&] {                                                   \
        if (NUM_SPLITS <= 32) {                             \
            constexpr static int NAME = 32;                 \
            return __VA_ARGS__();                           \
        } else if (NUM_SPLITS <= 64) {                      \
            constexpr static int NAME = 64;                 \
            return __VA_ARGS__();                           \
        } else if (NUM_SPLITS <= 96) {                      \
            constexpr static int NAME = 96;                 \
            return __VA_ARGS__();                           \
        } else if (NUM_SPLITS <= 128) {                     \
            constexpr static int NAME = 128;                \
            return __VA_ARGS__();                           \
        } else if (NUM_SPLITS <= 160) {                     \
            constexpr static int NAME = 160;                \
            return __VA_ARGS__();                           \
        } else {                                            \
            KU_ASSERT(false);                               \
        }                                                   \
    }()


void run_flash_mla_dense_combine_kernel(const DenseAttnDecodeParams &params) {
    KU_ASSERT(params.n_split > 1);
    constexpr int BLOCK_SIZE_M = 8;
    const int num_head_blocks = ku::ceil_div(params.h_q, BLOCK_SIZE_M);
    // Slice the channels until the grid has about 2 CTAs per SM (at most 4 slices of 128 channels)
    int num_d_slices = 1;
    while (num_d_slices < 4 && (int64_t)params.num_tokens*num_head_blocks*num_d_slices < 2*params.num_sm) {
        num_d_slices *= 2;
    }
    MLA_DENSE_NUM_SPLITS_SWITCH(params.n_split, MAX_SPLITS, [&] {
        auto launch = [&]<int NUM_D_SLICES>() {
            ku::KernelLaunchConfig launch_config = {
                dim3(params.num_tokens, num_head_blocks, NUM_D_SLICES),
                dim3(BLOCK_SIZE_M*32, 1, 1),
                0,
                params.stream,
                dim3(1, 1, 1),
                /*use_pdl=*/true
            };
            ku::launch_kernel(launch_config, &flash_fwd_mla_dense_combine_kernel<MAX_SPLITS, BLOCK_SIZE_M, NUM_D_SLICES>, params);
        };
        if (num_d_slices == 1) {
            launch.template operator()<1>();
        } else if (num_d_slices == 2) {
            launch.template operator()<2>();
        } else {
            launch.template operator()<4>();
        }
    });
}

}
