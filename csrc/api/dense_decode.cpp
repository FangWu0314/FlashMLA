#include "common.h"
#include "params.h"

#include <algorithm>

#ifdef FLASH_MLA_IS_BUILD_ON_CUDA

#include "cuda_kernels/sm100/decode/dense/k3_head96/kernel.h"
#include "cuda_kernels/smxx/decode/combine/dense_combine.h"

static constexpr int K3_D_NOPE = KVCacheFormat<ModelType::K3>::D_NOPE;
static constexpr int K3_D_ROPE = KVCacheFormat<ModelType::K3>::D_ROPE;
static constexpr int K3_BYTES_PER_TOKEN = KVCacheFormat<ModelType::K3>::BYTES_PER_TOKEN;
// The tile schedule: a header of 4 ints, then 8 ints per tile (see decode/dense/k3_head96/config.h)
static constexpr int SCHED_HEADER_INTS = 4;
static constexpr int SCHED_RECORD_INTS = 8;

static bool is_aligned_16(const Tensor &t) {
    return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

// Returns the LSE ([T, h_q], natural log, +inf for rows without keys) and writes `out`
static Tensor
dense_decode_fwd(
    const Tensor &q,            // [T, h_q, 576], or [T, h_q, 512] with q_rope
    const Tensor &kv_cache,     // [num_kv_slots, 640] or [num_kv_slots, 1, 640], uint8
    const Tensor &kv_scale,     // [16], uint8 (ue8m0)
    const Tensor &block_table,  // [num_reqs, max_pages], int32
    const Tensor &q_kv_len,     // [T], int32
    const Tensor &sched,        // [4 + 8*num_tiles], int32
    int64_t n_split,
    double sm_scale_fp64,       // Use double since Torch's stable API only accepts double instead of float
    const std::optional<Tensor> &q_rope,    // [T, h_q, 64]
    Tensor out,                             // [T, h_q, 512], bf16, contiguous
    const std::optional<Tensor> &partial_buf,   // [>= T*n_split, h_q, 512], fp32, contiguous
    const std::optional<Tensor> &lse_buf        // [>= T*n_split, h_q], fp32, contiguous
) {
    const float sm_scale = static_cast<float>(sm_scale_fp64);
    Arch arch = Arch();
    STD_TORCH_CHECK(arch.is_sm100f(), "Dense Attention Decode Kernel (dense_decode_fwd) is only supported on SM100f architectures.");

    KU_CHECK_NDIM(q, 3);
    const int num_tokens = q.size(0);
    const int h_q = q.size(1);
    STD_TORCH_CHECK(h_q > 0 && h_q % 32 == 0, "h_q must be a positive multiple of 32, got ", h_q);
    STD_TORCH_CHECK(n_split >= 1 && n_split <= 160, "n_split must be in [1, 160] (the combine kernel's limit)");

    KU_CHECK_DEVICE(q);
    KU_CHECK_DEVICE(q_rope);
    KU_CHECK_DEVICE(kv_cache);
    KU_CHECK_DEVICE(kv_scale);
    KU_CHECK_DEVICE(block_table);
    KU_CHECK_DEVICE(q_kv_len);
    KU_CHECK_DEVICE(sched);
    KU_CHECK_DEVICE(out);
    KU_CHECK_DEVICE(partial_buf);
    KU_CHECK_DEVICE(lse_buf);

    KU_CHECK_DTYPE(q, ScalarType::BFloat16);
    KU_CHECK_DTYPE(q_rope, ScalarType::BFloat16);
    KU_CHECK_DTYPE(kv_cache, ScalarType::Byte);
    KU_CHECK_DTYPE(kv_scale, ScalarType::Byte);
    KU_CHECK_DTYPE(block_table, ScalarType::Int);
    KU_CHECK_DTYPE(q_kv_len, ScalarType::Int);
    KU_CHECK_DTYPE(sched, ScalarType::Int);
    KU_CHECK_DTYPE(out, ScalarType::BFloat16);
    KU_CHECK_DTYPE(partial_buf, ScalarType::Float);
    KU_CHECK_DTYPE(lse_buf, ScalarType::Float);

    // Q: the NoPE and RoPE parts, each with unit stride on the last dimension and 16 B aligned rows
    KU_CHECK_LAST_DIM_CONTIGUOUS(q);
    if (q_rope.has_value()) {
        KU_CHECK_SHAPE(q, num_tokens, h_q, K3_D_NOPE);
        KU_CHECK_SHAPE(q_rope, num_tokens, h_q, K3_D_ROPE);
        KU_CHECK_LAST_DIM_CONTIGUOUS(q_rope);
    } else {
        KU_CHECK_SHAPE(q, num_tokens, h_q, K3_D_NOPE + K3_D_ROPE);
    }
    const Tensor &q_rope_tensor = q_rope.has_value() ? *q_rope : q;
    const int q_rope_offset = q_rope.has_value() ? 0 : K3_D_NOPE;
    for (const Tensor *t : {&q, &q_rope_tensor}) {
        STD_TORCH_CHECK(is_aligned_16(*t) && t->stride(0) % 8 == 0 && t->stride(1) % 8 == 0, "The rows of q and q_rope must be 16 B aligned");
    }

    // The KV pool
    STD_TORCH_CHECK(kv_cache.dim() == 2 || (kv_cache.dim() == 3 && kv_cache.size(1) == 1), "kv_cache must be [num_kv_slots, 640] or [num_kv_slots, 1, 640]");
    STD_TORCH_CHECK(kv_cache.size(-1) == K3_BYTES_PER_TOKEN, "kv_cache rows must be ", K3_BYTES_PER_TOKEN, " bytes");
    KU_CHECK_LAST_DIM_CONTIGUOUS(kv_cache);
    const int64_t num_kv_slots = kv_cache.size(0);
    STD_TORCH_CHECK(num_kv_slots > 0);
    STD_TORCH_CHECK(is_aligned_16(kv_cache) && kv_cache.stride(0) % 16 == 0, "kv_cache rows must be 16 B aligned (TMA)");

    KU_CHECK_SHAPE(kv_scale, KVCacheFormat<ModelType::K3>::NUM_STATIC_SCALES);
    KU_CHECK_CONTIGUOUS(kv_scale);
    STD_TORCH_CHECK(is_aligned_16(kv_scale), "kv_scale must be 16 B aligned");
    KU_CHECK_NDIM(block_table, 2);
    KU_CHECK_LAST_DIM_CONTIGUOUS(block_table);
    KU_CHECK_SHAPE(q_kv_len, num_tokens);
    KU_CHECK_CONTIGUOUS(q_kv_len);

    KU_CHECK_NDIM(sched, 1);
    KU_CHECK_CONTIGUOUS(sched);
    STD_TORCH_CHECK(is_aligned_16(sched), "sched must be 16 B aligned");
    STD_TORCH_CHECK(sched.size(0) > SCHED_HEADER_INTS && (sched.size(0) - SCHED_HEADER_INTS) % SCHED_RECORD_INTS == 0, "sched must hold a 4-int header and 8 ints per tile");
    const int num_tiles = (sched.size(0) - SCHED_HEADER_INTS) / SCHED_RECORD_INTS;

    KU_CHECK_SHAPE(out, num_tokens, h_q, K3_D_NOPE);
    KU_CHECK_CONTIGUOUS(out);

    torch::stable::accelerator::DeviceGuard device_guard(q.get_device_index());
    Tensor lse = torch::stable::new_empty(q, {num_tokens, h_q}, ScalarType::Float);
    if (num_tokens == 0) {
        return lse;
    }

    const bool is_split_kv = n_split > 1;
    Tensor o_accum, lse_accum;
    if (is_split_kv) {
        const int64_t num_units = num_tokens * n_split;
        auto check_buf = [&](const std::optional<Tensor> &buf, std::vector<int64_t> shape, const char* name) -> Tensor {
            if (!buf.has_value()) {
                return torch::stable::new_empty(q, shape, ScalarType::Float);
            }
            STD_TORCH_CHECK(buf->is_contiguous() && buf->dim() == (int64_t)shape.size() && buf->size(0) >= num_units, name, " must be contiguous with at least ", num_units, " rows");
            for (size_t d = 1; d < shape.size(); ++d) {
                STD_TORCH_CHECK(buf->size(d) == shape[d], name, " has the wrong shape");
            }
            return *buf;
        };
        o_accum = check_buf(partial_buf, {num_units, h_q, K3_D_NOPE}, "partial_buf");
        lse_accum = check_buf(lse_buf, {num_units, h_q}, "lse_buf");
    }

    const int64_t num_items = is_split_kv ? (int64_t)num_tiles * n_split : num_tiles;
    const int n_launch = (int)std::max<int64_t>(1, std::min<int64_t>(num_items, arch.num_sms / 2));

    DenseAttnDecodeParams params = {
        num_tokens, h_q, num_tiles, static_cast<int>(n_split),
        sm_scale, sm_scale * LOG_2_E,
        static_cast<int>(num_kv_slots), n_launch, arch.num_sms,

        (bf16*)q.data_ptr(),
        (bf16*)q_rope_tensor.data_ptr() + q_rope_offset,
        (uint8_t*)kv_cache.data_ptr(),
        (uint8_t*)kv_scale.data_ptr(),
        (int*)block_table.data_ptr(),
        (int*)q_kv_len.data_ptr(),
        (int*)sched.data_ptr(),

        int64_stride_to_int(q.stride(0)), int64_stride_to_int(q.stride(1)),
        int64_stride_to_int(q_rope_tensor.stride(0)), int64_stride_to_int(q_rope_tensor.stride(1)),
        int64_stride_to_int(kv_cache.stride(0)),
        int64_stride_to_int(block_table.stride(0)),

        (bf16*)out.data_ptr(),
        lse.mutable_data_ptr<float>(),
        is_split_kv ? o_accum.mutable_data_ptr<float>() : nullptr,
        is_split_kv ? lse_accum.mutable_data_ptr<float>() : nullptr,

        get_current_stream()
    };

    DISPATCH_BOOLEAN_FLAG(is_split_kv, IS_SPLIT_KV, ([&]() {
        sm100::decode::dense::k3_head96::run_flash_mla_dense_decode_kernel<IS_SPLIT_KV>(params);
    }));
    if (is_split_kv) {
        smxx::decode::run_flash_mla_dense_combine_kernel(params);
    }
    return lse;
}

STABLE_TORCH_LIBRARY_IMPL(flash_mla, CUDA, m) {
    m.impl("dense_decode_fwd", TORCH_BOX(&dense_decode_fwd));
}

#endif  // FLASH_MLA_IS_BUILD_ON_CUDA
