#include "../kernel.cuh"

namespace sm100::decode::sparse::head96_k31 {

template
void run_flash_splitkv_mla_fp8_sparse_kernel<SparseAttnFwdMode::DecodeWithSplitKV, ModelType::K31>(const SparseAttnDecodeParams &params);

}
