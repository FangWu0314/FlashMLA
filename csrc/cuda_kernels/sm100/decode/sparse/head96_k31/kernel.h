#pragma once

#include "params.h"
#include "cuda_kernels/defines.h"

namespace sm100::decode::sparse::head96_k31 {

template<SparseAttnFwdMode FWD_MODE, ModelType MODEL_TYPE>
void run_flash_splitkv_mla_fp8_sparse_kernel(const SparseAttnDecodeParams &params);

}
