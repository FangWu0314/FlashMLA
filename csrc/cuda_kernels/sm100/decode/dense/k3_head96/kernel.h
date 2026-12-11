#pragma once

#include "params.h"
#include "cuda_kernels/defines.h"

namespace sm100::decode::dense::k3_head96 {

template<bool IS_SPLIT_KV>
void run_flash_mla_dense_decode_kernel(const DenseAttnDecodeParams &params);

}
