#pragma once

#include "params.h"
#include "cuda_kernels/defines.h"

namespace sm100::prefill::sparse::head96_k31 {

void run_k31_sparse_prefill_kernel(const SparseAttnFwdParams &params);

}
