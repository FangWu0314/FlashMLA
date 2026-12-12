#include "../kernel.cuh"

namespace sm100::decode::dense::k3_head96 {

template
void run_flash_mla_dense_decode_kernel<false>(const DenseAttnDecodeParams &params);

}
