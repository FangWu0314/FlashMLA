This directory holds the decoding kernel for Kimi K3.1: d_qk = 576 (512 NoPE + 64 RoPE) on the K3.1 MX KV cache (656 bytes per token). K3.1 has 96 query heads and the kernel computes 128 (64 per CTA of the pair). The caller passes the 96-head Q as is: the TMA loads of Q zero-fill heads 96~127 in shared memory, and the TMA stores of O skip them. h_q = 128 is also accepted.

The kernel is derived from the decode path of `sm100/prefill/sparse/fwd_for_small_topk/head128` (2-CTA cluster, dual GEMM).
