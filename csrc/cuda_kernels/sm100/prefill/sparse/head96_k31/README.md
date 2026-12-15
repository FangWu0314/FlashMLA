This directory holds the sparse prefill kernel for Kimi K3.1 on a bf16 KV: d_qk = 576 (512 NoPE + 64 RoPE), KV rows `[s_kv, 1, 576]` bf16, called through `flash_mla_sparse_fwd`. The caller dequantizes the K3.1 MX KV cache (656 bytes per token) to bf16 first; the kernel itself does no dequantization.

It is the prefill path of `sm100/prefill/sparse/fwd_for_small_topk/head128` (2-CTA cluster, dual GEMM, KV gathered with `tma_gather4` straight into the K buffers) with the 576-dim handling of `sm100/decode/sparse/head96_k31`: the RoPE part has its own buffers and its own K32 GEMM. K3.1 has 96 query heads and the kernel computes 128 (64 per CTA of the pair); the caller passes the 96-head Q as is, the TMA loads of Q zero-fill heads 96~127 and the TMA stores of O skip them. h_q = 128 is also accepted.

It keeps 3 NoPE K buffers where the bf16 head128 prefill keeps 4: Q_rope and the RoPE buffers leave no room for a 4th within 232448 bytes of shared memory.
