"""
Correctness tests of the dense MLA decoding kernel on the Kimi K3 static-MX KV cache (flash_mla_static_mx_fwd), against
an FP32 reference of the same algorithm (MXFP8 Q, P quantized per 32 keys with the running-max staleness rule).

    python tests/test-static-mx-decode.py
"""

import math
import sys
from typing import List, Optional, Tuple

import torch

import flash_mla

D_NOPE, D_ROPE, PAGE_SIZE = 512, 64, 64
MAX_STALENESS_LOG2 = 8.0
LOG2E = 1.4426950408889634

# Split-KV runs restart the running max at each split, so P is quantized against a different stale max than in the
# unsplit reference; the largest element error seen on CG2 grows from 0.20 to 0.28.
SPLIT_TOL = 0.35


def synthetic_kv_scale() -> torch.Tensor:
    """Static per-32-channel ue8m0 KV scales (16 groups)"""
    return torch.tensor([121, 122, 123, 124] * 4, dtype=torch.uint8, device="cuda")


def ceil_ue8m0(amax: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """The kernel's ue8m0 scale of a group with absolute max `amax`: exponent and value"""
    val = torch.clamp(amax.float(), min=1e-10) * (1.0 / 448.0)
    exp = ((val.view(torch.int32) + 0x7FFFFF) >> 23) & 0xFF
    exp = exp.clamp(1, 254)
    return exp.to(torch.uint8), torch.pow(2.0, exp.float() - 127.0)


def pack_kv(k_nope: torch.Tensor, k_rope: torch.Tensor, kv_scale: torch.Tensor) -> torch.Tensor:
    """[N, 640] uint8 KV rows: 512 e4m3 (static ue8m0 scales) + 64 bf16 RoPE"""
    n = k_nope.shape[0]
    inv_scale = torch.pow(2.0, 127.0 - kv_scale.float())
    k_fp8 = (k_nope.float().view(n, 16, 32) * inv_scale[None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    out = torch.empty((n, 640), dtype=torch.uint8, device=k_nope.device)
    out[:, :512] = k_fp8.view(n, 512).view(torch.uint8)
    out[:, 512:] = k_rope.contiguous().view(torch.uint8).view(n, 128)
    return out


def make_paged_kv(seq_lens: List[int], kv_scale: torch.Tensor, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """A KV pool with the pages of each request at random physical pages (page 0 unused), unused table entries -1"""
    g = torch.Generator(device="cuda").manual_seed(seed)
    max_pages = max(1, max((L + PAGE_SIZE - 1) // PAGE_SIZE for L in seq_lens))
    total_pages = sum(max(1, (L + PAGE_SIZE - 1) // PAGE_SIZE) for L in seq_lens) + 4
    perm = torch.randperm(total_pages - 1, generator=g, device="cuda") + 1
    kv_cache = torch.zeros((total_pages * PAGE_SIZE, 640), dtype=torch.uint8, device="cuda")
    block_table = torch.full((len(seq_lens), max_pages), -1, dtype=torch.int32, device="cuda")
    cur = 0
    for b, L in enumerate(seq_lens):
        for p in range(max(1, (L + PAGE_SIZE - 1) // PAGE_SIZE)):
            phys = int(perm[cur].item())
            cur += 1
            block_table[b, p] = phys
            n_tok = min(PAGE_SIZE, max(0, L - p * PAGE_SIZE))
            if n_tok > 0:
                kn = torch.randn((n_tok, 512), generator=g, device="cuda", dtype=torch.bfloat16) * 1.5
                kr = torch.randn((n_tok, 64), generator=g, device="cuda", dtype=torch.bfloat16) * 1.5
                kv_cache[phys * PAGE_SIZE: phys * PAGE_SIZE + n_tok] = pack_kv(kn, kr, kv_scale)
    return kv_cache, block_table


def make_sched(q_kv_len: torch.Tensor, tiles, h_q: int) -> torch.Tensor:
    """The live-first tile schedule. `tiles`: (request, first token, first row, end row) per 128-row tile; a tile's
    kv_len is the largest kv_len of its rows."""
    kv = q_kv_len.tolist()
    recs = []
    for t, (req, tok, lb, le) in enumerate(tiles):
        hi = min(lb + 128, le)
        tile_kv = max((kv[tok + r // h_q] for r in range(lb, hi)), default=0)
        recs.append((t, max(tile_kv, 0), req, tok, lb, le))
    order = [r for r in recs if r[1] > 0] + [r for r in recs if r[1] <= 0]
    flat = [sum(r[1] > 0 for r in recs), 0, 0, 0]
    for r in order:
        flat += [r[0], r[1], r[2], r[3], r[4], r[5], 0, 0]
    return torch.tensor(flat, dtype=torch.int32, device="cuda")


def uniform_tiles(bs: int, window: int, h_q: int):
    """Tiles of bs requests x `window` query tokens (decode: 1, verify: the draft length)"""
    tiles_per_req = (window * h_q + 127) // 128
    return [(r, r * window, t * 128, window * h_q) for r in range(bs) for t in range(tiles_per_req)]


def packed_tiles(seg_lens: List[int], h_q: int):
    """Tiles of requests whose query tokens are packed back to back"""
    tiles, cur = [], 0
    for req, L in enumerate(seg_lens):
        for lb in range(0, L * h_q, 128):
            tiles.append((req, cur, lb, L * h_q))
        cur += L
    return tiles


def ref_static_mx_mla(q, kv_cache, kv_scale, block_table, q_req_idx, q_kv_len, sm_scale, online_blockwise=True):
    """FP32 reference: (out [T, H, 512] bf16, lse [T, H] natural log, +inf without keys).

    online_blockwise=True follows the kernel's 128-key online softmax: P = exp2(S - m) quantized per 32 keys against
    the running max, which moves only past MAX_STALENESS_LOG2. False quantizes the globally normalized probabilities.
    The LSE does not depend on P's quantization."""
    T, H, _ = q.shape
    dev = q.device
    kv_scale_f = torch.pow(2.0, kv_scale.float() - 127.0)
    q_nope = q[..., :512].float()
    q_rope = q[..., 512:].float()
    _, q_sf = ceil_ue8m0(q_nope.view(T, H, 16, 32).abs().amax(dim=-1))
    q_nope_dq = ((q_nope.view(T, H, 16, 32) / q_sf[..., None]).to(torch.float8_e4m3fn).float() * q_sf[..., None]).view(T, H, 512)

    out = torch.zeros((T, H, 512), dtype=torch.float32, device=dev)
    lse = torch.full((T, H), float("inf"), dtype=torch.float32, device=dev)
    for t in range(T):
        req, L = int(q_req_idx[t].item()), int(q_kv_len[t].item())
        if L <= 0:
            continue
        pos = torch.arange(L, device=dev)
        rows = kv_cache[block_table[req, pos // PAGE_SIZE].long() * PAGE_SIZE + pos % PAGE_SIZE]
        k_dq = (rows[:, :512].view(torch.float8_e4m3fn).float().view(L, 16, 32) * kv_scale_f[None, :, None]).view(L, 512)
        k_rope = rows[:, 512:].contiguous().view(torch.bfloat16).view(L, 64).float()
        logits = (q_nope_dq[t] @ k_dq.T + q_rope[t] @ k_rope.T) * sm_scale
        lse[t] = torch.logsumexp(logits, dim=-1)

        if not online_blockwise:
            probs = torch.softmax(logits, dim=-1)
            L_pad = (L + 127) // 128 * 128
            probs_pad = torch.zeros((H, L_pad), dtype=torch.float32, device=dev)
            probs_pad[:, :L] = probs
            _, s_sf = ceil_ue8m0(probs_pad.view(H, L_pad // 32, 32).amax(dim=-1))
            s_dq = ((probs_pad.view(H, L_pad // 32, 32) / s_sf[..., None]).to(torch.float8_e4m3fn).float() * s_sf[..., None]).view(H, L_pad)
            out[t] = s_dq[:, :L] @ k_dq
            continue

        logits_log2 = logits * LOG2E
        mi = torch.full((H,), float("-inf"), dtype=torch.float32, device=dev)
        li = torch.zeros((H,), dtype=torch.float32, device=dev)
        acc = torch.zeros((H, 512), dtype=torch.float32, device=dev)
        for blk_start in range(0, L, 128):
            blk_len = min(L, blk_start + 128) - blk_start
            blk = logits_log2[:, blk_start: blk_start + blk_len]
            blk_max = blk.max(dim=-1).values
            has_old = mi != float("-inf")
            stale = has_old & ((blk_max - mi) > MAX_STALENESS_LOG2)
            new_m = torch.where(~has_old | stale, torch.maximum(mi, blk_max), mi)
            scale_old = torch.where(stale, torch.exp2(mi - new_m), torch.ones_like(mi))
            mi = new_m
            lg = torch.full((H, 128), float("-inf"), dtype=torch.float32, device=dev)
            lg[:, :blk_len] = blk
            valid_m = new_m != float("-inf")
            gmax = lg.view(H, 4, 32).amax(dim=-1)
            amax = torch.where(valid_m[:, None] & (gmax != float("-inf")), torch.exp2(gmax - new_m[:, None]), torch.zeros_like(gmax))
            u_p, s_sf = ceil_ue8m0(amax)
            add_g = torch.where(valid_m[:, None], (127.0 - u_p.float()) - new_m[:, None], torch.full_like(gmax, float("-inf")))
            qp = torch.exp2(lg.view(H, 4, 32) + add_g[..., None])
            li = li * scale_old + (qp.sum(dim=-1) * s_sf).sum(dim=-1)
            s_dq = (qp.clamp(max=448.0).to(torch.float8_e4m3fn).float() * s_sf[..., None]).view(H, 128)[:, :blk_len]
            acc = acc * scale_old[:, None] + s_dq @ k_dq[blk_start: blk_start + blk_len]
        out[t] = acc / li[:, None]
    return out.to(torch.bfloat16), lse


class Checker:
    def __init__(self):
        self.failures = []

    def close(self, name: str, out: torch.Tensor, ref: torch.Tensor, tol: float, min_cos: float = 0.9995):
        finite = bool(torch.isfinite(out).all())
        diff = (out.float() - ref.float()).abs()
        max_err = diff.max().item() if diff.numel() else 0.0
        cos = torch.nn.functional.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0).item() \
            if ref.abs().max().item() > 0 else 1.0
        ok = finite and max_err <= tol and cos >= min_cos
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: max_err {max_err:.3e} (tol {tol}), mean_err {diff.mean().item():.3e}, cos {cos:.6f}")
        if not ok:
            self.failures.append(name)

    def lse(self, name: str, lse: torch.Tensor, ref: torch.Tensor, tol: float = 1e-2):
        inf_match = bool(torch.equal(torch.isinf(lse), torch.isinf(ref)))
        finite = torch.isfinite(ref)
        max_err = (lse[finite] - ref[finite]).abs().max().item() if finite.any() else 0.0
        ok = inf_match and max_err <= tol and not bool(torch.isnan(lse).any())
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: max_err {max_err:.3e} (tol {tol}), +inf rows match: {inf_match}")
        if not ok:
            self.failures.append(name)

    def true(self, name: str, cond: bool):
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
        if not cond:
            self.failures.append(name)


def run(q, kv_cache, kv_scale, block_table, q_kv_len, sm_scale, sched, n_split, **kwargs):
    out, lse = flash_mla.flash_mla_static_mx_fwd(
        q, kv_cache, kv_scale, block_table, q_kv_len, sm_scale, sched=sched, n_split=n_split, **kwargs)
    torch.cuda.synchronize()
    return out, lse


def test_decode_and_splits(c: Checker, h_q: int, kv_scale: torch.Tensor):
    print(f"decode, h_q {h_q}")
    torch.manual_seed(1)
    sm_scale = 1.0 / math.sqrt(192.0)
    seq_lens = [1, 17, 64, 128, 129, 513, 2048]
    kv_cache, block_table = make_paged_kv(seq_lens, kv_scale, seed=11)
    B = len(seq_lens)
    q = torch.randn((B, h_q, 576), dtype=torch.bfloat16, device="cuda") * 1.2
    q_req_idx = torch.arange(B, dtype=torch.int32, device="cuda")
    q_kv_len = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    sched = make_sched(q_kv_len, uniform_tiles(B, 1, h_q), h_q)
    ref_online, ref_lse = ref_static_mx_mla(q, kv_cache, kv_scale, block_table, q_req_idx, q_kv_len, sm_scale)
    ref_global, _ = ref_static_mx_mla(q, kv_cache, kv_scale, block_table, q_req_idx, q_kv_len, sm_scale, online_blockwise=False)
    for n_split in (1, 4, 16):
        out, lse = run(q, kv_cache, kv_scale, block_table, q_kv_len, sm_scale, sched, n_split)
        if n_split == 1:
            c.close(f"h{h_q} n_split=1 vs online ref", out, ref_online, tol=3e-2)
        else:
            c.close(f"h{h_q} n_split={n_split} vs global ref", out, ref_global, tol=SPLIT_TOL)
        c.lse(f"h{h_q} n_split={n_split} lse", lse, ref_lse)


def test_verify_with_empty_request(c: Checker, kv_scale: torch.Tensor):
    print("verify (8 tokens per request), with a padded request without keys")
    torch.manual_seed(3)
    sm_scale = 1.0 / math.sqrt(192.0)
    h_q, gamma = 96, 8
    prefix_lens = [64, 512, 1024, 33]
    seq_lens = [p + gamma for p in prefix_lens] + [1]
    kv_cache, block_table = make_paged_kv(seq_lens, kv_scale, seed=33)
    req_ids, kv_lens = [], []
    for i, p in enumerate(prefix_lens):
        for s in range(gamma):
            req_ids.append(i)
            kv_lens.append(p + s + 1)
    req_ids += [len(prefix_lens)] * gamma
    kv_lens += [0] * gamma
    T = len(req_ids)
    q = torch.randn((T, h_q, 576), dtype=torch.bfloat16, device="cuda")
    q_req_idx = torch.tensor(req_ids, dtype=torch.int32, device="cuda")
    q_kv_len = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")
    sched = make_sched(q_kv_len, uniform_tiles(T // gamma, gamma, h_q), h_q)
    ref, ref_lse = ref_static_mx_mla(q, kv_cache, kv_scale, block_table, q_req_idx, q_kv_len, sm_scale)
    for n_split, tol, min_cos in ((4, SPLIT_TOL, 0.9995), (1, 3e-2, 0.99995)):
        out, lse = run(q, kv_cache, kv_scale, block_table, q_kv_len, sm_scale, sched, n_split)
        c.close(f"verify n_split={n_split}", out, ref, tol=tol, min_cos=min_cos)
        c.lse(f"verify n_split={n_split} lse", lse, ref_lse)
        c.true(f"verify n_split={n_split}: rows without keys are exact zeros", bool((out[-gamma:] == 0).all()))


def test_packed_rows_and_q_rope(c: Checker, kv_scale: torch.Tensor):
    print("packed verify rows (ragged lengths), separate q_rope, preallocated buffers")
    torch.manual_seed(5)
    sm_scale = 1.0 / math.sqrt(192.0)
    h_q = 96
    seg_lens = [3, 7, 1, 5]
    prefix_lens = [200, 64, 1500, 0]
    kv_cache, block_table = make_paged_kv([p + s for p, s in zip(prefix_lens, seg_lens)], kv_scale, seed=55)
    req_ids, kv_lens = [], []
    for i, (p, s) in enumerate(zip(prefix_lens, seg_lens)):
        for j in range(s):
            req_ids.append(i)
            kv_lens.append(p + j + 1)
    T = len(req_ids)
    q_full = torch.randn((T, h_q, 576), dtype=torch.bfloat16, device="cuda")
    q_nope = q_full[..., :512].contiguous()
    q_rope = q_full[..., 512:].contiguous()
    q_req_idx = torch.tensor(req_ids, dtype=torch.int32, device="cuda")
    q_kv_len = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")
    sched = make_sched(q_kv_len, packed_tiles(seg_lens, h_q), h_q)
    ref, ref_lse = ref_static_mx_mla(q_full, kv_cache, kv_scale, block_table, q_req_idx, q_kv_len, sm_scale)
    out_buf = torch.empty((T, h_q, 512), dtype=torch.bfloat16, device="cuda")
    partial_buf = torch.empty((T * 8, h_q, 512), dtype=torch.float32, device="cuda")
    lse_buf = torch.empty((T * 8, h_q), dtype=torch.float32, device="cuda")
    for n_split, tol in ((1, 3e-2), (3, SPLIT_TOL)):
        out, lse = run(q_nope, kv_cache, kv_scale, block_table, q_kv_len, sm_scale, sched, n_split,
                       q_rope=q_rope, out=out_buf, partial_buf=partial_buf, lse_buf=lse_buf)
        c.true(f"packed n_split={n_split}: writes into `out`", out.data_ptr() == out_buf.data_ptr())
        c.close(f"packed n_split={n_split}", out, ref, tol=tol)
        c.lse(f"packed n_split={n_split} lse", lse, ref_lse)


def test_cuda_graph(c: Checker, kv_scale: torch.Tensor):
    print("CUDA graph: captured once, replayed after the inputs and the schedule change in place")
    torch.manual_seed(4)
    sm_scale = 1.0 / math.sqrt(192.0)
    h_q, B, n_split = 96, 4, 4
    lens_1, lens_2 = [256, 512, 128, 700], [300, 64, 1000, 513]
    kv_cache, block_table = make_paged_kv([max(a, b) for a, b in zip(lens_1, lens_2)], kv_scale, seed=44)
    q = torch.randn((B, h_q, 576), dtype=torch.bfloat16, device="cuda")
    q_kv_len = torch.tensor(lens_1, dtype=torch.int32, device="cuda")
    tiles = uniform_tiles(B, 1, h_q)
    sched = make_sched(q_kv_len, tiles, h_q)
    out = torch.empty((B, h_q, 512), dtype=torch.bfloat16, device="cuda")
    partial_buf = torch.empty((B * n_split, h_q, 512), dtype=torch.float32, device="cuda")
    lse_buf = torch.empty((B * n_split, h_q), dtype=torch.float32, device="cuda")
    kwargs = dict(sched=sched, n_split=n_split, out=out, partial_buf=partial_buf, lse_buf=lse_buf)

    run(q, kv_cache, kv_scale, block_table, q_kv_len, sm_scale, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, lse_graph = flash_mla.flash_mla_static_mx_fwd(q, kv_cache, kv_scale, block_table, q_kv_len, sm_scale, **kwargs)
    for lens in (lens_1, lens_2):
        q.copy_(torch.randn_like(q))
        q_kv_len.copy_(torch.tensor(lens, dtype=torch.int32, device="cuda"))
        sched.copy_(make_sched(q_kv_len, tiles, h_q))
        graph.replay()
        torch.cuda.synchronize()
        out_graph, lse_g = out.clone(), lse_graph.clone()
        out_eager, lse_eager = run(q, kv_cache, kv_scale, block_table, q_kv_len, sm_scale, sched, n_split)
        c.true(f"graph replay (lens {lens}) == eager", torch.equal(out_graph, out_eager) and torch.equal(lse_g, lse_eager))
        ref, _ = ref_static_mx_mla(q, kv_cache, kv_scale, block_table, torch.arange(B, dtype=torch.int32, device="cuda"),
                                   q_kv_len, sm_scale, online_blockwise=False)
        c.close(f"graph replay (lens {lens}) vs global ref", out_graph, ref, tol=SPLIT_TOL)


def main() -> int:
    assert torch.cuda.get_device_capability()[0] == 10, "needs SM100"
    c = Checker()
    kv_scale = synthetic_kv_scale()
    for h_q in (96, 64, 128):
        test_decode_and_splits(c, h_q, kv_scale)
    test_verify_with_empty_request(c, kv_scale)
    test_packed_rows_and_q_rope(c, kv_scale)
    test_cuda_graph(c, kv_scale)
    if c.failures:
        print(f"{len(c.failures)} checks FAILED: {c.failures}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
