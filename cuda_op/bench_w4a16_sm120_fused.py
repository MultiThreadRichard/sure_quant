#!/usr/bin/env python
"""Fused GEMM + inverse-rotation vs the unfused pair, on the RTX 6000D (sm_120).

Unfused baseline : w4a16_sm120_ops.w4a16_gemm_sm120  ->  inverse_rotate_sm120
Fused            : w4a16_sm120_fused.w4a16_gemm_rot_sm120 (auto tile, then every
                   explicit tile in the table, reporting the best)

Four parts:
  1. correctness  : fused vs unfused (auto must be bit-identical; every tile must
                    agree within the drop-in threshold)
  2. speed        : per-shape latency, decode and prefill
  3. memory       : transient peak allocation of one call (above its inputs)
  4. end-to-end   : one LLaVA-1.5-7B decoder block's linear stack, summed per layer

Run:  CUDA_VISIBLE_DEVICES=3 python cuda_op/bench_w4a16_sm120_fused.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
# Per-version sources live in cuda_op/<version>/; this driver stays at the top
# level because it compares two versions.  See dev-op-version.md.
for _p in (str(_HERE), str(_HERE / "sm120"), str(_HERE / "fused")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

assert torch.cuda.device_count() >= 1, "no CUDA device visible"
_name = torch.cuda.get_device_name(0)
_cap = torch.cuda.get_device_capability(0)
assert _cap[0] == 12, f"expected sm_120, got {_name} sm_{_cap[0]}{_cap[1]}"

import w4a16_sm120_ops as U      # noqa: E402  unfused baseline
import w4a16_sm120_fused as F    # noqa: E402  fused under test

DEV = "cuda:0"
REL_TOL = 5e-3                   # drop-in threshold used by the SM120 test suite
NUM_CFGS = F.NUM_CFGS
CFG_BK = [64, 64, 64, 64, 64, 64, 64, 64, 32, 32, 32, 32, 32]  # BK of cfg 1..13


def valid_cfgs(K):
    return [c for c in range(1, NUM_CFGS + 1) if K % CFG_BK[c - 1] == 0]


def pack_signed_int4(code: torch.Tensor) -> torch.Tensor:
    nib = (code.to(torch.int16) & 0x0F).to(torch.uint8)
    return (nib[..., 0::2] | (nib[..., 1::2] << 4)).contiguous()


def make_weights(K: int, N: int, seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    code = torch.randint(-8, 7, (K, N), generator=g, dtype=torch.int8).to(DEV)
    scale = (torch.rand(K, N // 128, generator=g) + 0.5).to(DEV)
    packed = pack_signed_int4(code)
    nb = N // 128
    signs = (torch.randint(0, 2, (nb, 128), generator=g).float() * 2 - 1).to(DEV)
    theta = (torch.rand(nb, 448, generator=g) * 0.6 - 0.3).to(DEV)
    return packed, scale, signs, theta


def rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    return (out.float() - ref.float()).abs().max().item() / (ref.float().abs().max().item() + 1e-6)


def bench(fn, iters=100, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters  # ms


def unfused(A, P, S, sg, th):
    return U.inverse_rotate_sm120(U.w4a16_gemm_sm120(A, P, S), sg, th)


def fused(A, P, S, sg, th, cfg=0):
    return F.w4a16_gemm_rot_sm120(A, P, S, sg, th, cfg)


def best_cfg(A, P, S, sg, th):
    """Latency of every explicit tile; returns (best_cfg, best_ms, all_ms)."""
    times = {c: bench(lambda c=c: fused(A, P, S, sg, th, c), 50)
             for c in valid_cfgs(A.shape[1])}
    c_best = min(times, key=times.get)
    return c_best, times[c_best], times


# ---------------------------------------------------------------------------
# 1. correctness
# ---------------------------------------------------------------------------
def part1_correctness():
    print("=" * 96)
    print("Part 1: fused vs unfused correctness")
    print("=" * 96)
    shapes = [(1, 4096, 4096), (4, 4096, 4096), (8, 4096, 4096), (9, 4096, 4096),
              (16, 4096, 4096), (64, 4096, 4096), (100, 11008, 4096),
              (512, 4096, 11008), (2048, 4096, 4096),
              (9, 4128, 4096), (64, 4128, 4096), (512, 4128, 4096)]
    ok = True
    for M, K, N in shapes:
        P, S, sg, th = make_weights(K, N)
        A = torch.randn(M, K, device=DEV, dtype=torch.float16)
        ref = unfused(A, P, S, sg, th)
        auto = fused(A, P, S, sg, th, 0)
        bitwise = torch.equal(auto, ref)
        worst_cfg, worst = 0, rel_err(auto, ref)
        if M > 8:
            for c in valid_cfgs(K):
                r = rel_err(fused(A, P, S, sg, th, c), ref)
                if r > worst:
                    worst, worst_cfg = r, c
        passed = worst <= REL_TOL
        ok &= passed
        print(f"  M={M:5d} K={K:5d} N={N:5d}  auto==unfused bitwise={str(bitwise):5s}  "
              f"worst rel over tiles={worst:.3e} (cfg {worst_cfg if M > 8 else 'stream'})  "
              f"[{'OK' if passed else 'FAIL'}]")
    print(f"  -> {'PASSED' if ok else 'FAILED'}\n")
    return ok


# ---------------------------------------------------------------------------
# 2. speed
# ---------------------------------------------------------------------------
def part2_speed():
    print("=" * 96)
    print("Part 2: latency, unfused (GEMM -> rotate) vs fused")
    print("=" * 96)
    print(f"  {'M':>5} {'K':>6} {'N':>6} {'unfused ms':>11} {'fused auto':>11} "
          f"{'x auto':>7} {'best cfg':>9} {'fused best':>11} {'x best':>7}")
    print("  " + "-" * 84)
    rows = [
        (1, 4096, 4096), (1, 4096, 11008), (1, 11008, 4096),
        (4, 4096, 4096), (8, 4096, 4096),
        (16, 4096, 4096), (64, 4096, 4096), (512, 4096, 4096),
        (512, 4096, 11008), (512, 11008, 4096),
        (2048, 4096, 4096), (2048, 4096, 11008),
    ]
    results = {}
    for M, K, N in rows:
        P, S, sg, th = make_weights(K, N)
        A = torch.randn(M, K, device=DEV, dtype=torch.float16)
        t_unf = bench(lambda: unfused(A, P, S, sg, th))
        t_auto = bench(lambda: fused(A, P, S, sg, th, 0))
        if M > 8:
            c_best, t_best, _ = best_cfg(A, P, S, sg, th)
        else:
            c_best, t_best = 0, t_auto
        results[(M, K, N)] = (t_unf, t_auto, t_best)
        print(f"  {M:5d} {K:6d} {N:6d} {t_unf:11.4f} {t_auto:11.4f} "
              f"{t_unf / t_auto:6.2f}x {('cfg' + str(c_best)) if M > 8 else 'stream':>9} "
              f"{t_best:11.4f} {t_unf / t_best:6.2f}x")
    print()
    return results


# ---------------------------------------------------------------------------
# 3. memory
# ---------------------------------------------------------------------------
def transient_peak(fn):
    """Peak extra bytes allocated during fn(), above what was live before the call."""
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    out_bytes = out.numel() * out.element_size()
    del out
    torch.cuda.synchronize()
    return peak, out_bytes


def part3_memory():
    print("=" * 96)
    print("Part 3: transient peak memory of one call (above its inputs)")
    print("=" * 96)
    print(f"  {'M':>5} {'K':>6} {'N':>6} {'unfused MB':>11} {'fused MB':>10} "
          f"{'saved MB':>9} {'z tensor MB':>12}")
    print("  " + "-" * 66)
    shapes = [(1, 4096, 4096), (8, 4096, 4096), (16, 4096, 4096), (64, 4096, 4096),
              (512, 4096, 4096), (512, 4096, 11008), (2048, 4096, 11008)]
    for M, K, N in shapes:
        P, S, sg, th = make_weights(K, N)
        A = torch.randn(M, K, device=DEV, dtype=torch.float16)
        unfused(A, P, S, sg, th)
        fused(A, P, S, sg, th, 0)
        pu, _ = transient_peak(lambda: unfused(A, P, S, sg, th))
        pf, _ = transient_peak(lambda: fused(A, P, S, sg, th, 0))
        z_mb = M * N * 2 / 2**20
        print(f"  {M:5d} {K:6d} {N:6d} {pu / 2**20:11.2f} {pf / 2**20:10.2f} "
              f"{(pu - pf) / 2**20:9.2f} {z_mb:12.2f}")
    print()


# ---------------------------------------------------------------------------
# 4. end-to-end: one LLaVA-1.5-7B decoder block's linear stack
# ---------------------------------------------------------------------------
BLOCK_LAYERS = [("q_proj", 4096, 4096), ("k_proj", 4096, 4096), ("v_proj", 4096, 4096),
                ("o_proj", 4096, 4096), ("gate_proj", 4096, 11008),
                ("up_proj", 4096, 11008), ("down_proj", 11008, 4096)]


def part4_end_to_end():
    print("=" * 96)
    print("Part 4: end-to-end, one decoder block's 7 linear layers (sum of per-layer)")
    print("=" * 96)
    for M in (1, 512):
        t_unf = t_fus = 0.0
        print(f"  M={M}")
        print(f"    {'layer':<12} {'K':>6} {'N':>6} {'unfused ms':>11} {'fused ms':>10} {'x':>6}")
        for name, K, N in BLOCK_LAYERS:
            P, S, sg, th = make_weights(K, N, seed=len(name))
            A = torch.randn(M, K, device=DEV, dtype=torch.float16)
            tu = bench(lambda: unfused(A, P, S, sg, th))
            tf = bench(lambda: fused(A, P, S, sg, th, 0))
            t_unf += tu
            t_fus += tf
            print(f"    {name:<12} {K:6d} {N:6d} {tu:11.4f} {tf:10.4f} {tu / tf:5.2f}x")
        print(f"    {'block sum':<12} {'':>6} {'':>6} {t_unf:11.4f} {t_fus:10.4f} "
              f"{t_unf / t_fus:5.2f}x")
        print()


def main():
    print(f"device: {_name} sm_{_cap[0]}{_cap[1]}  (fused tiles: {NUM_CFGS})\n")
    part1_correctness()
    part2_speed()
    part3_memory()
    part4_end_to_end()
    print("done.")


if __name__ == "__main__":
    main()
