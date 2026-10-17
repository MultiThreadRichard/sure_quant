#!/usr/bin/env python
"""Original vs optimized SM120 W4A16 kernels (unfused pair and fused GEMM + rotation).

Original  : w4a16_sm120_ops, w4a16_sm120_fused           (unchanged)
Optimized : w4a16_sm120_ops_opt, w4a16_sm120_fused_opt   (see w4a16_sm120_optimization_report.md)

Parts:
  1. bitwise equality of optimized and original outputs, every path
  2. latency of the unfused pair and of the fused op, original vs optimized
  3. per-kernel GPU time (torch.profiler) for decode and prefill
  4. transient peak memory of one call, original vs optimized

Run:  CUDA_VISIBLE_DEVICES=3 python cuda_op/bench_w4a16_sm120_opt.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

_HERE = Path(__file__).resolve().parent
# Per-version sources live in cuda_op/<version>/; this driver stays at the top
# level because it compares all four versions.  See dev-op-version.md.
for _p in (str(_HERE), str(_HERE / "sm120"), str(_HERE / "fused"),
           str(_HERE / "opt"), str(_HERE / "fused_opt")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

assert torch.cuda.device_count() >= 1, "no CUDA device visible"
_name = torch.cuda.get_device_name(0)
_cap = torch.cuda.get_device_capability(0)
assert _cap[0] == 12, f"expected sm_120, got {_name} sm_{_cap[0]}{_cap[1]}"

import w4a16_sm120_ops as U0        # noqa: E402  original unfused
import w4a16_sm120_fused as F0      # noqa: E402  original fused
import w4a16_sm120_ops_opt as U1    # noqa: E402  optimized unfused
import w4a16_sm120_fused_opt as F1  # noqa: E402  optimized fused

DEV = "cuda:0"
NUM_CFGS = F0.NUM_CFGS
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


def unfused(mod, A, P, S, sg, th):
    return mod.inverse_rotate_sm120(mod.w4a16_gemm_sm120(A, P, S), sg, th)


# ---------------------------------------------------------------------------
# 1. bitwise equality
# ---------------------------------------------------------------------------
def part1_equality():
    print("=" * 100)
    print("Part 1: optimized vs original, bitwise (torch.equal) unless noted")
    print("=" * 100)
    shapes = [(1, 4096, 4096), (4, 4096, 4096), (8, 4096, 4096), (9, 4096, 4096),
              (16, 4096, 4096), (64, 4096, 4096), (512, 4096, 11008), (100, 11008, 4096),
              (2048, 4096, 4096), (1, 4128, 4096), (9, 4128, 4096), (64, 4128, 4096)]
    all_ok = True
    print(f"  {'M':>5} {'K':>6} {'N':>6}  {'unfused==':>10} {'fused auto==':>13} "
          f"{'explicit tiles ==':>18}  {'max rel vs orig unfused':>24}")
    for M, K, N in shapes:
        P, S, sg, th = make_weights(K, N)
        A = torch.randn(M, K, device=DEV, dtype=torch.float16)
        ref_u = unfused(U0, A, P, S, sg, th)
        new_u = unfused(U1, A, P, S, sg, th)
        eq_u = torch.equal(ref_u, new_u)
        ref_f = F0.w4a16_gemm_rot_sm120(A, P, S, sg, th, 0)
        new_f = F1.w4a16_gemm_rot_sm120(A, P, S, sg, th, 0)
        eq_f = torch.equal(ref_f, new_f)
        eq_tiles = "n/a"
        if M > 8:
            ok_tiles = True
            for c in valid_cfgs(K):
                ok_tiles &= torch.equal(F0.w4a16_gemm_rot_sm120(A, P, S, sg, th, c),
                                        F1.w4a16_gemm_rot_sm120(A, P, S, sg, th, c))
            eq_tiles = str(ok_tiles)
        else:
            ok_tiles = True
        r = max(rel_err(new_u, ref_u), rel_err(new_f, ref_u))
        all_ok &= eq_u and eq_f and ok_tiles
        print(f"  {M:5d} {K:6d} {N:6d}  {str(eq_u):>10} {str(eq_f):>13} {eq_tiles:>18}  {r:24.3e}")
    print(f"  -> {'ALL BITWISE EQUAL' if all_ok else 'DIFFERENCES PRESENT'}\n")
    return all_ok


# ---------------------------------------------------------------------------
# 2. latency
# ---------------------------------------------------------------------------
SPEED_ROWS = [
    (1, 4096, 4096), (1, 4096, 11008), (1, 11008, 4096),
    (4, 4096, 4096), (8, 4096, 4096),
    (16, 4096, 4096), (64, 4096, 4096), (512, 4096, 4096),
    (512, 4096, 11008), (512, 11008, 4096),
    (2048, 4096, 4096), (2048, 4096, 11008),
]


def part2_speed():
    print("=" * 100)
    print("Part 2: latency (ms), original vs optimized; fused uses the automatic tile")
    print("=" * 100)
    print(f"  {'M':>5} {'K':>6} {'N':>6} | {'unfused orig':>13} {'unfused opt':>12} {'x':>6} | "
          f"{'fused orig':>11} {'fused opt':>10} {'x':>6} | {'opt fused vs opt unfused':>25}")
    print("  " + "-" * 118)
    for M, K, N in SPEED_ROWS:
        P, S, sg, th = make_weights(K, N)
        A = torch.randn(M, K, device=DEV, dtype=torch.float16)
        tu0 = bench(lambda: unfused(U0, A, P, S, sg, th))
        tu1 = bench(lambda: unfused(U1, A, P, S, sg, th))
        tf0 = bench(lambda: F0.w4a16_gemm_rot_sm120(A, P, S, sg, th, 0))
        tf1 = bench(lambda: F1.w4a16_gemm_rot_sm120(A, P, S, sg, th, 0))
        print(f"  {M:5d} {K:6d} {N:6d} | {tu0:13.4f} {tu1:12.4f} {tu0 / tu1:5.2f}x | "
              f"{tf0:11.4f} {tf1:10.4f} {tf0 / tf1:5.2f}x | {tu1 / tf1:24.2f}x")
    print()


# ---------------------------------------------------------------------------
# 3. per-kernel GPU time
# ---------------------------------------------------------------------------
KERNEL_SHAPES = [(1, 4096, 4096), (1, 11008, 4096), (512, 4096, 4096), (2048, 4096, 4096)]
KERNEL_TOKENS = ("w4a16_", "gemv_partial", "gemm_partial", "gemm_rot", "reduce_rot",
                 "inverse_rotate")
# 256 MB > the 112 MB L2.  Reading it before each call evicts the weights without
# leaving dirty lines behind, so the timed kernels read the packed weights from DRAM.
FLUSH = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device=DEV)


def short(key: str) -> str:
    return key.replace("void ", "").split("(")[0]


def kernel_times(fn, iters=20, rounds=3):
    """Per-call GPU time of each kernel under test, min over profiler rounds."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    per_round = []
    for _ in range(rounds):
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(iters):
                FLUSH.sum()
                fn()
            torch.cuda.synchronize()
        d = {}
        for ev in prof.key_averages():
            name = short(ev.key)
            if ev.self_device_time_total > 0 and ev.count > 0 and any(t in name for t in KERNEL_TOKENS):
                d[name] = ev.self_device_time_total / ev.count
        per_round.append(d)
    return {n: min(r[n] for r in per_round if n in r) for n in per_round[0]}


def part3_kernels():
    print("=" * 100)
    print("Part 3: per-kernel GPU time per call (us), L2 flushed before each call, min of 3 rounds")
    print("=" * 100)
    for M, K, N in KERNEL_SHAPES:
        P, S, sg, th = make_weights(K, N)
        A = torch.randn(M, K, device=DEV, dtype=torch.float16)
        print(f"  M={M} K={K} N={N}")
        for label, fn in [
            ("unfused orig", lambda: unfused(U0, A, P, S, sg, th)),
            ("unfused opt ", lambda: unfused(U1, A, P, S, sg, th)),
            ("fused orig  ", lambda: F0.w4a16_gemm_rot_sm120(A, P, S, sg, th, 0)),
            ("fused opt   ", lambda: F1.w4a16_gemm_rot_sm120(A, P, S, sg, th, 0)),
        ]:
            d = kernel_times(fn)
            parts = "; ".join(f"{k} {v:.2f}" for k, v in d.items())
            print(f"    {label} sum {sum(d.values()):9.2f}  |  {parts}")
    print()


# ---------------------------------------------------------------------------
# 4. transient memory
# ---------------------------------------------------------------------------
def transient_peak(fn):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del out
    torch.cuda.synchronize()
    return peak


def part4_memory():
    print("=" * 100)
    print("Part 4: transient peak memory of one call (MB above its inputs), original vs optimized")
    print("=" * 100)
    print(f"  {'M':>5} {'K':>6} {'N':>6} | {'unfused orig':>13} {'unfused opt':>12} | "
          f"{'fused orig':>11} {'fused opt':>10}")
    for M, K, N in [(1, 4096, 4096), (64, 4096, 4096), (512, 4096, 11008), (2048, 4096, 11008)]:
        P, S, sg, th = make_weights(K, N)
        A = torch.randn(M, K, device=DEV, dtype=torch.float16)
        for fn in (lambda: unfused(U0, A, P, S, sg, th), lambda: unfused(U1, A, P, S, sg, th),
                   lambda: F0.w4a16_gemm_rot_sm120(A, P, S, sg, th, 0),
                   lambda: F1.w4a16_gemm_rot_sm120(A, P, S, sg, th, 0)):
            fn()
        pu0 = transient_peak(lambda: unfused(U0, A, P, S, sg, th))
        pu1 = transient_peak(lambda: unfused(U1, A, P, S, sg, th))
        pf0 = transient_peak(lambda: F0.w4a16_gemm_rot_sm120(A, P, S, sg, th, 0))
        pf1 = transient_peak(lambda: F1.w4a16_gemm_rot_sm120(A, P, S, sg, th, 0))
        print(f"  {M:5d} {K:6d} {N:6d} | {pu0 / 2**20:13.2f} {pu1 / 2**20:12.2f} | "
              f"{pf0 / 2**20:11.2f} {pf1 / 2**20:10.2f}")
    print()


def main():
    print(f"device: {_name} sm_{_cap[0]}{_cap[1]}\n")
    part1_equality()
    part2_speed()
    part3_kernels()
    part4_memory()
    print("done.")


if __name__ == "__main__":
    main()
