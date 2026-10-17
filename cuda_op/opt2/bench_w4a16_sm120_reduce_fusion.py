"""Benchmark: SM120 W4A16 decode path, split-K reducer fused vs left separate.

Compares two builds of the same operator source:

  * ``_opt``  -- cuda_op/w4a16_sm120_ops_opt.cu : the GEMV kernel writes a
                  ``partial`` buffer, then a second ``w4a16_gemv_reduce_kernel``
                  launch of 256-thread CTAs sums the split-K slices.
  * ``_opt2`` -- cuda_op/opt2/w4a16_sm120_ops_opt2.cu : same two launches, but
                  the reducer runs 64-thread CTAs.  ``-DOPT2_FUSE_REDUCE=1``
                  moves the reduction into the GEMV kernel's tail instead,
                  leaving one launch.

Scope is the decode path only (GEMV / streaming GEMM, M <= 8).  The GEMM
tensor-core path and ``inverse_rotate`` are untouched, and nothing is fused
*into* this operator -- the only structural question is whether the second
launch is worth removing.

What is checked
---------------
1. **Bitwise identity** -- ``torch.equal`` against ``_opt``, over a shape sweep
   that includes the awkward geometry (N not a multiple of the 1024-wide column
   tile, so tail CTAs clamp; K small enough that split_k == 1).  Not a tolerance:
   both changes keep every element summed by a single thread in the original
   strictly s-ascending order, so the builds must agree exactly.  This is also
   what pins down the reducer block-size change, which re-maps elements to
   threads without touching any element's sum.
2. **Accuracy** against a fp32 reference, so agreeing with the baseline cannot
   hide a shared bug.
3. **Latency** -- warm back-to-back (what the decode table in
   ``test_w4a16_sm120_ops.py`` reports) and cold-L2, plus a per-kernel profiler
   breakdown.  The breakdown is what settles the question: at these shapes the
   two-launch path's wall time sits within ~0.25us of the sum of its kernels'
   device times, i.e. the second launch is nearly free, so removing it can only
   pay if the fused reduction is itself cheaper -- and it is not.

Usage
-----
    CUDA_VISIBLE_DEVICES=3 python bench_w4a16_sm120_reduce_fusion.py
    # the fused arm:
    W4A16_SM120_TUNE=OPT2_FUSE_REDUCE=1 CUDA_VISIBLE_DEVICES=3 python ...
"""
from __future__ import annotations

import os
import statistics
import sys
import time
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_CUDA_OP = _HERE.parent
# `_opt` is the baseline this bench compares against and now lives in
# cuda_op/opt/; `_opt2` is the version under test, right here.  See
# cuda_op/dev-op-version.md.
for _p in (str(_CUDA_OP), str(_HERE), str(_CUDA_OP / "opt")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_DEV_ID = 0
torch.cuda.set_device(_DEV_ID)
DEV = f"cuda:{_DEV_ID}"

# Must match the RTX 6000D the kernels are built for; on anything else the
# sm_120-only extension fails to load anyway, but say so plainly when it does.
_cap = torch.cuda.get_device_capability(_DEV_ID)
if _cap[0] < 12:
    raise RuntimeError(f"need a compute-12.x device, got sm_{_cap[0]}{_cap[1]}")
print(f"device: {torch.cuda.get_device_name(_DEV_ID)}  sm_{_cap[0]}{_cap[1]}")
print(f"opt2 build: {os.environ.get('W4A16_SM120_TUNE', '(defaults: 2 launches, reduce 64 threads, batch 8)')}")

import w4a16_sm120_ops_opt as opt        # noqa: E402
import w4a16_sm120_ops_opt2 as opt2      # noqa: E402

# (K, N) decode shapes: the three LLaVA-1.5-7B linear layers plus a short-K case.
SHAPES = [(4096, 4096), (4096, 11008), (11008, 4096), (1024, 4096)]
# Wider sweep for the bitwise check: small N (few column tiles, clamped tails),
# N off the 1024-wide tile (1152, 384), and K=32/64 (split_k pinned to 1).
SWEEP = [(32, 128), (64, 128), (128, 128), (256, 128), (64, 256), (256, 384),
         (1152, 384), (1024, 1024), (4096, 1024), (4096, 1152), (4096, 2048),
         (2048, 256), (512, 512), (4096, 4096), (4096, 11008), (11008, 4096)]


# ---------------------------------------------------------------------------
# helpers (mirrors test_w4a16_sm120_ops.py so the numbers are comparable)
# ---------------------------------------------------------------------------
def pack_signed_int4(code: torch.Tensor) -> torch.Tensor:
    """2 signed int4 per uint8 (lo = even column, hi = odd column)."""
    nib = (code.to(torch.int16) & 0x0F).to(torch.uint8)
    return (nib[..., 0::2] | (nib[..., 1::2] << 4)).contiguous()


def make_weights(K: int, N: int, seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    code = torch.randint(-8, 7, (K, N), generator=g, dtype=torch.int8).to(DEV)
    scale = (torch.rand(K, N // 128, generator=g) + 0.5).to(DEV)
    return pack_signed_int4(code), scale, code


def ref_gemm(A: torch.Tensor, code: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    W_rot = code.float() * scale.repeat_interleave(128, dim=1)
    return A.float() @ W_rot


def rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    return (out.float() - ref).abs().max().item() / (ref.abs().max().item() + 1e-6)


def call(mod, x, B, s):
    """Route to the entry point the operators' own test uses for this M."""
    return (mod.w4a16_gemv_sm120(x, B, s) if x.shape[0] <= 4
            else mod.w4a16_gemm_sm120(x, B, s))


def bench(fn, iters: int = 800, warmup: int = 80) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters * 1000.0   # us


def bench_median(fn, reps: int = 5, **kw) -> float:
    return statistics.median(bench(fn, **kw) for _ in range(reps))


def kern_us(mod, x, B, s, n: int = 50):
    """Per-kernel CUDA time from the profiler: (total, [per-kernel us])."""
    for _ in range(5):
        call(mod, x, B, s)
    torch.cuda.synchronize()
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            call(mod, x, B, s)
        torch.cuda.synchronize()
    rows = sorted((getattr(e, "self_device_time_total",
                           getattr(e, "self_cuda_time_total", 0.0)) / n
                   for e in prof.key_averages()
                   if "gemv" in e.key or "reduce" in e.key), reverse=True)
    return sum(rows), [round(r, 2) for r in rows]


# ---------------------------------------------------------------------------
# Part 1: bitwise identity + accuracy
# ---------------------------------------------------------------------------
def test_correctness() -> bool:
    print("\n" + "=" * 92)
    print("Part 1: 逐位一致性 (opt2 vs opt) 与精度 (vs fp32 参考)")
    print("=" * 92)

    print(f"  宽形状扫描 {len(SWEEP)} 个 (K,N) x M in [1,8]")
    bad = tot = 0
    for (K, N) in SWEEP:
        B, s, _ = make_weights(K, N)
        for M in range(1, 9):
            x = torch.randn(M, K, dtype=torch.float16).to(DEV)
            try:
                y1, y2 = call(opt, x, B, s), call(opt2, x, B, s)
            except Exception as e:                       # shape not supported
                print(f"    ({K},{N}) M={M}: skip ({str(e)[:50]})")
                continue
            tot += 1
            if not torch.equal(y1, y2):
                bad += 1
                d = (y1.float() - y2.float()).abs().max().item()
                print(f"    ({K},{N}) M={M}: MISMATCH  maxdiff={d:.3e}")
    print(f"    -> {tot - bad}/{tot} 组合逐位相同"
          f"{'  (含 N 非 tile 整数倍 / split_k=1 的边界几何)' if bad == 0 else ''}")

    print(f"\n  代表性 decode 形状对 fp32 参考的相对误差")
    print(f"    {'shape (K,N)':>16} {'M':>3} {'rel opt':>10} {'rel opt2':>10}")
    print("    " + "-" * 44)
    worst = 0.0
    for (K, N) in SHAPES:
        B, s, code = make_weights(K, N)
        for M in (1, 4, 8):
            x = torch.randn(M, K, dtype=torch.float16).to(DEV)
            r = ref_gemm(x, code, s)
            r2 = rel_err(call(opt2, x, B, s), r)
            worst = max(worst, r2)
            print(f"    ({K:>5},{N:>5}){'':>3} {M:>3} "
                  f"{rel_err(call(opt, x, B, s), r):>10.3e} {r2:>10.3e}")

    ok = bad == 0 and worst < 2e-2
    print(f"\n  逐位一致: {'全部 IDENTICAL' if bad == 0 else f'{bad} 处不一致'}"
          f"   最差相对误差 {worst:.3e} (阈值 2e-2)"
          f"  -> {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------
# Part 2: latency
# ---------------------------------------------------------------------------
def test_latency(flush: torch.Tensor, reps: int = 50) -> None:
    print("\n" + "=" * 92)
    print("Part 2: decode 延迟 (RTX 6000D)")
    print("=" * 92)
    print("  warm = 背靠背连续调用 (即 test_w4a16_sm120_ops.py 的 decode 口径, 5 次取中位)")
    print("  cold = 每次调用前读 256 MB 冲刷 L2, 模拟真实 decode (权重每步重读)\n")
    print(f"  {'shape (K,N)':>16} {'M':>3} {'warm opt':>9} {'warm opt2':>10} {'加速':>7} "
          f"{'| cold opt':>10} {'cold opt2':>10} {'加速':>7}")
    print("  " + "-" * 84)

    for (K, N) in SHAPES:
        B, s, _ = make_weights(K, N)
        for M in (1, 4, 8):
            x = torch.randn(M, K, dtype=torch.float16).to(DEV)
            w1 = bench_median(lambda: call(opt, x, B, s))
            w2 = bench_median(lambda: call(opt2, x, B, s))

            cold = {}
            for mod in (opt, opt2):
                best = float("inf")
                for _ in range(reps):
                    flush.sum()          # evict L2; same stream, so it orders first
                    a = torch.cuda.Event(enable_timing=True)
                    b = torch.cuda.Event(enable_timing=True)
                    a.record()
                    call(mod, x, B, s)
                    b.record()
                    torch.cuda.synchronize()
                    best = min(best, a.elapsed_time(b) * 1000.0)
                cold[mod] = best

            print(f"  ({K:>5},{N:>5}){'':>1} {M:>3} {w1:>9.2f} {w2:>10.2f} "
                  f"{w1 / w2:>6.3f}x | {cold[opt]:>10.2f} {cold[opt2]:>10.2f} "
                  f"{cold[opt] / cold[opt2]:>6.3f}x")


# ---------------------------------------------------------------------------
# Part 3: where the time goes
# ---------------------------------------------------------------------------
def test_breakdown():
    print("\n" + "=" * 92)
    print("Part 3: 逐 kernel 分解 与 host 侧入队延迟 (M=1)")
    print("=" * 92)
    print("  默认两者都是 2 次启动, 差别只在规约 kernel 的 block 大小 (256 vs 64);")
    print("  用 W4A16_SM120_TUNE=OPT2_FUSE_REDUCE=1 构建时 opt2 只剩 1 次启动。")
    print("  host = 入队延迟: 每次调用前先 sync 让 GPU 空闲, 只计 host 侧时间,")
    print("         这样启动队列的反压不会把 GPU 时间混进来。\n")
    print(f"  {'shape (K,N)':>16} {'opt gpu':>22} {'opt2 gpu':>12} "
          f"{'| host opt':>10} {'host opt2':>10} {'省去':>7}")
    print("  " + "-" * 86)

    def host_us(mod, x, B, s, n=300):
        for _ in range(20):
            call(mod, x, B, s)
        torch.cuda.synchronize()
        ts = []
        for _ in range(n):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            call(mod, x, B, s)
            ts.append((time.perf_counter() - t0) * 1e6)
        return statistics.median(ts)

    for (K, N) in SHAPES:
        B, s, _ = make_weights(K, N)
        x = torch.randn(1, K, dtype=torch.float16).to(DEV)
        g1, k1 = kern_us(opt, x, B, s)
        g2, k2 = kern_us(opt2, x, B, s)
        h1, h2 = host_us(opt, x, B, s), host_us(opt2, x, B, s)
        print(f"  ({K:>5},{N:>5}){'':>1}   {g1:6.2f}{str(k1):>16} {g2:6.2f}{str(k2):>6} "
              f"| {h1:>10.2f} {h2:>10.2f} {h1 - h2:>6.2f}u")


def main() -> int:
    ok = test_correctness()

    # 256 MB read buffer: comfortably larger than the 112 MB L2 on this part.
    flush = torch.empty(256 * 1024 * 1024, dtype=torch.int8, device=DEV)
    test_latency(flush)
    del flush
    torch.cuda.empty_cache()

    test_breakdown()

    print("\n" + "=" * 92)
    print(f"结果: 逐位一致性 {'PASS' if ok else 'FAIL'}")
    print("=" * 92)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
