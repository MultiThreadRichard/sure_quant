#!/usr/bin/env python
"""Correctness + performance + memory tests for the SM120 W4A16 ops.

This mirrors ``test_w4a16_ops.py`` -- same three parts, same reference
implementations, same acceptance thresholds -- and adds what is specific to the
SM120 rewrite:

  * a cross-check that ``w4a16_sm120_ops`` and ``w4a16_ops`` agree numerically
    (they are drop-in interchangeable, so any disagreement is a bug in one) --
    for the GEMM, for the inverse-rotation epilogue and for the two combined,
  * an end-to-end check that the new GEMM composes with the inverse-rotation
    epilogue, run through *both* GEMM dispatches (tensor-core at M=64 and
    streaming at M in {1,4}),
  * an impulse-response check on the epilogue: a delta at each of the 128
    columns isolates every coefficient of R^-1 in turn, which catches an
    indexing error that a max-relative-to-peak metric would average away,
  * a v1-vs-new column and a DRAM-roofline column in the speed tables, so the
    numbers can be read against the RTX 6000D's measured 1341 GB/s instead of
    against each other.

Hardware and design notes: see ``w4a16_sm120_kernel_design.md``.

Run:  python cuda_op/test_w4a16_sm120_ops.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE.parent          # <repo>/cuda_op -> <repo>
# Per-version sources live in cuda_op/<version>/; this driver stays at the top
# level because it compares two versions.  See dev-op-version.md.
for _p in (str(_HERE), str(REPO_ROOT), str(_HERE / "base"), str(_HERE / "sm120")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# device selection
# ---------------------------------------------------------------------------
# w4a16_sm120_ops is built for sm_120 only (see w4a16_sm120_ops.py).  This box
# also carries an RTX 4090, so pick the compute-12.x device with the most free
# memory rather than blindly taking device 0 -- that also keeps the test off a
# GPU that another process (e.g. an inference server) is holding.
def pick_sm120_device() -> int:
    override = os.environ.get("W4A16_SM120_DEVICE")
    if override is not None:
        return int(override)
    best, best_free = None, -1
    for i in range(torch.cuda.device_count()):
        if torch.cuda.get_device_capability(i)[0] < 12:
            continue
        free, _total = torch.cuda.mem_get_info(i)
        if free > best_free:
            best, best_free = i, free
    if best is None:
        raise RuntimeError(
            "no compute-12.x (sm_120) device found; w4a16_sm120_ops only builds for "
            "sm_120.  Set W4A16_SM120_DEVICE or TORCH_CUDA_ARCH_LIST to override."
        )
    return best


_DEV_ID = pick_sm120_device()
torch.cuda.set_device(_DEV_ID)

import w4a16_ops        # noqa: E402  (JIT-builds the extension on first import)
import w4a16_sm120_ops  # noqa: E402

DEV = f"cuda:{_DEV_ID}"

# Measured on the RTX 6000D (see w4a16_sm120_kernel_design.md): 448-bit bus at
# 12.48 GHz -> 1398 GB/s spec, 1341 GB/s achieved by a pure streaming read.
DRAM_GBPS = 1341.0

# LLaVA-1.5-7B representative linear shapes: (in_features=K, out_features=N)
LANG_SHAPES = [
    ("q/k/v/o_proj", 4096, 4096),
    ("gate/up_proj", 4096, 11008),
    ("down_proj", 11008, 4096),
]
PREFILL_M = [1, 8, 64, 512, 2048]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def pack_signed_int4(code: torch.Tensor) -> torch.Tensor:
    """Mirror of persistence._pack_signed_int4: 2 signed int4 per uint8 (lo=even, hi=odd)."""
    nib = (code.to(torch.int16) & 0x0F).to(torch.uint8)
    return (nib[..., 0::2] | (nib[..., 1::2] << 4)).contiguous()


def make_weights(K: int, N: int, seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    code = torch.randint(-8, 7, (K, N), generator=g, dtype=torch.int8).to(DEV)
    scale = (torch.rand(K, N // 128, generator=g) + 0.5).to(DEV)
    packed = pack_signed_int4(code)
    return packed, scale, code


def ref_gemm(A: torch.Tensor, code: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    W_rot = code.float() * scale.repeat_interleave(128, dim=1)   # [K, N]
    return A.float() @ W_rot


def rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    return (out.float() - ref).abs().max().item() / (ref.abs().max().item() + 1e-6)


def bench(fn, iters=100, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters  # ms


def gemm_bytes(M: int, K: int, N: int) -> int:
    """Traffic a perfect GEMM must move: weights + activation + output."""
    return K * (N // 2) + K * (N // 128) * 4 + M * K * 2 + M * N * 2


# ---------------------------------------------------------------------------
# Part 1: correctness
# ---------------------------------------------------------------------------
def test_correctness():
    print("=" * 84)
    print("Part 1: 算子计算正确性  (SM120 ops vs torch 参考实现)")
    print("=" * 84)
    print(f"  device: {torch.cuda.get_device_name(_DEV_ID)}  sm_{''.join(map(str, torch.cuda.get_device_capability(_DEV_ID)))}")

    torch.manual_seed(0)
    shapes = [(128, 32, 128), (16, 4096, 1024), (128, 4096, 4096),
              (1, 4096, 4096), (256, 11008, 4096), (128, 1024, 4096)]
    max_rel = 0.0
    for (M, K, N) in shapes:
        A = torch.randn(M, K, device=DEV, dtype=torch.float16)
        packed, scale, code = make_weights(K, N)
        out = w4a16_sm120_ops.w4a16_gemm_sm120(A, packed, scale)
        ref = ref_gemm(A, code, scale)
        rel = rel_err(out, ref)
        max_rel = max(max_rel, rel)
        print(f"  GEMM  M={M:4d} K={K:5d} N={N:5d}: rel={rel:.3e}  [{'OK' if rel < 2e-2 else 'FAIL'}]")
    assert max_rel < 2e-2, f"SM120 GEMM correctness failed, max rel={max_rel:.3e}"

    # GEMV (decode) correctness, single vector and small-M batched
    for (K, N) in [(4096, 4096), (11008, 4096)]:
        x = torch.randn(K, device=DEV, dtype=torch.float16)
        packed, scale, code = make_weights(K, N)
        y = w4a16_sm120_ops.w4a16_gemv_sm120(x, packed, scale)
        ref = x.float() @ (code.float() * scale.repeat_interleave(128, dim=1))
        rel = rel_err(y, ref)
        print(f"  GEMV  K={K:5d} N={N:5d}      : rel={rel:.3e}  [{'OK' if rel < 2e-2 else 'FAIL'}]")
        assert rel < 2e-2, f"SM120 GEMV correctness failed, rel={rel:.3e}"

    for M in (2, 4):
        K, N = 4096, 4096
        x = torch.randn(M, K, device=DEV, dtype=torch.float16)
        packed, scale, code = make_weights(K, N)
        y = w4a16_sm120_ops.w4a16_gemv_sm120(x, packed, scale)
        rel = rel_err(y, ref_gemm(x, code, scale))
        print(f"  GEMV  M={M} K={K:5d} N={N:5d}: rel={rel:.3e}  [{'OK' if rel < 2e-2 else 'FAIL'}]")
        assert rel < 2e-2, f"SM120 batched GEMV correctness failed (M={M}), rel={rel:.3e}"

    # ---- drop-in agreement with the existing op on identical inputs ----
    # Both kernels implement z[m,n] = sum_k A[m,k]*code[k,n]*scale[k,n>>7]; they
    # must agree to fp16 rounding, so a divergence here means one of them is
    # wrong even though each matches the float reference within tolerance.
    print()
    print("  与 w4a16_ops 的交叉一致性 (drop-in 等价性)")
    worst_x = 0.0
    for (M, K, N) in [(128, 4096, 4096), (16, 1024, 512), (1, 4096, 11008)]:
        A = torch.randn(M, K, device=DEV, dtype=torch.float16)
        packed, scale, code = make_weights(K, N, seed=M)
        a = w4a16_ops.w4a16_gemm(A, packed, scale).float()
        b = w4a16_sm120_ops.w4a16_gemm_sm120(A, packed, scale).float()
        rel = (a - b).abs().max().item() / (a.abs().max().item() + 1e-6)
        worst_x = max(worst_x, rel)
        print(f"  xcheck M={M:4d} K={K:5d} N={N:5d}: rel={rel:.3e}  [{'OK' if rel < 5e-3 else 'FAIL'}]")
    assert worst_x < 5e-3, f"SM120 and v1 GEMM disagree, max rel={worst_x:.3e}"

    # ---- the optimized epilogue must be a drop-in for the v1 one ----
    # Same argument as above, and the same sweep shape: the two rotate kernels
    # take identical inputs, so anything past fp16 rounding is a bug.  Note both
    # are compared against each other rather than against a torch reference --
    # the reference path is exercised just below, and this catches the case
    # where the new kernel is self-consistently wrong (e.g. a mis-indexed angle)
    # in a way a float reference at 5e-3 would pass.
    print()
    print("  与 w4a16_ops.inverse_rotate 的交叉一致性")
    worst_r = 0.0
    for (M, N) in [(1, 128), (7, 128), (9, 128), (16, 384), (64, 4096), (128, 11008)]:
        nb = N // 128
        g = torch.Generator(device="cpu").manual_seed(M * 1000 + N)
        signs = (torch.randint(0, 2, (nb, 128), generator=g).float() * 2 - 1).to(DEV)
        theta = (torch.rand(nb, 448, generator=g) * 0.6 - 0.3).to(DEV)
        z = torch.randn(M, N, device=DEV, dtype=torch.float16)
        a = w4a16_ops.inverse_rotate(z, signs, theta)
        b = w4a16_sm120_ops.inverse_rotate_sm120(z, signs, theta)
        rel = rel_err(b, a)
        worst_r = max(worst_r, rel)
        print(f"  xcheck M={M:4d} N={N:6d}: rel={rel:.3e}  [{'OK' if rel < 5e-3 else 'FAIL'}]")
    assert worst_r < 5e-3, f"SM120 and v1 inverse_rotate disagree, max rel={worst_r:.3e}"

    # ---- impulse response: one element in, every coefficient of R^{-1} out ----
    # A single non-zero input means the output is one *column* of R^{-1}, so a
    # wrong pair partner or a wrong angle index anywhere in the 14-stage
    # butterfly shows up as a large absolute error rather than as a plausible
    # number that a max-relative-to-peak metric averages away.
    print("  impulse (delta at each of 128 columns)")
    nb = 1
    gg = torch.Generator(device="cpu").manual_seed(0)
    signs = (torch.randint(0, 2, (nb, 128), generator=gg).float() * 2 - 1).to(DEV)
    theta = (torch.rand(nb, 448, generator=gg) * 0.6 - 0.3).to(DEV)
    worst_i, bad = 0.0, 0
    for c in range(128):
        z = torch.zeros(1, 128, device=DEV, dtype=torch.float16)
        z[0, c] = 1.0
        a = w4a16_ops.inverse_rotate(z, signs, theta)
        b = w4a16_sm120_ops.inverse_rotate_sm120(z, signs, theta)
        d = (a.float() - b.float()).abs().max().item()
        worst_i = max(worst_i, d)
        bad += d > 1e-3
    print(f"  impulse 128 columns: {bad} bad, worst abs diff={worst_i:.3e}  "
          f"[{'OK' if bad == 0 else 'FAIL'}]")
    assert bad == 0, f"impulse response mismatch on {bad}/128 columns"

    # ---- end-to-end: new GEMM feeding the *unchanged* inverse_rotate ----
    from ops.hadamard import BlockHadamardTransform
    from ops.givens import BlockGivensRotation
    from model.wrappers import CompositeBlockRotation

    print()
    print("  与逆旋转 epilogue 的端到端组合 (new GEMM -> 逆旋转 epilogue)")
    torch.manual_seed(1)
    max_rot = 0.0
    for (M, N) in [(4, 1024), (1, 4096), (8, 4096)]:
        nb = N // 128
        had = BlockHadamardTransform(128, nb).to(DEV)
        giv = BlockGivensRotation(128, nb).to(DEV)
        with torch.no_grad():
            giv.theta.uniform_(-0.3, 0.3)
        rot = CompositeBlockRotation(had, giv, order="hadamard_givens").to(DEV)

        z = torch.randn(M, N, device=DEV, dtype=torch.float16)
        y_ref = rot.inverse(z.view(M, nb, 128)).reshape(M, N)
        # both rotate implementations face the same reference, so a failure names
        # which one is wrong instead of just "the epilogue differs"
        for tag, fn in (("v1   ", w4a16_ops.inverse_rotate),
                        ("sm120", w4a16_sm120_ops.inverse_rotate_sm120)):
            y_k = fn(z, had.signs.detach().float(), giv.theta.detach().float())
            rel = (y_k.float() - y_ref).abs().max().item() / (y_ref.abs().max().item() + 1e-6)
            max_rot = max(max_rot, rel)
            print(f"  ROT {tag} M={M:4d} N={N:5d}: rel={rel:.3e}  "
                  f"[{'OK' if rel < 5e-3 else 'FAIL'}]")
    assert max_rot < 5e-3, f"inverse_rotate failed, max rel={max_rot:.3e}"

    # the SM120 GEMM's own output must round-trip through that epilogue.  Both
    # dispatches of the GEMM are covered: M=64 takes the tensor-core path and
    # M in {1,4} take the streaming path, which was previously verified only
    # against the float reference and never through the rotation.
    print()
    K, N = 4096, 4096
    packed, scale, code = make_weights(K, N)
    nb = N // 128
    had = BlockHadamardTransform(128, nb).to(DEV)
    giv = BlockGivensRotation(128, nb).to(DEV)
    with torch.no_grad():
        giv.theta.uniform_(-0.3, 0.3)
    rot = CompositeBlockRotation(had, giv, order="hadamard_givens").to(DEV)
    signs, theta = had.signs.detach().float(), giv.theta.detach().float()
    max_e2e = 0.0
    for M in (1, 4, 64):
        A = torch.randn(M, K, device=DEV, dtype=torch.float16)
        # the reference applies the *same* rotation to the reference z, so this
        # isolates the GEMM; end-to-end error is bounded by the GEMM's own error.
        z_ref = ref_gemm(A, code, scale).half()
        y_ref = rot.inverse(z_ref.view(M, nb, 128)).reshape(M, N)
        z = w4a16_sm120_ops.w4a16_gemm_sm120(A, packed, scale)
        for tag, fn in (("v1   ", w4a16_ops.inverse_rotate),
                        ("sm120", w4a16_sm120_ops.inverse_rotate_sm120)):
            y_k = fn(z, signs, theta)
            rel = rel_err(y_k, y_ref)
            max_e2e = max(max_e2e, rel)
            print(f"  E2E {tag} M={M:4d} K={K:5d} N={N:5d}: rel={rel:.3e}  "
                  f"[{'OK' if rel < 5e-2 else 'FAIL'}]")
    assert max_e2e < 5e-2, f"end-to-end SM120 GEMM + rotate failed, rel={max_e2e:.3e}"

    print(f"\n  -> correctness PASSED (GEMM rel<=%.1e, rotate rel<=%.1e, "
          f"E2E rel<=%.1e)\n" % (max_rel, max_rot, max_e2e))


# ---------------------------------------------------------------------------
# Part 2: speed (SM120 int4 op vs fp16 cuBLAS, with v1 for reference)
# roof_us：理论带宽跑满，用时多少ms
# TFLOP/s：GPU 算力的计算公式，每秒多少万亿次浮点运算
# % DRAM：带宽利用率，接近 100% → 带宽就是那堵墙，优化只能从"少搬字节"下手；远低于 100% → 带宽还有余量，问题在别的资源上
# ---------------------------------------------------------------------------
def test_speed():
    print("=" * 84)
    print("Part 2: 推理速度对比 (SM120 int4 op vs fp16 cuBLAS, 参照 v1)")
    print("=" * 84)

    # ---- decode (M=1): int4 GEMV vs fp16 cuBLAS ----
    print("  [decode, M=1]  int4 GEMV vs fp16 cuBLAS")
    print(f"  {'shape (K,N)':<20} {'fp16 cuBLAS':>12} {'v1 gemv':>10} {'SM120 gemv':>12} "
          f"{'vs v1':>7} {'vs fp16':>8} {'% DRAM':>8}")
    print("  " + "-" * 84)
    for (K, N) in [(4096, 4096), (4096, 11008), (11008, 4096), (1024, 4096)]:
        x = torch.randn(1, K, device=DEV, dtype=torch.float16)
        packed, scale, code = make_weights(K, N)
        W_fp16 = (code.float() * scale.repeat_interleave(128, dim=1)).half()
        t_fp16 = bench(lambda: x @ W_fp16, 1000)
        t_v1 = bench(lambda: w4a16_ops.w4a16_gemv(x[0], packed, scale), 1000)
        t_new = bench(lambda: w4a16_sm120_ops.w4a16_gemv_sm120(x[0], packed, scale), 1000)
        roof_us = (packed.numel() + scale.numel() * 4 + K * 2 + N * 2) / (DRAM_GBPS * 1e6)
        print(f"  {'(%d,%d)' % (K, N):<20} {t_fp16:>10.3f}ms {t_v1:>9.3f}ms {t_new:>11.3f}ms "
              f"{t_v1 / t_new:>6.2f}x {t_fp16 / t_new:>7.2f}x {roof_us / t_new * 100:>7.1f}%")

    # ---- prefill (M>=8): int4 GEMM vs fp16 cuBLAS ----
    print("\n  [prefill]  int4 GEMM vs fp16 cuBLAS (K=N=4096)")
    print(f"  {'M':>6} {'fp16 cuBLAS':>12} {'v1 gemm':>10} {'SM120 gemm':>12} {'vs v1':>7} "
          f"{'vs fp16':>8} {'TFLOP/s':>9} {'% DRAM':>8}")
    print("  " + "-" * 84)
    K = N = 4096
    packed, scale, code = make_weights(K, N)
    W_fp16 = (code.float() * scale.repeat_interleave(128, dim=1)).half()
    for M in PREFILL_M + [16, 128, 1024, 4096]:
        A = torch.randn(M, K, device=DEV, dtype=torch.float16)
        t_fp16 = bench(lambda: A @ W_fp16, 200)
        t_v1 = bench(lambda: w4a16_ops.w4a16_gemm(A, packed, scale), 200)
        t_new = bench(lambda: w4a16_sm120_ops.w4a16_gemm_sm120(A, packed, scale), 200)
        tf = 2 * M * K * N / (t_new * 1e-3) / 1e12
        roof_us = gemm_bytes(M, K, N) / (DRAM_GBPS * 1e6)
        print(f"  {M:>6} {t_fp16:>11.3f}ms {t_v1:>9.3f}ms {t_new:>11.3f}ms {t_v1 / t_new:>6.2f}x "
              f"{t_fp16 / t_new:>7.2f}x {tf:>8.1f} {roof_us / t_new * 100:>7.1f}%")

    # ---- inverse rotation epilogue ----
    # v1's epilogue is priced the same way as the GEMMs above: against the same
    # work done by the original kernel, against the DRAM roofline for its
    # traffic, and as a fraction of the GEMM it is attached to (it runs once per
    # linear layer, so at M=1 it is the *larger* half of the layer's cost).
    print("\n  [epilogue]  逆旋转 R^-1 (Givens^-1 -> Hadamard^-1)  vs 原有实现")
    print(f"  {'shape':<16} {'v1 (ms)':>9} {'sm120 (ms)':>11} {'speedup':>8} "
          f"{'roofline us':>11} {'% DRAM':>7} {'GB/s':>7} {'+GEMM':>7}")
    print("  " + "-" * 84)
    # (M, N) of the epilogue tensor; K is the GEMM's reduction dim and is
    # irrelevant to the epilogue, so any K works for the "+GEMM" comparison as
    # long as the GEMM's *output* is [M, N] -- i.e. the shape a real layer has.
    for (M, N, Ki) in [(1, 4096, 4096), (8, 4096, 4096), (512, 4096, 4096),
                       (4096, 4096, 4096), (4096, 11008, 4096), (1024, 512, 4096)]:
        nb = N // 128
        gg = torch.Generator(device="cpu").manual_seed(0)
        signs = (torch.randint(0, 2, (nb, 128), generator=gg).float() * 2 - 1).to(DEV)
        theta = (torch.rand(nb, 448, generator=gg) * 0.6 - 0.3).to(DEV)
        z = torch.randn(M, N, device=DEV, dtype=torch.float16)
        t1 = bench(lambda: w4a16_ops.inverse_rotate(z, signs, theta), 200)
        t2 = bench(lambda: w4a16_sm120_ops.inverse_rotate_sm120(z, signs, theta), 200)
        rot_bytes = M * N * 2 * 2                      # read z, write y
        roof_us = rot_bytes / (DRAM_GBPS * 1e6)        # ms; see design note appendix B
        # the GEMM whose output this epilogue would consume, at the same (M, N)
        gw, gs, _ = make_weights(Ki, N)
        A = torch.randn(M, Ki, device=DEV, dtype=torch.float16)
        t_gemm = bench(lambda: w4a16_sm120_ops.w4a16_gemm_sm120(A, gw, gs), 100)
        print(f"  {'rot (%d,%d)' % (M, N):<16} {t1:>9.4f} {t2:>11.4f} {t1 / t2:>7.2f}x "
              f"{roof_us * 1000:>11.2f} {roof_us / t2 * 100:>6.1f}% "
              f"{rot_bytes / (t2 * 1e-3) / 1e9:>7.0f} {t2 / (t2 + t_gemm) * 100:>6.1f}%")

    # where the v1 epilogue's time goes: its own kernel vs the two elementwise
    # kernels the python wrapper launches to build theta.cos()/theta.sin().
    # The trig is a fixed cost independent of M, so at M=1 it is most of the op.
    nb = 32
    gg = torch.Generator(device="cpu").manual_seed(0)
    signs = (torch.randint(0, 2, (nb, 128), generator=gg).float() * 2 - 1).to(DEV)
    theta = (torch.rand(nb, 448, generator=gg) * 0.6 - 0.3).to(DEV)
    z1 = torch.randn(1, 4096, device=DEV, dtype=torch.float16)
    t_trig = bench(lambda: (theta.cos(), -theta.sin()), 500)
    t_v1_1 = bench(lambda: w4a16_ops.inverse_rotate(z1, signs, theta), 500)
    t_new_1 = bench(lambda: w4a16_sm120_ops.inverse_rotate_sm120(z1, signs, theta), 500)
    print(f"  v1 epilogue at M=1: {t_v1_1 * 1000:6.1f}us total, of which "
          f"theta.cos()+(-theta.sin()) is {t_trig * 1000:.1f}us "
          f"({t_trig / t_v1_1 * 100:.0f}%, a fixed cost paid at every M); "
          f"sm120 (trig fused into the kernel): {t_new_1 * 1000:.1f}us")

    # ---- representative LLaVA shapes ----
    print("\n  代表性 LLaVA-1.5-7B 形状")
    print(f"  {'shape':<28} {'fp16 cuBLAS':>12} {'v1 gemm':>10} {'SM120 gemm':>12} "
          f"{'vs v1':>7} {'vs fp16':>8}")
    print("  " + "-" * 84)
    for (name, K, N) in LANG_SHAPES:
        packed, scale, code = make_weights(K, N)
        W_fp16 = (code.float() * scale.repeat_interleave(128, dim=1)).half()
        for M in (1, 512):
            if M == 1:
                x = torch.randn(1, K, device=DEV, dtype=torch.float16)
                t_fp16 = bench(lambda: x @ W_fp16, 500)
                t_v1 = bench(lambda: w4a16_ops.w4a16_gemv(x[0], packed, scale), 500)
                t_new = bench(lambda: w4a16_sm120_ops.w4a16_gemv_sm120(x[0], packed, scale), 500)
            else:
                A = torch.randn(M, K, device=DEV, dtype=torch.float16)
                t_fp16 = bench(lambda: A @ W_fp16, 100)
                t_v1 = bench(lambda: w4a16_ops.w4a16_gemm(A, packed, scale), 100)
                t_new = bench(lambda: w4a16_sm120_ops.w4a16_gemm_sm120(A, packed, scale), 100)
            tag = f"{name} M={M}"
            print(f"  {tag:<28} {t_fp16:>11.3f}ms {t_v1:>9.3f}ms {t_new:>11.3f}ms "
                  f"{t_v1 / t_new:>6.2f}x {t_fp16 / t_new:>7.2f}x")
    print()


# ---------------------------------------------------------------------------
# Part 3: memory (int4 vs fp16 weight storage)
# ---------------------------------------------------------------------------
def test_memory():
    print("=" * 84)
    print("Part 3: 权重显存占用 (int4 vs fp16)")
    print("=" * 84)

    # per-element bytes
    packed_bpe = 0.5                    # int4: 0.5 B/elem
    scale_bpe = 4.0 / 128.0             # fp32 scale per (k, 128-block): 4/128 B/elem
    fp16_bpe = 2.0                      # fp16: 2 B/elem
    print(f"  每元素: int4 {packed_bpe:.3f} B + scale {scale_bpe:.4f} B = "
          f"{packed_bpe + scale_bpe:.4f} B  vs  fp16 {fp16_bpe} B")
    print(f"  压缩比: {fp16_bpe / (packed_bpe + scale_bpe):.2f}x\n")

    # model-level: sum the real checkpoint's packed int4 weights + scales
    art_path = (REPO_ROOT / "model_saved/llava_7b_surequant_w4a16"
                / "best_quantized_model" / "surequant_int4_weights.pt")
    if art_path.exists():
        art = torch.load(art_path, map_location="cpu", weights_only=True)
        tot_packed = sum(s["packed_weight"].numel() for s in art["layers"].values())
        tot_scale = sum(s["scale"].numel() * 4 for s in art["layers"].values())
        tot_elems = 2 * tot_packed                       # 2 int4 per byte
        fp16_bytes = tot_elems * 2
        int4_bytes = tot_packed + tot_scale              # packed bytes + fp32 scale bytes
        print(f"  量化层数: {len(art['layers'])}")
        print(f"  权重总元素: {tot_elems/1e9:.3f} B")
        print(f"  int4 权重(含 scale): {int4_bytes/1e9:.3f} GB")
        print(f"  fp16 权重:           {fp16_bytes/1e9:.3f} GB")
        print(f"  -> 显存节省: {fp16_bytes - int4_bytes:.0f} B = {(fp16_bytes - int4_bytes)/1e9:.2f} GB "
              f"({fp16_bytes / int4_bytes:.2f}x)\n")
    else:
        print(f"  (skipped: {art_path} not found)\n")


# ---------------------------------------------------------------------------
def main():
    test_correctness()
    test_speed()
    test_memory()
    print("done.")


if __name__ == "__main__":
    main()
