"""End-to-end checks of the SM120 W4A16 / W4A4-float linear kernels that use split-K.

Covers, for the production entry points in component/cuda_ext.py:
  1. correctness against an fp64 reference (W dequantised exactly as the kernel defines it);
  2. run-to-run determinism (bitwise);
  3. row invariance: a row's output bits do not depend on how many other rows are in the call;
  4. the W4A4 fused GEMV equals act_rotate_quant + w4a16_gemv bit for bit (claimed in the .cu header).

Item 3 is the long-sequence question. Changing M changes the kernel path (GEMV / streaming / tensor
core) and, for the tensor-core path, the split_k factor, so the prints below report how many output
bits move between sequence lengths. Those cross-M differences are measured, not asserted to be zero.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

PIPELINE_ROOT = Path(__file__).resolve().parents[2]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from component import cuda_ext as ops  # noqa: E402

K = 4096
GROUP = 128
CLIP = 1.0
QMAX = 7


@pytest.fixture(scope="module", autouse=True)
def _device(gpu):
    torch.cuda.set_device(gpu)


def make_weight(device: str, n: int, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    packed = torch.randint(0, 256, (K, n // 2), dtype=torch.uint8, generator=g).to(device)
    scale = (torch.rand(K, n // GROUP, generator=g) * 0.02 + 0.005).to(device)
    return packed, scale


def dequant_fp64(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    lo = (packed & 0xF).long()
    hi = (packed >> 4).long()
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = torch.where(hi >= 8, hi - 16, hi)
    w = torch.empty(packed.shape[0], packed.shape[1] * 2, dtype=torch.float64, device=packed.device)
    w[:, 0::2] = lo
    w[:, 1::2] = hi
    return w * scale.double().repeat_interleave(GROUP, dim=1)


def make_rotation(device: str, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    signs = (torch.randint(0, 2, (K // GROUP, GROUP), generator=g).float() * 2 - 1).to(device)
    theta = (torch.rand(K // GROUP, 448, generator=g) * 2 - 1) * math.pi
    ang = torch.stack((theta.cos(), theta.sin()), dim=-1).float().contiguous().to(device)
    return signs, ang


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def max_rel_err(y: torch.Tensor, ref: torch.Tensor) -> float:
    return ((y.double() - ref).abs().max() / ref.abs().max()).item()


def mirror_split_k(m: int, n: int) -> int:
    """Split factor the tensor-core path picks (mirrors choose_tile in w4a16_sm120_ops_opt2.cu)."""
    bm = 128 if m > 64 else 64 if m > 32 else 32 if m > 16 else 16
    nb = -(-m // bm) * (n // 128)
    if nb >= 156:
        return 1
    return min(-(-156 // nb), max(1, (K // 64) // 4))


# ---------------------------------------------------------------- W4A16 correctness and determinism
W4A16_CASES = [
    (m, n)
    for n in (1024, 4096, 11008)
    for m in (1, 2, 3, 4, 5, 8, 9, 16, 64, 512, 600)
]


@pytest.mark.parametrize("m,n", W4A16_CASES, ids=[f"M{m}-N{n}" for m, n in W4A16_CASES])
def test_w4a16_matches_fp64_reference_and_is_deterministic(gpu, m, n):
    packed, scale = make_weight(gpu, n, seed=m * 31 + n)
    x = torch.randn(m, K, device=gpu, dtype=torch.float16)
    ref = x.double() @ dequant_fp64(packed, scale)

    first = ops.w4a16_matmul(x, packed, scale)
    assert first.shape == (m, n) and first.dtype == torch.float16
    err = max_rel_err(first, ref)
    assert err < 5e-3, f"M={m} N={n}: max error {err:.2e} of max|ref|"
    for _ in range(5):
        assert torch.equal(bits(ops.w4a16_matmul(x, packed, scale)), bits(first))
    print(f"\n[w4a16] M={m:4d} N={n:5d} split_k(tensor-core mirror)={mirror_split_k(m, n) if m > 8 else '-'} "
          f"max_rel_err={err:.2e}")


# ---------------------------------------------------------------- long-sequence behaviour
@pytest.mark.parametrize("n", [1024, 4096, 11008])
def test_w4a16_row_invariant_on_streaming_path(gpu, n):
    """M in [1, 8] all use the streaming kernel with a split that depends only on (N, K)."""
    packed, scale = make_weight(gpu, n, seed=5 + n)
    x = torch.randn(8, K, device=gpu, dtype=torch.float16)
    batched = ops.w4a16_matmul(x, packed, scale)
    for row in range(8):
        single = ops.w4a16_matmul(x[row : row + 1].contiguous(), packed, scale)
        assert torch.equal(bits(single), bits(batched[row : row + 1])), f"row {row} changed with batch size"


@pytest.mark.parametrize("n", [1024, 4096, 11008])
def test_w4a16_long_sequence_rows_across_lengths(gpu, n):
    """Same token rows at different prompt lengths (M=1 decode, M=512, M=600 prefill)."""
    packed, scale = make_weight(gpu, n, seed=77 + n)
    x = torch.randn(600, K, device=gpu, dtype=torch.float16)
    y512 = ops.w4a16_matmul(x[:512].contiguous(), packed, scale)
    y600 = ops.w4a16_matmul(x, packed, scale)[:512]
    y1 = ops.w4a16_matmul(x[:1].contiguous(), packed, scale)
    ref = x[:512].double() @ dequant_fp64(packed, scale)

    d_512_600 = (bits(y512) != bits(y600)).sum().item()
    d_1_512 = (bits(y1) != bits(y512[:1])).sum().item()
    print(
        f"\n[w4a16 long-seq] N={n}: split(M=512)={mirror_split_k(512, n)} split(M=600)={mirror_split_k(600, n)} | "
        f"rows 0..511 bits differing, M=512 vs M=600: {d_512_600}/{512 * n} | "
        f"row 0 bits differing, M=1 vs M=512: {d_1_512}/{n} | "
        f"max_rel_err M=512 {max_rel_err(y512, ref):.2e}, M=600 {max_rel_err(y600, ref):.2e}"
    )
    assert max_rel_err(y512, ref) < 5e-3
    assert max_rel_err(y600, ref) < 5e-3


# ---------------------------------------------------------------- W4A4-float
W4A4_CASES = [(m, n) for n in (1024, 4096, 11008) for m in (1, 2, 3, 4)]


@pytest.mark.parametrize("n", [1024, 4096, 11008])
def test_w4a4_row_invariant_on_gemv_path(gpu, n):
    packed, scale = make_weight(gpu, n, seed=3 + n)
    signs, ang = make_rotation(gpu, seed=17)
    x = torch.randn(4, K, device=gpu, dtype=torch.float16)
    batched = ops.w4a4_gemv(x, signs, ang, packed, scale, CLIP, QMAX)
    for row in range(4):
        single = ops.w4a4_gemv(x[row : row + 1].contiguous(), signs, ang, packed, scale, CLIP, QMAX)
        assert torch.equal(bits(single), bits(batched[row : row + 1])), f"row {row} changed with batch size"


@pytest.mark.parametrize("m,n", W4A4_CASES, ids=[f"M{m}-N{n}" for m, n in W4A4_CASES])
def test_w4a4_fused_gemv_matches_reference_and_unfused_bitwise(gpu, m, n):
    packed, scale = make_weight(gpu, n, seed=901 + n)
    signs, ang = make_rotation(gpu, seed=17)
    x = torch.randn(m, K, device=gpu, dtype=torch.float16)

    fused = ops.w4a4_gemv(x, signs, ang, packed, scale, CLIP, QMAX)
    x_hat = ops.act_rotate_quant(x, signs, ang, CLIP, QMAX)
    unfused = ops.w4a16_gemv(x_hat, packed, scale)
    assert torch.equal(bits(fused), bits(unfused)), "fused W4A4 GEMV differs from act_rotate_quant + w4a16_gemv"

    ref = x_hat.double() @ dequant_fp64(packed, scale)
    err = max_rel_err(fused, ref)
    assert err < 5e-3, f"M={m} N={n}: max error {err:.2e}"
    for _ in range(5):
        assert torch.equal(bits(ops.w4a4_gemv(x, signs, ang, packed, scale, CLIP, QMAX)), bits(fused))
    print(f"\n[w4a4] M={m} N={n} max_rel_err(vs fp64 of x_hat)={err:.2e}")
