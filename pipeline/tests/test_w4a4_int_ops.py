from __future__ import annotations

import pytest
import torch

from component import w4a4_int_ops as ops
from component import w4a4_int_ref as ref


def _rotation(nb: int, device, seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = (torch.randint(0, 2, (nb, 128), generator=gen) * 2 - 1).float().to(device)
    theta = (torch.randn(nb, 448, generator=gen) * 0.5).float().to(device)
    return signs, theta


def test_offset_packing_and_integer_identities():
    torch.manual_seed(0)
    q = torch.randint(-8, 8, (16, 256), dtype=torch.int8)
    assert torch.equal(ref.unpack_offset_int4(ref.pack_offset_int4(q)), q)

    a = torch.randint(-8, 8, (4, 256), dtype=torch.int8).long()
    qw = q.long()
    u = qw + 8
    lhs = a @ u.T - 8 * a.sum(-1, keepdim=True)
    rhs = a @ qw.T
    assert torch.equal(lhs, rhs)

    qa8 = a.to(torch.int8)
    assert torch.equal(ref.window_sums(qa8).long(), a.reshape(4, 8, 32).sum(-1))

    sa = torch.rand(4, 2) + 0.5
    sw = torch.rand(16, 2).half().float() + 0.5
    assert torch.allclose(
        ref.reference_gemm(qa8, sa, q, sw),
        ref.dequant_matmul(qa8, sa, q, sw),
        rtol=1e-12,
        atol=1e-9,
    )


@pytest.mark.parametrize("M,K", [(5, 1024), (37, 4096)])
def test_act_quant_int4_matches_reference(gpu, M, K):
    torch.manual_seed(1)
    device = torch.device(gpu)
    nb = K // 128
    signs, theta = _rotation(nb, device, seed=2)
    ang = ops.theta_to_ang(theta)
    x = (torch.randn(M, K, device=device) * 0.5).half()

    q, s, ws = ops.act_quant_int4(x, signs, ang, clip=1.0, qmax=7)
    q_ref, s_ref, _ = ref.act_reference(x.float(), signs, theta, clip=1.0)

    assert q.dtype == torch.int8 and s.dtype == torch.float32 and ws.dtype == torch.int16
    assert int(q.min()) >= -8 and int(q.max()) <= 7
    assert torch.equal(ws.int(), ref.window_sums(q))
    assert torch.allclose(s, s_ref, rtol=1e-4, atol=1e-8)
    diff = (q.int() - q_ref.int()).abs()
    mismatch = (diff > 0).float().mean().item()
    print(f"[act M={M} K={K}] code mismatch fraction {mismatch:.2e}, max |diff| {int(diff.max())}")
    assert mismatch < 1e-3 and int(diff.max()) <= 1


@pytest.mark.parametrize("N,K", [(512, 1024), (4096, 4096), (11008, 4096), (4096, 11008)])
def test_gemv_matches_oracle(gpu, N, K):
    device = torch.device(gpu)
    nb = K // 128
    torch.manual_seed(3)
    x = (torch.randn(8, K, device=device) * 0.5).half()
    signs_a, theta_a = _rotation(nb, device, seed=4)
    signs_w, theta_w = _rotation(nb, device, seed=5)
    w = torch.randn(N, K, device=device) * 0.02
    qw, sw = ref.quantize_weight(w, signs_w, theta_w)
    packed = ref.pack_offset_int4(qw)
    scale = sw.contiguous()
    assert torch.equal(ref.unpack_offset_int4(packed), qw)

    worst = 0.0
    for M in (1, 2, 4, 8):
        xm = x[:M].contiguous()
        q, s, _ = ops.act_quant_int4(xm, signs_a, ops.theta_to_ang(theta_a))
        y = ops.w4a4_gemv(q, s, packed, scale)
        ref_y = ref.reference_gemm(q, s, qw, sw)
        rel = ((y.double() - ref_y).abs().max() / ref_y.abs().max()).item()
        worst = max(worst, rel)
        print(f"[gemv N={N} K={K} M={M}] max rel err vs fp64 oracle {rel:.2e}")
        assert rel < 2e-3
    print(f"[gemv N={N} K={K}] worst rel err {worst:.2e}")


@pytest.mark.parametrize("N,K", [(4096, 4096), (11008, 4096), (4096, 11008)])
@pytest.mark.parametrize("M", [1, 9, 64, 200])
def test_gemm_matches_oracle(gpu, N, K, M):
    device = torch.device(gpu)
    nb = K // 128
    torch.manual_seed(6)
    x = (torch.randn(M, K, device=device) * 0.5).half()
    signs_a, theta_a = _rotation(nb, device, seed=7)
    signs_w, theta_w = _rotation(nb, device, seed=8)
    w = torch.randn(N, K, device=device) * 0.02
    qw, sw = ref.quantize_weight(w, signs_w, theta_w)
    packed = ref.pack_offset_int4(qw)

    q, s, ws = ops.act_quant_int4(x, signs_a, ops.theta_to_ang(theta_a))
    y = ops.w4a4_gemm(q, s, ws, packed, sw.contiguous())
    ref_y = ref.reference_gemm(q, s, qw, sw)
    rel = ((y.double() - ref_y).abs().max() / ref_y.abs().max()).item()
    print(f"[gemm N={N} K={K} M={M}] max rel err vs fp64 oracle {rel:.2e}")
    assert rel < 2e-3


@pytest.mark.parametrize("N,K", [(512, 1024), (4096, 4096)])
@pytest.mark.parametrize("M", [1, 8, 64])
def test_zero_point_kernels_match_oracle(gpu, N, K, M):
    device = torch.device(gpu)
    nb = K // 128
    torch.manual_seed(9)
    x = (torch.randn(M, K, device=device) * 0.5).half()
    signs_a, theta_a = _rotation(nb, device, seed=10)
    signs_w, theta_w = _rotation(nb, device, seed=11)
    w = torch.randn(N, K, device=device) * 0.02
    qw, sw, zw = ref.quantize_weight_asym(w, signs_w, theta_w, clip=1.0)
    packed = ref.pack_offset_int4(qw)
    zero = zw.to(torch.int8).contiguous()

    q, s, ws = ops.act_quant_int4(x, signs_a, ops.theta_to_ang(theta_a))
    y = ops.w4a4_matmul(q, s, ws, packed, sw.contiguous(), zero)
    ref_y = ref.reference_gemm(q, s, qw, sw, zw)
    rel = ((y.double() - ref_y).abs().max() / ref_y.abs().max()).item()
    print(f"[zero-point N={N} K={K} M={M}] max rel err vs fp64 oracle {rel:.2e}")
    assert rel < 2e-3

