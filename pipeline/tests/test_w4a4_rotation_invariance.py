"""Rotation invariance of the v1 fake-quant path and of the integer W4A4 path.

The integer GEMM sums z_a . z_w over K, where z = R x in each 128-wide block. The dot product equals
x . w only when R_a^T R_w = I. The v1 path instead inverse-rotates both operands before the product.
"""

from __future__ import annotations

import torch

from component import w4a4_int_ref as ref
from component.calibrate import CalibrationSettings
from component.rotation import kernel_rotation_params, make_quantizer
from ops.block_ops import blockify

K = 1024
NB = K // 128


def _rotation(seed: int, clip: float = 1.0):
    torch.manual_seed(seed)
    quantizer = make_quantizer(K, CalibrationSettings(grid={}).quantizer_spec(clip))
    with torch.no_grad():
        quantizer.rotation.givens.theta.normal_(0.0, 0.5)
    return quantizer, kernel_rotation_params(quantizer)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach(), b.detach()
    return float((a - b).norm() / b.norm())


def test_block_rotation_is_orthogonal_and_inverse_is_transpose():
    quantizer, (signs, theta) = _rotation(0)
    eye = torch.eye(128, dtype=torch.float64)
    blocks = []
    for j in range(128):
        row = torch.zeros(1, K, dtype=torch.float64)
        row[0, j] = 1.0
        blocks.append(ref.rotate(row, signs.double(), theta.double())[0, 0])
    rot = torch.stack(blocks).double()
    assert torch.allclose(rot @ rot.T, eye, atol=1e-6)


def test_v1_inverse_restores_input_exactly():
    quantizer, _ = _rotation(1)
    x = torch.randn(7, K)
    out = quantizer.rotation.inverse(quantizer.rotation(blockify(x, 128)))
    assert _rel(out.reshape(7, K), x) < 1e-5


def test_independent_rotations_break_integer_product_invariance():
    x = torch.randn(64, K, dtype=torch.float64)
    w = torch.randn(256, K, dtype=torch.float64) * 0.02
    sa, ta = kernel_rotation_params(_rotation(2)[0])
    sw, tw = kernel_rotation_params(_rotation(3)[0])
    za = ref.rotate(x, sa.double(), ta.double()).reshape(64, K)
    zw = ref.rotate(w, sw.double(), tw.double()).reshape(256, K)
    err = _rel(za @ zw.T, x @ w.T)
    print(f"[independent, unquantized] integer-domain product rel err {err:.3e}")
    assert err > 0.5


def test_both_inverses_restore_invariance_but_are_dense():
    quantizer_a, (sa, ta) = _rotation(2)
    quantizer_w, (sw, tw) = _rotation(3)
    x = torch.randn(64, K, dtype=torch.float64)
    w = torch.randn(256, K, dtype=torch.float64) * 0.02
    za = ref.rotate(x, sa.double(), ta.double()).reshape(64, K)
    zw = ref.rotate(w, sw.double(), tw.double()).reshape(256, K)
    xa = quantizer_a.rotation.inverse(za.float().reshape(64, NB, 128).float()).reshape(64, K).double()
    xw = quantizer_w.rotation.inverse(zw.float().reshape(256, NB, 128).float()).reshape(256, K).double()
    err = _rel(xa @ xw.T, x @ w.T)
    print(f"[independent, both inverses in fp32] rel err {err:.3e}")
    assert err < 1e-4


def test_shared_rotation_integer_product_is_invariant():
    x = torch.randn(64, K, dtype=torch.float64)
    w = torch.randn(256, K, dtype=torch.float64) * 0.02
    s, t = kernel_rotation_params(_rotation(4)[0])
    za = ref.rotate(x, s.double(), t.double()).reshape(64, K)
    zw = ref.rotate(w, s.double(), t.double()).reshape(256, K)
    err = _rel(za @ zw.T, x @ w.T)
    print(f"[shared, unquantized] integer-domain product rel err {err:.3e}")
    assert err < 1e-6  # the reference evaluates cos/sin in fp32
