"""Output-aware rotation objective and uniform activation sampling for the integer W4A4 v2 path (CPU)."""

from __future__ import annotations

import torch

from component import w4a4_int_ref as ref
from component.calibrate import CalibrationSettings
from component.data import merge_bottom_k
from component.grid import Trial
from component.rotation import make_quantizer
from component.w4a4_calibrate import _fake_quant_ste, _fit_output, _output_terms

K = 256
N = 64


def _settings() -> CalibrationSettings:
    return CalibrationSettings(grid={}, device="cpu")


def _trial(steps: int = 60, lr: float = 0.01) -> Trial:
    return Trial(index=0, calibration_steps=steps, calibration_lr=lr, clip_ratio=0.9,
                 lambda_rec=1.0, lambda_dk=0.8, lambda_bal=0.0, lambda_range=0.01)


def test_fake_quant_ste_matches_reference_quantiser():
    torch.manual_seed(0)
    z = torch.randn(9, 2, 128)
    q, s = ref.quantize_activation(z, clip=0.85)
    expected = (q.float() * s[..., None])
    got = _fake_quant_ste(z, 0.85, ref.EPS)
    assert torch.allclose(got, expected, atol=1e-6)


def test_fake_quant_ste_passes_gradient_inside_range():
    z = torch.randn(4, 1, 128, requires_grad=True)
    _fake_quant_ste(z, 1.0, ref.EPS).sum().backward()
    assert torch.allclose(z.grad, torch.ones_like(z))


def test_output_loss_matches_reference_integer_gemm_and_reaches_theta():
    torch.manual_seed(1)
    x = torch.randn(40, K)
    w = torch.randn(N, K) * 0.05
    signs = torch.randint(0, 2, (K // 128, 128)).float() * 2 - 1
    theta = (torch.randn(K // 128, 448) * 0.3).requires_grad_(True)
    y_ref = x @ w.T
    energy = float(y_ref.square().mean())

    loss, _ = _output_terms(x, w, y_ref, energy, signs, theta, 0.9, 0.85)
    loss.backward()
    assert theta.grad is not None and float(theta.grad.abs().sum()) > 0

    with torch.no_grad():
        qa, sa, _ = ref.act_reference(x, signs, theta.detach(), clip=0.9)
        qw, sw = ref.quantize_weight(w, signs, theta.detach(), clip=0.85)
        reference = float((ref.dequant_matmul(qa, sa, qw, sw).float() - y_ref).square().mean()) / energy
    assert abs(float(loss.detach()) - reference) < 1e-2 * reference


def test_output_fit_reduces_layer_output_loss_below_identity_rotation():
    torch.manual_seed(2)
    settings = _settings()
    quantizer_spec = settings.quantizer_spec(1.0)
    act_init = make_quantizer(K, quantizer_spec).state_dict()
    x = torch.randn(300, K) * torch.linspace(0.2, 2.0, K)
    w = torch.randn(N, K) * 0.05
    x_val = x[:60]

    trial = _trial()
    fit = _fit_output(K, trial, act_init, x[60:], x_val, w, settings, train_weight_clip=0.85)

    y_train = x[60:] @ w.T
    energy = float(y_train.square().mean())
    identity = torch.zeros(K // 128, 448)
    signs_init = act_init["rotation.hadamard.signs"].float()
    before, _ = _output_terms(x[60:], w, y_train, energy, signs_init, identity, trial.clip_ratio, 0.85)
    after, _ = _output_terms(x[60:], w, y_train, energy, fit.signs, fit.theta, trial.clip_ratio, 0.85)
    assert float(after) < float(before)
    assert fit.theta.shape == (K // 128, 448)


def test_uniform_bottom_k_sampling_spreads_over_all_images():
    generator = torch.Generator().manual_seed(7)
    images, per_image, capacity = 128, 577, 1024
    values = keys = None
    for image in range(images):
        new_values = torch.full((per_image, 1), float(image))
        new_keys = torch.rand(per_image, generator=generator)
        values, keys = merge_bottom_k(values, keys, new_values, new_keys, capacity)
    chosen = torch.unique(values.squeeze(1).long())
    assert len(values) == capacity
    assert len(chosen) >= 120


def test_merge_bottom_k_keeps_smallest_keys_and_respects_capacity():
    values = torch.arange(5).float()[:, None]
    keys = torch.tensor([0.9, 0.1, 0.5, 0.7, 0.3])
    new_values = torch.tensor([[10.0], [11.0]])
    new_keys = torch.tensor([0.2, 0.95])
    out_values, out_keys = merge_bottom_k(values, keys, new_values, new_keys, 3)
    assert len(out_values) == 3
    assert torch.allclose(out_keys.sort().values, torch.tensor([0.1, 0.2, 0.3]))
