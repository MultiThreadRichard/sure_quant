"""Asymmetric int4 weight quantisation (per-block zero point) for the integer W4A4 v2 path."""

from __future__ import annotations

import pytest
import torch

from component import w4a4_int_ref as ref
from component.calibrate import CalibrationSettings, _cpu_state
from component.grid import Trial
from component.rotation import kernel_rotation_params, make_quantizer
from component.w4a4_calibrate import ActFit, Choice, _fake_quant_asym_ste, _fit_output, _output_terms, export_layer
from component.w4a4_int_linear import W4A4IntLinear

K = 256
N = 64


def _rotation(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    signs = torch.randint(0, 2, (K // 128, 128)).float() * 2 - 1
    theta = torch.randn(K // 128, 448) * 0.3
    return signs, theta


def _trial() -> Trial:
    return Trial(index=0, calibration_steps=60, calibration_lr=0.01, clip_ratio=0.9,
                 lambda_rec=1.0, lambda_dk=0.8, lambda_bal=0.0, lambda_range=0.01)


def test_asym_codes_stay_in_int4_range_and_reconstruct_within_half_step():
    signs, theta = _rotation(0)
    torch.manual_seed(0)
    w = torch.randn(N, K) * 0.05
    q, s, zw = ref.quantize_weight_asym(w, signs, theta, clip=1.0)
    assert q.dtype == torch.int8 and zw.dtype == torch.int8
    assert int(q.min()) >= ref.QMIN and int(q.max()) <= ref.QMAX
    assert int(zw.min()) >= ref.QMIN and int(zw.max()) <= ref.QMAX
    z = ref.rotate(w, signs, theta)
    recon = ref.dequantize_weight(q, s, zw).reshape(N, K // 128, 128)
    assert bool(((z.double() - recon).abs() <= 0.52 * s.double()[..., None]).all())


def test_asym_fake_quant_matches_reference_quantiser():
    signs, theta = _rotation(1)
    torch.manual_seed(1)
    w = torch.randn(N, K) * 0.05
    q, s, zw = ref.quantize_weight_asym(w, signs, theta, clip=0.9)
    expected = ref.dequantize_weight(q, s, zw).reshape(N, K // 128, 128).float()
    got = _fake_quant_asym_ste(ref.rotate(w, signs, theta), 0.9)
    assert torch.allclose(got, expected, atol=1e-6)


def test_asym_fake_quant_passes_gradient_on_interior_codes():
    torch.manual_seed(2)
    z = torch.randn(4, 2, 128, requires_grad=True)
    _fake_quant_asym_ste(z, 1.0).sum().backward()
    assert torch.isfinite(z.grad).all()
    assert float((z.grad == 1).float().mean()) > 0.9


def test_zero_point_gemm_matches_dequantised_matmul():
    signs, theta = _rotation(3)
    torch.manual_seed(3)
    x = torch.randn(20, K)
    w = torch.randn(N, K) * 0.05
    qa, sa, _ = ref.act_reference(x, signs, theta, clip=0.9)
    qw, sw, zw = ref.quantize_weight_asym(w, signs, theta, clip=0.9)
    integer = ref.reference_gemm(qa, sa, qw, sw, zw)
    dense = ref.dequant_matmul(qa, sa, qw, sw, zw)
    assert torch.allclose(integer, dense, rtol=1e-10, atol=1e-10)


def test_output_fit_with_asym_weight_reduces_output_loss_below_identity_rotation():
    torch.manual_seed(4)
    settings = CalibrationSettings(grid={}, device="cpu")
    act_init = make_quantizer(K, settings.quantizer_spec(1.0)).state_dict()
    x = torch.randn(300, K) * torch.linspace(0.2, 2.0, K)
    w = torch.randn(N, K) * 0.05
    trial = _trial()
    fit = _fit_output(K, trial, act_init, x[60:], x[:60], w, settings, train_weight_clip=0.85,
                      weight_quant="asym")

    y_train = x[60:] @ w.T
    energy = float(y_train.square().mean())
    identity = torch.zeros(K // 128, 448)
    signs_init = act_init["rotation.hadamard.signs"].float()
    before, _ = _output_terms(x[60:], w, y_train, energy, signs_init, identity, trial.clip_ratio, 0.85, "asym")
    after, _ = _output_terms(x[60:], w, y_train, energy, fit.signs, fit.theta, trial.clip_ratio, 0.85, "asym")
    assert float(after) < float(before)


@pytest.mark.parametrize("lead", [(2, 5), (1, 1)])
def test_asym_linear_matches_reference_with_zero_point_on_gpu(gpu, lead):
    kg, ng = 1024, 512
    device = torch.device(gpu)
    torch.manual_seed(6)
    settings = CalibrationSettings(grid={})
    quantizer = make_quantizer(kg, settings.quantizer_spec(0.9))
    with torch.no_grad():
        quantizer.rotation.givens.theta.normal_(0.0, 0.5)
    signs, theta = kernel_rotation_params(quantizer)
    fit = ActFit(trial=_trial(), signs=signs, theta=theta, state=_cpu_state(quantizer), recon_mse=0.0)
    weight = torch.randn(ng, kg) * 0.02
    bias = torch.randn(ng) * 0.1
    layer = export_layer(weight, Choice(fit=fit, weight_clip=0.9, output_rel_mse=0.0), gpu, weight_quant="asym")
    assert "weight_zero" in layer
    module = W4A4IntLinear(layer, bias.half(), device=device).eval()

    x = (torch.randn(*lead, kg) * 0.5).half().to(device)
    y = module(x)
    assert y.shape == (*lead, ng) and y.dtype == torch.float16

    flat = x.reshape(-1, kg).float()
    qa, sa, _ = ref.act_reference(flat, fit.signs.to(device), fit.theta.to(device), clip=layer["act_clip"])
    qw, sw, zw = ref.quantize_weight_asym(weight.to(device), fit.signs.to(device), fit.theta.to(device),
                                          clip=layer["weight_clip"])
    y_ref = ref.reference_gemm(qa, sa, qw, sw, zw) + bias.to(device).double()
    rel = float((y.reshape(-1, ng).double() - y_ref).abs().max() / y_ref.abs().max())
    assert rel < 2e-3
