from __future__ import annotations

import torch

from component import w4a4_int_ref as ref
from component.calibrate import CalibrationSettings, _cpu_state
from component.grid import Trial
from component.rotation import kernel_rotation_params, make_quantizer
from component.w4a4_calibrate import ActFit, Choice, export_layer
from component.w4a4_int_linear import W4A4IntLinear

K = 1024
N = 512


def _fit(clip: float, seed: int) -> ActFit:
    torch.manual_seed(seed)
    quantizer = make_quantizer(K, CalibrationSettings(grid={}).quantizer_spec(clip))
    with torch.no_grad():
        quantizer.rotation.givens.theta.normal_(0.0, 0.5)
    signs, theta = kernel_rotation_params(quantizer)
    trial = Trial(0, 1, 0.001, clip, 1.0, 1.0, 0.0, 0.01)
    return ActFit(trial=trial, signs=signs, theta=theta, state=_cpu_state(quantizer), recon_mse=0.0)


def test_module_forward_matches_reference_with_bias_on_3d_input(gpu):
    device = torch.device(gpu)
    torch.manual_seed(3)
    fit = _fit(0.9, 5)
    weight = torch.randn(N, K) * 0.02
    bias = torch.randn(N) * 0.1
    layer = export_layer(weight, Choice(fit=fit, weight_clip=0.9, output_rel_mse=0.0), gpu)
    module = W4A4IntLinear(layer, bias.half(), device=device).eval()

    x = (torch.randn(2, 5, K) * 0.5).half().to(device)
    y = module(x)
    assert y.shape == (2, 5, N) and y.dtype == torch.float16

    flat = x.reshape(-1, K).float()
    qa, sa, _ = ref.act_reference(flat, fit.signs.to(device), fit.theta.to(device), clip=layer["act_clip"])
    qw, sw = ref.quantize_weight(weight.to(device), fit.signs.to(device), fit.theta.to(device),
                                 clip=layer["weight_clip"])
    y_ref = ref.reference_gemm(qa, sa, qw, sw) + bias.to(device).double()
    rel = float((y.reshape(-1, N).double() - y_ref).abs().max() / y_ref.abs().max())
    assert rel < 2e-3
