from __future__ import annotations

import torch

from component import w4a4_int_ops as ops
from component import w4a4_int_ref as ref
from component.calibrate import CalibrationSettings, _cpu_state
from component.grid import Trial
from component.rotation import kernel_rotation_params, make_quantizer
from component.w4a4_calibrate import LAYOUT, ActFit, Choice, export_layer
from ops.block_ops import blockify

K = 1024
N = 512
M = 16


def _fit(clip: float, seed: int) -> ActFit:
    torch.manual_seed(seed)
    quantizer = make_quantizer(K, CalibrationSettings(grid={}).quantizer_spec(clip))
    with torch.no_grad():
        quantizer.rotation.givens.theta.normal_(0.0, 0.5)
    signs, theta = kernel_rotation_params(quantizer)
    trial = Trial(0, 1, 0.001, clip, 1.0, 1.0, 0.0, 0.01)
    return ActFit(trial=trial, signs=signs, theta=theta, state=_cpu_state(quantizer), recon_mse=0.0)


def test_ref_rotation_matches_sure_quantizer():
    torch.manual_seed(0)
    quantizer = make_quantizer(K, CalibrationSettings(grid={}).quantizer_spec(0.9))
    with torch.no_grad():
        quantizer.rotation.givens.theta.normal_(0.0, 0.5)
    x = torch.randn(9, K)
    signs, theta = kernel_rotation_params(quantizer)
    z_module = quantizer.rotation(blockify(x, 128))
    z_ref = ref.rotate(x, signs, theta).reshape(9, K // 128, 128)
    assert torch.allclose(z_module, z_ref, atol=1e-6)


def test_exported_layer_uses_activation_rotation_and_matches_reference_on_kernel(gpu):
    device = torch.device(gpu)
    torch.manual_seed(1)
    fit = _fit(0.9, 2)
    weight = torch.randn(N, K) * 0.02
    choice = Choice(fit=fit, weight_clip=0.95, output_rel_mse=0.0)
    layer = export_layer(weight, choice, gpu)

    assert set(layer) >= {"packed_weight", "weight_scale", "act_signs", "act_ang", "act_clip", "weight_clip"}
    assert "w_signs" not in layer and "w_theta" not in layer
    assert layer["packed_weight"].shape == (N, K // 2) and layer["packed_weight"].dtype == torch.uint8
    assert layer["weight_scale"].shape == (N, K // 128) and layer["weight_scale"].dtype == torch.float16
    assert layer["act_ang"].shape == (K // 128, 448, 2)
    assert LAYOUT == "k128_int4_v2"

    signs = fit.signs.to(device)
    theta = fit.theta.to(device)
    qw, sw = ref.quantize_weight(weight.to(device), signs, theta, clip=layer["weight_clip"])
    assert torch.equal(ref.unpack_offset_int4(layer["packed_weight"]).to(device), qw)
    assert torch.equal(layer["weight_scale"].to(device), sw)

    x = (torch.randn(M, K) * 0.5).half()
    q, s, ws = ops.act_quant_int4(x.to(device), layer["act_signs"].to(device), layer["act_ang"].to(device),
                                  clip=layer["act_clip"], qmax=7)
    y = ops.w4a4_matmul(q, s, ws, layer["packed_weight"].to(device), layer["weight_scale"].to(device)).double()
    qa, sa, _ = ref.act_reference(x.float().to(device), signs, theta, clip=layer["act_clip"])
    y_ref = ref.reference_gemm(qa, sa, qw, sw)
    kernel_rel = float((y - y_ref).abs().max() / y_ref.abs().max())
    assert kernel_rel < 2e-3

    y_float = x.double().to(device) @ weight.double().to(device).T
    quant_rel = float((y - y_float).norm() / y_float.norm())
    print(f"shared rotation, W4A4 kernel vs fp64 linear: rel {quant_rel:.3e}; kernel vs reference {kernel_rel:.3e}")
    assert quant_rel < 0.25
