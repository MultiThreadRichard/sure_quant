"""Calibration for the W8A8 / W4A4 low-bit path: the W4A4 v2 search with the element quantizer swapped.

Structure follows component/w4a4_calibrate.py (run_calibration_k, search_layer, _fit_output, _output_rel_mse):
per layer, fit the shared K-rotation theta on the layer output error (lambda_rec, DKoleo, balance and range
regularisers), try every fit with each weight clip, re-fit the best trial at each activation clip, and keep the
choice with the lowest validation output error. The int4 quantizer is replaced by ``lowbit_k128.element_quantizer``.

nvfp4 global scales are fixed per layer from the initial rotation (Hadamard only, Givens angles zero), for both
the weight and the activation (design-bittype 8.12.7, option A). Weights are symmetric only.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch
import transformers
from torch import nn
from torch.optim import Adam

from component.calibrate import CalibrationSettings, _cpu_state
from component.data import collect_linear_inputs_uniform, make_prompt, selected_linear_names, split_train_validation
from component.grid import Trial, expand_grid
from component.lowbit_k128 import (
    BLOCK,
    FORMATS,
    LAYOUT,
    element_quantizer,
    encode_weight,
    mode_name,
    quantize_z,
    rotate_activation,
)
from component.lowbit_quant import nvfp4_global_scale
from component.model_spec import get_spec
from component.rotation import kernel_rotation_params, make_quantizer
from loss.balance import balance_loss
from loss.dkoleo import DKoleoLoss
from loss.range_loss import range_loss
from ops.block_ops import blockify
from component import w4a4_int_ref as ref

WEIGHT_CLIP_GRID = (0.8, 0.85, 0.9, 0.95, 1.0)
TRAIN_WEIGHT_CLIP = 0.9


@dataclass
class ActFit:
    trial: Trial
    signs: torch.Tensor
    theta: torch.Tensor
    state: dict[str, torch.Tensor]


@dataclass
class Choice:
    fit: ActFit
    weight_clip: float
    output_rel_mse: float
    g_act: float | None = None
    g_w: float | None = None


def _fixed_globals(fmt: str, init_q: nn.Module, w: torch.Tensor, x_train: torch.Tensor) -> tuple[float | None, float | None]:
    """nvfp4: global scales from the initial rotation (Hadamard only). Other formats need none."""
    if fmt != "nvfp4":
        return None, None
    with torch.no_grad():
        z_w = init_q.rotation(blockify(w, BLOCK))
        z_a = init_q.rotation(blockify(x_train, BLOCK))
    return nvfp4_global_scale(float(z_a.abs().max())), nvfp4_global_scale(float(z_w.abs().max()))


def _output_terms(
    x: torch.Tensor,
    w: torch.Tensor,
    y_ref: torch.Tensor,
    energy: float,
    signs: torch.Tensor,
    theta: torch.Tensor,
    act_clip: float,
    weight_clip: float,
    fmt: str,
    g_act: float | None,
    g_w: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Relative layer-output MSE of the quantized path (differentiable in theta); also returns z_x."""
    z_x = rotate_activation(x, signs, theta)
    z_w = ref.rotate(w, signs, theta)
    xq = _ste_quantize(z_x, fmt, act_clip, g_act, role="act").reshape(x.shape[0], -1)
    wq = _ste_quantize(z_w, fmt, weight_clip, g_w).reshape(w.shape[0], -1)
    return (xq @ wq.T - y_ref).square().mean() / energy, z_x


def _ste_quantize(z: torch.Tensor, fmt: str, clip: float, global_scale: float | None,
                  role: str = "weight") -> torch.Tensor:
    """Forward = quantized value; backward = identity (through the element quantizer's STE)."""
    return element_quantizer(fmt, clip, global_scale, role)(z)[0]


def _fit(
    in_features: int,
    trial: Trial,
    init_state: dict[str, torch.Tensor],
    x_train: torch.Tensor,
    w: torch.Tensor,
    settings: CalibrationSettings,
    fmt: str,
    g_act: float | None,
    g_w: float | None,
) -> ActFit:
    device = torch.device(settings.device)
    cfg = trial.apply(settings.base_sure_config())
    q = make_quantizer(in_features, settings.quantizer_spec(trial.clip_ratio))
    q.load_state_dict(init_state)
    q.to(device)
    theta = q.rotation.givens.theta
    signs = q.rotation.hadamard.signs.detach().float()
    y_ref = x_train @ w.T
    energy = float(y_ref.square().mean())
    optimizer = Adam([theta], lr=trial.calibration_lr)
    dk_loss = DKoleoLoss(sample_size=cfg.dk_sample_size)
    for _ in range(trial.calibration_steps):
        optimizer.zero_grad(set_to_none=True)
        out_loss, z = _output_terms(
            x_train, w, y_ref, energy, signs, theta, trial.clip_ratio, TRAIN_WEIGHT_CLIP, fmt, g_act, g_w
        )
        loss = (
            trial.lambda_rec * out_loss
            + trial.lambda_dk * dk_loss(z)
            + trial.lambda_bal * balance_loss(z)
            + trial.lambda_range * range_loss(z)
        )
        loss.backward()
        optimizer.step()
    signs, theta = kernel_rotation_params(q)
    return ActFit(trial=trial, signs=signs.to(device), theta=theta.to(device), state=_cpu_state(q))


@torch.no_grad()
def _rel_mse(
    x_val: torch.Tensor,
    w: torch.Tensor,
    y_ref: torch.Tensor,
    energy: float,
    fit: ActFit,
    act_clip: float,
    weight_clip: float,
    fmt: str,
    g_act: float | None,
    g_w: float | None,
) -> float:
    xq = quantize_z(rotate_activation(x_val, fit.signs, fit.theta), fmt, act_clip, g_act, role="act").reshape(
        x_val.shape[0], -1)
    wq = quantize_z(ref.rotate(w, fit.signs, fit.theta), fmt, weight_clip, g_w).reshape(w.shape[0], -1)
    return float((xq @ wq.T - y_ref).square().mean()) / energy


def search_layer(
    layer_index: int,
    weight: torch.Tensor,
    act_train: torch.Tensor,
    act_val: torch.Tensor,
    trials: list[Trial],
    settings: CalibrationSettings,
    fmt: str,
    weight_clips: tuple[float, ...] = WEIGHT_CLIP_GRID,
) -> Choice:
    device = torch.device(settings.device)
    in_features = weight.shape[1]
    torch.manual_seed(settings.seed + layer_index)
    init_q = make_quantizer(in_features, settings.quantizer_spec(1.0))
    init_state = init_q.state_dict()
    init_q.load_state_dict(init_state)
    init_q.to(device)
    w = weight.detach().float().to(device)
    x_train = act_train.float().to(device)
    x_val = act_val.float().to(device)
    g_act, g_w = _fixed_globals(fmt, init_q, w, x_train)
    y_ref = x_val @ w.T
    energy = float(y_ref.square().mean())

    best: Choice | None = None

    def consider(fit: ActFit) -> None:
        nonlocal best
        for wc in weight_clips:
            err = _rel_mse(x_val, w, y_ref, energy, fit, fit.trial.clip_ratio, wc, fmt, g_act, g_w)
            if best is None or err < best.output_rel_mse:
                best = Choice(fit=fit, weight_clip=wc, output_rel_mse=err, g_act=g_act, g_w=g_w)

    def fit_at(trial: Trial) -> ActFit:
        return _fit(in_features, trial, init_state, x_train, w, settings, fmt, g_act, g_w)

    for trial in trials:
        consider(fit_at(trial))
    base = best.fit
    for clip in settings.activation_clip_grid:
        if clip != base.trial.clip_ratio:
            consider(fit_at(replace(base.trial, clip_ratio=clip)))
    return best


def export_layer(name: str, weight: torch.Tensor, choice: Choice, fmt: str, settings: CalibrationSettings) -> dict[str, Any]:
    fit = choice.fit
    device = torch.device(settings.device)
    w = weight.detach().float().to(device)
    # nvfp4 globals are the ones fixed during the search (None for the other formats).
    z_w = ref.rotate(w, fit.signs, fit.theta)
    payload = encode_weight(z_w, fmt, choice.weight_clip, choice.g_w)
    return {
        "name": name,
        "in_features": w.shape[1],
        "out_features": w.shape[0],
        "fmt": fmt,
        "act_signs": fit.signs.cpu(),
        "act_theta": fit.theta.cpu(),
        "act_clip": float(fit.trial.clip_ratio),
        "act_global": choice.g_act,
        "weight_clip": float(choice.weight_clip),
        "output_rel_mse": float(choice.output_rel_mse),
        "trials": {"activation": fit.trial.label},
        **{key: (value.cpu() if torch.is_tensor(value) else value) for key, value in payload.items()},
    }


def run_k128_calibration(
    model: nn.Module,
    processor: Any,
    images: list[Any],
    settings: CalibrationSettings,
    fmt: str,
    *,
    layer_limit: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (artifact, report) for format ``fmt`` (int8, mxfp8, mxfp4 or nvfp4). The model is only read."""
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}")
    if settings.selection not in ("per_layer", "global"):
        raise ValueError("selection must be per_layer or global")
    spec = get_spec(settings.arch)
    trials = expand_grid(settings.grid)
    names = selected_linear_names(
        model,
        block_size=settings.block_size,
        quantize_vision=settings.quantize_vision,
        quantize_mm_proj=settings.quantize_mm_proj,
        quantize_language=settings.quantize_language,
        spec=spec,
    )
    if layer_limit is not None:
        names = names[:layer_limit]
    if not names:
        raise RuntimeError("No linear layer is eligible for the low-bit path")
    activations = collect_linear_inputs_uniform(
        model,
        processor,
        images,
        prompt=make_prompt(processor, settings.prompt),
        layer_names=names,
        max_vectors_per_layer=settings.max_vectors_per_layer,
        seed=settings.seed,
    )
    layers: dict[str, dict[str, Any]] = {}
    for index, name in enumerate(names):
        linear = model.get_submodule(name)
        act_train, act_val = split_train_validation(
            activations.pop(name), settings.validation_fraction, settings.seed + index
        )
        print(f"[{index + 1}/{len(names)}] searching {name} over {len(trials)} trials", flush=True)
        choice = search_layer(index, linear.weight, act_train, act_val, trials, settings, fmt)
        layers[name] = export_layer(name, linear.weight, choice, fmt, settings)
        print(f"[{index + 1}/{len(names)}] {name}: act {choice.fit.trial.label} "
              f"weight clip {choice.weight_clip:g}, output rel mse {choice.output_rel_mse:.4g}", flush=True)
    quantized_keys = {f"{name}.weight" for name in names}
    dense_state = {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if key not in quantized_keys
    }
    artifact = {
        "format": LAYOUT,
        "version": 1,
        "arch": spec.arch,
        "image_size": spec.image_size,
        "padding": spec.padding_info(),
        "transformers_version": transformers.__version__,
        "fmt": fmt,
        "quant": {
            "layout": LAYOUT,
            "fmt": fmt,
            "mode": mode_name(fmt),
            "quantize_weight": True,
            "quantize_activation": True,
            "block_size": BLOCK,
            "weight_axis": "K",
            "weight_rotation": "shared",
            "weight_quant": "sym",
        },
        "layers": layers,
        "dense_state": dense_state,
    }
    errors = [layer["output_rel_mse"] for layer in layers.values()]
    report = {
        "fmt": fmt,
        "mode": mode_name(fmt),
        "arch": spec.arch,
        "layout": LAYOUT,
        "trials": [trial.label for trial in trials],
        "summary": {
            "layers": len(names),
            "mean_output_rel_mse": sum(errors) / len(errors),
            "max_output_rel_mse": max(errors),
        },
    }
    return artifact, report
