"""W4A4 calibration and export for the integer path in cuda_op/opt2/w4a4_int_sm120.cu.

The integer GEMM sums z_a . z_w over K, where z = R x per 128-wide block. That sum equals x . w only when
both operands use the same orthogonal R. The v1 path avoids this by inverse-rotating both operands in fp16,
which the integer MMA cannot do. Each layer therefore has one rotation R, calibrated on its activations,
and the weight codes are Q(R w). Activation and weight clips are chosen jointly by layer-output error.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch
import transformers
from torch import nn
from torch.optim import Adam

from loss.balance import balance_loss
from loss.dkoleo import DKoleoLoss
from loss.range_loss import range_loss

from . import w4a4_int_ref as ref
from .artifact import FORMAT, VERSION, load_artifact
from .calibrate import CalibrationSettings, _cpu_state, _quiet_calibrate, _reconstruction_mse
from .data import collect_linear_inputs_uniform, make_prompt, selected_linear_names, split_train_validation
from .grid import Trial, expand_grid
from .model_spec import get_spec
from .rotation import kernel_rotation_params, make_quantizer
from .w4a4_int_ops import theta_to_ang

LAYOUT = "k128_int4_v2"
WEIGHT_CLIP_GRID = (0.8, 0.85, 0.9, 0.95, 1.0)
OBJECTIVES = ("output", "activation")
WEIGHT_QUANTS = ("sym", "asym")
TRAIN_WEIGHT_CLIP = 0.9


def load_w4a4_v2(model_dir) -> dict[str, Any]:
    artifact = load_artifact(model_dir)
    if artifact["quant"].get("layout") != LAYOUT:
        raise ValueError(f"{model_dir} is not a {LAYOUT} artifact")
    return artifact


@dataclass
class ActFit:
    trial: Trial
    signs: torch.Tensor
    theta: torch.Tensor
    state: dict[str, torch.Tensor]
    recon_mse: float


@dataclass
class Choice:
    fit: ActFit
    weight_clip: float
    output_rel_mse: float


def _fake_quant_ste(z: torch.Tensor, clip: float, min_scale: float) -> torch.Tensor:
    """Symmetric int4 fake quantisation per 128-block with a straight-through round; matches ref in value."""
    scale = (z.detach().abs().amax(dim=-1, keepdim=True) * clip / ref.QMAX).clamp_min(min_scale)
    u = z / scale
    u = u + (torch.round(u) - u).detach()
    return torch.clamp(u, ref.QMIN, ref.QMAX) * scale


def _fake_quant_asym_ste(z: torch.Tensor, clip: float) -> torch.Tensor:
    """Asymmetric int4 fake quantisation per 128-block with a straight-through round; matches ref in value."""
    zmin = (z.detach().amin(dim=-1, keepdim=True) * clip).clamp(max=0)
    zmax = (z.detach().amax(dim=-1, keepdim=True) * clip).clamp(min=0)
    scale = ((zmax - zmin) / ref.UINT4_MAX).clamp_min(ref.WEIGHT_SCALE_MIN).half().float()
    zero = torch.round(-zmin / scale).clamp(0, ref.UINT4_MAX)
    u = z / scale + zero
    u = u + (torch.round(u) - u).detach()
    return (torch.clamp(u, 0, ref.UINT4_MAX) - zero) * scale


def _quantize_weight(
    w: torch.Tensor, signs: torch.Tensor, theta: torch.Tensor, clip: float, weight_quant: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if weight_quant == "asym":
        return ref.quantize_weight_asym(w, signs, theta, clip=clip)
    qw, sw = ref.quantize_weight(w, signs, theta, clip=clip)
    return qw, sw, None


def _output_terms(
    x: torch.Tensor,
    w: torch.Tensor,
    y_ref: torch.Tensor,
    energy: float,
    signs: torch.Tensor,
    theta: torch.Tensor,
    act_clip: float,
    weight_clip: float,
    weight_quant: str = "sym",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Relative layer-output MSE of the integer path, differentiable in theta; also returns z = R x."""
    z_x = ref.rotate(x, signs, theta)
    z_w = ref.rotate(w, signs, theta)
    xq = _fake_quant_ste(z_x, act_clip, ref.EPS).reshape(x.shape[0], -1)
    if weight_quant == "asym":
        wq = _fake_quant_asym_ste(z_w, weight_clip)
    else:
        wq = _fake_quant_ste(z_w, weight_clip, ref.WEIGHT_SCALE_MIN)
    return (xq @ wq.reshape(w.shape[0], -1).T - y_ref).square().mean() / energy, z_x


def _fit_output(
    in_features: int,
    trial: Trial,
    act_init: dict[str, torch.Tensor],
    act_train: torch.Tensor,
    act_val: torch.Tensor,
    w: torch.Tensor,
    settings: CalibrationSettings,
    train_weight_clip: float,
    weight_quant: str = "sym",
) -> ActFit:
    """Fit theta to the layer output Y = X W^T under the shared-rotation integer path.

    lambda_rec weights the relative output MSE; dkoleo, balance and range regularise the rotated activations
    as in the activation objective. Weight clip is fixed here and searched afterwards in search_layer.
    """
    device = torch.device(settings.device)
    cfg = trial.apply(settings.base_sure_config())
    act_q = make_quantizer(in_features, settings.quantizer_spec(trial.clip_ratio))
    act_q.load_state_dict(act_init)
    act_q.to(device)
    theta = act_q.rotation.givens.theta
    signs = act_q.rotation.hadamard.signs.detach().float()

    x = act_train.float()
    y_ref = x @ w.T
    energy = float(y_ref.square().mean())
    optimizer = Adam([theta], lr=trial.calibration_lr)
    dk_loss = DKoleoLoss(sample_size=cfg.dk_sample_size)
    for _ in range(trial.calibration_steps):
        optimizer.zero_grad(set_to_none=True)
        out_loss, z = _output_terms(
            x, w, y_ref, energy, signs, theta, trial.clip_ratio, train_weight_clip, weight_quant
        )
        loss = (
            trial.lambda_rec * out_loss
            + trial.lambda_dk * dk_loss(z)
            + trial.lambda_bal * balance_loss(z)
            + trial.lambda_range * range_loss(z)
        )
        loss.backward()
        optimizer.step()

    signs, theta = kernel_rotation_params(act_q)
    return ActFit(
        trial=trial,
        signs=signs.to(device),
        theta=theta.to(device),
        state=_cpu_state(act_q),
        recon_mse=_reconstruction_mse(act_q, act_val, settings.calibration_batch_size),
    )


def _fit_activation(
    in_features: int,
    trial: Trial,
    act_init: dict[str, torch.Tensor],
    act_train: torch.Tensor,
    act_val: torch.Tensor,
    settings: CalibrationSettings,
    objective: str,
    w: torch.Tensor,
    train_weight_clip: float,
    weight_quant: str = "sym",
) -> ActFit:
    if objective == "output":
        return _fit_output(in_features, trial, act_init, act_train, act_val, w, settings, train_weight_clip,
                           weight_quant)
    device = torch.device(settings.device)
    act_q = make_quantizer(in_features, settings.quantizer_spec(trial.clip_ratio))
    act_q.load_state_dict(act_init)
    act_q.to(device)
    _quiet_calibrate(act_q, act_train, trial.apply(settings.base_sure_config()))
    signs, theta = kernel_rotation_params(act_q)
    return ActFit(
        trial=trial,
        signs=signs.to(device),
        theta=theta.to(device),
        state=_cpu_state(act_q),
        recon_mse=_reconstruction_mse(act_q, act_val, settings.calibration_batch_size),
    )


@torch.no_grad()
def _output_rel_mse(
    x_val: torch.Tensor,
    w: torch.Tensor,
    y_ref: torch.Tensor,
    energy: float,
    fit: ActFit,
    act_clip: float,
    weight_clip: float,
    weight_quant: str = "sym",
) -> float:
    qa, sa, _ = ref.act_reference(x_val, fit.signs, fit.theta, clip=act_clip)
    qw, sw, zw = _quantize_weight(w, fit.signs, fit.theta, weight_clip, weight_quant)
    y = ref.reference_gemm(qa, sa, qw, sw, zw).float()
    return float((y - y_ref).square().mean()) / energy


def search_layer(
    layer_index: int,
    weight: torch.Tensor,
    act_train: torch.Tensor,
    act_val: torch.Tensor,
    trials: list[Trial],
    settings: CalibrationSettings,
    weight_clips: tuple[float, ...],
    *,
    objective: str = "activation",
    train_weight_clip: float = TRAIN_WEIGHT_CLIP,
    weight_quant: str = "sym",
) -> Choice:
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, got {objective}")
    if weight_quant not in WEIGHT_QUANTS:
        raise ValueError(f"weight_quant must be one of {WEIGHT_QUANTS}, got {weight_quant}")
    device = torch.device(settings.device)
    in_features = weight.shape[1]
    torch.manual_seed(settings.seed + layer_index)
    act_init = make_quantizer(in_features, settings.quantizer_spec(1.0)).state_dict()

    act_train = act_train.to(device)
    act_val = act_val.to(device)
    w = weight.detach().float().to(device)
    x_val = act_val.float()
    y_ref = x_val @ w.T
    energy = float(y_ref.square().mean())

    best: Choice | None = None

    def consider(fit: ActFit) -> None:
        nonlocal best
        for wc in weight_clips:
            err = _output_rel_mse(x_val, w, y_ref, energy, fit, fit.trial.clip_ratio, wc, weight_quant)
            if best is None or err < best.output_rel_mse:
                best = Choice(fit=fit, weight_clip=wc, output_rel_mse=err)

    def fit_at(trial: Trial) -> ActFit:
        return _fit_activation(in_features, trial, act_init, act_train, act_val, settings,
                               objective, w, train_weight_clip, weight_quant)

    for trial in trials:
        consider(fit_at(trial))

    base_fit = best.fit
    for clip in settings.activation_clip_grid:
        if clip != base_fit.trial.clip_ratio:
            consider(fit_at(replace(base_fit.trial, clip_ratio=clip)))
    return best


def export_layer(weight: torch.Tensor, choice: Choice, device: str, weight_quant: str = "sym") -> dict[str, Any]:
    fit = choice.fit
    w = weight.detach().float().to(torch.device(device))
    qw, sw, zw = _quantize_weight(w, fit.signs.to(w.device), fit.theta.to(w.device), choice.weight_clip,
                                  weight_quant)
    layer = {
        "in_features": weight.shape[1],
        "out_features": weight.shape[0],
        "packed_weight": ref.pack_offset_int4(qw).cpu(),
        "weight_scale": sw.cpu(),
        "act_signs": fit.signs.cpu(),
        "act_ang": theta_to_ang(fit.theta.cpu()),
        "act_clip": float(fit.trial.clip_ratio),
        "weight_clip": float(choice.weight_clip),
        "output_rel_mse": choice.output_rel_mse,
        "trials": {"activation": fit.trial.label},
    }
    if zw is not None:
        layer["weight_zero"] = zw.cpu()
    return layer


def run_calibration_k(
    model: nn.Module,
    processor: Any,
    images: list[Any],
    settings: CalibrationSettings,
    *,
    layer_limit: int | None = None,
    weight_clips: tuple[float, ...] = WEIGHT_CLIP_GRID,
    rotation_objective: str = "output",
    train_weight_clip: float = TRAIN_WEIGHT_CLIP,
    weight_quant: str = "sym",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (artifact, report). The model is only read, never modified."""
    if not settings.quantize_activation:
        raise ValueError("the integer W4A4 artifact is W4A4 only")
    if weight_quant not in WEIGHT_QUANTS:
        raise ValueError(f"weight_quant must be one of {WEIGHT_QUANTS}, got {weight_quant}")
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
        raise RuntimeError("No linear layer is eligible for W4A4 quantization")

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
        choice = search_layer(
            index, linear.weight, act_train, act_val, trials, settings, weight_clips,
            objective=rotation_objective, train_weight_clip=train_weight_clip, weight_quant=weight_quant,
        )
        layers[name] = export_layer(linear.weight, choice, settings.device, weight_quant)
        print(f"[{index + 1}/{len(names)}] {name}: act {choice.fit.trial.label} "
              f"weight clip {choice.weight_clip:g}, output rel mse {choice.output_rel_mse:.4g}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    quantized_weight_keys = {f"{name}.weight" for name in names}
    dense_state = {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if key not in quantized_weight_keys
    }
    artifact = {
        "format": FORMAT,
        "version": VERSION,
        "arch": spec.arch,
        "image_size": spec.image_size,
        "padding": spec.padding_info(),
        "transformers_version": transformers.__version__,
        "quant": {
            "mode": settings.mode,
            "layout": LAYOUT,
            "quantize_weight": True,
            "quantize_activation": True,
            "block_size": settings.block_size,
            "num_bits": settings.num_bits,
            "scale_granularity": "per_vector_block",
            "order": "hadamard_givens",
            "rotation_strategy": "rotation",
            "weight_axis": "K",
            "weight_rotation": "shared",
            "weight_packing": "offset_nibble_low_even",
            "weight_scale_dtype": "float16",
            "weight_quant": weight_quant,
        },
        "layers": layers,
        "dense_state": dense_state,
    }
    errors = [layer["output_rel_mse"] for layer in layers.values()]
    report = {
        "mode": settings.mode,
        "arch": spec.arch,
        "layout": LAYOUT,
        "rotation_objective": rotation_objective,
        "weight_quant": weight_quant,
        "train_weight_clip": train_weight_clip,
        "trials": [trial.label for trial in trials],
        "weight_clips": list(weight_clips),
        "summary": {
            "layers": len(names),
            "mean_output_rel_mse": sum(errors) / len(errors),
            "max_output_rel_mse": max(errors),
        },
        "layers": {name: {k: v for k, v in layer.items() if k in ("act_clip", "weight_clip", "output_rel_mse", "trials")}
                   for name, layer in layers.items()},
    }
    return artifact, report
