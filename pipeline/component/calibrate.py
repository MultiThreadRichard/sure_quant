"""Stage 1: calibrate SureQuant rotations per layer over the grid and export INT4 weights."""

from __future__ import annotations

import contextlib
import io
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any

import torch
import transformers
from torch import nn

from config.default_config import SureQuantConfig
from train.calibrate_rotations import calibrate_rotation

from .artifact import FORMAT, VERSION
from .data import collect_linear_inputs, make_prompt, selected_linear_names, split_train_validation
from .grid import Trial, expand_grid, select_global, select_per_layer
from .int4 import pack_signed_int4
from .model_spec import get_spec
from .paths import DEFAULT_PROMPT
from .rotation import kernel_rotation_params, make_quantizer, weight_int4_codes

ACTIVATION_CLIP_GRID = (0.8, 0.85, 0.9, 0.95, 1.0)


@dataclass
class CalibrationSettings:
    grid: dict[str, list[float | int]]
    device: str = "cuda"
    block_size: int = 128
    num_bits: int = 4
    calibration_samples: int = 128
    max_vectors_per_layer: int = 1024
    validation_fraction: float = 0.2
    seed: int = 42
    selection: str = "per_layer"
    prompt: str = DEFAULT_PROMPT
    calibration_batch_size: int = 128
    dk_sample_size: int = 1024
    quantize_vision: bool = True
    quantize_mm_proj: bool = True
    quantize_language: bool = True
    quantize_weight: bool = True
    quantize_activation: bool = True
    activation_clip_grid: list[float] = field(default_factory=lambda: list(ACTIVATION_CLIP_GRID))
    arch: str = "llava"

    def __post_init__(self) -> None:
        get_spec(self.arch)
        if self.selection not in ("per_layer", "global"):
            raise ValueError(f"selection must be per_layer or global, got {self.selection}")
        if not self.activation_clip_grid or any(not 0.0 < c <= 1.0 for c in self.activation_clip_grid):
            raise ValueError("activation_clip_grid must be non-empty with values in (0, 1]")
        if not self.quantize_weight:
            raise NotImplementedError("quantize_weight=False is not supported: the artifact stores int4 weights")

    @property
    def mode(self) -> str:
        return "w4a4" if self.quantize_activation else "w4a16"

    def quantizer_spec(self, clip_ratio: float) -> dict[str, Any]:
        return {
            "block_size": self.block_size,
            "num_bits": self.num_bits,
            "clip_ratio": float(clip_ratio),
            "scale_granularity": "per_vector_block",
            "order": "hadamard_givens",
            "rotation_strategy": "rotation",
        }

    def base_sure_config(self) -> SureQuantConfig:
        return SureQuantConfig(
            block_size=self.block_size,
            num_bits=self.num_bits,
            clip_ratio=1.0,
            activation_scale_granularity="per_vector_block",
            weight_scale_granularity="per_vector_block",
            order="hadamard_givens",
            calibration_batch_size=self.calibration_batch_size,
            dk_sample_size=self.dk_sample_size,
        )


@dataclass
class LayerSearch:
    name: str
    in_features: int
    out_features: int
    act_trials: list[Trial] = field(default_factory=list)
    act_mse: list[float] = field(default_factory=list)
    act_states: list[dict[str, torch.Tensor]] = field(default_factory=list)
    weight_mse: list[float] = field(default_factory=list)
    weight_states: list[dict[str, torch.Tensor]] = field(default_factory=list)


def _cpu_state(module: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def _quiet_calibrate(quantizer: nn.Module, values: torch.Tensor, cfg: SureQuantConfig) -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        calibrate_rotation(quantizer, values, cfg)


@torch.no_grad()
def _reconstruction_mse(
    quantizer: nn.Module, values: torch.Tensor, batch_size: int, mask: torch.Tensor | None = None
) -> float:
    total, count = 0.0, 0
    for start in range(0, len(values), batch_size):
        rows = slice(start, start + batch_size)
        out = quantizer(values[rows])
        difference = (out["x_blk"] - out["x_hat_blk"]).reshape(len(values[rows]), -1)
        if mask is not None:
            difference = difference[mask[rows]]
        total += float(difference.square().sum())
        count += difference.numel()
    return total / count


def _fit_activation(
    search: LayerSearch,
    trial: Trial,
    act_init: dict[str, torch.Tensor],
    act_train: torch.Tensor,
    act_val: torch.Tensor,
    base: SureQuantConfig,
    settings: CalibrationSettings,
) -> None:
    cfg = trial.apply(base)
    act_q = make_quantizer(search.in_features, settings.quantizer_spec(trial.clip_ratio))
    act_q.load_state_dict(act_init)
    act_q.to(torch.device(settings.device))
    _quiet_calibrate(act_q, act_train, cfg)
    search.act_trials.append(trial)
    search.act_mse.append(_reconstruction_mse(act_q, act_val, cfg.calibration_batch_size))
    search.act_states.append(_cpu_state(act_q))


def search_layer(
    name: str,
    layer_index: int,
    weight: torch.Tensor,
    weight_mask: torch.Tensor | None,
    act_train: torch.Tensor | None,
    act_val: torch.Tensor | None,
    trials: list[Trial],
    settings: CalibrationSettings,
) -> LayerSearch:
    """Calibrate every trial for one layer; act_train/act_val are None when activations are not quantized.

    Activations are fit for every trial at its grid clip, then the best of those trials is re-fit at each
    activation_clip_grid value. The weight calibration reseeds before each trial, so its result does not
    depend on whether the activation search ran first. weight_mask [in, out] marks entries that count
    toward the weight MSE (padded entries are excluded); None counts all entries.
    """
    device = torch.device(settings.device)
    out_features, in_features = weight.shape
    base = settings.base_sure_config()

    torch.manual_seed(settings.seed + 2 * layer_index + 1)
    weight_init = make_quantizer(out_features, settings.quantizer_spec(1.0)).state_dict()
    weight_t = weight.detach().float().T.contiguous().to(device)
    if weight_mask is not None:
        weight_mask = weight_mask.to(device)

    search = LayerSearch(name=name, in_features=in_features, out_features=out_features)
    act_init = None
    if settings.quantize_activation:
        torch.manual_seed(settings.seed + 2 * layer_index)
        act_init = make_quantizer(in_features, settings.quantizer_spec(1.0)).state_dict()
        act_train = act_train.to(device)
        act_val = act_val.to(device)

    for trial in trials:
        if act_init is not None:
            _fit_activation(search, trial, act_init, act_train, act_val, base, settings)

        cfg = trial.apply(base)
        weight_q = make_quantizer(out_features, settings.quantizer_spec(trial.clip_ratio))
        weight_q.load_state_dict(weight_init)
        weight_q.to(device)
        torch.manual_seed(settings.seed + 2 * layer_index + 1)
        _quiet_calibrate(weight_q, weight_t, cfg)
        search.weight_mse.append(
            _reconstruction_mse(weight_q, weight_t, cfg.calibration_batch_size, weight_mask)
        )
        search.weight_states.append(_cpu_state(weight_q))
        del weight_q

    if act_init is not None:
        best = search.act_trials[select_per_layer(search.act_mse)]
        for clip in settings.activation_clip_grid:
            if clip != best.clip_ratio:
                _fit_activation(search, replace(best, clip_ratio=clip), act_init, act_train, act_val, base, settings)
    return search


def _export_layer(
    search: LayerSearch,
    weight: torch.Tensor,
    settings: CalibrationSettings,
    act_trial: Trial | None,
    act_state: dict[str, torch.Tensor] | None,
    weight_trial: Trial,
    weight_state: dict[str, torch.Tensor],
) -> dict[str, Any]:
    device = torch.device(settings.device)
    weight_q = make_quantizer(search.out_features, settings.quantizer_spec(weight_trial.clip_ratio))
    weight_q.load_state_dict(weight_state)
    weight_q.to(device)
    codes, scale = weight_int4_codes(weight_q, weight.detach().float().to(device))
    signs, theta = kernel_rotation_params(weight_q)
    act = None
    if act_trial is not None:
        act = {
            "spec": settings.quantizer_spec(act_trial.clip_ratio),
            "state_dict": act_state,
        }
    return {
        "in_features": search.in_features,
        "out_features": search.out_features,
        "packed_weight": pack_signed_int4(codes).cpu(),
        "weight_scale": scale.cpu(),
        "out_signs": signs.cpu(),
        "out_theta": theta.cpu(),
        "weight_spec": settings.quantizer_spec(weight_trial.clip_ratio),
        "act": act,
        "trials": {
            "activation": None if act_trial is None else act_trial.label,
            "weight": weight_trial.label,
        },
    }


def run_calibration(
    model: nn.Module,
    processor: Any,
    images: list[Any],
    settings: CalibrationSettings,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (artifact, report). The model is only read, never modified."""
    trials = expand_grid(settings.grid)
    spec = get_spec(settings.arch)
    names = selected_linear_names(
        model,
        block_size=settings.block_size,
        quantize_vision=settings.quantize_vision,
        quantize_mm_proj=settings.quantize_mm_proj,
        quantize_language=settings.quantize_language,
        spec=spec,
    )
    if not names:
        raise RuntimeError("No linear layer is eligible for W4A16 quantization")

    activations: dict[str, torch.Tensor] = {}
    if settings.quantize_activation:
        activations = collect_linear_inputs(
            model,
            processor,
            images,
            prompt=make_prompt(processor, settings.prompt),
            layer_names=names,
            max_vectors_per_layer=settings.max_vectors_per_layer,
            seed=settings.seed,
        )

    searches: dict[str, LayerSearch] = {}
    for index, name in enumerate(names):
        linear = model.get_submodule(name)
        act_train = act_val = None
        if settings.quantize_activation:
            act_train, act_val = split_train_validation(
                activations.pop(name), settings.validation_fraction, settings.seed + index
            )
        weight_mask = spec.real_entry_mask(name, linear.in_features, linear.out_features)
        print(f"[{index + 1}/{len(names)}] searching {name} over {len(trials)} trials", flush=True)
        searches[name] = search_layer(
            name, index, linear.weight, weight_mask, act_train, act_val, trials, settings
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    weight_table = {name: search.weight_mse for name, search in searches.items()}
    global_index = select_global(weight_table)

    choices: dict[str, tuple[int | None, int]] = {}
    for name in names:
        if settings.selection == "global":
            weight_index = global_index
        else:
            weight_index = select_per_layer(weight_table[name])
        act_index = select_per_layer(searches[name].act_mse) if settings.quantize_activation else None
        choices[name] = (act_index, weight_index)

    layers: dict[str, dict[str, Any]] = {}
    for name in names:
        search = searches[name]
        act_index, weight_index = choices[name]
        layers[name] = _export_layer(
            search,
            model.get_submodule(name).weight,
            settings,
            None if act_index is None else search.act_trials[act_index],
            None if act_index is None else search.act_states[act_index],
            trials[weight_index],
            search.weight_states[weight_index],
        )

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
            "quantize_weight": settings.quantize_weight,
            "quantize_activation": settings.quantize_activation,
            "block_size": settings.block_size,
            "num_bits": settings.num_bits,
            "scale_granularity": "per_vector_block",
            "order": "hadamard_givens",
            "rotation_strategy": "rotation",
            "selection": settings.selection,
        },
        "layers": layers,
        "dense_state": dense_state,
    }
    report = _build_report(names, trials, searches, choices, global_index, settings)
    report["arch"] = spec.arch
    return artifact, report


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _build_report(
    names: list[str],
    trials: list[Trial],
    searches: dict[str, LayerSearch],
    choices: dict[str, tuple[int | None, int]],
    global_index: int,
    settings: CalibrationSettings,
) -> dict[str, Any]:
    weight_selected = [searches[n].weight_mse[choices[n][1]] for n in names]
    weight_global = [searches[n].weight_mse[global_index] for n in names]
    summary: dict[str, Any] = {
        "layers": len(names),
        "mode": settings.mode,
        "mean_weight_mse_selected": _mean(weight_selected),
        "mean_weight_mse_global_trial": _mean(weight_global),
        "weight_choice_histogram": dict(Counter(trials[choices[n][1]].label for n in names)),
    }
    layer_reports = {
        name: {
            "in_features": searches[name].in_features,
            "out_features": searches[name].out_features,
            "weight_mse": searches[name].weight_mse,
            "weight_trial": trials[choices[name][1]].label,
        }
        for name in names
    }
    if settings.quantize_activation:
        act_selected = [searches[n].act_mse[choices[n][0]] for n in names]
        summary["mean_activation_mse_selected"] = _mean(act_selected)
        summary["activation_choice_histogram"] = dict(
            Counter(searches[n].act_trials[choices[n][0]].label for n in names)
        )
        for name in names:
            search = searches[name]
            layer_reports[name]["activation_mse"] = search.act_mse
            layer_reports[name]["activation_trials"] = [t.label for t in search.act_trials]
            layer_reports[name]["activation_trial"] = search.act_trials[choices[name][0]].label
    return {
        "selection": settings.selection,
        "mode": settings.mode,
        "global_trial": trials[global_index].label,
        "trials": [trial.label for trial in trials],
        "summary": summary,
        "layers": layer_reports,
    }
