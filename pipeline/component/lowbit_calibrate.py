"""W4A16-style calibration with a low-bit element format: int8, mxfp8, mxfp4 or nvfp4.

The search itself (grid over calibration steps, lr, clip, loss weights; per-layer selection; Hadamard +
Givens rotation learning) is ``component.calibrate.run_calibration``, unchanged. Three module-level names are
swapped for the duration of the call:

* ``calibrate.search_layer``: a thin wrapper. For nvfp4 it fixes the layer's global scale before the
  search starts (see ``_initial_global``); other formats pass straight through.
* ``calibrate.make_quantizer``: the SureQuantizer for a layer gets the format's element quantizer. int8
  keeps the stock BlockUniformQuantizer(num_bits=8); mx formats get ``MXBlockQuantizer``; nvfp4 gets
  ``NVFP4BlockQuantizer``.
* ``calibrate._export_layer``: stores the format's codes and scales instead of packed int4.

The int4 code paths are not touched; they are restored when the context exits.
"""

from __future__ import annotations

import contextlib
from typing import Any, Iterator

import torch

from component import calibrate as cal
from component.lowbit_fp8 import encode as encode_fp8, granularity_for
from component.lowbit_k128 import element_quantizer
from component.lowbit_quant import (
    MXBlockQuantizer,
    NVFP4BlockQuantizer,
    mx_encode,
    nvfp4_encode,
    nvfp4_global_scale,
    pack_e2m1,
)
from component.rotation import kernel_rotation_params, make_quantizer
from model.sure_quantizer import SureQuantizer
from ops.block_ops import blockify

LOWBIT_FORMAT = "sure_lowbit_v1"
BLOCK = 128
NVFP4_GROUP = 16

# name -> (num_bits used by the base config, element format: None for int8, "e4m3"/"e2m1" for mx, "nvfp4")
FORMATS: dict[str, tuple[int, str | None]] = {
    "int8": (8, None),
    "mxfp8": (8, "e4m3"),
    "mxfp4": (4, "e2m1"),
    "nvfp4": (4, "nvfp4"),
    "fp8": (8, "fp8"),
    "bfp8": (8, "bfp8"),
}

# Per-run state for nvfp4. ``_LAYER_GLOBAL`` maps layer name -> global scale (used at export);
# ``_CURRENT`` holds the global scale of the layer whose search is running (used by the factory).
_LAYER_GLOBAL: dict[str, float] = {}
_CURRENT: dict[str, float | None] = {"global": None}


def _initial_global(weight: torch.Tensor, layer_index: int, settings: cal.CalibrationSettings) -> float:
    """Global scale of a layer: 448 * 6 / amax of the rotated weight at rotation initialisation.

    Reproduces the seeded initial rotation that ``search_layer`` builds, so the value is the same at
    calibration time and at export. The global scale is then held fixed; if the learned rotation raises
    a group's amax above the initial value, its stored FP8 scale saturates at 448 (see design-bittype 8.12).
    """
    torch.manual_seed(settings.seed + 2 * layer_index + 1)
    init = make_quantizer(weight.shape[0], settings.quantizer_spec(1.0))
    # The initial rotation state is built on CPU (as in search_layer), so compute on CPU too.
    weight_t = weight.detach().float().T.contiguous().cpu()
    with torch.no_grad():
        z = init.rotation(blockify(weight_t, BLOCK))
    return nvfp4_global_scale(float(z.abs().max()))


def _quantizer_factory(fmt: str):
    elem = FORMATS[fmt][1]

    def factory(dim: int, spec: dict[str, Any], global_scale: float | None = None) -> SureQuantizer:
        quantizer = make_quantizer(dim, spec)
        if elem == "nvfp4":
            g = global_scale if global_scale is not None else _CURRENT["global"]
            if g is None:
                raise RuntimeError("nvfp4 quantizer needs a global scale; none is set for this layer")
            quantizer.quantizer = NVFP4BlockQuantizer(g, clip_ratio=spec["clip_ratio"])
        elif elem in ("fp8", "bfp8"):
            # W8A16: the rotated axis is the output dimension, so rows are input indices (role "weight").
            quantizer.quantizer = element_quantizer(elem, spec["clip_ratio"], role="weight_only")
        elif elem is not None:
            quantizer.quantizer = MXBlockQuantizer(elem, clip_ratio=spec["clip_ratio"])
        return quantizer

    return factory


def _export_factory(fmt: str):
    elem = FORMATS[fmt][1]
    factory = _quantizer_factory(fmt)

    @torch.no_grad()
    def export(
        search: cal.LayerSearch,
        weight: torch.Tensor,
        settings: cal.CalibrationSettings,
        act_trial,
        act_state,
        weight_trial,
        weight_state: dict[str, torch.Tensor],
    ) -> dict[str, Any]:
        device = torch.device(settings.device)
        spec = settings.quantizer_spec(weight_trial.clip_ratio)
        global_scale = _LAYER_GLOBAL.get(search.name) if elem == "nvfp4" else None
        if elem == "nvfp4" and global_scale is None:
            raise RuntimeError(f"no global scale recorded for {search.name}")
        quantizer = factory(search.out_features, spec, global_scale=global_scale)
        quantizer.load_state_dict(weight_state)
        quantizer.to(device)
        quantizer.eval()

        weight_t = weight.detach().float().T.contiguous().to(device)
        z = quantizer.rotation(blockify(weight_t, BLOCK))  # [in, M, 128], rotated domain
        in_features, out_features = search.in_features, search.out_features

        if elem is None:
            _, scale = quantizer.quantizer(z)  # [in, M], same clip and eps as calibration
            codes = torch.round(z / scale[..., None]).clamp(-128, 127).to(torch.int8)
            payload = {
                "codes": codes.reshape(in_features, out_features).cpu(),
                "scale": scale.float().cpu(),
            }
        elif elem == "nvfp4":
            codes, stored = nvfp4_encode(z, global_scale, clip_ratio=weight_trial.clip_ratio)
            packed = pack_e2m1(codes.reshape(in_features, out_features))  # [in, out // 2] uint8
            payload = {
                "weight_packed": packed.cpu(),
                "weight_scale": stored.reshape(in_features, out_features // NVFP4_GROUP).cpu(),
                "weight_global_scale": torch.tensor(global_scale, dtype=torch.float32),
            }
        elif elem in ("fp8", "bfp8"):
            codes, stored = encode_fp8(z, granularity_for(elem, "weight_only"), clip_ratio=weight_trial.clip_ratio)
            payload = {"codes": codes.reshape(in_features, out_features).cpu(), "scale": stored.cpu()}
        else:
            codes, exponent = mx_encode(z, elem, clip_ratio=weight_trial.clip_ratio)
            codes = codes.reshape(in_features, out_features)
            if elem == "e2m1":
                codes = pack_e2m1(codes)  # [in, out // 2] uint8
            payload = {"codes": codes.cpu(), "exponent": exponent.cpu()}

        signs, theta = kernel_rotation_params(quantizer)
        return {
            "in_features": in_features,
            "out_features": out_features,
            "fmt": fmt,
            "out_signs": signs.cpu(),
            "out_theta": theta.cpu(),
            "weight_spec": spec,
            "act": None,
            "trials": {"activation": None, "weight": weight_trial.label},
            **payload,
        }

    return export


def _search_wrapper(fmt: str, original):
    is_nvfp4 = FORMATS[fmt][1] == "nvfp4"

    def search_layer(name, layer_index, weight, weight_mask, act_train, act_val, trials, settings):
        if is_nvfp4:
            global_scale = _initial_global(weight, layer_index, settings)
            _LAYER_GLOBAL[name] = global_scale
            _CURRENT["global"] = global_scale
        try:
            return original(name, layer_index, weight, weight_mask, act_train, act_val, trials, settings)
        finally:
            _CURRENT["global"] = None

    return search_layer


@contextlib.contextmanager
def _patched(fmt: str) -> Iterator[None]:
    saved_make = cal.make_quantizer
    saved_export = cal._export_layer
    saved_search = cal.search_layer
    _LAYER_GLOBAL.clear()
    _CURRENT["global"] = None
    cal.make_quantizer = _quantizer_factory(fmt)
    cal._export_layer = _export_factory(fmt)
    cal.search_layer = _search_wrapper(fmt, saved_search)
    try:
        yield
    finally:
        cal.make_quantizer = saved_make
        cal._export_layer = saved_export
        cal.search_layer = saved_search
        _LAYER_GLOBAL.clear()
        _CURRENT["global"] = None


def run_lowbit_calibration(
    model,
    processor,
    images,
    settings: cal.CalibrationSettings,
    fmt: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Calibrate the W4A16 weight search with format ``fmt``; return (artifact, report)."""
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}, expected one of {sorted(FORMATS)}")
    if settings.quantize_activation:
        raise ValueError("low-bit formats are weight-only (W*A16); set quantize_activation=False")
    with _patched(fmt):
        artifact, report = cal.run_calibration(model, processor, images, settings)
    artifact["format"] = LOWBIT_FORMAT
    artifact["fmt"] = fmt
    artifact["quant"]["fmt"] = fmt
    artifact["quant"]["num_bits"] = FORMATS[fmt][0]
    report["fmt"] = fmt
    return artifact, report
