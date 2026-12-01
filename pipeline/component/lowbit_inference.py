"""Load a low-bit artifact (sure_lowbit_v1) as a stock HF model with dequantized fp16 linears.

The stored weights are in the rotated domain: for each layer, z = Rot(W^T) per 128-column block, and the
codes/scales quantize z. Loading dequantizes z_hat, applies the inverse rotation over the output dimension
(the same dimension the int4 kernel path inverts at the output), and writes W back as an ordinary fp16
nn.Linear. Nothing runs at inference time beyond the HF forward, so no CUDA kernel is involved.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from component.inference import _check_artifact_matches, _replace_module
from component.lowbit_calibrate import BLOCK, LOWBIT_FORMAT
from component.lowbit_act import install_activation_hooks
from component.lowbit_fp8 import decode as decode_fp8, granularity_for
from component.lowbit_quant import NVFP4_GROUP, mx_decode, nvfp4_decode, unpack_e2m1
from component.model_spec import spec_for_model_dir
from component.rotation import make_quantizer

LOWBIT_FILE = "lowbit.pt"


def lowbit_artifact_path(model_dir: str | Path) -> Path:
    return Path(model_dir) / LOWBIT_FILE


def is_lowbit_dir(model_dir: str | Path) -> bool:
    return lowbit_artifact_path(model_dir).is_file()


def load_lowbit_artifact(model_dir: str | Path) -> dict[str, Any]:
    artifact = torch.load(lowbit_artifact_path(model_dir), map_location="cpu", weights_only=True)
    if artifact.get("format") != LOWBIT_FORMAT:
        raise ValueError(f"{model_dir} is not a {LOWBIT_FORMAT} artifact (format={artifact.get('format')!r})")
    return artifact


def _rotation_for(state: dict[str, Any], device: torch.device):
    quantizer = make_quantizer(state["out_features"], state["weight_spec"])
    with torch.no_grad():
        quantizer.rotation.hadamard.signs.copy_(state["out_signs"])
        quantizer.rotation.givens.theta.copy_(state["out_theta"])
    return quantizer.rotation.to(device).eval()


@torch.no_grad()
def dequantize_layer(state: dict[str, Any], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """One artifact layer -> dense weight [out, in] in the original (unrotated) domain."""
    in_features, out_features = state["in_features"], state["out_features"]
    fmt = state["fmt"]
    blocks = out_features // BLOCK
    if fmt == "int8":
        codes = state["codes"].to(device).float().reshape(in_features, blocks, BLOCK)
        z = codes * state["scale"].to(device).float()[..., None]
    elif fmt == "nvfp4":
        codes = unpack_e2m1(state["weight_packed"].to(device)).reshape(in_features, blocks, BLOCK)
        stored = state["weight_scale"].to(device).reshape(in_features, out_features // NVFP4_GROUP)
        global_scale = float(state["weight_global_scale"])
        z = nvfp4_decode(codes, stored, global_scale)
    elif fmt in ("mxfp8", "mxfp4"):
        elem = "e2m1" if fmt == "mxfp4" else "e4m3"
        codes = state["codes"].to(device)
        if elem == "e2m1":
            codes = unpack_e2m1(codes)
        codes = codes.reshape(in_features, blocks, BLOCK)
        z = mx_decode(codes, state["exponent"].to(device), elem)
    elif fmt in ("fp8", "bfp8"):
        # W8A16: rows of the rotated domain are input indices; codes are [in, out] float8 with fp16 scales.
        codes = state["codes"].to(device).reshape(in_features, blocks, BLOCK)
        z = decode_fp8(codes, state["scale"].to(device), granularity_for(fmt, "weight_only"))
    else:
        raise ValueError(f"unknown low-bit format {fmt!r}")
    rotation = _rotation_for(state, device)
    weight_t = rotation.inverse(z).reshape(in_features, out_features)
    return weight_t.T.contiguous().to(dtype)


def load_lowbit_model(
    model_dir: str | Path,
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
) -> tuple[nn.Module, Any]:
    """Build the stock HF model for the artifact's arch and swap in dequantized linears."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoProcessor
    from transformers.modeling_utils import no_init_weights

    model_dir = Path(model_dir)
    spec = spec_for_model_dir(model_dir)
    config = AutoConfig.from_pretrained(model_dir)
    artifact = load_lowbit_artifact(model_dir)
    _check_artifact_matches(artifact, spec, config)
    layers = artifact["layers"]
    dense = artifact["dense_state"]
    target = torch.device(device)

    with torch.device(device), no_init_weights(), init_empty_weights(include_buffers=False):
        model = spec.model_class()._from_config(config, torch_dtype=dtype)

    for name, state in layers.items():
        weight = dequantize_layer(state, target, dtype)
        bias_key = f"{name}.bias"
        has_bias = bias_key in dense
        linear = nn.Linear(
            state["in_features"], state["out_features"], bias=has_bias, device=target, dtype=dtype
        )
        with torch.no_grad():
            linear.weight.copy_(weight)
            if has_bias:
                linear.bias.copy_(dense[bias_key].to(device=target, dtype=dtype))
        _replace_module(model, name, linear)

    bias_keys = {f"{name}.bias" for name in layers}
    to_load = {key: value.to(device) for key, value in dense.items() if key not in bias_keys}
    missing, unexpected = model.load_state_dict(to_load, strict=False, assign=True)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in dense state: {unexpected[:5]}")
    owned_prefixes = tuple(f"{name}." for name in layers)
    uncovered = [key for key in missing if not key.startswith(owned_prefixes)]
    if uncovered:
        raise RuntimeError(f"Model keys without a stored tensor: {uncovered[:5]}")

    if artifact["quant"].get("quantize_activation"):
        # W8A8 / W4A4: quantize the input of every low-bit Linear per token (dynamic, no calibration).
        install_activation_hooks(model, list(layers), artifact["fmt"])

    model.eval()
    processor = AutoProcessor.from_pretrained(model_dir)
    return model, processor
