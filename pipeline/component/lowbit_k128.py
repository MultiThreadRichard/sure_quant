"""Shared pieces of the W8A8 / W4A4 low-bit path (artifact layout k128_lowbit_v2).

This path follows the existing W4A4 v2 pipeline (component/w4a4_calibrate.py): one Hadamard+Givens rotation R
per layer, applied along the input dimension K in 128-wide blocks to both the activation and the weight.
Then y = (R x)(R w)^T, so the output needs no inverse rotation. Only the element quantizer differs from int4:

    int8   BlockUniformQuantizer(8)  per 128-block, symmetric, scale = amax * clip / 127
    mxfp8  MXBlockQuantizer("e4m3")  32-element groups inside each 128-block, E8M0 scale
    mxfp4  MXBlockQuantizer("e2m1")  32-element groups inside each 128-block, E8M0 scale
    nvfp4  NVFP4BlockQuantizer(g)    16-element groups inside each 128-block, FP8 scale, fixed global g

The same quantizer objects are used for calibration, export and inference, so a format behaves the same
in every mode. The weight is stored already rotated; inference only rotates the activation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from component import w4a4_int_ref as ref
from component.lowbit_quant import (
    MXBlockQuantizer,
    NVFP4BlockQuantizer,
    mx_decode,
    mx_encode,
    nvfp4_decode,
    nvfp4_encode,
    pack_e2m1,
    unpack_e2m1,
)
from component.lowbit_fp8 import Fp8ScaleQuantizer, decode as decode_fp8, encode as encode_fp8, granularity_for
from quant.fake_quant import BlockUniformQuantizer

LAYOUT = "k128_lowbit_v2"
ARTIFACT_FILE = "k128_lowbit.pt"
BLOCK = 128
FORMAT_BITS = {"int8": 8, "mxfp8": 8, "mxfp4": 4, "nvfp4": 4, "fp8": 8, "bfp8": 8}
FORMATS = tuple(FORMAT_BITS)


def mode_name(fmt: str) -> str:
    """int8 and mxfp8 are W8A8; mxfp4 and nvfp4 are W4A4."""
    bits = FORMAT_BITS[fmt]
    return f"w{bits}a{bits}"


def element_quantizer(fmt: str, clip: float, global_scale: float | None = None, role: str = "weight") -> nn.Module:
    """The one quantizer used everywhere: forward(z [N, M, 128]) -> (z_hat, scale).

    role ("weight" or "act") only matters for bfp8, whose block shape differs between weights and activations.
    """
    if fmt not in FORMAT_BITS:
        raise ValueError(f"unknown format {fmt!r}, expected one of {FORMATS}")
    if fmt in ("fp8", "bfp8"):
        return Fp8ScaleQuantizer(granularity_for(fmt, role), clip_ratio=clip)
    if fmt == "int8":
        return BlockUniformQuantizer(8, scale_granularity="per_vector_block", clip_ratio=clip)
    if fmt == "mxfp8":
        return MXBlockQuantizer("e4m3", clip_ratio=clip)
    if fmt == "mxfp4":
        return MXBlockQuantizer("e2m1", clip_ratio=clip)
    if global_scale is None:
        raise ValueError("nvfp4 needs a fixed global scale")
    return NVFP4BlockQuantizer(global_scale, clip_ratio=clip)


@torch.no_grad()
def quantize_z(z: torch.Tensor, fmt: str, clip: float, global_scale: float | None = None,
               role: str = "weight") -> torch.Tensor:
    """Fake-quantize z [N, M, 128] with the format's quantizer; same shape out (float32)."""
    return element_quantizer(fmt, clip, global_scale, role)(z)[0].detach()


@torch.no_grad()
def encode_weight(z: torch.Tensor, fmt: str, clip: float, global_scale: float | None) -> dict[str, Any]:
    """Rotated weight blocks z [N, nb, 128] -> stored codes and scales (flat codes [N, K])."""
    n, nb, width = z.shape
    k = nb * width
    if fmt in ("fp8", "bfp8"):
        codes, stored = encode_fp8(z, granularity_for(fmt, "weight"), clip_ratio=clip)
        return {"weight_codes": codes.reshape(n, k), "weight_scale": stored}
    if fmt == "int8":
        _, scale = element_quantizer(fmt, clip)(z)
        codes = torch.round(z / scale[..., None]).clamp(-128, 127).to(torch.int8).reshape(n, k)
        return {"weight_codes": codes, "weight_scale": scale.float()}
    if fmt in ("mxfp8", "mxfp4"):
        elem = "e4m3" if fmt == "mxfp8" else "e2m1"
        codes, exponent = mx_encode(z, elem, clip_ratio=clip)
        codes = codes.reshape(n, k)
        if elem == "e2m1":
            codes = pack_e2m1(codes)
        return {"weight_codes": codes, "weight_exponent": exponent}
    codes, stored = nvfp4_encode(z, global_scale, clip_ratio=clip)
    return {
        "weight_codes": pack_e2m1(codes.reshape(n, k)),
        "weight_scale": stored,
        "weight_global_scale": float(global_scale),
    }


@torch.no_grad()
def decode_weight(layer: dict[str, Any]) -> torch.Tensor:
    """Stored layer -> dense weight [out, in] in the rotated domain (float32)."""
    fmt = layer["fmt"]
    n, k = layer["out_features"], layer["in_features"]
    nb = k // BLOCK
    codes = layer["weight_codes"]
    if fmt in ("fp8", "bfp8"):
        values = decode_fp8(codes.reshape(n, nb, BLOCK), layer["weight_scale"], granularity_for(fmt, "weight"))
        return values.reshape(n, k)
    if fmt == "int8":
        values = codes.float().reshape(n, nb, BLOCK) * layer["weight_scale"].float()[..., None]
        return values.reshape(n, k)
    if fmt in ("mxfp8", "mxfp4"):
        if fmt == "mxfp4":
            codes = unpack_e2m1(codes).reshape(n, nb, BLOCK)
            elem = "e2m1"
        else:
            codes = codes.reshape(n, nb, BLOCK)
            elem = "e4m3"
        return mx_decode(codes, layer["weight_exponent"], elem).reshape(n, k)
    codes = unpack_e2m1(codes).reshape(n, nb, BLOCK)
    return nvfp4_decode(codes, layer["weight_scale"], float(layer["weight_global_scale"])).reshape(n, k)


def rotate_activation(x2: torch.Tensor, signs: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """x2 [T, K] -> rotated blocks [T, K/128, 128] (same R as the weight)."""
    return ref.rotate(x2.float(), signs.float(), theta.float())


class LowbitK128Linear(nn.Module):
    """Linear layer of a k128_lowbit_v2 artifact: rotate the input, fake-quantize it, multiply by the
    dequantized rotated weight. Same call signature as nn.Linear."""

    def __init__(self, layer: dict[str, Any], bias: torch.Tensor | None, *, device, dtype=torch.float16):
        super().__init__()
        self.in_features = int(layer["in_features"])
        self.out_features = int(layer["out_features"])
        self.fmt = layer["fmt"]
        self.act_clip = float(layer["act_clip"])
        self.act_global = layer.get("act_global")
        self.register_buffer("act_signs", layer["act_signs"].to(device=device, dtype=torch.float32).contiguous())
        self.register_buffer("act_theta", layer["act_theta"].to(device=device, dtype=torch.float32).contiguous())
        self.register_buffer("weight", decode_weight(layer).to(device=device, dtype=dtype).contiguous())
        if bias is None:
            self.register_buffer("bias", None)
        else:
            self.register_buffer("bias", bias.to(device=device, dtype=dtype).contiguous())
        self.act_quantizer = element_quantizer(self.fmt, self.act_clip, self.act_global, role="act")

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.in_features)
        z = rotate_activation(x2, self.act_signs, self.act_theta)
        xq = self.act_quantizer(z)[0].reshape(x2.shape[0], self.in_features).to(self.weight.dtype)
        y = F.linear(xq, self.weight, self.bias)
        return y.reshape(*lead, self.out_features)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, fmt={self.fmt}"


def is_k128_lowbit_dir(model_dir: str | Path) -> bool:
    return (Path(model_dir) / ARTIFACT_FILE).is_file()


def load_k128_artifact(model_dir: str | Path) -> dict[str, Any]:
    artifact = torch.load(Path(model_dir) / ARTIFACT_FILE, map_location="cpu", weights_only=True)
    if artifact.get("format") != LAYOUT:
        raise ValueError(f"{model_dir} is not a {LAYOUT} artifact (format={artifact.get('format')!r})")
    return artifact


def load_k128_lowbit_model(model_dir: str | Path, *, device: str = "cuda", dtype: torch.dtype = torch.float16):
    """Build the stock HF model and swap in LowbitK128Linear for every stored layer."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoProcessor
    from transformers.modeling_utils import no_init_weights

    from component.inference import _check_artifact_matches, _replace_module
    from component.model_spec import spec_for_model_dir

    model_dir = Path(model_dir)
    spec = spec_for_model_dir(model_dir)
    config = AutoConfig.from_pretrained(model_dir)
    artifact = load_k128_artifact(model_dir)
    _check_artifact_matches(artifact, spec, config)
    layers = artifact["layers"]
    dense = artifact["dense_state"]

    with torch.device(device), no_init_weights(), init_empty_weights(include_buffers=False):
        model = spec.model_class()._from_config(config, torch_dtype=dtype)
    for name, layer in layers.items():
        bias_key = f"{name}.bias"
        bias = dense[bias_key] if bias_key in dense else None
        _replace_module(model, name, LowbitK128Linear(layer, bias, device=device, dtype=dtype))

    bias_keys = {f"{name}.bias" for name in layers}
    to_load = {key: value.to(device) for key, value in dense.items() if key not in bias_keys}
    missing, unexpected = model.load_state_dict(to_load, strict=False, assign=True)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in dense state: {unexpected[:5]}")
    owned_prefixes = tuple(f"{name}." for name in layers)
    uncovered = [key for key in missing if not key.startswith(owned_prefixes)]
    if uncovered:
        raise RuntimeError(f"Model keys without a stored tensor: {uncovered[:5]}")
    model.eval()
    processor = AutoProcessor.from_pretrained(model_dir)
    return model, processor
