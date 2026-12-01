"""Dynamic activation fake-quantization for the W8A8 and W4A4 low-bit modes (pure PyTorch).

Activations are quantized per token at inference time, so no activation calibration is needed. Each row
(token) is split into groups along the input dimension:

* int8:   symmetric int8, groups of 128 columns, FP32 scale = amax / 127 per group.
* mxfp8:  FP8 E4M3 elements, groups of 32, OCP E8M0 scale (same as the weight path).
* mxfp4:  FP4 E2M1 elements, groups of 32, OCP E8M0 scale.
* nvfp4:  FP4 E2M1 elements, groups of 16, FP8 stored scale, plus a per-tensor global scale recomputed
          from the current input (448 * 6 / amax). This is the dynamic NVFP4 input convention.

No rotation is applied to activations in this version (see design-bittype 8.14).

Modes: the weight format names the activation format of the same name; int8 and mxfp8 are W8A8, mxfp4
and nvfp4 are W4A4.
"""

from __future__ import annotations

import torch
from torch import nn

from component.lowbit_quant import (
    mx_decode,
    mx_encode,
    nvfp4_decode,
    nvfp4_encode,
    nvfp4_global_scale,
)

INT8_GROUP = 128
MX_BLOCK = 128  # MX sub-blocks of 32 are taken inside 128-column chunks
ACT_FORMATS = ("int8", "mxfp8", "mxfp4", "nvfp4")
ACT_BITS = {"int8": 8, "mxfp8": 8, "mxfp4": 4, "nvfp4": 4, "fp8": 8, "bfp8": 8}


def activation_mode(fmt: str, quantize_activation: bool) -> str:
    """Name of the quantization mode, e.g. 'w8a8' or 'w4a16'."""
    weight_bits = ACT_BITS[fmt]
    act_bits = ACT_BITS[fmt] if quantize_activation else 16
    return f"w{weight_bits}a{act_bits}"


def _check_width(width: int) -> None:
    if width % MX_BLOCK:
        raise ValueError(f"activation width {width} must be divisible by {MX_BLOCK}")


@torch.no_grad()
def fake_quant_activation(x: torch.Tensor, fmt: str) -> torch.Tensor:
    """Quantize and dequantize activations of shape [..., in] per token; same shape and dtype out."""
    if fmt not in ACT_FORMATS:
        raise ValueError(f"unknown activation format {fmt!r}, expected one of {ACT_FORMATS}")
    shape, dtype = x.shape, x.dtype
    width = shape[-1]
    _check_width(width)
    x2 = x.reshape(-1, width).float()
    tokens = x2.shape[0]

    if fmt == "int8":
        groups = x2.reshape(tokens, width // INT8_GROUP, INT8_GROUP)
        amax = groups.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
        q = torch.round(groups / scale).clamp(-128, 127)
        out = (q * scale).reshape(tokens, width)
    elif fmt in ("mxfp8", "mxfp4"):
        elem = "e4m3" if fmt == "mxfp8" else "e2m1"
        blocks = x2.reshape(tokens, width // MX_BLOCK, MX_BLOCK)
        codes, exponent = mx_encode(blocks, elem)
        out = mx_decode(codes, exponent, elem).reshape(tokens, width)
    else:  # nvfp4
        amax = float(x2.abs().max())
        global_scale = nvfp4_global_scale(amax) if amax > 0 else 1.0
        blocks = x2.reshape(tokens, width // MX_BLOCK, MX_BLOCK)
        codes, stored = nvfp4_encode(blocks, global_scale)
        out = nvfp4_decode(codes, stored, global_scale).reshape(tokens, width)
    return out.reshape(shape).to(dtype)


def install_activation_hooks(model: nn.Module, layer_names: list[str], fmt: str) -> list:
    """Register a forward pre-hook on each named Linear that quantizes its input. Returns the handles."""
    if fmt not in ACT_FORMATS:
        raise ValueError(f"unknown activation format {fmt!r}")

    def hook(_module, inputs):
        return (fake_quant_activation(inputs[0], fmt),) + tuple(inputs[1:])

    handles = []
    for name in layer_names:
        handles.append(model.get_submodule(name).register_forward_pre_hook(hook))
    return handles
