"""SureQuantizer construction, kernel-format rotation parameters, and INT4 code generation."""

from __future__ import annotations

from typing import Any

import torch

from model.sure_quantizer import SureQuantizer
from ops.block_ops import blockify

BLOCK_SIZE = 128
NUM_PAIRS = 448  # full butterfly over a 128-wide block: 7 stages x 64 pairs


def make_quantizer(dim: int, spec: dict[str, Any]) -> SureQuantizer:
    return SureQuantizer(
        dim=dim,
        block_size=spec["block_size"],
        num_bits=spec["num_bits"],
        order=spec["order"],
        rotation_strategy=spec["rotation_strategy"],
        scale_granularity=spec["scale_granularity"],
        clip_ratio=spec["clip_ratio"],
    )


def kernel_rotation_params(quantizer: SureQuantizer) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (signs [M,128], theta [M,448]) in fp32 for inverse_rotate_sm120."""
    if quantizer.order != "hadamard_givens":
        raise ValueError(f"opt2 inverse_rotate requires order hadamard_givens, got {quantizer.order}")
    rotation = quantizer.rotation
    signs = rotation.hadamard.signs.detach().float().contiguous()
    theta = rotation.givens.theta.detach().float().contiguous()
    if signs.shape[1] != BLOCK_SIZE or theta.shape[1] != NUM_PAIRS:
        raise ValueError(f"unsupported block layout: signs {tuple(signs.shape)}, theta {tuple(theta.shape)}")
    return signs, theta


@torch.no_grad()
def weight_int4_codes(
    quantizer: SureQuantizer, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a calibrated weight straight from its rotated domain.

    weight: nn.Linear weight [out, in]. Returns int8 codes [in, out] (signed, [-8, 7])
    and fp32 per-block scales [in, out // 128]. Scales come from the rotated tensor z
    itself, so clip_ratio < 1 does not introduce a second quantization round trip.
    """
    quantizer.eval()
    weight_t = weight.detach().T.contiguous()
    z = quantizer.rotation(blockify(weight_t, quantizer.block_size))
    _, scale = quantizer.quantizer(z)
    scale_bc = quantizer.quantizer.broadcast_scale(scale)
    codes = torch.round(z / scale_bc).clamp(quantizer.quantizer.qmin, quantizer.quantizer.qmax)
    return codes.to(torch.int8).reshape(weight_t.shape), scale.float().contiguous()
