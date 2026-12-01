"""FP8 E4M3 element quantizers with fp16 scales (fp8 and bfp8), pure PyTorch.

The quantizer sees rotated blocks z [R, M, 128], where R is the rotated row axis and M the number of
128-wide blocks along the rotated axis. Granularity depends on the format and the role:

  fp8  "row"        one scale per row over all M*128 values (per-channel; per output row for W8A8 weights,
                    per token for W8A8 activations, per input index for W8A16 weights).
  bfp8 "tile"       128 consecutive rows share one scale per block (W8A8 weight: 128 output rows x 128 K
                    columns; W8A16 weight: 128 input indices x 128 output columns). R must be a multiple of 128.
  bfp8 "row_block"  one scale per row per block (W8A8 activation: 1 token x 128 columns).

Scale rule: scale = fp16(amax * clip / 448), with a floor at the fp16 smallest normal, so that a zero block
decodes to zero. The scale is rounded to fp16 before the division, and the same rounding is used when the
codes are encoded and when they are decoded. The quantizer is straight-through, like BlockUniformQuantizer.
"""

from __future__ import annotations

import torch
from torch import nn

FP8_MAX = 448.0
FP16_FLOOR = float(torch.finfo(torch.float16).tiny)
TILE = 128
GRANULARITIES = ("row", "tile", "row_block")


ROLES = ("weight", "weight_only", "act")


def granularity_for(fmt: str, role: str) -> str:
    """Granularity by format and role.

    weight       W8A8 weight (rows = output channels): fp8 per row; bfp8 128x128 tiles.
    weight_only  W8A16 weight (rows = input indices, blocks along the output axis): fp8 per row;
                 bfp8 1x128 blocks. A 128-row tile cannot be formed by the row-minibatch rotation fit.
    act          W8A8 activation (rows = tokens): fp8 per row; bfp8 1x128 blocks.
    """
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    if fmt == "fp8":
        return "row"
    if fmt == "bfp8":
        return "tile" if role == "weight" else "row_block"
    raise ValueError(f"not an FP8 format: {fmt!r}")


def _check(z: torch.Tensor, granularity: str) -> None:
    if z.dim() != 3:
        raise ValueError(f"z must be 3D [R, M, B], got shape {tuple(z.shape)}")
    if granularity not in GRANULARITIES:
        raise ValueError(f"granularity must be one of {GRANULARITIES}, got {granularity!r}")
    if granularity == "tile" and z.shape[0] % TILE:
        raise ValueError(f"tile granularity needs the row count divisible by {TILE}, got {z.shape[0]}")


def _fp16(x: torch.Tensor) -> torch.Tensor:
    return x.clamp_min(FP16_FLOOR).half().float()


@torch.no_grad()
def stored_scale(z: torch.Tensor, granularity: str, clip_ratio: float = 1.0) -> torch.Tensor:
    """Stored fp16 scales (as float32 values): [R] for row, [R/128, M] for tile, [R, M] for row_block."""
    _check(z, granularity)
    r, m, b = z.shape
    if granularity == "row":
        amax = z.abs().reshape(r, m * b).amax(dim=-1)
    elif granularity == "row_block":
        amax = z.abs().amax(dim=-1)
    else:
        amax = z.abs().reshape(r // TILE, TILE, m, b).amax(dim=(1, 3))
    return _fp16(amax * clip_ratio / FP8_MAX)


def broadcast(stored: torch.Tensor, granularity: str, r: int, m: int) -> torch.Tensor:
    """Stored scales -> a tensor broadcastable to [R, M, B]."""
    if granularity == "row":
        return stored.reshape(r, 1, 1)
    if granularity == "row_block":
        return stored.reshape(r, m, 1)
    return stored.repeat_interleave(TILE, dim=0).reshape(r, m, 1)


@torch.no_grad()
def encode(z: torch.Tensor, granularity: str, clip_ratio: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """z [R, M, B] -> (FP8 codes [R, M, B] float8_e4m3fn, stored fp16 scales)."""
    stored = stored_scale(z, granularity, clip_ratio)
    scale = broadcast(stored, granularity, z.shape[0], z.shape[1])
    codes = (z.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return codes, stored.half()


@torch.no_grad()
def decode(codes: torch.Tensor, stored: torch.Tensor, granularity: str) -> torch.Tensor:
    """FP8 codes [R, M, B] + stored scales -> float32 values [R, M, B]."""
    r, m, _ = codes.shape
    return codes.float() * broadcast(stored.float(), granularity, r, m)


class Fp8ScaleQuantizer(nn.Module):
    """forward(z [R, M, B]) -> (z_hat, scale): the same interface as BlockUniformQuantizer."""

    def __init__(self, granularity: str, clip_ratio: float = 1.0):
        super().__init__()
        if granularity not in GRANULARITIES:
            raise ValueError(f"granularity must be one of {GRANULARITIES}, got {granularity!r}")
        if not 0.0 < clip_ratio <= 1.0:
            raise ValueError(f"clip_ratio must be in (0, 1], got {clip_ratio}")
        self.granularity = granularity
        self.clip_ratio = float(clip_ratio)

    def forward(self, z: torch.Tensor):
        _check(z, self.granularity)
        r, m, _ = z.shape
        stored = stored_scale(z.detach(), self.granularity, self.clip_ratio)
        scale = broadcast(stored, self.granularity, r, m)
        x = (z / scale).clamp(-FP8_MAX, FP8_MAX)
        z_q = x.to(torch.float8_e4m3fn).float() * scale
        z_hat = z + (z_q - z).detach()
        return z_hat, scale
