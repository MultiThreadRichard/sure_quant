"""Pure-PyTorch element quantizers for the low-bit formats (mxfp8 / mxfp4 with OCP E8M0 scales).

int8 needs no new code: ``quant/fake_quant.py:BlockUniformQuantizer(num_bits=8)`` already provides the
symmetric per-vector-block quantizer used by the W4A16 pipeline. This module adds the MX block quantizer
(32-column sub-blocks inside each 128-column rotated block) and the E2M1 nibble packing.

OCP rule (design-bittype.md 8.3 / 8.4.1): for a sub-block with amax > 0,
    e = floor(log2(clip * amax)) - emax,  clamped to [-127, 127];   scale = 2**e
with emax = 8 for E4M3 and 2 for E2M1. Elements are divided by the scale, saturated to the element maximum
(448 / 6), then rounded to the element grid. amax == 0 gives e = -127 and all codes 0.
"""

from __future__ import annotations

import torch
from torch import nn

MX_GROUP = 32
E8M0_BIAS = 127
FP8_E4M3_MAX = 448.0
FP4_E2M1_MAX = 6.0
# element format -> (emax, element maximum)
MX_ELEMENTS = {"e4m3": (8, FP8_E4M3_MAX), "e2m1": (2, FP4_E2M1_MAX)}
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

# Decision edges for |x| -> E2M1 magnitude index. Ties follow the existing FP4 rule in
# quant_args.py:cast_to_fp4: 0.25, 1.25, 2.5 and 5.0 fall to the lower value; 0.75, 1.75 and 3.5 to the upper.
_E2M1_EDGES = (
    (0.25, "gt"),
    (0.75, "ge"),
    (1.25, "gt"),
    (1.75, "ge"),
    (2.5, "gt"),
    (3.5, "ge"),
    (5.0, "gt"),
)


def round_e2m1(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Round to the E2M1 grid. Returns (values, codes): values float32 with the input's sign,
    codes uint8 in [0, 15] with the sign in bit 3 (zero is never negative)."""
    x = x.float()
    mag = x.abs()
    index = torch.zeros_like(mag, dtype=torch.long)
    for bound, op in _E2M1_EDGES:
        index += (mag > bound) if op == "gt" else (mag >= bound)
    grid = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=x.device)
    negative = (x < 0) & (index > 0)
    values = torch.where(negative, -grid[index], grid[index])
    codes = (index | (negative.long() << 3)).to(torch.uint8)
    return values, codes


def e2m1_values_from_codes(codes: torch.Tensor) -> torch.Tensor:
    """uint8 codes in [0, 15] -> float32 E2M1 values."""
    grid = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=codes.device)
    magnitude = grid[(codes & 0x7).long()]
    return torch.where((codes & 0x8) != 0, -magnitude, magnitude)


def pack_e2m1(codes: torch.Tensor) -> torch.Tensor:
    """uint8 codes [N, K] (K even) -> uint8 [N, K // 2]; low nibble = even column."""
    if codes.shape[-1] % 2:
        raise ValueError(f"last dimension must be even, got {codes.shape[-1]}")
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def unpack_e2m1(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [N, K // 2] -> uint8 codes [N, K]."""
    low = packed & 0xF
    high = (packed >> 4) & 0xF
    return torch.stack((low, high), dim=-1).flatten(-2)


def _groups(z: torch.Tensor) -> torch.Tensor:
    """[N, M, B] -> [N, M * (B // 32), 32]."""
    n, m, b = z.shape
    if b % MX_GROUP:
        raise ValueError(f"block size {b} must be divisible by {MX_GROUP}")
    return z.reshape(n, m * (b // MX_GROUP), MX_GROUP)


def mx_exponent(zg: torch.Tensor, elem: str, clip_ratio: float) -> torch.Tensor:
    """Unbiased E8M0 exponent per sub-block, shape [..., groups]."""
    emax, _ = MX_ELEMENTS[elem]
    amax = zg.abs().amax(dim=-1) * clip_ratio
    positive = amax > 0
    safe = torch.where(positive, amax, torch.ones_like(amax))
    exponent = torch.floor(torch.log2(safe)) - emax
    exponent = torch.where(positive, exponent, torch.full_like(exponent, -E8M0_BIAS))
    return exponent.clamp(-E8M0_BIAS, E8M0_BIAS)


def _element_round(x: torch.Tensor, elem: str) -> tuple[torch.Tensor, torch.Tensor]:
    """x already divided by the scale. Returns (values float32, codes); codes are float8 (e4m3) or uint8 (e2m1)."""
    _, elem_max = MX_ELEMENTS[elem]
    x = x.clamp(-elem_max, elem_max)
    if elem == "e4m3":
        codes = x.to(torch.float8_e4m3fn)
        return codes.float(), codes
    return round_e2m1(x)


def mx_encode(z: torch.Tensor, elem: str, clip_ratio: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """z [N, M, B] (B divisible by 32) -> (codes [N, M, B], biased E8M0 uint8 exponents [N, M*B//32])."""
    n, m, b = z.shape
    zg = _groups(z.float())
    exponent = mx_exponent(zg, elem, clip_ratio)
    scale = torch.exp2(exponent)[..., None]
    _, codes = _element_round(zg / scale, elem)
    return codes.reshape(n, m, b), (exponent + E8M0_BIAS).to(torch.uint8)


def mx_decode(codes: torch.Tensor, biased_exponent: torch.Tensor, elem: str) -> torch.Tensor:
    """codes [N, M, B] + biased exponents [N, M*B//32] -> float32 values [N, M, B]."""
    n, m, b = codes.shape
    values = e2m1_values_from_codes(codes) if elem == "e2m1" else codes.float()
    values = values.reshape(n, m * (b // MX_GROUP), MX_GROUP)
    scale = torch.exp2(biased_exponent.float() - E8M0_BIAS)[..., None]
    return (values * scale).reshape(n, m, b)


class MXBlockQuantizer(nn.Module):
    """Drop-in replacement for ``SureQuantizer.quantizer``: ``forward(z [N, M, B]) -> (z_hat, scale)``.

    Uses the same straight-through estimator as BlockUniformQuantizer. The exponent is a floor, so its
    gradient is zero and the rotation is learned through the element rounding alone.
    """

    def __init__(self, elem: str, clip_ratio: float = 1.0):
        super().__init__()
        if elem not in MX_ELEMENTS:
            raise ValueError(f"elem must be one of {sorted(MX_ELEMENTS)}, got {elem!r}")
        if not 0.0 < clip_ratio <= 1.0:
            raise ValueError(f"clip_ratio must be in (0, 1], got {clip_ratio}")
        self.elem = elem
        self.clip_ratio = float(clip_ratio)

    def forward(self, z: torch.Tensor):
        if z.dim() != 3:
            raise ValueError(f"z must be 3D [N, M, B], got shape {z.shape}")
        n, m, b = z.shape
        zg = _groups(z)
        exponent = mx_exponent(zg, self.elem, self.clip_ratio)
        scale = torch.exp2(exponent)[..., None]
        values, _ = _element_round(zg / scale, self.elem)
        z_q = (values * scale).reshape(n, m, b)
        z_hat = z + (z_q - z).detach()
        return z_hat, exponent.exp2()


# ---------------------------------------------------------------------------------------------
# NVFP4 (compressed-tensors NVFP4A16 convention): FP4 E2M1 elements, 16-element groups, FP8 E4M3
# stored group scale, one FP32 global scale per tensor. Effective group scale = stored / global.
#   global = 448 * 6 / tensor_amax
#   stored = fp8(min(group_amax * clip / 6 * global, 448)), with zero groups set to 0.125 (the
#            compressed-tensors eps for FP8 scales)
# ---------------------------------------------------------------------------------------------

NVFP4_GROUP = 16
NVFP4_ZERO_SCALE = 0.125
NVFP4_NUMERATOR = FP8_E4M3_MAX * FP4_E2M1_MAX  # 2688


def nvfp4_global_scale(tensor_amax: float) -> float:
    """Global scale for a tensor whose largest absolute value is ``tensor_amax``."""
    return NVFP4_NUMERATOR / max(float(tensor_amax), torch.finfo(torch.float32).tiny)


def nvfp4_stored_scale(zg: torch.Tensor, global_scale: float, clip_ratio: float = 1.0) -> torch.Tensor:
    """zg [..., G, 16] -> FP8 E4M3 stored scales [..., G] (global-scaled, as compressed-tensors stores them)."""
    amax = zg.abs().amax(dim=-1) * clip_ratio
    stored = (amax / FP4_E2M1_MAX * global_scale).clamp(0.0, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    values = stored.float()
    values = torch.where(values == 0, torch.full_like(values, NVFP4_ZERO_SCALE), values)
    return values.to(torch.float8_e4m3fn)


def nvfp4_encode(z: torch.Tensor, global_scale: float, clip_ratio: float = 1.0):
    """z [N, M, B] (B divisible by 16) -> (codes uint8 [N, M, B], stored FP8 scales [N, M*B//16])."""
    n, m, b = z.shape
    if b % NVFP4_GROUP:
        raise ValueError(f"block size {b} must be divisible by {NVFP4_GROUP}")
    zg = z.float().reshape(n, m * (b // NVFP4_GROUP), NVFP4_GROUP)
    stored = nvfp4_stored_scale(zg, global_scale, clip_ratio)
    effective = stored.float() / global_scale
    _, codes = round_e2m1(zg / effective[..., None])
    return codes.reshape(n, m, b), stored


def nvfp4_decode(codes: torch.Tensor, stored: torch.Tensor, global_scale: float) -> torch.Tensor:
    """codes [N, M, B] + stored FP8 scales [N, M*B//16] -> float32 values [N, M, B]."""
    n, m, b = codes.shape
    values = e2m1_values_from_codes(codes).reshape(n, m * (b // NVFP4_GROUP), NVFP4_GROUP)
    effective = stored.float() / global_scale
    return (values * effective[..., None]).reshape(n, m, b)


class NVFP4BlockQuantizer(nn.Module):
    """Drop-in ``SureQuantizer.quantizer`` for NVFP4: ``forward(z [N, M, B]) -> (z_hat, effective scale)``.

    The global scale is a plain float fixed for the layer (see component/lowbit_calibrate.py), so the
    weight state dict keeps its stock keys.
    """

    def __init__(self, global_scale: float, clip_ratio: float = 1.0):
        super().__init__()
        if not 0.0 < clip_ratio <= 1.0:
            raise ValueError(f"clip_ratio must be in (0, 1], got {clip_ratio}")
        self.global_scale = float(global_scale)
        self.clip_ratio = float(clip_ratio)

    def forward(self, z: torch.Tensor):
        if z.dim() != 3:
            raise ValueError(f"z must be 3D [N, M, B], got shape {z.shape}")
        n, m, b = z.shape
        zg = z.reshape(n, m * (b // NVFP4_GROUP), NVFP4_GROUP)
        stored = nvfp4_stored_scale(zg.detach(), self.global_scale, self.clip_ratio)
        effective = stored.float() / self.global_scale
        values, _ = round_e2m1(zg / effective[..., None])
        z_q = (values * effective[..., None]).reshape(n, m, b)
        z_hat = z + (z_q - z).detach()
        return z_hat, effective
