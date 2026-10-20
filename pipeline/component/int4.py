"""Signed INT4 (two's complement) packing: two values per uint8, low nibble = even column."""

from __future__ import annotations

import torch


def pack_signed_int4(codes: torch.Tensor) -> torch.Tensor:
    """codes [K, N] integer tensor in [-8, 7] -> uint8 [K, N // 2]."""
    if codes.shape[-1] % 2:
        raise ValueError(f"last dimension must be even, got {codes.shape[-1]}")
    nibbles = (codes.to(torch.int16) & 0xF).to(torch.uint8)
    return nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)


def unpack_signed_int4(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [K, N // 2] -> int8 [K, N] with values in [-8, 7]."""
    low = (packed & 0xF).to(torch.int8)
    high = ((packed >> 4) & 0xF).to(torch.int8)
    values = torch.stack((low, high), dim=-1).flatten(-2)
    return torch.where(values >= 8, values - 16, values)
