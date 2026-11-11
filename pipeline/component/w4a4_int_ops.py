"""Python entry points for the integer W4A4 kernels in cuda_op/opt2/w4a4_int_sm120.cu."""

from __future__ import annotations

import torch

from .cuda_ext import _load
from .paths import REPO_ROOT

W4A4_INT_CUDA_SOURCE = REPO_ROOT / "cuda_op" / "opt2" / "w4a4_int_sm120.cu"
GEMV_MAX_ROWS = 8


def _ext():
    return _load("w4a4_int_sm120", W4A4_INT_CUDA_SOURCE)


def theta_to_ang(theta: torch.Tensor) -> torch.Tensor:
    """theta [K/128, 448] -> contiguous fp32 (cos, sin) [K/128, 448, 2]."""
    return torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1).float().contiguous()


def act_quant_int4(
    x: torch.Tensor, signs: torch.Tensor, ang: torch.Tensor, clip: float = 1.0, qmax: int = 7
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """x [M,K] fp16 -> (Q int8 [M,K], S fp32 [M,K/128], WS int16 [M,K/32])."""
    q, s, ws = _ext().act_quant_int4_sm120(x.contiguous(), signs, ang, float(clip), int(qmax))
    return q, s, ws


def w4a4_gemv(
    q: torch.Tensor,
    s: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode path, 1 <= M <= GEMV_MAX_ROWS. zero is the optional int8 [N,K/128] zero point."""
    return _ext().w4a4_gemv_stream_sm120(q, s, packed, scale, zero)


def w4a4_gemm(
    q: torch.Tensor,
    s: torch.Tensor,
    ws: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor | None = None,
) -> torch.Tensor:
    """Prefill path, any M >= 1, N % 64 == 0."""
    return _ext().w4a4_gemm_tc_sm120(q, s, ws, packed, scale, zero)


def w4a4_matmul(
    q: torch.Tensor,
    s: torch.Tensor,
    ws: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor | None = None,
) -> torch.Tensor:
    if q.shape[0] <= GEMV_MAX_ROWS:
        return w4a4_gemv(q, s, packed, scale, zero)
    return w4a4_gemm(q, s, ws, packed, scale, zero)
