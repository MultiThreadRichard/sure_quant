"""[NOT ENABLED] Python entry for the fused decode kernel in cuda_op/opt2/w4a4_qwen_fused_sm120.cu (Qwen2.5-VL only)."""

from __future__ import annotations

import torch

from .cuda_ext import _load
from .paths import REPO_ROOT

QWEN_FUSED_CUDA_SOURCE = REPO_ROOT / "cuda_op" / "opt2" / "w4a4_qwen_fused_sm120.cu"
INT4_QMAX = 7


def _ext():
    return _load("w4a4_qwen_fused_sm120", QWEN_FUSED_CUDA_SOURCE)


def fused_act_gemv(
    x: torch.Tensor,
    signs: torch.Tensor,
    ang: torch.Tensor,
    clip: float,
    packed: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor | None = None,
) -> torch.Tensor:
    """x [1,K] fp16 -> y [1,N] fp16, equal to act_quant_int4 followed by w4a4_gemv for M = 1."""
    return _ext().w4a4_qwen_fused_gemv_sm120(x.contiguous(), signs, ang, float(clip), INT4_QMAX, packed, scale, zero)
