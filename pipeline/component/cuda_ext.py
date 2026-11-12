"""Build and expose the opt2 SM120 W4A16 kernels from pipeline/build (source is read-only)."""

from __future__ import annotations

import os

import torch
from torch.utils import cpp_extension

from .paths import ACT_CUDA_SOURCE, BUILD_DIR, CUDA_SOURCE, RMSNORM_CUDA_SOURCE, W4A4_CUDA_SOURCE

_EXTS: dict[str, object] = {}
_ARCH_LIST = "12.0+PTX"


def _load(name: str, source) -> object:
    if name not in _EXTS:
        os.environ["TORCH_CUDA_ARCH_LIST"] = _ARCH_LIST
        build_dir = BUILD_DIR / name
        build_dir.mkdir(parents=True, exist_ok=True)
        _EXTS[name] = cpp_extension.load(
            name=f"{name}_pipeline",
            sources=[str(source)],
            extra_cuda_cflags=["-O3"],
            extra_cflags=["-O3"],
            build_directory=str(build_dir),
            verbose=False,
        )
    return _EXTS[name]


def _ext():
    return _load("w4a16_sm120_ops_opt2", CUDA_SOURCE)


def _act_ext():
    return _load("act_quant_sm120", ACT_CUDA_SOURCE)


def _norm_ext():
    return _load("rmsnorm_sm120", RMSNORM_CUDA_SOURCE)


def _w4a4_ext():
    return _load("w4a4_sm120_ops", W4A4_CUDA_SOURCE)


def warm_up() -> None:
    """Build or load the W4A16 kernels used by stage2 so that no compilation happens inside generation."""
    _ext()
    _norm_ext()


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """LlamaRMSNorm over the last dim of fp16 x [..., D]."""
    shape = x.shape
    return _norm_ext().rmsnorm_sm120(x.reshape(-1, shape[-1]).contiguous(), weight.contiguous(), float(eps)).reshape(shape)


def w4a16_gemm(a: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """a [M,K] fp16, packed [K,N/2] uint8, scale [K,N/128] fp32 -> [M,N] fp16 (rotated output domain).

    packed and scale must already be contiguous; the modules that own them guarantee this at load time.
    """
    return _ext().w4a16_gemm_sm120(a.contiguous(), packed, scale)


GEMV_MAX_ROWS = 4  # w4a16_gemv_sm120 rejects M > 4 at runtime


def w4a16_gemv(a: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Decode path for 1 <= M <= GEMV_MAX_ROWS; packed and scale must already be contiguous."""
    return _ext().w4a16_gemv_sm120(a.contiguous(), packed, scale)


def w4a16_matmul(a: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if a.shape[0] <= GEMV_MAX_ROWS:
        return w4a16_gemv(a, packed, scale)
    return w4a16_gemm(a, packed, scale)


_NO_BIAS: dict[torch.device, torch.Tensor] = {}


def _no_bias(device: torch.device) -> torch.Tensor:
    if device not in _NO_BIAS:
        _NO_BIAS[device] = torch.empty(0, dtype=torch.float16, device=device)
    return _NO_BIAS[device]


def inverse_rotate(
    z: torch.Tensor, signs: torch.Tensor, theta: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Apply R^-1 per 128-wide block, then add bias [N] if given.

    z [M,N] fp16 (contiguous), signs [N/128,128] fp32, theta [N/128,448] fp32 (both contiguous).
    """
    if bias is None:
        bias = _no_bias(z.device)
    return _ext().inverse_rotate_sm120(z, signs, theta, bias)


def act_rotate_quant(
    x: torch.Tensor, signs: torch.Tensor, ang: torch.Tensor, clip: float, qmax: int
) -> torch.Tensor:
    """SureQuant activation x_hat in one launch.

    x [M,K] fp16, signs [K/128,128] fp32, ang [K/128,448,2] fp32 holding (cos, sin) of the
    Givens angles, clip ratio, qmax (7 for int4). Returns fp16 [M,K].
    """
    return _act_ext().act_rotate_quant_sm120(x.contiguous(), signs, ang, float(clip), int(qmax))


def w4a4_gemv(
    x: torch.Tensor,
    signs: torch.Tensor,
    ang: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    clip: float,
    qmax: int,
) -> torch.Tensor:
    """act_rotate_quant followed by w4a16_gemv in one op, for 1 <= M <= GEMV_MAX_ROWS.

    Returns [M,N] fp16 in the rotated output domain; packed and scale must already be contiguous.
    """
    return _w4a4_ext().w4a4_gemv_sm120(x.contiguous(), signs, ang, packed, scale, float(clip), int(qmax))
