"""Loader for the SureQuant W4A16 custom CUDA ops.

Builds (once, cached) and imports the extension produced from ``w4a16_ops.cu``.
Import this module and call :func:`w4a16_gemm` / :func:`inverse_rotate`.
"""
from __future__ import annotations

import os
from pathlib import Path

from torch.utils import cpp_extension

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "w4a16_ops.cu"
_BUILD_DIR = _HERE / "build"

# This box has both an RTX 4090 (sm_89 / Ada) and an RTX 6000D
# (sm_120 / Blackwell), so build SASS for both.  The trailing "+PTX" on 12.0
# also embeds compute_120 PTX, which the driver can JIT onto other 12.x parts;
# without it a mismatched device fails with
# "no kernel image is available for execution on the device".
# Override with TORCH_CUDA_ARCH_LIST in the environment to build for other GPUs.
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9;12.0+PTX")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(_BUILD_DIR))

# `build_directory` is passed explicitly rather than left to the
# TORCH_EXTENSIONS_DIR setdefault above: every loader under cuda_op/ sets that
# same variable the same way, so whichever one is imported first would otherwise
# decide where *all* of them build -- which is how a single build dir ended up
# holding five different extensions.  Pinning it keeps each version's cache in
# its own directory; see cuda_op/dev-op-version.md.
# `load()` only creates the dir when it derives it itself, so make it first.
(_BUILD_DIR / "w4a16_ops").mkdir(parents=True, exist_ok=True)

_ext = cpp_extension.load(
    name="w4a16_ops",
    sources=[str(_SRC)],
    extra_cuda_cflags=["-O3"],
    extra_cflags=["-O3"],
    build_directory=str(_BUILD_DIR / "w4a16_ops"),
    verbose=False,
)

# --- public API -----------------------------------------------------------
def w4a16_gemm(A, B_packed, scale):
    """int4 x fp16 dequant GEMM.

    A         : [M, K] fp16  (activations)
    B_packed  : [K, N//2] uint8  (signed twos-complement int4, 2/byte)
    scale     : [K, N//128] fp32
    returns   : [M, N] fp16  (pre-rotation output z = A @ W_rot)
    """
    return _ext.w4a16_gemm(A.contiguous(), B_packed.contiguous(), scale.contiguous())


def w4a16_gemm_v2(A, B_packed, scale):
    """v2 int4 x fp16 dequant GEMM (BK=64 pipelined) for compute-bound prefill.

    Same signature as :func:`w4a16_gemm`.
    """
    return _ext.w4a16_gemm_v2(A.contiguous(), B_packed.contiguous(), scale.contiguous())


def w4a16_gemm_v3(A, B_packed, scale):
    """v3 int4 x fp16 dequant GEMM (BK=32 pipelined, 2 blocks/SM).

    Same signature as :func:`w4a16_gemm`.
    """
    return _ext.w4a16_gemm_v3(A.contiguous(), B_packed.contiguous(), scale.contiguous())


def w4a16_gemv(x, B_packed, scale):
    """int4 x fp16 GEMV for decode (M == 1).

    x        : [K] fp16
    B_packed : [K, N//2] uint8
    scale    : [K, N//128] fp32
    returns  : [N] fp16  (pre-rotation z = x @ W_rot)
    """
    y_f32 = _ext.w4a16_gemv(x.contiguous(), B_packed.contiguous(), scale.contiguous())
    return y_f32.half()


def inverse_rotate(z, signs, theta):
    """Apply R^{-1} per 128-wide output block (Givens^-1 then Hadamard^-1).

    z     : [M, N] fp16
    signs : [N//128, 128] fp32  (+-1 hadamard signs buffer)
    theta : [N//128, 448] fp32  (full-butterfly givens angles)
    returns : [M, N] fp16
    """
    theta_cos = theta.cos()
    theta_sin = -theta.sin()
    return _ext.inverse_rotate(
        z.contiguous(), signs.contiguous(), theta_cos.contiguous(), theta_sin.contiguous()
    )
