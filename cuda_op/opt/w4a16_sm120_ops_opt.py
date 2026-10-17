"""Loader for the SM120-specific SureQuant W4A16 CUDA ops.

Builds (once, cached) and imports the extension produced from
``w4a16_sm120_ops_opt.cu``, the RTX 6000D (sm_120) re-implementation of the W4A16
kernels.  The compute contract is identical to :mod:`w4a16_ops`, so
:func:`w4a16_gemm_sm120` is a drop-in replacement for ``w4a16_ops.w4a16_gemm``.

Design notes, hardware measurements and benchmark results are in
``w4a16_sm120_kernel_design.md``.
"""
from __future__ import annotations

import os
from pathlib import Path

from torch.utils import cpp_extension

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "w4a16_sm120_ops_opt.cu"
# A separate build cache from w4a16_ops.py's ``build/``: the two extensions must
# not share a directory, because cpp_extension keys the cache on the extension
# name and a stale .so from the other module would otherwise be picked up.
_BUILD_DIR = _HERE / "build_sm120_ops_opt"

# The kernels here are written against the RTX 6000D (sm_120 / compute_120)
# only -- see the design note for why (the whole point is to exploit this
# part's SM count, L2 size and measured tensor-core ratios).  The trailing
# "+PTX" embeds compute_120 PTX so the driver can JIT onto other 12.x devices;
# on anything else this extension will fail with "no kernel image is available
# for execution on the device", which is intentional rather than a fallback to
# the slower generic path.  Override TORCH_CUDA_ARCH_LIST to build elsewhere.
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0+PTX")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(_BUILD_DIR))

_CUDA_FLAGS = ["-O3"]
_tune = os.environ.get("W4A16_SM120_TUNE")
if _tune:   # e.g. W4A16_SM120_TUNE=SM120_STAGES=8
    _CUDA_FLAGS += [f"-D{kv}" for kv in _tune.split(",") if kv]

# Pinned for the same reason as base/w4a16_ops.py: the setdefault above is
# import-order dependent, so the path must be explicit.  See cuda_op/dev-op-version.md.
(_BUILD_DIR / "w4a16_sm120_ops_opt").mkdir(parents=True, exist_ok=True)

_ext = cpp_extension.load(
    name="w4a16_sm120_ops_opt",
    sources=[str(_SRC)],
    extra_cuda_cflags=_CUDA_FLAGS,
    extra_cflags=["-O3"],
    build_directory=str(_BUILD_DIR / "w4a16_sm120_ops_opt"),
    verbose=False,
)


# --- public API -----------------------------------------------------------
def w4a16_gemm_sm120(A, B_packed, scale):
    """int4 x fp16 dequant GEMM, SM120-tuned.

    A         : [M, K] fp16  (activations)
    B_packed  : [K, N//2] uint8  (signed twos-complement int4, 2/byte)
    scale     : [K, N//128] fp32  (per_vector_block, k-dependent)
    returns   : [M, N] fp16  (pre-rotation output z = A @ W_rot)

    M may be any value (rows past a block-tile boundary are zero-filled);
    K must be a multiple of 32 and N a multiple of 128.
    """
    return _ext.w4a16_gemm_sm120(A.contiguous(), B_packed.contiguous(), scale.contiguous())


def w4a16_gemv_sm120(x, B_packed, scale):
    """int4 x fp16 GEMV for decode, SM120-tuned.

    Accepts either a [K] vector or an [M, K] matrix with M in [1, 4]; both
    return fp16.

    x         : [K] or [M, K] fp16 , M <= 4
    B_packed  : [K, N//2] uint8
    scale     : [K, N//128] fp32
    returns   : [N] or [M, N] fp16  (pre-rotation output z = x @ W_rot)
    """
    squeeze = x.dim() == 1
    x2 = x.unsqueeze(0) if squeeze else x
    y = _ext.w4a16_gemv_sm120(x2.contiguous(), B_packed.contiguous(), scale.contiguous())
    return y.squeeze(0) if squeeze else y


def inverse_rotate_sm120(z, signs, theta):
    """Apply R^{-1} per 128-wide output block (Givens^-1 then Hadamard^-1), SM120-tuned.

    Drop-in for ``w4a16_ops.inverse_rotate``: same arguments, same result.  The
    difference is that the cos/sin of ``theta`` is evaluated inside the kernel
    instead of by two elementwise torch kernels, and the butterfly runs in
    registers with warp shuffles instead of through shared memory with a barrier
    per stage.  See the design note for the measurements.

    z      : [M, N] fp16
    signs  : [N//128, 128] fp32  (+-1 hadamard signs buffer)
    theta  : [N//128, 448] fp32  (full-butterfly givens angles)
    returns: [M, N] fp16
    """
    return _ext.inverse_rotate_sm120(z.contiguous(), signs.contiguous(), theta.contiguous())
