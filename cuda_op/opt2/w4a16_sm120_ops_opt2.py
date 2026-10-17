"""Loader for the SM120 W4A16 CUDA ops, "opt2" iteration (decode reduce path).

Same public API and bit-identical numerics as
:mod:`cuda_op.w4a16_sm120_ops_opt`.  The decode (streaming / GEMV) path keeps
its two launches, but the split-K reducer now runs 64 threads per CTA instead of
256: at M=1 the reducer only has ``total/256`` = 16 CTAs, far too few to fill 156
SMs, and halving the block doubles the CTA count for the same element count.
Worth up to 0.71us (~6%) of decode latency and never worse.

The source also carries a *fused* single-launch variant -- the reduction running
in the tail of ``w4a16_gemv_sm120_kernel``, elected by a per-tile atomic counter
-- behind ``-DOPT2_FUSE_REDUCE=1``.  It is bit-identical and fully parallel, but
measurably *slower* than the two-launch path, so it is off by default; see
``w4a16_sm120_splitk_reduce_optimization.md`` for why, and how to reproduce it::

    W4A16_SM120_TUNE=OPT2_FUSE_REDUCE=1 python ...
"""
from __future__ import annotations

import os
from pathlib import Path

from torch.utils import cpp_extension

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "w4a16_sm120_ops_opt2.cu"
# Separate cache dir again: cpp_extension keys the cache on the extension name,
# and sharing a directory with the _opt build would risk picking up its .so.
#
# `build_directory` is passed explicitly rather than relying on this module's
# TORCH_EXTENSIONS_DIR setdefault below, because _opt.py sets the same variable
# the same way: whichever loader is imported first would otherwise decide where
# *both* extensions build.  Importing the bench (which pulls in _opt) before this
# module silently redirected this build into _opt's tree, and a stale .so left
# there made the numbers unreproducible.  Pinning the path makes the two loaders
# independent of import order.
_BUILD_DIR = _HERE / "build_sm120_ops_opt2"

# sm_120 (RTX 6000D) only, with PTX embedded so the driver can JIT onto other
# 12.x parts.  Building for a different arch gives "no kernel image available",
# which is intentional rather than a fallback.  See w4a16_sm120_kernel_design.md.
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0+PTX")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(_BUILD_DIR))

_CUDA_FLAGS = ["-O3"]
_tune = os.environ.get("W4A16_SM120_TUNE")
if _tune:   # e.g. W4A16_SM120_TUNE=SM120_STAGES=8
    _CUDA_FLAGS += [f"-D{kv}" for kv in _tune.split(",") if kv]

# `load()` only creates the build dir when it derives it itself; with an explicit
# `build_directory` it goes straight to opening the lock file, so a cleaned cache
# fails with a bare FileNotFoundError on `.../lock` instead of rebuilding.
(_BUILD_DIR / "w4a16_sm120_ops_opt2").mkdir(parents=True, exist_ok=True)

_ext = cpp_extension.load(
    name="w4a16_sm120_ops_opt2",
    sources=[str(_SRC)],
    extra_cuda_cflags=_CUDA_FLAGS,
    extra_cflags=["-O3"],
    build_directory=str(_BUILD_DIR / "w4a16_sm120_ops_opt2"),
    verbose=False,
)


# --- public API -----------------------------------------------------------
def w4a16_gemm_sm120(A, B_packed, scale):
    """int4 x fp16 dequant GEMM, SM120-tuned.

    A         : [M, K] fp16  (activations)
    B_packed  : [K, N//2] uint8  (signed twos-complement int4, 2/byte)
    scale     : [K, N//128] fp32  (per_vector_block, k-dependent)
    returns   : [M, N] fp16  (pre-rotation output z = A @ W_rot)

    M may be any value; M <= 8 takes the single-launch streaming path.
    K must be a multiple of 32 and N a multiple of 128.
    """
    return _ext.w4a16_gemm_sm120(A.contiguous(), B_packed.contiguous(), scale.contiguous())


def w4a16_gemv_sm120(x, B_packed, scale):
    """int4 x fp16 GEMV for decode, SM120-tuned, single kernel launch.

    Accepts either a [K] vector or an [M, K] matrix with M in [1, 8]; both
    return fp16.

    x         : [K] or [M, K] fp16 , M <= 8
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

    z      : [M, N] fp16
    signs  : [N//128, 128] fp32  (+-1 hadamard signs buffer)
    theta  : [N//128, 448] fp32  (full-butterfly givens angles)
    returns: [M, N] fp16
    """
    return _ext.inverse_rotate_sm120(z.contiguous(), signs.contiguous(), theta.contiguous())
