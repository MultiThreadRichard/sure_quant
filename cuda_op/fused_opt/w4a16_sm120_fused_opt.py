"""JIT loader for the fused SM120 W4A16 GEMM + inverse-rotation kernel.

Builds and imports ``w4a16_sm120_fused_opt.cu`` into a cache separate from both
``build/`` (v1) and ``build_sm120/`` (unfused SM120), so the three extensions never
share a stale .so.  Design and measurements: ``w4a16_sm120_fused_design.md``.
"""
from __future__ import annotations

import os
from pathlib import Path

from torch.utils import cpp_extension

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "w4a16_sm120_fused_opt.cu"
_BUILD_DIR = _HERE / "build_sm120_fused_opt"

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0+PTX")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(_BUILD_DIR))

# Pinned for the same reason as base/w4a16_ops.py: the setdefault above is
# import-order dependent, so the path must be explicit.  See cuda_op/dev-op-version.md.
(_BUILD_DIR / "w4a16_sm120_fused_opt").mkdir(parents=True, exist_ok=True)

_ext = cpp_extension.load(
    name="w4a16_sm120_fused_opt",
    sources=[str(_SRC)],
    extra_cuda_cflags=["-O3"],
    extra_cflags=["-O3"],
    build_directory=str(_BUILD_DIR / "w4a16_sm120_fused_opt"),
    verbose=False,
)

NUM_CFGS = _ext.num_fused_cfgs()


def w4a16_gemm_rot_sm120(A, B_packed, scale, signs, theta, cfg: int = 0):
    """y = R^{-1}(A @ W_int4), with the inverse rotation fused into the GEMM.

    A        : [M, K] fp16
    B_packed : [K, N//2] uint8  (signed int4, 2/byte, low nibble = even column)
    scale    : [K, N//128] fp32
    signs    : [N//128, 128] fp32
    theta    : [N//128, 448] fp32
    cfg      : 0 = automatic tile choice (M > 8); i in [1, NUM_CFGS] forces tile i-1.
               Ignored for M <= 8, which always takes the streaming path.
    returns  : [M, N] fp16, identical contract to
               inverse_rotate_sm120(w4a16_gemm_sm120(A, B_packed, scale), signs, theta)
    """
    return _ext.w4a16_gemm_rot_sm120(
        A.contiguous(), B_packed.contiguous(), scale.contiguous(),
        signs.contiguous(), theta.contiguous(), cfg,
    )
