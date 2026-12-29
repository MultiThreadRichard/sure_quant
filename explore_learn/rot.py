"""Per-128-group independent randomized Hadamard + Givens rotation and symmetric INT4 fake quantisation.

For every 128-element group g of a linear's input / weight row:
    rotate(x_g) = G_6 ... G_0 ( (x_g * s_g) H )
    s_g : random signs in {-1, +1}^128 (seed 42, drawn group by group per linear)
    H   : normalised 128x128 Hadamard
    G_t : 7 butterfly stages; stage t has 64 Givens rotations on pairs (i, i + 2^t), angles theta[g, t, :]
theta (init 0) is the only learned quantity. Weights and activations share the same rotation, so
W4A4 computes (W R^T)(R x).

Fake quantisation: INT4 symmetric, per 128-group, initial scale = absmax / 7 (optionally refined by LS), codes clamped to [-8, 7],
straight-through rounding.
"""

from __future__ import annotations

import math

import torch

GROUP = 128
STAGES = 7          # log2(GROUP)
PAIRS = GROUP // 2  # 64 Givens rotations per stage
SIGN_SEED = 42
QMAX = 7
QMIN = -8


def hadamard(n: int) -> torch.Tensor:
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def stage_pairs(t: int) -> tuple[torch.Tensor, torch.Tensor]:
    stride = 1 << t
    idx = torch.arange(GROUP)
    lo = idx[((idx // stride) % 2) == 0]
    return lo, lo + stride


LO = torch.stack([stage_pairs(t)[0] for t in range(STAGES)])   # [7, 64]
HI = torch.stack([stage_pairs(t)[1] for t in range(STAGES)])   # [7, 64]
H = hadamard(GROUP)


def make_signs(num_groups: int, seed: int = SIGN_SEED) -> torch.Tensor:
    """[num_groups, 128] in {-1, +1}. One generator per linear; groups are drawn sequentially."""
    gen = torch.Generator().manual_seed(seed)
    signs = torch.empty(num_groups, GROUP)
    for g in range(num_groups):
        signs[g] = torch.randint(0, 2, (GROUP,), generator=gen).float() * 2 - 1
    return signs


def rotate(x: torch.Tensor, signs: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """x [N, G*128] -> rotated [N, G*128]. signs [G, 128], theta [G, 7, 64]; differentiable in theta."""
    n = x.shape[0]
    g = signs.shape[0]
    y = (x.reshape(n, g, GROUP) * signs.to(x.device)) @ H.to(x.device)
    lo_all, hi_all = LO.to(x.device), HI.to(x.device)
    for t in range(STAGES):
        lo, hi = lo_all[t], hi_all[t]
        c = torch.cos(theta[:, t])          # [G, 64]
        s = torch.sin(theta[:, t])
        yl = y[..., lo]
        yh = y[..., hi]
        y = y.index_copy(-1, lo, c * yl + s * yh).index_copy(-1, hi, -s * yl + c * yh)
    return y.reshape(n, g * GROUP)


def rotation_matrices(theta: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """M [G, 128, 128] with rotate(x)_g = x_g @ M[g] (row-vector convention, identical to rotate())."""
    g = signs.shape[0]
    eye = torch.eye(GROUP, device=theta.device, dtype=torch.float32).repeat(1, g)
    out = rotate(eye, signs, theta)                       # [128, G*128]
    return out.reshape(GROUP, g, GROUP).permute(1, 0, 2).contiguous()


def rotate_blocks(x: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """x [n, G*128] -> [n, G, 128]; each 128-group multiplied by its own M[g]."""
    return torch.einsum("ngi,gij->ngj", x.reshape(x.shape[0], -1, GROUP), M)


def fake_quant_int4(x: torch.Tensor, mode: str = "absmax") -> torch.Tensor:
    """Symmetric INT4 fake quantisation per group (last dim = GROUP); scale not detached."""
    scale = (x.abs().amax(dim=-1, keepdim=True) / QMAX).clamp_min(1e-8)
    if mode != "absmax":
        if mode not in ("ls", "grid_ls"):
            raise ValueError(f"Unknown INT4 scale mode: {mode}")
        # Import only for the 7B variants so standalone B/P stays self-contained.
        from quant.fake_quant import refine_scale

        scale = refine_scale(x, scale, qmin=QMIN, qmax=QMAX, eps=1e-8,
                             steps=2, search_grid=mode == "grid_ls")
    z = x / scale
    z = z + (torch.round(z) - z).detach()                 # straight-through round
    return torch.clamp(z, QMIN, QMAX) * scale


def quant_weight(W: torch.Tensor, M: torch.Tensor, mode: str = "absmax") -> torch.Tensor:
    """Q(R_g W_g) for a weight [out, in]; differentiable in M (used in calibration)."""
    out, inn = W.shape
    return fake_quant_int4(rotate_blocks(W, M), mode).reshape(out, inn)
