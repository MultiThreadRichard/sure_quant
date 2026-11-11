"""fp32 reference for the integer W4A4 path.

Activation: z = G(H(x)) per 128-column block, then symmetric int4 with fp32 block scale.
Weight:     z = G(H(w)) along K with the same rotation as the activation (shared rotation),
            then symmetric int4 with fp16 block scale.
Output:     Y[m,n] = sum_kb sa[m,kb] * sw[n,kb] * (qa[m,kb] . qw[n,kb]), integer block dots.
            Both sides share one orthogonal block-diagonal T, so no output inverse rotation is needed.
"""

from __future__ import annotations

import math

import torch

BLK = 128
WIN = 32
PAIRS = 448
QMAX = 7
QMIN = -8
EPS = 1e-8
WEIGHT_SCALE_MIN = 1e-4  # keeps the fp16-rounded scale strictly positive
UINT4_MAX = 15  # top level of the unsigned grid used before the zero-point offset QMIN


def _fwht_blocks(z: torch.Tensor) -> torch.Tensor:
    lead = z.shape[:-1]
    h = 1
    while h < BLK:
        z = z.reshape(*lead, BLK // (2 * h), 2, h)
        a = z[..., 0, :]
        b = z[..., 1, :]
        z = torch.stack((a + b, a - b), dim=-2).reshape(*lead, BLK)
        h *= 2
    return z / math.sqrt(BLK)


def _pair_index(stage: int, col: torch.Tensor) -> torch.Tensor:
    return ((col >> (stage + 1)) << stage) | (col & ((1 << stage) - 1))


def _givens_forward(z: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """z [R, nb, 128], theta [nb, 448]: apply the 7 butterfly stages in order."""
    cols = torch.arange(BLK, device=z.device)
    out = z
    for s in range(7):
        lo = cols[((cols >> s) & 1) == 0]
        hi = lo + (1 << s)
        pidx = _pair_index(s, lo)
        ang = theta[:, s * 64 + pidx]
        c, sn = torch.cos(ang), torch.sin(ang)
        zl = out[..., lo]
        zh = out[..., hi]
        out = out.clone()
        out[..., lo] = c * zl - sn * zh
        out[..., hi] = sn * zl + c * zh
    return out


def rotate(x: torch.Tensor, signs: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """x [R, K] -> z [R, K/128, 128] in fp32, z = G(H(x))."""
    R, K = x.shape
    nb = K // BLK
    z = x.float().reshape(R, nb, BLK) * signs.float()
    z = _fwht_blocks(z)
    return _givens_forward(z, theta.float())


def quantize_activation(z: torch.Tensor, clip: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """z [R, nb, 128] -> int8 codes [R, nb, 128], fp32 scale [R, nb]."""
    amax = z.abs().amax(dim=-1)
    scale = (amax * clip / QMAX).clamp_min(EPS)
    q = torch.round(z / scale[..., None]).clamp(QMIN, QMAX).to(torch.int8)
    return q, scale


def quantize_weight(
    w: torch.Tensor, signs: torch.Tensor, theta: torch.Tensor, clip: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """w [N, K] -> int8 codes [N, K] of Q(W T_w), fp16 block scale [N, K/128]."""
    N, K = w.shape
    z = rotate(w, signs, theta)
    amax = z.abs().amax(dim=-1)
    scale = (amax * clip / QMAX).clamp_min(WEIGHT_SCALE_MIN).half()
    q = torch.round(z / scale.float()[..., None]).clamp(QMIN, QMAX).to(torch.int8)
    return q.reshape(N, K), scale


def quantize_weight_asym(
    w: torch.Tensor, signs: torch.Tensor, theta: torch.Tensor, clip: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """w [N, K] -> codes int8 [N, K] in [-8, 7], fp16 scale [N, K/128], int8 zero point [N, K/128].

    Asymmetric per block: the rotated block range (zero included) maps onto 16 levels and the dequantised
    weight is scale * (q - zero). The codes use the symmetric nibble layout, so the integer kernel is
    unchanged and the zero point is subtracted afterwards (see reference_gemm).
    """
    N, K = w.shape
    z = rotate(w, signs, theta)
    lo = (z.amin(dim=-1) * clip).clamp(max=0)
    hi = (z.amax(dim=-1) * clip).clamp(min=0)
    scale = ((hi - lo) / UINT4_MAX).clamp_min(WEIGHT_SCALE_MIN).half()
    zu = torch.round(-lo / scale.float()).clamp(0, UINT4_MAX)
    u = torch.round(z / scale.float()[..., None] + zu[..., None]).clamp(0, UINT4_MAX)
    return (u + QMIN).to(torch.int8).reshape(N, K), scale, (zu + QMIN).to(torch.int8)


def dequantize_weight(q: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor | None = None) -> torch.Tensor:
    """int8 codes [N, K] with block scale [N, K/128] (and optional zero point) -> fp64 [N, K]."""
    N, K = q.shape
    nb = K // BLK
    v = q.double().reshape(N, nb, BLK)
    if zero is not None:
        v = v - zero.double()[..., None]
    return (v * scale.double()[..., None]).reshape(N, K)


def pack_offset_int4(q: torch.Tensor) -> torch.Tensor:
    """int8 codes [N, K] in [-8, 7] -> uint8 [N, K/2], nibble = q + 8, low nibble = even column."""
    u = (q.to(torch.int16) + 8).to(torch.uint8)
    return u[:, 0::2] | (u[:, 1::2] << 4)


def unpack_offset_int4(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [N, K/2] -> int8 codes [N, K] in [-8, 7]."""
    lo = (packed & 0xF).to(torch.int16)
    hi = ((packed >> 4) & 0xF).to(torch.int16)
    u = torch.stack((lo, hi), dim=-1).flatten(-2)
    return (u - 8).to(torch.int8)


def window_sums(q: torch.Tensor) -> torch.Tensor:
    """int8 codes [M, K] -> int32 sums over each 32-column window [M, K/32]."""
    M, K = q.shape
    return q.reshape(M, K // WIN, WIN).sum(dim=-1, dtype=torch.int32)


def act_reference(
    x: torch.Tensor, signs: torch.Tensor, theta: torch.Tensor, clip: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """x [M, K] -> (Q int8 [M, K], S fp32 [M, K/128], WS int32 [M, K/32])."""
    M, K = x.shape
    z = rotate(x, signs, theta)
    q, s = quantize_activation(z, clip)
    q = q.reshape(M, K)
    return q, s, window_sums(q)


def reference_gemm(
    qa: torch.Tensor, sa: torch.Tensor, qw: torch.Tensor, sw: torch.Tensor, zw: torch.Tensor | None = None
) -> torch.Tensor:
    """Block-wise integer dot products with fp64 accumulation -> Y [M, N].

    With a zero point zw [N, K/128], sum_k qa (qw - zw) = qa.qw - zw * sum_k qa per block.
    """
    M, K = qa.shape
    N = qw.shape[0]
    nb = K // BLK
    qa3 = qa.double().reshape(M, nb, BLK)
    qw3 = qw.double().reshape(N, nb, BLK)
    sa64 = sa.double()
    sw64 = sw.double()
    out = torch.zeros(M, N, dtype=torch.float64, device=qa.device)
    for b in range(nb):
        dot = qa3[:, b] @ qw3[:, b].T
        if zw is not None:
            dot = dot - qa3[:, b].sum(dim=-1, keepdim=True) * zw[:, b].double()[None, :]
        out += dot * sa64[:, b : b + 1] * sw64[:, b][None, :]
    return out


def dequant_matmul(
    qa: torch.Tensor, sa: torch.Tensor, qw: torch.Tensor, sw: torch.Tensor, zw: torch.Tensor | None = None
) -> torch.Tensor:
    """Same quantity as reference_gemm, computed as a dense fp64 matmul of dequantised operands."""
    M, K = qa.shape
    a = (qa.double().reshape(M, K // BLK, BLK) * sa.double()[..., None]).reshape(M, K)
    return a @ dequantize_weight(qw, sw, zw).T
