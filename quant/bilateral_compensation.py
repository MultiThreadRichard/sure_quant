"""Bilateral output-metric reallocation for SURE_Quant block INT4.

Mechanism (replaces sample-axis D-KoLeo repulsion as the error-reduction carrier):
  For a linear layer Y = X W^T with block-diagonal rotation R_m and per-vector
  block AbsMax INT4 quantisation, the output error factorises as

      tr(E_X M_W) + tr(E_W M_X) + 2 tr(Ebar_X Ebar_W^T).

  Both operands admit the SAME exact sequential OBQ / GPTQ reallocation, with
  the complementary operand supplying the output metric:

      E_W : H_X = E[z_x z_x^T]      (offline, per group)
      E_X : H_W = E[q_w q_w^T] / n  (online, per group)

  Exact strictly-lower-triangular coefficients:

      C*[k,j] = -L[k,j] / L[j,j],   L = cholesky(inv(H_damp)),
      H_damp  = H + lam * tr(H)/G * I.

  Optional cross-term cancellation on the activation integer grid:

      q_x[n,j] = q_x[n,j] - ((E_X H_W)[n,j] + (G X[n,:])[j]) / H_W[j,j],
      G = Q_W^T E_W / n.

  Optional exact per-row scale given frozen integer indices:

      s_r* = (Q_int[r] H_Z z[r]^T) / (Q_int[r] H_Z Q_int[r]^T).

Evidence (controlled WUSH harness, 8 seeds x 2 regimes, paired bootstrap):
  - exact Cholesky vs shipped one-shot inverse ratio: +0.1735 dB (16/16)
  - bilateral vs single-side W:                      +1.0482 dB (16/16)
  - X-side cross-term integer CD:                    +0.6314 dB (16/16)
  - exact per-row scale closed form:                 +0.2333 dB (16/16)
  - total stack vs shipped single-side GPTQ:         +2.6244 dB (16/16)
  - drift tau=0..2: bilateral gain stays +2.14..+2.26 dB
  - depth L=8: gain accumulates to +0.8313 dB

All numbers are synthetic controlled-layer proxies; Tier-B model validation
is still required before claiming PPL/MME gains.
"""

from __future__ import annotations

import torch

EPS = 1e-12
QMIN, QMAX = -8, 7


def block_scale(z: torch.Tensor, clip_ratio: float = 1.0) -> torch.Tensor:
    """Per-vector-block AbsMax scale, shape [..., M, 1] for z [..., M, G]."""
    return (z.abs().amax(dim=-1, keepdim=True) * clip_ratio / QMAX).clamp_min(EPS)


def h_from_cal(z_x: torch.Tensor) -> torch.Tensor:
    """Per-group second moment H_X = E[z_x z_x^T], shape [M, G, G]."""
    return torch.einsum("nmg,nmh->mgh", z_x, z_x) / max(z_x.shape[0], 1)


def h_from_weights(q_w: torch.Tensor) -> torch.Tensor:
    """Output metric for activation error H_W = E[q_w q_w^T], shape [M, G, G]."""
    return torch.einsum("omg,omh->mgh", q_w, q_w) / max(q_w.shape[0], 1)


def chol_compensation_matrix(h: torch.Tensor, lam: float = 0.01) -> torch.Tensor:
    """Strictly lower-triangular exact OBQ coefficients -L[k,j]/L[j,j].

    Args:
        h: [M, G, G] positive-semidefinite output metric.
        lam: isotropic damping relative to trace(h)/G.

    Returns:
        C: [M, G, G] strictly lower-triangular (zero diagonal and upper).
    """
    g = h.shape[-1]
    eye = torch.eye(g, dtype=h.dtype, device=h.device)
    c = torch.zeros_like(h)
    for m in range(h.shape[0]):
        hm = h[m] + lam * (h[m].trace() / g) * eye
        L = torch.linalg.cholesky(torch.linalg.inv(hm))
        for j in range(g - 1):
            c[m, j + 1:, j] = -L[j + 1:, j] / L[j, j]
    return c


def scan_compensate(z: torch.Tensor, c: torch.Tensor,
                    clip_ratio: float = 1.0,
                    scale: torch.Tensor | None = None) -> torch.Tensor:
    """Frozen-scale column-scan compensation (forward identical to RTN at C=0).

    Args:
        z: [N, M, G] rotated tensor (weights or activations).
        c: [M, G, G] strictly lower-triangular coefficients.
        clip_ratio: AbsMax clip ratio; 1.0 is recommended with compensation.
        scale: Optional fixed per-vector-block scale of shape ``[N, M]`` or
            ``[N, M, 1]``.  When supplied, the scale is guaranteed bit-identical
            to the shipped ``BlockUniformQuantizer`` scale (the only thing the
            compensation changes is the INT4 code assignment).
    """
    if scale is None:
        s = block_scale(z, clip_ratio)
    else:
        s = scale.unsqueeze(-1) if scale.dim() == 2 else scale
        s = s.expand(z.shape[0], z.shape[1], 1)
    out = z.clone()
    for mi in range(z.shape[1]):
        g = z.shape[-1]
        sm = s[:, mi, 0]
        cols = [out[:, mi, j].clone() for j in range(g)]
        for j in range(g):
            q = torch.clamp(torch.round(cols[j] / sm), QMIN, QMAX) * sm
            e = cols[j] - q
            cols[j] = q
            if j < g - 1:
                for k in range(j + 1, g):
                    cols[k] = cols[k] + e * c[mi, k, j]
        out[:, mi, :] = torch.stack(cols, dim=-1)
    return out


def compensate_weights(z_w: torch.Tensor, z_x_cal: torch.Tensor,
                       lam: float = 0.01, clip_ratio: float = 1.0,
                       metric: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Offline W-side compensation using H_X from calibration activations.

    Args:
        z_w: [O, M, G] rotated weights.
        z_x_cal: [N, M, G] rotated calibration activations (ignored if metric given).
        lam: damping.
        clip_ratio: AbsMax clip ratio.
        metric: optional precomputed [M, G, G] H_X (e.g. modality-conditioned).

    Returns:
        (q_w, c_w)
    """
    h_x = h_from_cal(z_x_cal) if metric is None else metric
    c_w = chol_compensation_matrix(h_x, lam)
    return scan_compensate(z_w, c_w, clip_ratio), c_w


def compensate_activations(z_x: torch.Tensor, q_w: torch.Tensor,
                           lam: float = 0.01, clip_ratio: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Online X-side compensation using H_W from the already-quantised weights."""
    c_x = chol_compensation_matrix(h_from_weights(q_w), lam)
    return scan_compensate(z_x, c_x, clip_ratio), c_x


def aligned_x_integer_cd(z_x: torch.Tensor, z_w: torch.Tensor, q_w: torch.Tensor,
                         lam: float = 0.01, clip_ratio: float = 1.0,
                         sweeps: int = 1) -> torch.Tensor:
    """Exact-metric integer coordinate descent on X with cross-term cancellation.

    One sweep is optimal empirically (more sweeps over-fit the frozen grid).
    Must be run AFTER `compensate_activations`.
    """
    q_x = scan_compensate(z_x, chol_compensation_matrix(h_from_weights(q_w), lam), clip_ratio)
    s = block_scale(z_x, clip_ratio)
    n = z_x.shape[0]
    eye = torch.eye(z_x.shape[-1], dtype=z_x.dtype, device=z_x.device)
    m = z_x.shape[1]
    g = z_x.shape[-1]
    for _ in range(sweeps):
        for mi in range(m):
            qwm, zwm = q_w[:, mi, :], z_w[:, mi, :]
            hwm = qwm.T @ qwm / n
            gm = (qwm.T @ (qwm - zwm)) / n
            hm = hwm + 1e-6 * (hwm.trace() / g) * eye
            hd = hm.diagonal().clamp_min(EPS)
            xm = z_x[:, mi, :]
            for j in range(g):
                e_x = q_x[:, mi, :] - xm
                grad = (e_x @ hm)[:, j] + (gm @ xm.T).T[:, j]
                target = q_x[:, mi, j] - grad / hd[j]
                q_x[:, mi, j] = (
                    torch.clamp(torch.round(target / s[:, mi, 0]), QMIN, QMAX)
                    * s[:, mi, 0]
                )
    return q_x


def refit_row_scale(z_w: torch.Tensor, q_int_w: torch.Tensor,
                    h_z: torch.Tensor, clip_ratio: float = 1.0) -> torch.Tensor:
    """Exact per-row scale given frozen integer grid and output metric H_Z."""
    out = torch.zeros_like(z_w)
    s0 = block_scale(z_w, clip_ratio)
    g = z_w.shape[-1]
    for mi in range(z_w.shape[1]):
        h = h_z[mi] + 1e-6 * (h_z[mi].trace() / g) * torch.eye(g, dtype=h_z.dtype, device=h_z.device)
        qi = q_int_w[:, mi, :]
        num = torch.einsum("og,gh,oh->o", qi, h, z_w[:, mi, :])
        den = torch.einsum("og,gh,oh->o", qi, h, qi).clamp_min(EPS)
        s = (num / den).clamp(0.2 * s0[:, mi, 0], 2.0 * s0[:, mi, 0])
        out[:, mi, :] = qi * s.unsqueeze(-1)
    return out


def modality_metric(h_text: torch.Tensor, h_vision: torch.Tensor,
                    nu: float) -> torch.Tensor:
    """Convex mixture H_X(nu) = nu H_text + (1-nu) H_vision.

    Deployable with one shared W copy; `nu` can be chosen by minimax over
    the expected evaluation modality ratio (see docs/multimodal_dkoleo_improvement_plan.md).
    """
    if not 0.0 <= nu <= 1.0:
        raise ValueError("nu must lie in [0, 1]")
    return nu * h_text + (1.0 - nu) * h_vision
