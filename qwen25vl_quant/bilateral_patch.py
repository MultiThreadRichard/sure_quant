"""Deployable landing patch: coordinate-crest theta + bilateral INT4 reallocation.

Plugs the verified mechanisms from ``docs/multimodal_dkoleo_improvement_plan.md``
into the shipped SURE_Quant calibration / persistence path with ZERO changes to
the INT4 artifact format:

  * Rotation (theta): ``dk_loss_type="crest"`` -> ``CoordinateCrestLoss`` in
    ``loss/dkoleo.py``; the only coordinate-uniformity objective with a
    non-zero gradient on Givens angles and a measured INT4 gain.
  * Compensation (non-theta): exact Cholesky sequential OBQ reallocation on
    the frozen AbsMax grid.  ``scan_compensate`` keeps the SAME scale and only
    reassigns INT4 codes in ``[-8, 7]``, so ``WeightRecord`` ({codes, scale}),
    ``bake_weight_from_record`` and the export path remain bit-compatible.

Exact output metrics for the SHIPPED SURE_Quant weight path (important):
  ``encode_weight_record`` rotates ``W.T`` (shape ``[D_in, D_out]``), so the
  weight rotation partitions **output channels**, while the activation
  rotation partitions **input channels**.  For ``Y = X W^T``:

    * W-side error ``e_w`` lives in ``[D_in, M_out, G]``; the Frobenius output
      error is invariant to the orthogonal output-channel rotation, so its
      exact metric is the unrotated activation covariance
      ``H_X[m_out] = E[x[:, m_out, :]^T x[:, m_out, :]]``.
    * X-side error ``e_x`` lives in ``[N, M_in, G]``; its exact metric is
      ``H_W[m_in] = E[W_tilde^T W_tilde] / O`` with
      ``W_tilde = R_x(blockify(W_q, G))``, where ``W_q`` is the baked weight
      reconstructed from the INT4 record.

  Using a shared-rotation metric (the implicit proxy assumption) instead of
  ``H_W`` from the baked, activation-rotated weight is a basis mismatch and
  measurably destroys the X-side gain (~-0.9 dB in the integration harness).

Multimodal guidance from the pre-registered MM1..MM5 experiment:
  * ONE shared W copy with an empirical 50/50 text-vision mixture H_X works;
    minimax nu selection (MM2) and two-copy modality separation (MM3) failed
    and are NOT used here.
"""

from __future__ import annotations

import torch

from model.sure_quantizer import SureQuantizer
from ops.block_ops import blockify, deblockify
from quant.bilateral_compensation import (
    chol_compensation_matrix, h_from_cal, h_from_weights, scan_compensate,
)
from .calibration import WeightRecord


@torch.no_grad()
def baked_weight_from_record(record: WeightRecord,
                             quantizer: SureQuantizer) -> torch.Tensor:
    """Float32 ``[O, D_in]`` weight reconstructed from a WeightRecord (I1-safe)."""
    scale = record.scale.to(dtype=torch.float32)
    scale_bc = quantizer.quantizer.broadcast_scale(scale)
    rotated = record.codes.to(dtype=torch.float32) * scale_bc
    return deblockify(quantizer.rotation.inverse(rotated)).T.contiguous()


@torch.no_grad()
def encode_weight_record_bilateral(
    quantizer: SureQuantizer,
    linear: torch.nn.Module,
    *,
    x_text_cal: torch.Tensor,
    x_vision_cal: torch.Tensor | None = None,
    nu: float = 0.5,
    lam: float = 0.01,
    dtype: torch.dtype = torch.float32,
) -> tuple[WeightRecord, torch.Tensor]:
    """Encode W into INT4 codes with exact output-metric reallocation.

    Args:
        quantizer: Calibrated (eval-mode) weight quantizer.
        linear: Wrapped ``nn.Linear`` holding the FP32 weight.
        x_text_cal: ``[N, D_in]`` text calibration activations (raw space).
        x_vision_cal: Optional ``[N, D_in]`` vision calibration activations;
            when given, ``H_X = nu * H_text + (1 - nu) * H_vision``.
        nu: Text weight in the modality mixture (default 0.5, empirical).
        lam: Isotropic damping of H_X relative to trace(H_X)/G.
        dtype: Compute dtype (float32 per design issue I4).

    Returns:
        ``(record, c_w)`` where ``record`` is a standard :class:`WeightRecord`
        (unchanged scale, improved INT4 codes) and ``c_w`` is the
        ``[M_out, G, G]`` strictly lower-triangular compensation matrix.
    """
    quantizer.eval()
    weight = linear.weight.detach()
    weight_t = weight.T.contiguous().to(dtype)
    g = quantizer.block_size
    rotated = quantizer.rotation(blockify(weight_t, g))          # [D_in, M_out, G]
    _, scale = quantizer.quantizer(rotated)                      # [D_in, M_out] or [M_out]
    scale_bc = quantizer.quantizer.broadcast_scale(scale)

    h_text = h_from_cal(blockify(x_text_cal.to(dtype), g))
    h_x = h_text if x_vision_cal is None else (
        nu * h_text + (1.0 - nu) * h_from_cal(blockify(x_vision_cal.to(dtype), g))
    )
    c_w = chol_compensation_matrix(h_x.to(rotated.dtype), lam)
    q_z = scan_compensate(
        rotated, c_w,
        clip_ratio=quantizer.quantizer.clip_ratio,
        scale=scale_bc[:, :, 0],
    )
    qmax = quantizer.quantizer.qmax
    qmin = quantizer.quantizer.qmin
    codes = torch.round(q_z / scale_bc).clamp(qmin, qmax).to(torch.int8)

    record = WeightRecord(
        codes=codes.cpu(),
        scale=scale.detach().to(torch.float32).cpu(),
        rotated_shape=tuple(codes.shape),
        weight_shape=tuple(weight.shape),
        scale_granularity=quantizer.quantizer.scale_granularity,
        clip_ratio=quantizer.quantizer.clip_ratio,
    )
    return record, c_w


@torch.no_grad()
def activation_compensation_matrix(
    record: WeightRecord,
    weight_quantizer: SureQuantizer,
    act_quantizer: SureQuantizer,
    lam: float = 0.01,
) -> torch.Tensor:
    """Derive the fixed per-group X-side compensation matrix from baked W codes.

    Uses ``H_W = E[W_tilde^T W_tilde] / O`` with ``W_tilde`` the baked weight
    expressed in the activation-rotation basis.  Data-independent at inference
    time, so ``c_x`` is precomputed once per layer and stored as ``[M_in,G,G]``.
    """
    w_q = baked_weight_from_record(record, weight_quantizer)
    w_tilde = act_quantizer.rotation(blockify(w_q, act_quantizer.block_size))
    return chol_compensation_matrix(
        h_from_weights(w_tilde).to(w_tilde.dtype), lam
    )


@torch.no_grad()
def quantize_activation_bilateral(
    quantizer: SureQuantizer,
    x: torch.Tensor,
    c_x: torch.Tensor,
) -> torch.Tensor:
    """Inference-time activation quantisation with frozen-scale compensation.

    Shape: ``x`` is ``[N, D]``; returns ``[N, D]``.  The scale is identical to
    ``quantizer(x)["x_hat"]``; only the INT4 code assignment changes.
    """
    quantizer.eval()
    g = quantizer.block_size
    z = quantizer.rotation(blockify(x, g))
    _, scale = quantizer.quantizer(z)
    scale_bc = quantizer.quantizer.broadcast_scale(scale)
    q_z = scan_compensate(
        z, c_x.to(z.dtype),
        clip_ratio=quantizer.quantizer.clip_ratio,
        scale=scale_bc[:, :, 0],
    )
    return deblockify(quantizer.rotation.inverse(q_z))
