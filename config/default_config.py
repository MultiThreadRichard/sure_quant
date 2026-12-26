"""Configuration for rotation quantization training and inference."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class SureQuantConfig:
    """Central configuration for the sure quantization framework.

    Recommended defaults for first release:
        block_size=16, num_bits=4, num_givens_layers=2, lambda_dk=0.05.
        If calibration is unstable, set lambda_dk=0 first, verify reconstruction
        loss converges, then gradually re‑enable DKoleo.
    """

    # --- Block & quantization ---
    block_size: int = 16
    num_bits: int = 4
    clip_ratio: float = 1.0
    activation_scale_granularity: str = "per_vector_block"
    weight_scale_granularity: str = "per_vector_block"

    # --- Givens rotation ---
    givens_pairs_strategy: str = "butterfly"
    num_givens_layers: int = 2
    num_pairs_per_layer: int = 8

    # --- Composite rotation ---
    order: str = "hadamard_givens"  # "hadamard_givens" | "givens_hadamard"

    # --- Loss weights ---
    lambda_rec: float = 1.0
    lambda_dk: float = 0.05
    lambda_bal: float = 0.01
    lambda_range: float = 0.01
    lambda_orth: float = 0.0

    # --- Calibration training ---
    calibration_steps: int = 500
    calibration_lr: float = 1e-2
    calibration_batch_size: int = 256
    dk_sample_size: int = 128
    # legacy | projected_qgr | crest | grid_crest
    # "crest" = CoordinateCrestLoss (rotation-differentiable coordinate-level
    # uniformisation; recommended over sample-axis spherical DKoleo).
    dk_loss_type: str = "legacy"
    dk_grid_crest_weight: float = 0.005
    dk_crest_beta: float = 4.0
    # Evaluate DKoleo on the fake-quantised rotated space z_hat. On the
    # pre-quant z the term is orthogonal-invariant and carries no gradient to
    # the Givens angles. False restores the legacy pre-quant behaviour.
    dk_on_z_hat: bool = True
    dk_qgr_temp: float = 0.35
    dk_qgr_gamma: float = 0.5
    dk_qgr_lambda_rep: float = 1.0
    dk_qgr_lambda_bin: float = 0.0
    dk_qgr_lambda_scale: float = 0.0
    dk_qgr_proj_rank: int = 0
    dk_qgr_projected_rep: bool = False
    dk_qgr_enable_sn: bool = True
    dk_dkc_temp: float = 0.35
    dk_dkc_spec_eps: float = 1e-8
    dk_dkc_lambda_rep: float = 0.0
    dk_dkc_lambda_util: float = 1.0
    dk_dkc_lambda_row: float = 0.0
    dk_dkc_d_min_ratio: float = 0.0

    # --- Stiefel (Householder parameterization) ---
    stiefel_num_reflectors: int = 8

    # --- Quantisation mode ---
    scale_mode: str = "clipped_absmax"
    target_types: Tuple[str, ...] = ("weight", "activation")

    # --- Device / dtype ---
    device: str = "cuda"
    dtype: str = "float32"
