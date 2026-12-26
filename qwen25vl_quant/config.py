"""Configuration for Qwen2.5-VL rotation quantization.

Design references: docs/qwen2_5_vl_7b_quant_design.md sections 3.5, 4.1, 4.7.

Two rules from the design review are enforced here rather than left to callers:

* **I3** -- ``SureQuantConfig`` defaults to ``block_size=16``, which the W4A16
  kernel cannot consume. Every config built through this module is pinned to
  128 and validated.
* **I10** -- ``dk_sample_size`` larger than ``calibration_batch_size`` silently
  disables DKoleo subsampling, because :class:`loss.dkoleo.DKoleoLoss` only
  subsamples when ``n > sample_size`` and ``n`` is capped by the batch. We clamp
  it instead of shipping a config option that does nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import torch

from config.default_config import SureQuantConfig

#: Vision MLP intermediate size in the released checkpoint. Not divisible by 128.
VISION_MLP_ORIGINAL = 3420
#: Zero-padded width used so the vision MLP satisfies the 128-block constraint.
VISION_MLP_PADDED = 3456

#: Block size required by the W4A16 kernel (cuda_op/w4a16_gemm_kernel_design.md).
KERNEL_BLOCK_SIZE = 128
#: Givens angles per 128-block: a 7-stage butterfly with 64 disjoint pairs each.
GIVENS_PAIRS_PER_BLOCK = 448

QuantMode = Literal["weight_only", "wa", "kv_only", "weight_kv"]

_VALID_MODES: tuple[str, ...] = ("weight_only", "wa", "kv_only", "weight_kv")


def resolve_block_size(dim: int, cap: int = KERNEL_BLOCK_SIZE, floor: int = 2) -> int:
    """Largest power of two no greater than ``cap`` that divides ``dim``.

    Callers must pad *before* calling this: ``3420`` resolves to ``4`` (useless
    for the kernel), while the padded ``3456`` resolves to ``128``.

    Args:
        dim: Dimension to be split into blocks.
        cap: Upper bound on the returned block size.
        floor: Smallest acceptable block size.

    Returns:
        The resolved block size.

    Raises:
        ValueError: If no power of two in ``[floor, cap]`` divides ``dim``.
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    g = cap
    while g >= floor:
        if dim % g == 0:
            return g
        g //= 2
    raise ValueError(f"dim={dim} is not divisible by any power of two >= {floor}")


@dataclass
class Qwen25VLQuantScope:
    """Which component groups to quantize."""

    language: bool = True
    vision: bool = True
    merger: bool = True
    lm_head: bool = False
    pad_vision_intermediate: bool = True

    def enabled(self, group: str) -> bool:
        """Whether ``group`` ("language" / "vision" / "merger") is in scope."""
        try:
            return bool(getattr(self, group))
        except AttributeError as exc:  # pragma: no cover - programmer error
            raise KeyError(f"Unknown quantization group: {group!r}") from exc


@dataclass
class Qwen25VLQuantConfig:
    """Top-level Qwen2.5-VL quantization configuration."""

    surequant: SureQuantConfig = field(default_factory=lambda: build_surequant_config())
    scope: Qwen25VLQuantScope = field(default_factory=Qwen25VLQuantScope)
    mode: QuantMode = "weight_only"
    calibration_dtype: torch.dtype = torch.float32
    #: Force vision-MLP pad coordinates back to zero after every weight write.
    enforce_pad_zero: bool = True

    def __post_init__(self) -> None:
        if self.mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {self.mode!r}")
        validate_surequant_config(self.surequant)

    @property
    def quantize_weight(self) -> bool:
        """Whether this mode quantizes Linear weights."""
        return self.mode in ("weight_only", "wa", "weight_kv")

    @property
    def quantize_activation(self) -> bool:
        """Whether this mode quantizes Linear activations (W4A4 simulation)."""
        return self.mode == "wa"

    @property
    def quantize_kv(self) -> bool:
        """Whether this mode quantizes the text-side KV cache."""
        return self.mode in ("kv_only", "weight_kv")


def build_surequant_config(
    *,
    block_size: int = KERNEL_BLOCK_SIZE,
    num_bits: int = 4,
    clip_ratio: float = 0.9,
    calibration_steps: int = 100,
    calibration_lr: float = 0.005,
    calibration_batch_size: int = 128,
    dk_sample_size: int | None = None,
    dk_loss_type: str = "legacy",
    lambda_rec: float = 1.0,
    lambda_dk: float = 0.5,
    lambda_bal: float = 0.0,
    lambda_range: float = 0.01,
    device: str = "cuda",
) -> SureQuantConfig:
    """Build a kernel-compatible :class:`SureQuantConfig`.

    Defaults mirror ``BEST_TRIAL_FALLBACK`` in ``llava_quant/llava_wa/search.py``
    except for two deliberate corrections documented in the design:

    * ``block_size`` is 128, not the dataclass default of 16 (I3).
    * ``dk_sample_size`` is clamped to ``calibration_batch_size`` (I10).

    Args:
        dk_sample_size: DKoleo subsample size. ``None`` clamps to the batch size.

    Returns:
        A validated config with ``dtype="float32"`` for calibration (I4).
    """
    if dk_sample_size is None:
        dk_sample_size = calibration_batch_size
    elif dk_sample_size > calibration_batch_size:
        raise ValueError(
            f"dk_sample_size={dk_sample_size} exceeds "
            f"calibration_batch_size={calibration_batch_size}; DKoleo would never "
            "subsample. Raise the batch size or lower dk_sample_size."
        )

    cfg = SureQuantConfig(
        block_size=block_size,
        num_bits=num_bits,
        clip_ratio=clip_ratio,
        activation_scale_granularity="per_vector_block",
        weight_scale_granularity="per_vector_block",
        order="hadamard_givens",
        dk_loss_type=dk_loss_type,
        lambda_rec=lambda_rec,
        lambda_dk=lambda_dk,
        lambda_bal=lambda_bal,
        lambda_range=lambda_range,
        calibration_steps=calibration_steps,
        calibration_lr=calibration_lr,
        calibration_batch_size=calibration_batch_size,
        dk_sample_size=dk_sample_size,
        device=device,
        dtype="float32",
    )
    validate_surequant_config(cfg)
    return cfg


def validate_surequant_config(cfg: SureQuantConfig) -> None:
    """Reject configs the W4A16 kernel cannot consume.

    Raises:
        ValueError: On a non-128 block size, a non-4-bit width, or a
            ``dk_sample_size`` that disables DKoleo subsampling.
    """
    if cfg.block_size != KERNEL_BLOCK_SIZE:
        raise ValueError(
            f"block_size must be {KERNEL_BLOCK_SIZE} for kernel compatibility, "
            f"got {cfg.block_size}. The SureQuantConfig default of 16 is a legacy "
            "value (design issue I3)."
        )
    if cfg.num_bits != 4:
        raise ValueError(f"num_bits must be 4 for the packed INT4 path, got {cfg.num_bits}")
    if cfg.dk_sample_size > cfg.calibration_batch_size:
        raise ValueError(
            f"dk_sample_size={cfg.dk_sample_size} > "
            f"calibration_batch_size={cfg.calibration_batch_size}: DKoleo "
            "subsampling would never trigger (design issue I10)."
        )
    for name in ("activation_scale_granularity", "weight_scale_granularity"):
        value = getattr(cfg, name)
        if value != "per_vector_block":
            raise ValueError(
                f"{name} must be 'per_vector_block' to match the kernel scale "
                f"layout [K, N/128], got {value!r}"
            )


def describe_model_dimensions(model: Any) -> dict[str, Any]:
    """Derive structural parameters from a live model's config.

    Every field is derived rather than hardcoded. ``head_dim``,
    ``tie_word_embeddings`` and the RoPE settings are all version-sensitive
    (design issue D10): ``head_dim`` is not in ``config.json``, transformers 5.x
    renamed ``rope_scaling`` to ``rope_parameters``, and reading
    ``tie_word_embeddings`` off the text config raises ``AttributeError``.

    Returns:
        A dict describing text and vision dimensions, with ``None`` for fields
        this transformers version does not expose.
    """
    config = model.config
    text = getattr(config, "text_config", config)
    vision = getattr(config, "vision_config", None)

    hidden = getattr(text, "hidden_size", None)
    heads = getattr(text, "num_attention_heads", None)
    head_dim = getattr(text, "head_dim", None)
    if head_dim is None and hidden and heads:
        head_dim = hidden // heads

    rope: Any = getattr(text, "rope_parameters", None)
    if rope is None:
        rope = getattr(text, "rope_scaling", None)

    info: dict[str, Any] = {
        "hidden_size": hidden,
        "num_hidden_layers": getattr(text, "num_hidden_layers", None),
        "num_attention_heads": heads,
        "num_key_value_heads": getattr(text, "num_key_value_heads", None),
        "head_dim": head_dim,
        "intermediate_size": getattr(text, "intermediate_size", None),
        "vocab_size": getattr(text, "vocab_size", None),
        "rope": rope,
        # Read from the top-level config: the text config does not carry it.
        "tie_word_embeddings": getattr(config, "tie_word_embeddings", None),
    }
    if vision is not None:
        info["vision"] = {
            "depth": getattr(vision, "depth", None),
            "hidden_size": getattr(vision, "hidden_size", None),
            "num_heads": getattr(vision, "num_heads", None),
            "intermediate_size": getattr(vision, "intermediate_size", None),
            "hidden_act": getattr(vision, "hidden_act", None),
            "out_hidden_size": getattr(vision, "out_hidden_size", None),
            "spatial_merge_size": getattr(vision, "spatial_merge_size", None),
            "fullatt_block_indexes": getattr(vision, "fullatt_block_indexes", None),
        }
    return info
