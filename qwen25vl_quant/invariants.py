"""Invariants that must hold across the Qwen2.5-VL quantization pipeline.

The central one is the vision-MLP pad invariant (design issue D1/I9).

Zero-padding ``gate_proj``/``up_proj`` from 3420 to 3456 output channels is only
output-equivalent while the pad rows stay zero. Weight quantization breaks that:
the rotation block covering output coordinates ``[3328, 3456)`` mixes 92 real
coordinates with the 36 pad coordinates, so quantization residue lands on the
pad rows. Measured on a 3456x1280 ``gate_proj`` with sigma=0.02 weights,
g=128, 4 bits, clip_ratio=0.9: pad rows reach ``max|w| ~ 1.0e-2``, the same
order as the real weights.

In ``weight_only`` this happens to be harmless, because ``down_proj``'s pad
columns *do* stay exactly zero and cancel the junk channel. In ``wa`` (W4A4) it
is not: ``down_proj``'s activation quantizer rotates along the padded input
dimension, mixing pad junk into real coordinates. Measured leakage into real
coordinates was 0.208 against a real activation magnitude of 0.4.

So the pads are re-zeroed after every weight write, and this module provides the
assertion that proves it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .config import VISION_MLP_ORIGINAL


class PadInvariantError(AssertionError):
    """Raised when a vision-MLP pad coordinate is not exactly zero."""


@dataclass(frozen=True)
class PadViolation:
    """A single tensor whose pad region is non-zero."""

    module_name: str
    tensor: str
    max_abs: float
    numel_nonzero: int

    def __str__(self) -> str:  # pragma: no cover - formatting only
        return (
            f"{self.module_name}.{self.tensor}: max|w|={self.max_abs:.6e} "
            f"over {self.numel_nonzero} non-zero pad elements"
        )


def _unwrap_linear(module: nn.Module) -> nn.Linear:
    """Return the underlying ``nn.Linear``, seeing through ``SureQuantLinear``."""
    inner = getattr(module, "linear", module)
    if not isinstance(inner, nn.Linear):
        raise TypeError(f"Expected nn.Linear (or a wrapper of one), got {type(module).__name__}")
    return inner


def iter_vision_mlps(vision_root: nn.Module):
    """Yield ``(block_name, mlp_module)`` for every vision transformer block."""
    for name, block in vision_root.named_children():
        mlp = getattr(block, "mlp", None)
        if mlp is None:
            continue
        if all(hasattr(mlp, proj) for proj in ("gate_proj", "up_proj", "down_proj")):
            yield name, mlp


@torch.no_grad()
def vision_mlp_pad_report(
    vision_root: nn.Module,
    original: int | None = None,
) -> list[PadViolation]:
    """Collect every non-zero pad coordinate in the vision MLPs.

    Args:
        vision_root: The ``visual.blocks`` module (an ``nn.ModuleList``).
        original: Unpadded intermediate size; coordinates at or past this index
            are pads. ``None`` uses the width recorded on each block by
            ``pad_vision_mlp_intermediate``.

    Returns:
        One :class:`PadViolation` per offending tensor; empty when the invariant
        holds. Blocks that were never padded have no pad region and are skipped.
    """
    violations: list[PadViolation] = []
    for block_name, mlp in iter_vision_mlps(vision_root):
        boundary = original if original is not None else getattr(
            mlp, "_surequant_pad_original", None
        )
        if boundary is None:
            continue  # not padded; nothing to check

        for proj_name in ("gate_proj", "up_proj"):
            linear = _unwrap_linear(getattr(mlp, proj_name))
            pad_w = linear.weight[boundary:]
            _record(violations, f"{block_name}.{proj_name}", "weight", pad_w)
            if linear.bias is not None:
                _record(violations, f"{block_name}.{proj_name}", "bias", linear.bias[boundary:])

        down = _unwrap_linear(mlp.down_proj)
        _record(violations, f"{block_name}.down_proj", "weight", down.weight[:, boundary:])
    return violations


def _record(out: list[PadViolation], module_name: str, tensor: str, values: torch.Tensor) -> None:
    """Append a violation if ``values`` holds any non-zero element."""
    if values.numel() == 0:
        return
    nonzero = int(torch.count_nonzero(values))
    if nonzero:
        out.append(
            PadViolation(
                module_name=module_name,
                tensor=tensor,
                max_abs=float(values.abs().max()),
                numel_nonzero=nonzero,
            )
        )


def assert_vision_mlp_pads_zero(
    vision_root: nn.Module,
    original: int | None = None,
) -> None:
    """Assert every vision-MLP pad coordinate is exactly zero.

    Call this after calibration, after restoring INT4 weights, and at every
    evaluation or export entry point.

    Raises:
        PadInvariantError: Listing each offending tensor.
    """
    violations = vision_mlp_pad_report(vision_root, original=original)
    if violations:
        detail = "\n  ".join(str(v) for v in violations)
        raise PadInvariantError(
            f"{len(violations)} vision-MLP tensor(s) have non-zero pad coordinates. "
            "Call zero_vision_mlp_pads() after any weight write (design issue "
            f"D1/I9).\n  {detail}"
        )
