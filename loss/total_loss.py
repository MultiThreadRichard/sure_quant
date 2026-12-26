"""Total loss builder – weighted sum of all sub‑losses."""

from typing import TYPE_CHECKING, NamedTuple

import torch

from .balance import balance_loss
from .dkoleo import build_dk_context
from .range_loss import range_loss
from .reconstruction import reconstruction_loss

if TYPE_CHECKING:
    from config.default_config import SureQuantConfig


def build_total_loss(
    loss_rec: torch.Tensor,
    loss_dk: torch.Tensor,
    loss_bal: torch.Tensor,
    loss_range: torch.Tensor,
    cfg: "SureQuantConfig",
) -> torch.Tensor:
    """Combine reconstruction, DKoleo, balance, and range losses.

    Args:
        loss_rec: Reconstruction (MSE) loss.
        loss_dk: DKoleo loss.
        loss_bal: Balance loss.
        loss_range: Range loss.
        cfg: Configuration with ``lambda_*`` weights.

    Returns:
        Scalar weighted total loss.
    """
    return (
        cfg.lambda_rec * loss_rec
        + cfg.lambda_dk * loss_dk
        + cfg.lambda_bal * loss_bal
        + cfg.lambda_range * loss_range
    )


class CalibrationLoss(NamedTuple):
    total: torch.Tensor
    rec: torch.Tensor
    dk: torch.Tensor
    bal: torch.Tensor
    rng: torch.Tensor

    def log(self, step: int, cfg: "SureQuantConfig") -> dict:
        return {
            "step": step,
            "loss": float(self.total.detach()),
            "loss_rec": float(self.rec.detach()),
            "loss_dk": float(self.dk.detach()),
            "loss_bal": float(self.bal.detach()),
            "loss_rng": float(self.rng.detach()),
            "dk_on_z_hat": bool(getattr(cfg, "dk_on_z_hat", True)),
            "dk_loss_type": getattr(cfg, "dk_loss_type", "legacy"),
        }


def calibration_loss(out: dict, dk_loss_fn, cfg: "SureQuantConfig") -> CalibrationLoss:
    """Compute the common Givens objective without choosing an optimizer or stopping rule."""
    rec = reconstruction_loss(out["x_blk"], out["x_hat_blk"])
    dk = dk_loss_fn(build_dk_context(out, cfg))
    bal = balance_loss(out["z"])
    rng = range_loss(out["z"])
    return CalibrationLoss(build_total_loss(rec, dk, bal, rng, cfg), rec, dk, bal, rng)
