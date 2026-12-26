"""Per-layer rotation calibration for Qwen2.5-VL.

Design references: docs/qwen2_5_vl_7b_quant_design.md sections 4.4, 4.7, 5.6.

Two corrections relative to ``llava_quant/llava_wa/calibration.py``:

* **I1** -- the LLaVA persistence path bakes ``W_q`` into ``linear.weight`` and
  then *re-encodes* from the baked tensor, so the shipped INT4 codes are
  ``Q(bake(W))`` rather than the calibrated ``Q(RW)``. Measured on a 3584x3584
  layer: MSE against the original weight rises from 4.61e-6 to 6.41e-6 (1.39x)
  and 3.94% of codes differ. Here :class:`WeightRecord` captures codes and scale
  *before* baking, and persistence writes that record.
* **I4** -- calibration runs in float32. ``BlockGivensRotation`` writes results
  back with ``index_copy_(..., new_p.to(y.dtype))``, so a bf16 work tensor is
  re-rounded at each of the 7 butterfly stages.

Weight calibration is data-free: the calibration input is the layer's own
transposed weight, so the weight-only path needs no images (design issue D5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from model.sure_quant_linear import SureQuantLinear
from model.sure_quantizer import SureQuantizer
from ops.block_ops import blockify

from .modeling import zero_vision_mlp_pads


@dataclass
class WeightRecord:
    """Calibrated INT4 codes for one layer, captured before baking (I1).

    Attributes:
        codes: INT4 codes in ``[-8, 7]``, shaped ``[K, N/g, g]``.
        scale: FP32 scales, ``[K, N/g]`` under ``per_vector_block``.
        rotated_shape: Shape of the blockified rotated weight.
        weight_shape: Shape of the original ``linear.weight``.
    """

    codes: torch.Tensor
    scale: torch.Tensor
    rotated_shape: tuple[int, ...]
    weight_shape: tuple[int, ...]
    scale_granularity: str
    clip_ratio: float

    def nbytes_packed(self) -> int:
        """Bytes needed for packed INT4 codes plus FP32 scales."""
        return (self.codes.numel() + 1) // 2 + self.scale.numel() * 4


@dataclass
class LayerCalibrationRecord:
    """Calibration outcome for one layer."""

    name: str
    group: str
    weight_logs: list[dict[str, Any]] = field(default_factory=list)
    activation_logs: list[dict[str, Any]] = field(default_factory=list)
    weight_record: WeightRecord | None = None
    weight_mse: float | None = None
    activation_mse: float | None = None
    stopped_at_step: int | None = None


@torch.no_grad()
def encode_weight_record(
    quantizer: SureQuantizer, linear: nn.Linear, *, dtype: torch.dtype = torch.float32
) -> WeightRecord:
    """Encode ``linear.weight`` into calibrated INT4 codes.

    Mirrors the deployment path exactly: rotate the transposed weight along its
    output dimension, derive the per-vector-block scale, then round and clamp.

    Args:
        quantizer: The layer's calibrated (and ``eval()``-mode) weight quantizer.
        linear: The wrapped Linear whose weight is encoded.
        dtype: Compute dtype; float32 per design issue I4.

    Returns:
        The :class:`WeightRecord` to persist.
    """
    quantizer.eval()
    weight = linear.weight.detach()
    weight_t = weight.T.contiguous().to(dtype)

    rotated = quantizer.rotation(blockify(weight_t, quantizer.block_size))
    _, scale = quantizer.quantizer(rotated)
    scale_bc = quantizer.quantizer.broadcast_scale(scale)

    qmax = quantizer.quantizer.qmax
    qmin = quantizer.quantizer.qmin
    codes = torch.round(rotated / scale_bc).clamp(qmin, qmax).to(torch.int8)

    return WeightRecord(
        codes=codes.cpu(),
        scale=scale.detach().to(torch.float32).cpu(),
        rotated_shape=tuple(codes.shape),
        weight_shape=tuple(weight.shape),
        scale_granularity=quantizer.quantizer.scale_granularity,
        clip_ratio=quantizer.quantizer.clip_ratio,
    )


@torch.no_grad()
def bake_weight_from_record(
    quantizer: SureQuantizer, linear: nn.Linear, record: WeightRecord
) -> None:
    """Write the dequantized record back into ``linear.weight``.

    Using the record (rather than re-running the quantizer) keeps the simulated
    weights bit-identical to what the INT4 artifact will reconstruct, which is
    what makes the round-trip test in ``tests/`` meaningful.
    """
    from ops.block_ops import deblockify

    device = linear.weight.device
    scale = record.scale.to(device=device, dtype=torch.float32)
    scale_bc = quantizer.quantizer.broadcast_scale(scale)
    rotated = record.codes.to(device=device, dtype=torch.float32) * scale_bc
    weight_t = deblockify(quantizer.rotation.inverse(rotated))
    linear.weight.copy_(weight_t.T.to(dtype=linear.weight.dtype))


@torch.no_grad()
def weight_mse(quantizer: SureQuantizer, linear: nn.Linear) -> float:
    """Reconstruction MSE of the rotated-domain round trip, in float32."""
    quantizer.eval()
    weight_t = linear.weight.detach().T.contiguous().float()
    out = quantizer(weight_t)
    return float((out["x_blk"] - out["x_hat_blk"]).square().mean())


def calibrate_layer(
    quantizer: SureQuantizer,
    sample: torch.Tensor,
    cfg,
    *,
    patience: int = 20,
    dtype: torch.dtype = torch.float32,
) -> tuple[list[dict[str, Any]], int | None]:
    """Train one quantizer's Givens angles with early stopping.

    Wraps :func:`train.calibrate_rotations.calibrate_rotation` with the early
    stop the design calls for: ``calibration_steps`` is an upper bound, not a
    fixed count. The best angles seen are restored on exit, so a late
    divergence cannot leave the layer worse than its best checkpoint.

    Args:
        quantizer: Quantizer to calibrate, already on the target device.
        sample: Calibration matrix ``[N, D]``.
        cfg: SureQuant config supplying steps, lr and loss weights.
        patience: Stop after this many steps without improvement.
        dtype: Compute dtype (float32 per I4).

    Returns:
        ``(logs, stopped_at_step)``; ``stopped_at_step`` is ``None`` if the full
        budget ran.
    """
    from loss.dkoleo import build_dk_loss
    from loss.reconstruction import reconstruction_loss
    from loss.total_loss import calibration_loss

    quantizer.train()
    if not hasattr(quantizer.rotation, "givens"):
        raise ValueError("calibrate_layer requires a rotation strategy with Givens angles")

    sample = sample.to(dtype)
    optimizer = torch.optim.Adam(
        quantizer.rotation.givens.parameters(), lr=cfg.calibration_lr
    )
    dk_loss_fn = build_dk_loss(cfg)

    logs: list[dict[str, Any]] = []
    n = sample.shape[0]
    best_loss = float("inf")
    best_theta = quantizer.rotation.givens.theta.detach().clone()
    stale = 0
    stopped_at: int | None = None

    for step in range(cfg.calibration_steps):
        optimizer.zero_grad(set_to_none=True)
        if n > cfg.calibration_batch_size:
            idx = torch.randperm(n, device=sample.device)[: cfg.calibration_batch_size]
            batch = sample[idx]
        else:
            batch = sample

        losses = calibration_loss(quantizer(batch), dk_loss_fn, cfg)
        if not torch.isfinite(losses.total):
            logs.append({"step": step, "loss": float("nan"), "diverged": True})
            stopped_at = step
            break

        item = losses.log(step, cfg)
        logs.append(item)
        rec_value = item["loss_rec"]

        # Select on reconstruction loss: the auxiliary terms are regularizers,
        # and the deployed metric is reconstruction fidelity.
        if rec_value < best_loss - 1e-12:
            best_loss = rec_value
            best_theta = quantizer.rotation.givens.theta.detach().clone()
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                stopped_at = step
                break

        losses.total.backward()
        optimizer.step()
        del losses

    with torch.no_grad():
        # Score the final update too, including a one-step calibration.
        if logs and stopped_at is None:
            final = quantizer(batch)
            final_rec = reconstruction_loss(final["x_blk"], final["x_hat_blk"])
            if float(final_rec) < best_loss:
                best_theta = quantizer.rotation.givens.theta.detach().clone()
        quantizer.rotation.givens.theta.copy_(best_theta)
    quantizer.eval()
    return logs, stopped_at


def calibrate_qwen25vl(
    model: nn.Module,
    cfg,
    *,
    targets: list | None = None,
    activations: dict[str, torch.Tensor] | None = None,
    patience: int = 20,
    dtype: torch.dtype = torch.float32,
    enforce_pad_zero: bool = True,
    vision_mlp_original: int | None = None,
    progress: bool = True,
) -> dict[str, LayerCalibrationRecord]:
    """Calibrate every wrapped layer, then bake weights from the records.

    Order follows the design: vision tower, then merger, then the text tower.
    ``activations`` is only needed in ``wa`` mode; the weight-only path is
    data-free (D5).

    Args:
        model: Model whose Linears are already wrapped.
        cfg: Validated SureQuant config.
        targets: Optional target list from preparation, used for group labels.
        activations: Per-layer activation matrices for W4A4, keyed by name.
        patience: Early-stopping patience.
        dtype: Calibration dtype (float32 per I4).
        enforce_pad_zero: Re-zero vision-MLP pads after each bake (D1/I9).
        progress: Print per-layer progress.

    Returns:
        One :class:`LayerCalibrationRecord` per calibrated layer.
    """
    group_of = {t.name: t.group for t in (targets or [])}
    modules = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SureQuantLinear)
    ]
    modules.sort(key=lambda item: _calibration_order(item[0], group_of.get(item[0])))

    records: dict[str, LayerCalibrationRecord] = {}
    touched_vision = False

    for index, (name, module) in enumerate(modules, start=1):
        group = group_of.get(name, _infer_group(name))
        record = LayerCalibrationRecord(name=name, group=group)
        device = module.linear.weight.device
        if progress:
            print(f"[calibrate {index}/{len(modules)}] {name} ({group})")

        if module.activation_quantizer is not None:
            if activations is None or name not in activations:
                raise ValueError(
                    f"{name}: activation quantization requested but no activation "
                    "data supplied. Collect activations first (qwen25vl_quant.data) "
                    "or use mode='weight_only'."
                )
            values = activations[name]
            if values.shape[-1] != module.activation_quantizer.dim:
                raise ValueError(
                    f"{name}: activation dim {values.shape[-1]} != quantizer dim "
                    f"{module.activation_quantizer.dim}"
                )
            module.activation_quantizer.to(device)
            logs, stopped = calibrate_layer(
                module.activation_quantizer,
                values.to(device),
                cfg,
                patience=patience,
                dtype=dtype,
            )
            record.activation_logs = logs
            record.stopped_at_step = stopped

        if module.weight_quantizer is not None:
            module.weight_quantizer.to(device)
            weight_t = module.linear.weight.detach().T.contiguous().to(dtype)
            logs, stopped = calibrate_layer(
                module.weight_quantizer, weight_t, cfg, patience=patience, dtype=dtype
            )
            record.weight_logs = logs
            record.stopped_at_step = stopped

            # Capture codes BEFORE baking: this is the I1 fix.
            record.weight_record = encode_weight_record(
                module.weight_quantizer, module.linear, dtype=dtype
            )
            record.weight_mse = weight_mse(module.weight_quantizer, module.linear)
            bake_weight_from_record(
                module.weight_quantizer, module.linear, record.weight_record
            )
            if ".mlp." in name and _is_vision_name(name):
                touched_vision = True

        records[name] = record
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if enforce_pad_zero and touched_vision:
        zeroed = zero_vision_mlp_pads(model, original=vision_mlp_original)
        if progress:
            print(f"[calibrate] re-zeroed {zeroed} vision-MLP pad tensor(s)")
    return records


def _is_vision_name(name: str) -> bool:
    return "visual" in name


def _calibration_order(name: str, group: str | None) -> tuple[int, int, str]:
    """Sort key: vision, then merger, then text; q/k/v/o before gate/up/down."""
    effective = group or _infer_group(name)
    group_rank = {"vision": 0, "merger": 1, "language": 2}.get(effective, 3)
    if "q_proj" in name or "qkv" in name:
        inner = 0
    elif "k_proj" in name:
        inner = 1
    elif "v_proj" in name:
        inner = 2
    elif "o_proj" in name or name.endswith("attn.proj"):
        inner = 3
    elif "gate_proj" in name:
        inner = 4
    elif "up_proj" in name:
        inner = 5
    elif "down_proj" in name:
        inner = 6
    else:
        inner = 7
    return group_rank, inner, name


def _infer_group(name: str) -> str:
    if "merger" in name:
        return "merger"
    if "visual" in name:
        return "vision"
    return "language"
