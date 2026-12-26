"""INT4 artifact packing and the quantization manifest.

Design references: docs/qwen2_5_vl_7b_quant_design.md sections 5.8, 4.9.

The packing format matches ``llava_quant/llava_wa/persistence.py`` exactly --
signed two's-complement nibbles, two values per uint8, low nibble first -- so
the existing W4A16 kernel can consume these artifacts unchanged.

**Design issue I1.** The LLaVA path re-encodes from the baked weight, shipping
``Q(bake(W))`` instead of the calibrated ``Q(RW)``. Here the codes come from
the :class:`~qwen25vl_quant.calibration.WeightRecord` captured during
calibration, so the artifact is bit-identical to what calibration selected.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn

from model.sure_quant_linear import SureQuantLinear
from ops.block_ops import deblockify

from .calibration import LayerCalibrationRecord, WeightRecord
from .config import (
    GIVENS_PAIRS_PER_BLOCK,
    VISION_MLP_ORIGINAL,
    VISION_MLP_PADDED,
)
from .modeling import zero_vision_mlp_pads

INT4_WEIGHTS_NAME = "surequant_int4_weights.pt"
MANIFEST_NAME = "quantization_manifest.json"
KV_CONTROLLER_NAME = "surequant_kv_controller.pt"
INT4_FORMAT_VERSION = 1


def pack_signed_int4(values: torch.Tensor) -> torch.Tensor:
    """Pack signed values in ``[-8, 7]`` two per uint8 (low nibble first)."""
    values = values.detach().to(device="cpu", dtype=torch.int8).flatten()
    if values.numel() and (int(values.min()) < -8 or int(values.max()) > 7):
        raise ValueError("INT4 values must lie in [-8, 7]")
    nibbles = torch.bitwise_and(values.to(torch.int16), 0x0F).to(torch.uint8)
    if nibbles.numel() % 2:
        nibbles = torch.cat((nibbles, torch.zeros(1, dtype=torch.uint8)))
    return nibbles[0::2] | (nibbles[1::2] << 4)


def unpack_signed_int4(packed: torch.Tensor, value_count: int) -> torch.Tensor:
    """Unpack two's-complement nibbles back into an int8 vector."""
    packed = packed.detach().to(device="cpu", dtype=torch.uint8).flatten()
    nibbles = torch.empty(packed.numel() * 2, dtype=torch.uint8)
    nibbles[0::2] = packed & 0x0F
    nibbles[1::2] = (packed >> 4) & 0x0F
    signed = nibbles.to(torch.int8)
    signed[signed >= 8] -= 16
    if value_count < 0 or value_count > signed.numel():
        raise ValueError(
            f"Invalid unpacked INT4 value count: {value_count} vs {signed.numel()}"
        )
    return signed[:value_count]


def build_int4_artifact(records: dict[str, LayerCalibrationRecord]) -> dict[str, Any]:
    """Serialize calibrated weight records into the packed INT4 artifact.

    Args:
        records: Calibration output; layers without a ``weight_record`` are
            skipped (for example activation-only layers).

    Returns:
        A dict suitable for ``torch.save``.
    """
    layers: dict[str, Any] = {}
    for name, record in records.items():
        weight_record = record.weight_record
        if weight_record is None:
            continue
        layers[name] = {
            "packed_weight": pack_signed_int4(weight_record.codes),
            "scale": weight_record.scale,
            "rotated_shape": list(weight_record.rotated_shape),
            "weight_shape": list(weight_record.weight_shape),
            "scale_granularity": weight_record.scale_granularity,
            "clip_ratio": weight_record.clip_ratio,
        }
    return {
        "format_version": INT4_FORMAT_VERSION,
        "num_bits": 4,
        "packing": "signed_twos_complement_two_values_per_uint8",
        "layers": layers,
    }


@torch.no_grad()
def restore_int4_weights(
    model: nn.Module,
    artifact: dict[str, Any],
    *,
    enforce_pad_zero: bool = True,
    vision_mlp_original: int | None = None,
) -> int:
    """Decode packed weights and write them back through the inverse rotation.

    Pads are re-zeroed afterwards: the inverse rotation reintroduces residue on
    the vision-MLP pad rows (design issue D1/I9).

    Args:
        model: Model whose Linears are already wrapped and whose rotation
            parameters are already loaded.
        artifact: Output of :func:`build_int4_artifact`.
        enforce_pad_zero: Re-zero vision-MLP pads after restoring.
        vision_mlp_original: Unpadded vision intermediate size.

    Returns:
        Number of restored layers.

    Raises:
        ValueError: On a version or bit-width mismatch, or a shape disagreement.
        KeyError: If the artifact names a layer the model does not have.
    """
    if artifact.get("format_version") != INT4_FORMAT_VERSION:
        raise ValueError(f"Unsupported INT4 format version: {artifact.get('format_version')}")
    if artifact.get("num_bits") != 4:
        raise ValueError(f"Expected a 4-bit artifact, got {artifact.get('num_bits')}")

    modules = dict(model.named_modules())
    restored = 0
    for name, state in artifact["layers"].items():
        module = modules.get(name)
        if not isinstance(module, SureQuantLinear) or module.weight_quantizer is None:
            raise KeyError(f"No matching SureQuantLinear for packed weight: {name}")

        rotated_shape = tuple(int(v) for v in state["rotated_shape"])
        value_count = 1
        for dim in rotated_shape:
            value_count *= dim
        codes = unpack_signed_int4(state["packed_weight"], value_count)

        device = module.linear.weight.device
        scale = state["scale"].to(device=device, dtype=torch.float32)
        scale_bc = module.weight_quantizer.quantizer.broadcast_scale(scale)
        rotated = codes.reshape(rotated_shape).to(device=device, dtype=torch.float32)
        rotated = rotated * scale_bc

        weight_t = deblockify(module.weight_quantizer.rotation.inverse(rotated))
        weight = weight_t.T.to(dtype=module.linear.weight.dtype)
        if list(weight.shape) != list(state["weight_shape"]):
            raise ValueError(
                f"{name}: restored shape {list(weight.shape)} != saved "
                f"{state['weight_shape']}"
            )
        module.linear.weight.copy_(weight)
        restored += 1

    if enforce_pad_zero:
        zero_vision_mlp_pads(model, original=vision_mlp_original)
    return restored


def build_manifest(
    *,
    model_name: str,
    mode: str,
    cfg,
    report,
    records: dict[str, LayerCalibrationRecord] | None = None,
    padded: bool = True,
    transformers_version: str | None = None,
) -> dict[str, Any]:
    """Assemble the quantization manifest.

    Every discovered Linear appears either under ``modules`` or ``skipped``;
    nothing is dropped silently (design issue I2).
    """
    if transformers_version is None:
        try:
            import transformers

            transformers_version = transformers.__version__
        except Exception:  # pragma: no cover - transformers always present in use
            transformers_version = None

    records = records or {}
    # Report the widths actually used, not the released checkpoint's 3420/3456.
    pad_widths = getattr(report, "pad_widths", None) or (
        VISION_MLP_ORIGINAL,
        VISION_MLP_PADDED,
    )
    pad_original, pad_padded = pad_widths

    modules: dict[str, Any] = {}
    for target in report.targets:
        record = records.get(target.name)
        entry: dict[str, Any] = {
            "group": target.group,
            "weight_quantized": target.weight_block_size is not None,
            "activation_quantized": target.activation_block_size is not None,
            "block_size": target.weight_block_size or target.activation_block_size,
            "kernel_compatible": target.weight_block_size == 128,
            "weight_shape": list(target.module.weight.shape),
        }
        if target.group == "vision" and "mlp." in target.name and padded:
            original_shape = _original_vision_shape(
                target.name,
                list(target.module.weight.shape),
                original=pad_original,
                padded=pad_padded,
            )
            # Only record it when padding actually changed the shape.
            if original_shape != list(target.module.weight.shape):
                entry["original_weight_shape"] = original_shape
        if record is not None:
            if record.weight_mse is not None:
                entry["weight_mse"] = record.weight_mse
            if record.stopped_at_step is not None:
                entry["stopped_at_step"] = record.stopped_at_step
        modules[target.name] = entry

    counts = report.counts_by_group()
    return {
        "model": model_name,
        "transformers_version": transformers_version,
        "mode": mode,
        "block_size": cfg.block_size,
        "num_bits": cfg.num_bits,
        "clip_ratio": cfg.clip_ratio,
        "dk_loss_type": cfg.dk_loss_type,
        "scale_refine_steps": 2 if cfg.dk_loss_type == "grid_crest_ls" else 0,
        "givens_pairs_per_block": GIVENS_PAIRS_PER_BLOCK,
        "scale_granularity": cfg.weight_scale_granularity,
        "rotation_order": cfg.order,
        "calibration_dtype": cfg.dtype,
        "padded": {
            "vision_mlp_intermediate": {
                "original": pad_original,
                "padded": pad_padded,
                "pads_zeroed": True,
                "blocks_padded": report.padded_blocks,
            }
        }
        if padded
        else {},
        "counts": {**counts, "total": len(report.targets)},
        "modules": modules,
        "skipped": [asdict(s) for s in report.skipped],
    }


def _original_vision_shape(
    name: str,
    shape: list[int],
    *,
    original: int = VISION_MLP_ORIGINAL,
    padded: int = VISION_MLP_PADDED,
) -> list[int]:
    """Map a padded vision-MLP weight shape back to its unpadded form."""
    if name.endswith("down_proj") and len(shape) == 2 and shape[1] == padded:
        return [shape[0], original]
    if len(shape) == 2 and shape[0] == padded:
        return [original, shape[1]]
    return shape


def save_quantized_artifacts(
    output_dir: str | Path,
    *,
    records: dict[str, LayerCalibrationRecord],
    manifest: dict[str, Any],
    kv_controller: nn.Module | None = None,
) -> Path:
    """Write the INT4 artifact, manifest and optional KV controller state.

    Returns:
        The output directory.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    artifact = build_int4_artifact(records)
    if artifact["layers"]:
        torch.save(artifact, output_dir / INT4_WEIGHTS_NAME)

    (output_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if kv_controller is not None:
        torch.save(kv_controller.state_dict(), output_dir / KV_CONTROLLER_NAME)
    return output_dir


def load_int4_artifact(output_dir: str | Path) -> dict[str, Any]:
    """Load the packed INT4 artifact from ``output_dir``."""
    path = Path(output_dir) / INT4_WEIGHTS_NAME
    if not path.exists():
        raise FileNotFoundError(f"Packed INT4 weight file is missing: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def load_manifest(output_dir: str | Path) -> dict[str, Any]:
    """Load the quantization manifest from ``output_dir``."""
    return json.loads((Path(output_dir) / MANIFEST_NAME).read_text(encoding="utf-8"))
