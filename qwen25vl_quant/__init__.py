"""SureQuant rotation quantization for Qwen2.5-VL.

See ``docs/qwen2_5_vl_7b_quant_design.md`` for the design this implements.
"""

from __future__ import annotations

from .config import (
    VISION_MLP_ORIGINAL,
    VISION_MLP_PADDED,
    Qwen25VLQuantConfig,
    Qwen25VLQuantScope,
    QuantMode,
    build_surequant_config,
    resolve_block_size,
)
from .invariants import (
    PadInvariantError,
    assert_vision_mlp_pads_zero,
    vision_mlp_pad_report,
)
from .modeling import (
    QuantTarget,
    SkippedTarget,
    find_language_root,
    find_merger_root,
    find_vision_root,
    iter_linear_targets,
    pad_vision_mlp_intermediate,
    prepare_qwen25vl_for_quantization,
    vision_mlp_pad_widths,
    zero_vision_mlp_pads,
)

__all__ = [
    "VISION_MLP_ORIGINAL",
    "VISION_MLP_PADDED",
    "Qwen25VLQuantConfig",
    "Qwen25VLQuantScope",
    "QuantMode",
    "build_surequant_config",
    "resolve_block_size",
    "PadInvariantError",
    "assert_vision_mlp_pads_zero",
    "vision_mlp_pad_report",
    "QuantTarget",
    "SkippedTarget",
    "find_language_root",
    "find_merger_root",
    "find_vision_root",
    "iter_linear_targets",
    "pad_vision_mlp_intermediate",
    "prepare_qwen25vl_for_quantization",
    "vision_mlp_pad_widths",
    "zero_vision_mlp_pads",
]
