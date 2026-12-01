"""Model loading for the benchmark scripts: the six low-bit artifact types plus the original SureQuant saves.

Dispatch matches stage2_lowbit.py: a k128_lowbit.pt directory (W8A8 / W4A4) goes through
load_k128_lowbit_model, a lowbit.pt directory (W8A16 / W4A16) through load_lowbit_model. Any other directory is
loaded exactly as before (load_quantized_model), and the caller keeps using model_mode for its label.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from component.inference import load_quantized_model
from component.lowbit_inference import is_lowbit_dir, load_lowbit_artifact, load_lowbit_model
from component.lowbit_k128 import is_k128_lowbit_dir, load_k128_artifact, load_k128_lowbit_model


def load_eval_quantized(model_path: str | Path, device: str, dtype: torch.dtype) -> tuple[Any, Any, str | None]:
    """Return (model, processor, label). label is None for the original saves (use model_mode)."""
    model_path = Path(model_path)
    if is_k128_lowbit_dir(model_path):
        artifact = load_k128_artifact(model_path)
        model, processor = load_k128_lowbit_model(model_path, device=device, dtype=dtype)
        return model, processor, f"{artifact['quant']['mode']} {artifact['fmt']} (k128_lowbit_v2)"
    if is_lowbit_dir(model_path):
        artifact = load_lowbit_artifact(model_path)
        model, processor = load_lowbit_model(model_path, device=device, dtype=dtype)
        return model, processor, f"{artifact['quant']['mode']} {artifact['fmt']} (sure_lowbit_v1)"
    model, processor = load_quantized_model(model_path, device=device, dtype=dtype)
    return model, processor, None
