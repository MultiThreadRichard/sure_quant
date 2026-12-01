"""Rebuild the stock HF model for the artifact's arch and swap in the integer W4A4 linears from a k128_int4_v2 artifact."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .fused_ops import fuse_rmsnorm
from .fused_ops_qwen import fuse_qwen_rmsnorm
from .inference import _check_artifact_matches, _replace_module
from .model_spec import spec_for_model_dir
from .w4a4_calibrate import load_w4a4_v2
from .w4a4_int_linear import W4A4IntLinear
from .w4a4_qwen_linear import W4A4QwenLinear

# Fused act-quant + GEMV decode path for Qwen2.5-VL. Measured slower than the two-step path (about 10 ms vs
# 5.4 ms per token for the same linears), so it stays off; see pipeline/doc/exp_op_qwen.md section 7.10.
FUSED_QWEN_DECODE = False


def load_w4a4_int_model(
    model_dir: str | Path,
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    fuse_norms: bool = True,
):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoProcessor
    from transformers.modeling_utils import no_init_weights

    model_dir = Path(model_dir)
    spec = spec_for_model_dir(model_dir)
    config = AutoConfig.from_pretrained(model_dir)
    artifact = load_w4a4_v2(model_dir)
    _check_artifact_matches(artifact, spec, config)
    layers = artifact["layers"]
    dense = artifact["dense_state"]

    with torch.device(device), no_init_weights(), init_empty_weights(include_buffers=False):
        model = spec.model_class()._from_config(config, torch_dtype=dtype)

    linear_cls = W4A4QwenLinear if (spec.arch == "qwen25vl" and FUSED_QWEN_DECODE) else W4A4IntLinear
    for name, state in layers.items():
        bias_key = f"{name}.bias"
        bias = dense[bias_key] if bias_key in dense else None
        _replace_module(model, name, linear_cls(state, bias, device=device, dtype=dtype))

    bias_keys = {f"{name}.bias" for name in layers}
    to_load = {key: value.to(device) for key, value in dense.items() if key not in bias_keys}
    missing, unexpected = model.load_state_dict(to_load, strict=False, assign=True)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in dense state: {unexpected[:5]}")
    owned_prefixes = tuple(f"{name}." for name in layers)
    uncovered = [key for key in missing if not key.startswith(owned_prefixes)]
    if uncovered:
        raise RuntimeError(f"Model keys without a stored tensor: {uncovered[:5]}")

    if fuse_norms:
        if spec.arch == "qwen25vl":
            fuse_qwen_rmsnorm(model)
        else:
            fuse_rmsnorm(model)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_dir)
    return model, processor
