"""Fused RMSNorm for the Qwen2.5-VL text decoder (Qwen2RMSNorm), swapped in at load time.

LLaVA keeps using fused_ops.fuse_rmsnorm (LlamaRMSNorm only). The vision tower also uses Qwen2RMSNorm, but
it runs once per prompt, so it is left untouched here.
"""

from __future__ import annotations

import types

import torch
from torch import nn
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2RMSNorm

from .cuda_ext import rmsnorm


def _fused_qwen_rmsnorm_forward(self: Qwen2RMSNorm, hidden_states: torch.Tensor) -> torch.Tensor:
    if hidden_states.dtype != torch.float16 or not hidden_states.is_cuda:
        return Qwen2RMSNorm.forward(self, hidden_states)
    return rmsnorm(hidden_states, self.weight, self.variance_epsilon)


def fuse_qwen_rmsnorm(model: nn.Module) -> int:
    """Patch every text-decoder Qwen2RMSNorm; returns the number patched."""
    count = 0
    for name, module in model.named_modules():
        if isinstance(module, Qwen2RMSNorm) and "visual" not in name:
            module.forward = types.MethodType(_fused_qwen_rmsnorm_forward, module)
            count += 1
    return count
