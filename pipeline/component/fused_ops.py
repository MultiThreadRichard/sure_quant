"""Fused kernels swapped into a stock LLaVA module tree at load time (instance-level, no global patch)."""

from __future__ import annotations

import types

import torch
from torch import nn
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from .cuda_ext import rmsnorm


def _fused_rmsnorm_forward(self: LlamaRMSNorm, hidden_states: torch.Tensor) -> torch.Tensor:
    if hidden_states.dtype != torch.float16 or not hidden_states.is_cuda:
        return LlamaRMSNorm.forward(self, hidden_states)
    return rmsnorm(hidden_states, self.weight, self.variance_epsilon)


def fuse_rmsnorm(model: nn.Module) -> int:
    count = 0
    for module in model.modules():
        if isinstance(module, LlamaRMSNorm):
            module.forward = types.MethodType(_fused_rmsnorm_forward, module)
            count += 1
    return count
