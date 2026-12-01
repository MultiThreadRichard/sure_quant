"""[NOT ENABLED] Qwen2.5-VL W4A4 linear: decode steps (one token) use the fused act-quant + GEMV kernel.

Only used when w4a4_int_inference.FUSED_QWEN_DECODE is True. Measured slower than the two-step path.

Prefill and any other shape fall back to W4A4IntLinear.forward, so the numerics match the LLaVA path.
"""

from __future__ import annotations

import torch

from .w4a4_int_linear import W4A4IntLinear
from .w4a4_qwen_fused_ops import fused_act_gemv


class W4A4QwenLinear(W4A4IntLinear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.float16 or not x.is_cuda or x.numel() != self.in_features:
            return super().forward(x)
        lead = x.shape[:-1]
        y = fused_act_gemv(
            x.reshape(1, self.in_features),
            self.act_signs,
            self.act_ang,
            self.act_clip,
            self.packed_weight,
            self.weight_scale,
            self.weight_zero,
        )
        if self.bias is not None:
            y = y + self.bias
        return y.to(self.dtype).reshape(*lead, self.out_features)
