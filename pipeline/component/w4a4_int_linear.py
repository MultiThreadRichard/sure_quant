"""Linear layer for the integer W4A4 artifact (layout k128_int4_v2).

Activations are rotated and quantized per 128-block, then multiplied with the packed int4 weight by the
s8 MMA kernels. The weight codes are Q(R w) with the same R as the activation, so the integer sum over K
equals x . w up to quantization error. Asymmetric weights pass their int8 zero point to the kernels,
which subtract it inside the block accumulation. The bias is added in the output dtype.
"""

from __future__ import annotations

import torch
from torch import nn

from . import w4a4_int_ops as ops


class W4A4IntLinear(nn.Module):
    def __init__(self, state: dict, bias: torch.Tensor | None, *, device, dtype: torch.dtype = torch.float16):
        super().__init__()
        self.in_features = int(state["in_features"])
        self.out_features = int(state["out_features"])
        self.act_clip = float(state["act_clip"])
        self.dtype = dtype
        self.register_buffer("act_signs", state["act_signs"].to(device))
        self.register_buffer("act_ang", state["act_ang"].to(device).contiguous())
        self.register_buffer("packed_weight", state["packed_weight"].to(device).contiguous())
        self.register_buffer("weight_scale", state["weight_scale"].to(device=device, dtype=torch.float16).contiguous())
        if "weight_zero" in state:
            self.register_buffer("weight_zero", state["weight_zero"].to(device=device, dtype=torch.int8).contiguous())
        else:
            self.weight_zero = None
        if bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", bias.to(device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        q, s, ws = ops.act_quant_int4(
            x.reshape(-1, self.in_features).to(torch.float16),
            self.act_signs,
            self.act_ang,
            clip=self.act_clip,
            qmax=7,
        )
        y = ops.w4a4_matmul(q, s, ws, self.packed_weight, self.weight_scale, self.weight_zero)
        if self.bias is not None:
            y = y + self.bias
        return y.to(self.dtype).reshape(*lead, self.out_features)
