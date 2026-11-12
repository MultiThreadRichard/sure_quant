"""W4A16 linear: INT4 weights through the opt2 SM120 kernels, same call signature as nn.Linear."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .cuda_ext import GEMV_MAX_ROWS, act_rotate_quant, inverse_rotate, w4a4_gemv, w4a16_matmul
from .rotation import kernel_rotation_params, make_quantizer

SHARED_INPUT_PROJECTIONS =(("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"))


class SureQlinear(nn.Module):
    def __init__(
        self,
        state: dict[str, Any],
        bias: torch.Tensor | None,
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        if dtype != torch.float16:
            raise ValueError("opt2 kernels operate on fp16 activations")
        self.in_features = int(state["in_features"])
        self.out_features = int(state["out_features"])
        self.dtype = dtype

        act = state.get("act")
        self.act_enabled = act is not None
        if self.act_enabled:
            act_quantizer = make_quantizer(self.in_features, act["spec"])
            act_quantizer.load_state_dict(act["state_dict"])
            act_signs, act_theta = kernel_rotation_params(act_quantizer)
            act_ang = torch.stack((act_theta.cos(), act_theta.sin()), dim=-1)
            self.act_bits = int(act["spec"]["num_bits"])
            self.act_qmax = 2 ** (self.act_bits - 1) - 1
            self.act_clip = float(act["spec"]["clip_ratio"])
            self.register_buffer("act_signs", act_signs.to(device=device, dtype=torch.float32).contiguous())
            self.register_buffer("act_ang", act_ang.to(device=device, dtype=torch.float32).contiguous())
        else:
            self.act_bits = 16

        self.register_buffer("packed_weight", state["packed_weight"].to(device=device, dtype=torch.uint8).contiguous())
        self.register_buffer("weight_scale", state["weight_scale"].to(device=device, dtype=torch.float32).contiguous())
        self.register_buffer("out_signs", state["out_signs"].to(device=device, dtype=torch.float32).contiguous())
        self.register_buffer("out_theta", state["out_theta"].to(device=device, dtype=torch.float32).contiguous())
        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(bias.to(device=device, dtype=dtype).contiguous(), requires_grad=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        leading = x.shape[:-1]
        x2 = x.reshape(-1, self.in_features).to(self.dtype)
        if self.act_enabled and x2.shape[0] <= GEMV_MAX_ROWS:
            z = w4a4_gemv(
                x2, self.act_signs, self.act_ang, self.packed_weight, self.weight_scale, self.act_clip, self.act_qmax
            )
        else:
            if self.act_enabled:
                x2 = act_rotate_quant(x2, self.act_signs, self.act_ang, self.act_clip, self.act_qmax)
            z = w4a16_matmul(x2, self.packed_weight, self.weight_scale)
        y = inverse_rotate(z, self.out_signs, self.out_theta, self.bias)
        return y.view(*leading, self.out_features)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"w_bits=4, a_bits={self.act_bits}"
        )


class SharedInputGroup(nn.Module):
    """Projections that read the same weight-only input, served by one GEMV/GEMM and one epilogue.

    The members' packed weights, scales and rotations are concatenated along the output axis.
    Every 128-wide output block keeps its own rotation, so the concatenated result equals the
    separate projections. Members cache the last fused result by input identity, which only
    changes speed: a call with a different tensor recomputes the group.
    """

    def __init__(self, states: list[dict[str, Any]], biases: list[torch.Tensor | None], *, device, dtype=torch.float16):
        super().__init__()
        if any(state["act"] is not None for state in states):
            raise ValueError("shared-input fusion only applies to weight-only (W4A16) members")
        in_features = {int(state["in_features"]) for state in states}
        if len(in_features) != 1:
            raise ValueError(f"group members disagree on in_features: {sorted(in_features)}")
        self.in_features = in_features.pop()

        self.bounds: list[tuple[int, int]] = []
        start = 0
        for state in states:
            width = int(state["out_features"])
            self.bounds.append((start, start + width))
            start += width
        self.out_features = start

        self.register_buffer("packed_weight", torch.cat([s["packed_weight"] for s in states], dim=1).to(device))
        self.register_buffer(
            "weight_scale", torch.cat([s["weight_scale"] for s in states], dim=1).to(device, torch.float32)
        )
        self.register_buffer("out_signs", torch.cat([s["out_signs"] for s in states], dim=0).to(device, torch.float32))
        self.register_buffer("out_theta", torch.cat([s["out_theta"] for s in states], dim=0).to(device, torch.float32))
        if all(bias is None for bias in biases):
            self.register_buffer("bias", None)
        else:
            parts = [
                torch.zeros(hi - lo, dtype=dtype) if bias is None else bias.detach().to("cpu", dtype)
                for (lo, hi), bias in zip(self.bounds, biases)
            ]
            self.register_buffer("bias", torch.cat(parts).to(device))
        self._last_x: torch.Tensor | None = None
        self._last_y: torch.Tensor | None = None

    @torch.no_grad()
    def project(self, slot: int, x: torch.Tensor) -> torch.Tensor:
        if x is not self._last_x:
            x2 = x.reshape(-1, self.in_features).to(torch.float16)
            z = w4a16_matmul(x2, self.packed_weight, self.weight_scale)
            self._last_y = inverse_rotate(z, self.out_signs, self.out_theta, self.bias)
            self._last_x = x
        lo, hi = self.bounds[slot]
        return self._last_y[:, lo:hi].reshape(*x.shape[:-1], hi - lo)


class SharedInputMember(nn.Module):
    """One projection of a SharedInputGroup; same call signature as nn.Linear."""

    def __init__(self, group: SharedInputGroup, slot: int, out_features: int):
        super().__init__()
        self.group = group
        self.slot = slot
        self.in_features = group.in_features
        self.out_features = out_features
        self.act_enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.group.project(self.slot, x)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, slot={self.slot}"


W4A16_MODULES = (SureQlinear, SharedInputMember)


def plan_shared_input_groups(layers: dict[str, dict[str, Any]]) -> list[list[str]]:
    """Sibling projections over one input whose members are all weight-only."""
    groups = []
    for name in layers:
        parent, _, leaf = name.rpartition(".")
        for members in SHARED_INPUT_PROJECTIONS:
            if leaf != members[0]:
                continue
            names = [f"{parent}.{member}" if parent else member for member in members]
            if all(n in layers and layers[n]["act"] is None for n in names):
                groups.append(names)
    return groups
