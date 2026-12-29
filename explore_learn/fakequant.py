"""Install the W4A4 fake quantisation of a calibrated rot.pt on the FP16 Qwen2.5-VL-7B model (all 358 linears).

For every target linear with weight W [out, in] and rotation (signs s, angles theta):
  weight      <- Q(R W)        (rotate the weight per 128-group, quantise, store in fp16)
  input hook  : x -> Q(R x)    (forward pre-hook; the same R and Q as calibration)
Targets: LM decoder (language_model.layers.*, 196 linears), vision blocks (visual.blocks.*, 160 linears),
and merger MLP (visual.merger.mlp.*, 2 linears). lm_head and the embeddings stay FP16.

A rot.pt entry with "pad" (vision down_proj, input 3420 -> 3456) replaces the linear with one of padded input
width; the input hook zero-pads the activation. Padding is function preserving.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

if __package__:
    from . import rot
else:
    import rot

EXPECTED_LINEARS = 358


def fq(z: torch.Tensor, mode: str = "absmax") -> torch.Tensor:
    """INT4 fake quantisation per 128-group on the last dim of a [N, G*128] tensor."""
    return rot.fake_quant_int4(z.reshape(z.shape[0], -1, rot.GROUP), mode).reshape(z.shape)


def quant_targets(model: nn.Module) -> dict[str, nn.Linear]:
    """The 358 linears of the 'all' scope (LM decoder 196 + vision blocks 160 + merger 2)."""
    targets = {}
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        dotted = "." + name + "."
        if ".language_model.layers." in dotted or ".visual.blocks." in dotted or ".visual.merger.mlp." in dotted:
            targets[name] = mod
    return targets


def apply_fake_quant(model: nn.Module, rot_path: Path, device: str) -> int:
    """Fake-quantise all targets with the rotations in rot_path. Returns the number of quantised linears."""
    state = torch.load(rot_path, weights_only=True)["layers"]
    return apply_rotations(model, state, device, quant_targets(model))


def apply_rotations(model, state, device, targets):
    """Apply in-memory shared rotations to an explicit set of original linears."""
    missing = [n for n in targets if n not in state]
    if missing:
        raise KeyError(f"no rotation for {missing[:3]} ({len(missing)} layers missing)")
    n_applied = 0
    with torch.no_grad():
        for name, mod in targets.items():
            s = state[name]
            signs = s["signs"].to(device)
            theta = s["theta"].to(device)
            weight_scale = s.get("weight_scale", "absmax")
            activation_scale = s.get("activation_scale", "absmax")
            pad = s.get("pad")
            w = mod.weight.data.float()
            if pad:
                w = F.pad(w, (0, pad - w.shape[1]))
            wq = fq(rot.rotate(w, signs, theta), weight_scale)
            if pad:
                new = nn.Linear(pad, mod.out_features, bias=mod.bias is not None, device=device, dtype=torch.float16)
                parent_name, child = name.rsplit(".", 1)
                setattr(model.get_submodule(parent_name), child, new)
                new.weight.data.copy_(wq.to(torch.float16))
                if mod.bias is not None:
                    new.bias.data.copy_(mod.bias.data)
                target, in_pad = new, pad
            else:
                mod.weight.data.copy_(wq.to(torch.float16))
                target, in_pad = mod, None

            def pre(_m, inp, signs=signs, theta=theta, in_pad=in_pad, mode=activation_scale):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                if in_pad and in_pad > x.shape[-1]:
                    x = F.pad(x, (0, in_pad - x.shape[-1]))
                xq = fq(rot.rotate(x, signs, theta), mode)
                return (xq.reshape(*inp[0].shape[:-1], xq.shape[-1]).to(torch.float16),)

            target.register_forward_pre_hook(pre)
            n_applied += 1
    return n_applied
