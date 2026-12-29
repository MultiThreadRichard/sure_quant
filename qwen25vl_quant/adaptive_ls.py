"""Layer-wise GridLS selection on a fixed, calibrated P rotation."""

import math

import torch

from explore_learn import fakequant, rot

from .w4a4_protocol import P_REFINEMENTS


def balanced_error(pred, target, labels):
    """Average token relative squared error with equal weight per present modality."""
    error = (pred - target).square().sum(1) / target.square().sum(1).clamp_min(1e-30)
    counts = torch.bincount(labels, minlength=2)
    return (error / counts[labels]).sum() / (counts > 0).sum()


@torch.no_grad()
def select_scale(xr, wr, target, labels, min_gain):
    """Compare both grids on the same P rotation. Prefer absmax on ties."""
    scores = []
    for mode in ("absmax", "grid_ls"):
        pred = fakequant.fq(xr, mode) @ fakequant.fq(wr, mode).T
        scores.append(balanced_error(pred, target, labels))
    base, grid = torch.stack(scores).tolist()
    if not (math.isfinite(base) and math.isfinite(grid)):
        raise ValueError("Nonfinite scale selection loss")
    selected = "grid_ls" if grid < base * (1 - min_gain) else "absmax"
    return selected, base, grid


def apply_scale_budget(state, diagnostics, fraction):
    """Use GridLS only on eligible layers with the greatest relative error reduction."""
    if not 0 <= fraction <= 1 or state.keys() != diagnostics.keys():
        raise ValueError("Invalid adaptive scale budget or layer coverage")
    eligible = []
    for name, row in diagnostics.items():
        if row["selected"] == "grid_ls":
            gain = (row["p_error"] - row["grid_error"]) / max(row["p_error"], 1e-30)
            eligible.append((gain, name))
    keep = {name for _, name in sorted(eligible, reverse=True)[: int(len(state) * fraction)]}
    for name, layer in state.items():
        mode = "grid_ls" if name in keep else "absmax"
        layer.update(weight_scale=mode, activation_scale=mode)
        diagnostics[name]["selected"] = mode
    return len(keep)


@torch.no_grad()
def assess_layer(weight, rows, labels, state):
    """Compare both grids after P calibration with the same rotation used at inference."""
    cfg = P_REFINEMENTS["P-AdaptiveLS"]
    device = weight.device
    x = rows.to(device, torch.float32)
    y = x @ weight.T
    signs, theta = state["signs"].to(device), state["theta"].to(device)
    wr = rot.rotate(weight, signs, theta)
    xr = rot.rotate(x, signs, theta)
    mode, base, grid = select_scale(xr, wr, y, labels.to(device), cfg["min_gain"])
    return {"selected": mode, "p_error": base, "grid_error": grid}
