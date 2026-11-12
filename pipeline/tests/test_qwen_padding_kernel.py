import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from component.calibrate import CalibrationSettings, _export_layer, search_layer
from component.grid import Trial
from component.int4 import unpack_signed_int4
from component.model_spec import QWEN25VL
from component.qlinear import SureQlinear

QWEN_DIR = Path("/home/ecnu01/workspace/models/Qwen2.5-VL-7B-Instruct")
BLOCK = "visual.blocks.0.mlp"
REAL = QWEN25VL.real_vision_mlp
PADDED = QWEN25VL.padded_vision_mlp
HIDDEN = 1280
TRIAL = Trial(0, 50, 1e-3, 0.9, 1.0, 0.8, 0.0, 0.01)

pytestmark = pytest.mark.skipif(not (QWEN_DIR / "model.safetensors.index.json").exists(), reason="Qwen checkpoint missing")


def _checkpoint_tensor(key: str) -> torch.Tensor:
    index = json.loads((QWEN_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))
    with safe_open(QWEN_DIR / index["weight_map"][key], framework="pt", device="cpu") as f:
        return f.get_tensor(key).to(torch.float16)


class _Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, REAL)
        self.up_proj = nn.Linear(HIDDEN, REAL)
        self.down_proj = nn.Linear(REAL, HIDDEN)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Visual(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Module()])
        self.blocks[0].mlp = _Mlp()


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = _Visual()
        self.config = SimpleNamespace(vision_config=SimpleNamespace(intermediate_size=REAL))


def _real_block_model(device: str) -> _Model:
    model = _Model()
    mlp = model.visual.blocks[0].mlp
    with torch.no_grad():
        for name in ("gate_proj", "up_proj", "down_proj"):
            layer = getattr(mlp, name)
            layer.weight.copy_(_checkpoint_tensor(f"{BLOCK}.{name}.weight"))
            layer.bias.copy_(_checkpoint_tensor(f"{BLOCK}.{name}.bias"))
    return model.to(device=device, dtype=torch.float16)


def _calibrate_layer(name: str, weight: torch.Tensor, mask, device: str):
    settings = CalibrationSettings(grid={}, device=device, quantize_activation=False)
    search = search_layer(name, 0, weight, mask, None, None, [TRIAL], settings)
    return _export_layer(search, weight, settings, None, None, TRIAL, search.weight_states[0])


def test_padded_vision_mlp_matches_unpadded_on_real_weights(gpu):
    model = _real_block_model(gpu)
    reference = _real_block_model(gpu)
    QWEN25VL.pad_model(model)
    assert model.config.vision_config.intermediate_size == PADDED
    mlp = model.visual.blocks[0].mlp
    assert mlp.gate_proj.weight.shape == (PADDED, HIDDEN)
    assert mlp.down_proj.weight.shape == (HIDDEN, PADDED)
    assert not mlp.down_proj.weight[:, REAL:].any()

    torch.manual_seed(0)
    x = (torch.randn(16, HIDDEN, device=gpu) * 0.1).half()
    with torch.no_grad():
        expected = reference.visual.blocks[0].mlp(x).float()
        got = mlp(x).float()
    relative = float((got - expected).norm() / expected.norm())
    print(f"padded vs unpadded fp16 vision MLP relative error: {relative:.3e}")
    assert relative < 1e-3


def test_padded_gate_and_down_export_w4a16(gpu):
    model = _real_block_model("cpu")
    QWEN25VL.pad_model(model)
    mlp = model.visual.blocks[0].mlp

    gate_mask = QWEN25VL.real_entry_mask(f"{BLOCK}.gate_proj", HIDDEN, PADDED)
    gate_w = mlp.gate_proj.weight.detach().float()
    gate_state = _calibrate_layer(f"{BLOCK}.gate_proj", gate_w, gate_mask, gpu)
    gate = SureQlinear(gate_state, mlp.gate_proj.bias.detach().half().to(gpu), device=gpu)

    torch.manual_seed(1)
    x = (torch.randn(8, HIDDEN) * 0.1).half()
    dense = x.float() @ gate_w.T + mlp.gate_proj.bias.detach().float()
    got = gate(x.to(gpu)).float().cpu()
    assert torch.isfinite(got).all()
    real_error = float((got[:, :REAL] - dense[:, :REAL]).norm() / dense[:, :REAL].norm())
    print(f"W4A16 gate_proj real-channel relative error: {real_error:.4f}")
    assert real_error < 0.25

    aligned = REAL - REAL % 128
    aligned_w = gate_w[:aligned].contiguous()
    aligned_b = mlp.gate_proj.bias.detach().float()[:aligned].contiguous()
    aligned_state = _calibrate_layer(f"{BLOCK}.gate_proj_aligned", aligned_w, None, gpu)
    aligned_layer = SureQlinear(aligned_state, aligned_b.half().to(gpu), device=gpu)
    aligned_dense = x.float() @ aligned_w.T + aligned_b
    aligned_error = float(
        (aligned_layer(x.to(gpu)).float().cpu() - aligned_dense).norm() / aligned_dense.norm()
    )
    padded_on_aligned = float(
        (got[:, :aligned] - aligned_dense).norm() / aligned_dense.norm()
    )
    ratio = padded_on_aligned / aligned_error
    print(f"W4A16 gate aligned-unpadded error on first {aligned} ch: {aligned_error:.4f}, "
          f"padded layer on same ch: {padded_on_aligned:.4f}, ratio: {ratio:.3f}")
    assert ratio <= 1.1

    down_w = mlp.down_proj.weight.detach().float()
    down_mask = QWEN25VL.real_entry_mask(f"{BLOCK}.down_proj", PADDED, HIDDEN)
    down_state = _calibrate_layer(f"{BLOCK}.down_proj", down_w, down_mask, gpu)
    codes = unpack_signed_int4(down_state["packed_weight"]).to(torch.int8)
    assert codes.shape == (PADDED, HIDDEN)
    assert not codes[REAL:].any()
