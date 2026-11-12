import copy
import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from component.data import selected_linear_names
from component.model_spec import LLAVA, QWEN25VL, resolve_spec, spec_for_model_dir

QWEN_DIR = Path("/home/ecnu01/workspace/models/Qwen2.5-VL-7B-Instruct")
requires_qwen = pytest.mark.skipif(not (QWEN_DIR / "config.json").exists(), reason="Qwen2.5-VL checkpoint missing")


def _meta_qwen(padded: bool):
    from accelerate import init_empty_weights
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(QWEN_DIR)
    if padded:
        config.vision_config.intermediate_size = QWEN25VL.padded_vision_mlp
    with init_empty_weights():
        return QWEN25VL.model_class()._from_config(config)


def _select(model, spec=QWEN25VL, **flags):
    options = {"quantize_vision": True, "quantize_mm_proj": True, "quantize_language": True, **flags}
    return selected_linear_names(model, block_size=128, spec=spec, **options)


@requires_qwen
def test_padded_qwen_selects_358_layers():
    names = _select(_meta_qwen(padded=True))
    assert len(names) == QWEN25VL.expected_layers == 358


@requires_qwen
def test_unpadded_qwen_drops_vision_mlp_only():
    names = _select(_meta_qwen(padded=False))
    assert len(names) == 262
    assert not any(".mlp.gate_proj" in n or ".mlp.up_proj" in n or ".mlp.down_proj" in n for n in names if "visual" in n)


@requires_qwen
def test_qwen_group_flags_partition_the_layers():
    model = _meta_qwen(padded=True)
    vision = _select(model, quantize_mm_proj=False, quantize_language=False)
    merger = _select(model, quantize_vision=False, quantize_language=False)
    language = _select(model, quantize_vision=False, quantize_mm_proj=False)
    assert (len(vision), len(merger), len(language)) == (160, 2, 196)


@requires_qwen
def test_qwen_selection_only_touches_qwen_prefixes():
    names = _select(_meta_qwen(padded=True))
    allowed = QWEN25VL.prefixes(vision=True, mm_proj=True, language=True)
    assert all(any(n.startswith(p) for p in allowed) for n in names)
    assert not any(n.startswith("lm_head") for n in names)


@requires_qwen
def test_llava_spec_never_selects_qwen_vision_or_merger():
    names = _select(_meta_qwen(padded=True), spec=LLAVA)
    assert not any(n.startswith(("visual.", "model.visual.")) for n in names)


@requires_qwen
def test_resolve_spec_auto_and_mismatch():
    assert spec_for_model_dir(QWEN_DIR) == QWEN25VL
    assert resolve_spec("auto", QWEN_DIR) == QWEN25VL
    assert resolve_spec("qwen25vl", QWEN_DIR) == QWEN25VL
    with pytest.raises(ValueError):
        resolve_spec("llava", QWEN_DIR)


def test_real_entry_mask_marks_only_padded_entries():
    gate = QWEN25VL.real_entry_mask("visual.blocks.3.mlp.gate_proj", 1280, 3456)
    assert gate.shape == (1280, 3456) and gate.dtype == torch.bool
    assert gate[:, :3420].all() and not gate[:, 3420:].any()

    down = QWEN25VL.real_entry_mask("visual.blocks.3.mlp.down_proj", 3456, 1280)
    assert down.shape == (3456, 1280)
    assert down[:3420].all() and not down[3420:].any()


def test_real_entry_mask_is_none_outside_padded_mlp():
    assert QWEN25VL.real_entry_mask("visual.blocks.3.attn.qkv", 1280, 3840) is None
    assert QWEN25VL.real_entry_mask("model.layers.0.mlp.gate_proj", 3584, 18944) is None
    assert LLAVA.real_entry_mask("vision_tower.encoder.layers.0.mlp.fc1", 1024, 4096) is None


class _Mlp(nn.Module):
    def __init__(self, hidden, inter):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter)
        self.up_proj = nn.Linear(hidden, inter)
        self.down_proj = nn.Linear(inter, hidden)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Block(nn.Module):
    def __init__(self, hidden, inter):
        super().__init__()
        self.mlp = _Mlp(hidden, inter)


class _Fake(nn.Module):
    def __init__(self, hidden=8, real=10):
        super().__init__()
        self.visual = nn.Module()
        self.visual.blocks = nn.ModuleList([_Block(hidden, real)])
        self.config = SimpleNamespace(vision_config=SimpleNamespace(intermediate_size=real))


def test_pad_model_preserves_mlp_output_and_zeroes_padding():
    torch.manual_seed(0)
    spec = dataclasses.replace(QWEN25VL, real_vision_mlp=10, padded_vision_mlp=12)
    model = _Fake()
    reference = copy.deepcopy(model)
    spec.pad_model(model)

    mlp = model.visual.blocks[0].mlp
    assert mlp.gate_proj.weight.shape == (12, 8) and mlp.up_proj.bias.shape == (12,)
    assert mlp.down_proj.weight.shape == (8, 12)
    assert not mlp.gate_proj.weight[10:].any() and not mlp.down_proj.weight[:, 10:].any()
    assert model.config.vision_config.intermediate_size == 12

    x = torch.randn(3, 8)
    with torch.no_grad():
        assert torch.allclose(model.visual.blocks[0].mlp(x), reference.visual.blocks[0].mlp(x), atol=1e-6)
