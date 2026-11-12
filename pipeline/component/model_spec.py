"""Per-architecture settings for the W4A16 pipeline: model class, layer prefixes, padding and image size."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import nn

KERNEL_BLOCK = 128
QWEN_FIXED_SIZE = 448


@dataclass(frozen=True)
class ArchSpec:
    arch: str
    model_type: str
    model_class_name: str
    vision_prefixes: tuple[str, ...]
    mm_proj_prefixes: tuple[str, ...]
    language_prefixes: tuple[str, ...]
    expected_layers: int
    image_size: int
    resize_input: bool
    output_prefix: str
    real_vision_mlp: int | None = None
    padded_vision_mlp: int | None = None

    def model_class(self) -> type[nn.Module]:
        import transformers

        return getattr(transformers, self.model_class_name)

    def prefixes(self, *, vision: bool, mm_proj: bool, language: bool) -> list[str]:
        out: list[str] = []
        if vision:
            out += self.vision_prefixes
        if mm_proj:
            out += self.mm_proj_prefixes
        if language:
            out += self.language_prefixes
        return out

    def prepare_image(self, image: Image.Image) -> Image.Image:
        if not self.resize_input:
            return image
        return image.resize((self.image_size, self.image_size), Image.BICUBIC)

    def padding_info(self) -> dict[str, Any]:
        if self.padded_vision_mlp is None:
            return {}
        return {"vision_mlp_intermediate": {"real": self.real_vision_mlp, "padded": self.padded_vision_mlp}}

    def pad_model(self, model: nn.Module) -> None:
        """Zero-pad the vision MLP intermediate dim in place (no-op unless the spec defines padding)."""
        if self.padded_vision_mlp is None:
            return
        real, padded = self.real_vision_mlp, self.padded_vision_mlp
        for name, block_mlp in list(model.named_modules()):
            if not _is_vision_mlp(name, self.vision_prefixes):
                continue
            block_mlp.gate_proj = _pad_linear(block_mlp.gate_proj, padded_out=padded, real_out=real)
            block_mlp.up_proj = _pad_linear(block_mlp.up_proj, padded_out=padded, real_out=real)
            block_mlp.down_proj = _pad_linear(block_mlp.down_proj, padded_in=padded, real_in=real)
        model.config.vision_config.intermediate_size = padded

    def real_entry_mask(self, name: str, in_features: int, out_features: int) -> torch.Tensor | None:
        """Boolean [in, out] mask of non-padded weight entries, or None when the layer is not padded."""
        if self.padded_vision_mlp is None or not _is_vision_mlp_linear(name, self.vision_prefixes):
            return None
        leaf = name.rsplit(".", 1)[-1]
        mask = torch.ones(in_features, out_features, dtype=torch.bool)
        if leaf == "down_proj":
            mask[self.real_vision_mlp :, :] = False
        elif leaf in ("gate_proj", "up_proj"):
            mask[:, self.real_vision_mlp :] = False
        else:
            return None
        return mask


def _is_vision_mlp(name: str, vision_prefixes: tuple[str, ...]) -> bool:
    return any(name.startswith(prefix) for prefix in vision_prefixes) and name.endswith(".mlp")


def _is_vision_mlp_linear(name: str, vision_prefixes: tuple[str, ...]) -> bool:
    return any(name.startswith(prefix) for prefix in vision_prefixes) and ".mlp." in name


def _pad_linear(
    linear: nn.Linear,
    *,
    padded_out: int | None = None,
    padded_in: int | None = None,
    real_out: int | None = None,
    real_in: int | None = None,
) -> nn.Linear:
    padded_out = padded_out or linear.out_features
    padded_in = padded_in or linear.in_features
    padded = nn.Linear(
        padded_in,
        padded_out,
        bias=linear.bias is not None,
        device=linear.weight.device,
        dtype=linear.weight.dtype,
    )
    real_out = real_out or linear.out_features
    real_in = real_in or linear.in_features
    with torch.no_grad():
        padded.weight.zero_()
        padded.weight[:real_out, :real_in] = linear.weight[:real_out, :real_in]
        if linear.bias is not None:
            padded.bias.zero_()
            padded.bias[:real_out] = linear.bias[:real_out]
    return padded


LLAVA = ArchSpec(
    arch="llava",
    model_type="llava",
    model_class_name="LlavaForConditionalGeneration",
    vision_prefixes=("vision_tower.", "model.vision_tower."),
    mm_proj_prefixes=("multi_modal_projector.", "model.multi_modal_projector."),
    language_prefixes=("language_model.", "model.language_model."),
    expected_layers=370,
    image_size=336,
    resize_input=False,
    output_prefix="llava",
)

QWEN25VL = ArchSpec(
    arch="qwen25vl",
    model_type="qwen2_5_vl",
    model_class_name="Qwen2_5_VLForConditionalGeneration",
    vision_prefixes=("visual.blocks.", "model.visual.blocks."),
    mm_proj_prefixes=("visual.merger.", "model.visual.merger."),
    language_prefixes=("model.layers.", "model.language_model.layers."),
    expected_layers=358,
    image_size=QWEN_FIXED_SIZE,
    resize_input=True,
    output_prefix="qwen25vl",
    real_vision_mlp=3420,
    padded_vision_mlp=3456,
)

SPECS = {spec.arch: spec for spec in (LLAVA, QWEN25VL)}
ARCH_CHOICES = ("auto", *SPECS)


def get_spec(arch: str) -> ArchSpec:
    if arch not in SPECS:
        raise ValueError(f"unknown arch {arch!r}, expected one of {sorted(SPECS)}")
    return SPECS[arch]


def spec_for_model_type(model_type: str) -> ArchSpec:
    for spec in SPECS.values():
        if spec.model_type == model_type:
            return spec
    raise ValueError(f"unsupported model_type {model_type!r}")


def spec_for_model_dir(model_dir: str | Path) -> ArchSpec:
    config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    return spec_for_model_type(config["model_type"])


def resolve_spec(arch: str, model_dir: str | Path) -> ArchSpec:
    """'auto' takes the arch from config.json; an explicit arch must match it."""
    detected = spec_for_model_dir(model_dir)
    if arch == "auto":
        return detected
    spec = get_spec(arch)
    if spec != detected:
        raise ValueError(f"--arch {arch} does not match model_type {detected.model_type!r} in {model_dir}")
    return spec
