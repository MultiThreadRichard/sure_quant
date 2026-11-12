"""Stage 2: rebuild the stock HF model for the artifact's arch and swap in W4A16 linears."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from .artifact import load_artifact
from .fused_ops import fuse_rmsnorm
from .data import make_prompt, model_input_device
from .model_spec import ArchSpec, spec_for_model_dir
from .qlinear import (
    W4A16_MODULES,
    SharedInputGroup,
    SharedInputMember,
    SureQlinear,
    plan_shared_input_groups,
)


def _replace_module(model: nn.Module, name: str, new: nn.Module) -> None:
    parent_name, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent_name) if parent_name else model, child, new)


def _check_artifact_matches(artifact: dict[str, Any], spec: ArchSpec, config: Any) -> None:
    if artifact.get("arch", "llava") != spec.arch:
        raise ValueError(f"artifact arch {artifact.get('arch')!r} does not match model dir arch {spec.arch!r}")
    if artifact.get("padding", {}) != spec.padding_info():
        raise ValueError(f"artifact padding {artifact.get('padding')} does not match arch {spec.arch!r}")
    if spec.padded_vision_mlp is not None and config.vision_config.intermediate_size != spec.padded_vision_mlp:
        raise ValueError(
            f"config vision intermediate_size {config.vision_config.intermediate_size} "
            f"!= padded {spec.padded_vision_mlp}"
        )


def load_quantized_model(
    model_dir: str | Path,
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    fuse_shared_inputs: bool = True,
    fuse_norms: bool = True,
) -> tuple[nn.Module, Any]:
    """Load a stage1 artifact directory for any supported arch (LLaVA or Qwen2.5-VL)."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoProcessor
    from transformers.modeling_utils import no_init_weights

    model_dir = Path(model_dir)
    spec = spec_for_model_dir(model_dir)
    config = AutoConfig.from_pretrained(model_dir)
    artifact = load_artifact(model_dir)
    _check_artifact_matches(artifact, spec, config)
    layers = artifact["layers"]
    dense = artifact["dense_state"]

    with torch.device(device), no_init_weights(), init_empty_weights(include_buffers=False):
        model = spec.model_class()._from_config(config, torch_dtype=dtype)

    def bias_of(name: str) -> torch.Tensor | None:
        if model.get_submodule(name).bias is None:
            return None
        return dense[f"{name}.bias"].to(device)

    groups = plan_shared_input_groups(layers) if fuse_shared_inputs else []
    grouped = {name for names in groups for name in names}
    for name, state in layers.items():
        if name in grouped:
            continue
        _replace_module(model, name, SureQlinear(state, bias_of(name), device=device, dtype=dtype))

    for names in groups:
        group = SharedInputGroup(
            [layers[name] for name in names],
            [bias_of(name) for name in names],
            device=device,
            dtype=dtype,
        )
        for slot, name in enumerate(names):
            _replace_module(model, name, SharedInputMember(group, slot, layers[name]["out_features"]))

    bias_keys = {f"{name}.bias" for name in layers}
    to_load = {key: value.to(device) for key, value in dense.items() if key not in bias_keys}
    missing, unexpected = model.load_state_dict(to_load, strict=False, assign=True)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in dense state: {unexpected[:5]}")
    owned_prefixes = tuple(f"{name}." for name in layers)
    uncovered = [key for key in missing if not key.startswith(owned_prefixes)]
    if uncovered:
        raise RuntimeError(f"Model keys without a stored tensor: {uncovered[:5]}")

    if fuse_norms:
        fuse_rmsnorm(model)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_dir)
    return model, processor


def model_mode(model: nn.Module) -> str:
    """'w4a4' when every SureQlinear quantizes activations, 'w4a16' when none does."""
    flags = {module.act_enabled for module in model.modules() if isinstance(module, W4A16_MODULES)}
    if flags == {True}:
        return "w4a4"
    if flags == {False}:
        return "w4a16"
    raise RuntimeError(f"model has no W4A16 linears or mixes activation modes: {sorted(flags)}")


@torch.inference_mode()
def generate_answers(
    model: nn.Module,
    processor: Any,
    images: list[Any],
    *,
    prompt: str,
    max_new_tokens: int,
) -> list[str]:
    device = model_input_device(model)
    prompt_text = make_prompt(processor, prompt)
    answers = []
    for image in images:
        inputs = processor(images=image, text=prompt_text, return_tensors="pt").to(device)
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = generated[:, inputs["input_ids"].shape[1] :]
        text = processor.batch_decode(
            new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )[0]
        answers.append(text.strip())
    return answers
