"""Stage 2: rebuild the stock LlavaForConditionalGeneration and swap in W4A16 linears."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from .artifact import load_artifact
from .fused_ops import fuse_rmsnorm
from .data import make_prompt, model_input_device
from .qlinear import (
    W4A16_MODULES,
    SharedInputGroup,
    SharedInputMember,
    W4A16Linear,
    plan_shared_input_groups,
)


def _replace_module(model: nn.Module, name: str, new: nn.Module) -> None:
    parent_name, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent_name) if parent_name else model, child, new)


def load_quantized_llava(
    model_dir: str | Path,
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    fuse_shared_inputs: bool = True,
    fuse_norms: bool = True,
) -> tuple[nn.Module, Any]:
    from transformers import AutoProcessor, LlavaConfig, LlavaForConditionalGeneration
    from transformers.modeling_utils import no_init_weights

    model_dir = Path(model_dir)
    config = LlavaConfig.from_pretrained(model_dir)
    artifact = load_artifact(model_dir)
    layers = artifact["layers"]

    with no_init_weights(), torch.device(device):
        model = LlavaForConditionalGeneration._from_config(config, torch_dtype=dtype)

    groups = plan_shared_input_groups(layers) if fuse_shared_inputs else []
    grouped = {name for names in groups for name in names}
    for name, state in layers.items():
        if name in grouped:
            continue
        original = model.get_submodule(name)
        bias = original.bias.detach() if original.bias is not None else None
        _replace_module(model, name, W4A16Linear(state, bias, device=device, dtype=dtype))

    missing, unexpected = model.load_state_dict(artifact["dense_state"], strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in dense state: {unexpected[:5]}")
    owned_prefixes = tuple(f"{name}." for name in layers)
    uncovered = [key for key in missing if not key.startswith(owned_prefixes)]
    if uncovered:
        raise RuntimeError(f"Model keys without a stored tensor: {uncovered[:5]}")

    for names in groups:
        originals = [model.get_submodule(name) for name in names]
        group = SharedInputGroup(
            [layers[name] for name in names],
            [original.bias for original in originals],
            device=device,
            dtype=dtype,
        )
        for slot, name in enumerate(names):
            _replace_module(model, name, SharedInputMember(group, slot, layers[name]["out_features"]))

    if fuse_norms:
        fuse_rmsnorm(model)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_dir)
    return model, processor


def model_mode(model: nn.Module) -> str:
    """'w4a4' when every W4A16Linear quantizes activations, 'w4a16' when none does."""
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
