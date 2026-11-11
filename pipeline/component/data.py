"""Calibration images, prompt construction, and per-layer activation collection."""

from __future__ import annotations

import io
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn


def load_parquet_images(path: str | Path, column: str, count: int) -> list[Any]:
    import pyarrow.parquet as pq
    from PIL import Image

    table = pq.read_table(path, columns=[column]).slice(0, count)
    images = []
    for value in table.column(column).to_pylist():
        raw = value["bytes"] if isinstance(value, dict) else value
        images.append(Image.open(io.BytesIO(raw)).convert("RGB"))
    return images


def load_image_files(paths: Sequence[str | Path]) -> list[Any]:
    from PIL import Image

    return [Image.open(Path(p).expanduser()).convert("RGB") for p in paths]


def make_prompt(processor: Any, text: str) -> str:
    messages = [{"role": "user", "content": [{"type": "text", "text": text}, {"type": "image"}]}]
    return processor.apply_chat_template(messages, add_generation_prompt=True)


def model_input_device(model: nn.Module) -> torch.device:
    return next(model.get_input_embeddings().parameters()).device


def selected_linear_names(
    model: nn.Module,
    *,
    block_size: int,
    quantize_vision: bool,
    quantize_mm_proj: bool,
    quantize_language: bool,
) -> list[str]:
    """Linear layers whose in and out dims both fit the 128-wide kernel blocks."""
    prefixes = []
    if quantize_vision:
        prefixes += ["vision_tower.", "model.vision_tower."]
    if quantize_mm_proj:
        prefixes += ["multi_modal_projector.", "model.multi_modal_projector."]
    if quantize_language:
        prefixes += ["language_model.", "model.language_model."]
    names = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or "lm_head" in name:
            continue
        if not any(name.startswith(prefix) for prefix in prefixes):
            continue
        if module.in_features % block_size or module.out_features % block_size:
            continue
        names.append(name)
    return names


@torch.inference_mode()
def collect_linear_inputs(
    model: nn.Module,
    processor: Any,
    images: Iterable[Any],
    *,
    prompt: str,
    layer_names: Sequence[str],
    max_vectors_per_layer: int,
    seed: int,
) -> dict[str, torch.Tensor]:
    """Bounded CPU copies of each selected linear's inputs, flattened to [N, in]."""
    model.eval()
    wanted = set(layer_names)
    activations: dict[str, torch.Tensor] = {}
    generator = torch.Generator().manual_seed(seed)

    def make_hook(name: str):
        def hook(_module, inputs, _output):
            value = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float().cpu()
            if name in activations:
                value = torch.cat((activations[name], value), dim=0)
            if len(value) > max_vectors_per_layer:
                keep = torch.randperm(len(value), generator=generator)[:max_vectors_per_layer]
                value = value[keep]
            activations[name] = value

        return hook

    handles = [
        module.register_forward_hook(make_hook(name))
        for name, module in model.named_modules()
        if name in wanted
    ]
    device = model_input_device(model)
    try:
        for image in images:
            inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
            model(**inputs)
            del inputs
    finally:
        for handle in handles:
            handle.remove()
    missing = wanted - set(activations)
    if missing:
        raise RuntimeError(f"No activations captured for {sorted(missing)[:5]}")
    return {name: value.contiguous() for name, value in activations.items()}


def merge_bottom_k(
    values: torch.Tensor | None,
    keys: torch.Tensor | None,
    new_values: torch.Tensor,
    new_keys: torch.Tensor,
    capacity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the `capacity` rows with the smallest random keys; i.i.d. keys make this a uniform sample."""
    if values is not None:
        new_values = torch.cat((values, new_values), dim=0)
        new_keys = torch.cat((keys, new_keys), dim=0)
    if len(new_values) > capacity:
        keep = torch.topk(new_keys, capacity, largest=False).indices
        new_values, new_keys = new_values[keep], new_keys[keep]
    return new_values, new_keys


@torch.inference_mode()
def collect_linear_inputs_uniform(
    model: nn.Module,
    processor: Any,
    images: Iterable[Any],
    *,
    prompt: str,
    layer_names: Sequence[str],
    max_vectors_per_layer: int,
    seed: int,
) -> dict[str, torch.Tensor]:
    """Uniform sample of each linear's input vectors across all images, flattened to [N, in].

    Each vector gets an i.i.d. random key and the buffer keeps the smallest keys seen so far. Unlike
    collect_linear_inputs, which re-subsamples after every image, no image is favoured by its position.
    """
    model.eval()
    wanted = set(layer_names)
    store: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    generator = torch.Generator().manual_seed(seed)

    def make_hook(name: str):
        def hook(_module, inputs, _output):
            value = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float().cpu()
            key = torch.rand(len(value), generator=generator)
            store[name] = merge_bottom_k(*store.get(name, (None, None)), value, key, max_vectors_per_layer)

        return hook

    handles = [
        module.register_forward_hook(make_hook(name))
        for name, module in model.named_modules()
        if name in wanted
    ]
    device = model_input_device(model)
    try:
        for image in images:
            inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
            model(**inputs)
            del inputs
    finally:
        for handle in handles:
            handle.remove()
    missing = wanted - set(store)
    if missing:
        raise RuntimeError(f"No activations captured for {sorted(missing)[:5]}")
    return {name: values.contiguous() for name, (values, _) in store.items()}


def split_train_validation(
    values: torch.Tensor, validation_fraction: float, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    if len(values) < 2:
        return values, values
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(values), generator=generator)
    validation_size = min(max(1, round(len(values) * validation_fraction)), len(values) - 1)
    return values[order[validation_size:]], values[order[:validation_size]]
