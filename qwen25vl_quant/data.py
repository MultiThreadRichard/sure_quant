"""Calibration data collection for Qwen2.5-VL.

Design references: docs/qwen2_5_vl_7b_quant_design.md sections 5.5, 6.

Only needed for ``wa`` (W4A4) mode, KV calibration and end-to-end metrics. The
weight-only path is data-free, because weight calibration's input is the
layer's own transposed weight (design issue D5).

Two Qwen-specific details the LLaVA collector does not handle:

* the forward pass needs ``image_grid_thw`` alongside ``pixel_values``, or
  M-RoPE assigns wrong positions to vision tokens and the activations are
  mis-calibrated;
* vision-tower tensors are ``[tokens, dim]`` (packed by ``cu_seqlens``, no batch
  axis) while text-tower tensors are ``[batch, seq, dim]``, so collection
  reshapes with ``(-1, dim)`` rather than assuming three axes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator

import torch
from torch import nn

from model.sure_quant_linear import SureQuantLinear

DEFAULT_PROMPT = "Describe this image in detail."
#: ~1.0M pixels, about 1280 vision tokens per image.
DEFAULT_MAX_PIXELS = 1280 * 28 * 28
DEFAULT_MIN_PIXELS = 4 * 28 * 28


class ReservoirBuffer:
    """Bounded uniform sample of row vectors, with a fixed seed.

    Reservoir sampling keeps the retained rows representative of the whole
    stream rather than of whichever batch happened to arrive first.
    """

    def __init__(self, capacity: int, seed: int = 0):
        self.capacity = int(capacity)
        self.generator = torch.Generator().manual_seed(seed)
        self.seen = 0
        self._rows: list[torch.Tensor] = []

    def extend(self, rows: torch.Tensor) -> None:
        """Offer ``[N, D]`` rows to the reservoir."""
        for row in rows:
            if len(self._rows) < self.capacity:
                self._rows.append(row.clone())
            else:
                j = int(torch.randint(0, self.seen + 1, (1,), generator=self.generator))
                if j < self.capacity:
                    self._rows[j] = row.clone()
            self.seen += 1

    def tensor(self) -> torch.Tensor:
        """Stack the retained rows into ``[n, D]``."""
        if not self._rows:
            raise ValueError("Reservoir is empty: no activations were collected")
        return torch.stack(self._rows)


def load_calibration_manifest(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL calibration manifest.

    Each line should carry ``image_path`` (optional, for text-only samples),
    ``prompt``, and optionally ``min_pixels`` / ``max_pixels``.
    """
    samples: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
    if not samples:
        raise ValueError(f"No calibration samples found in {path}")
    return samples


def build_inputs(processor: Any, sample: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Turn one manifest entry into model inputs via the Qwen processor.

    Text-only samples (no ``image_path``) are supported and matter: calibrating
    purely on image-caption traffic skews the text-tower activation
    distribution.
    """
    prompt = sample.get("prompt", DEFAULT_PROMPT)
    image_path = sample.get("image_path") or sample.get("image")

    if image_path is None:
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return processor(text=[text], return_tensors="pt")

    from PIL import Image

    with Image.open(image_path) as handle:
        image = handle.convert("RGB")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return processor(
        text=[text],
        images=[image],
        return_tensors="pt",
        min_pixels=sample.get("min_pixels", DEFAULT_MIN_PIXELS),
        max_pixels=sample.get("max_pixels", DEFAULT_MAX_PIXELS),
    )


def _iter_hook_sites(
    model: nn.Module, target_names: set[str] | None
) -> Iterator[tuple[str, nn.Module]]:
    """Yield the modules whose inputs feed an activation quantizer.

    Hook the wrapper input. The inner Linear sees an already quantized tensor.
    """
    for name, module in model.named_modules():
        if target_names is not None and name not in target_names:
            continue
        if isinstance(module, SureQuantLinear):
            yield name, module
        elif isinstance(module, nn.Linear) and target_names is not None:
            yield name, module


@torch.inference_mode()
def collect_qwen25vl_calibration(
    model: nn.Module,
    processor: Any,
    samples: Iterable[dict[str, Any]],
    *,
    max_vectors_per_layer: int = 512,
    seed: int = 0,
    target_names: set[str] | None = None,
    device: torch.device | str | None = None,
    prepared_inputs: bool = False,
    progress: bool = True,
) -> dict[str, torch.Tensor]:
    """Collect bounded, CPU-resident Linear inputs for activation calibration.

    Activations are stored on CPU in float32: at 512 vectors per layer the full
    7B model needs roughly 2.9 GB, which must not sit on the GPU.

    Args:
        model: The model, already wrapped if calibrating wrapped layers.
        processor: A Qwen2.5-VL processor.
        samples: Manifest entries (see :func:`load_calibration_manifest`).
        max_vectors_per_layer: Reservoir capacity per layer.
        seed: Reservoir seed, for reproducibility.
        target_names: Restrict collection to these module names.
        device: Device to run the forward pass on; defaults to the model's.
        prepared_inputs: Samples already contain processor outputs.
        progress: Print per-sample progress.

    Returns:
        ``{module_name: [n, D] float32 CPU tensor}``.
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    buffers: dict[str, ReservoirBuffer] = {}
    handles = []

    def make_hook(name: str):
        def hook(_module, inputs, _output) -> None:
            if not inputs or inputs[0] is None:
                return
            value = inputs[0].detach()
            # Vision tensors are [tokens, dim], text tensors [batch, seq, dim].
            rows = value.reshape(-1, value.shape[-1]).float().cpu()
            buffers.setdefault(
                name, ReservoirBuffer(max_vectors_per_layer, seed)
            ).extend(rows)

        return hook

    for name, module in _iter_hook_sites(model, target_names):
        handles.append(module.register_forward_hook(make_hook(name)))

    try:
        for index, sample in enumerate(samples, start=1):
            inputs = sample if prepared_inputs else build_inputs(processor, sample)
            kwargs: dict[str, Any] = {
                "input_ids": inputs["input_ids"].to(device),
                "use_cache": False,
            }
            if "attention_mask" in inputs:
                kwargs["attention_mask"] = inputs["attention_mask"].to(device)
            if "mm_token_type_ids" in inputs:
                kwargs["mm_token_type_ids"] = inputs["mm_token_type_ids"].to(device)
            if "pixel_values" in inputs:
                kwargs["pixel_values"] = inputs["pixel_values"].to(
                    device, dtype=model.dtype
                )
                # Required for M-RoPE to place vision tokens correctly.
                kwargs["image_grid_thw"] = inputs["image_grid_thw"].to(device)
            model(**kwargs)
            if progress:
                print(f"[collect {index}] layers seen: {len(buffers)}")
    finally:
        for handle in handles:
            handle.remove()

    if not buffers:
        raise ValueError(
            "No activations collected. Check that target_names match module "
            "names and that the samples produced a forward pass."
        )
    return {name: buffer.tensor() for name, buffer in buffers.items()}
