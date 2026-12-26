"""KV-cache rotation quantization for Qwen2.5-VL.

Design references: docs/qwen2_5_vl_7b_quant_design.md section 4.8.

Interception point: ``Qwen2_5_VLAttention.forward`` applies RoPE to K and only
then calls ``past_key_values.update(...)``. Hooking ``update`` therefore
quantizes post-RoPE K and unrotated V, which is the convention the experiment
plan requires of every method.

**Design issue D4.** The design draft put an ``nn.ModuleList`` of quantizers
inside a ``DynamicCache`` subclass and called ``.to(device)`` on it. That cannot
work: on transformers 5.x ``DynamicCache`` derives from ``object``
(MRO ``DynamicCache -> Cache -> object``), so it has no ``.to()`` and assigning
submodules to it does not register them -- the angles would never move device,
never appear in ``state_dict``, and never be trainable. The quantizers live in
an ``nn.Module`` controller here, and the cache only delegates.

``update``'s signature on transformers 5.x is
``(key_states, value_states, layer_idx, *args, **kwargs)``, so arguments are
passed through positionally and by keyword rather than via a named
``cache_kwargs``.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from model.sure_quant_kv import SureQuantKVCache

from .config import KERNEL_BLOCK_SIZE, resolve_block_size
from .modeling import find_language_root


class Qwen25VLKVController(nn.Module):
    """Holds the per-layer K/V quantizers as real ``nn.Module`` state.

    Being an ``nn.Module`` is the point: the Givens angles and Hadamard signs
    are then trainable, serializable via ``state_dict()``, and movable with
    ``.to(device)``.

    Args:
        num_layers: Number of text decoder layers.
        head_dim: Per-head dimension, the quantization dimension.
        num_bits: Quantization bit-width.
        block_size: Rotation block size; must divide ``head_dim``.
        clip_ratio: Absmax clipping ratio.
        quantize_k: Quantize the key cache.
        quantize_v: Quantize the value cache.
    """

    def __init__(
        self,
        num_layers: int,
        head_dim: int,
        *,
        num_bits: int = 4,
        block_size: int = KERNEL_BLOCK_SIZE,
        clip_ratio: float = 0.9,
        quantize_k: bool = True,
        quantize_v: bool = True,
    ):
        super().__init__()
        if head_dim % block_size != 0:
            raise ValueError(
                f"head_dim={head_dim} must be divisible by block_size={block_size}"
            )
        self.num_layers = int(num_layers)
        self.head_dim = int(head_dim)
        self.num_bits = int(num_bits)
        self.block_size = int(block_size)
        # One module per layer holding both quantizers, rather than two parallel
        # lists: a single SureQuantKVCache already supports K and V.
        self.layers = nn.ModuleList(
            [
                SureQuantKVCache(
                    head_dim=head_dim,
                    num_bits=num_bits,
                    block_size=block_size,
                    scale_granularity="per_vector_block",
                    clip_ratio=clip_ratio,
                    quantize_k=quantize_k,
                    quantize_v=quantize_v,
                )
                for _ in range(num_layers)
            ]
        )
        # Inference is the default use; calibration opts in with .train().
        self.eval()

    def apply_to(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize one layer's K/V, returning reconstructions in the input dtype.

        In ``eval()`` mode the rotation runs under ``no_grad``: cache writes
        happen on every decode step, and keeping the STE graph alive there would
        retain the whole decode history. Calibration puts the controller in
        ``train()`` mode, where gradients are needed and so are kept.
        """
        if layer_idx >= self.num_layers:
            raise IndexError(
                f"layer_idx={layer_idx} exceeds controller capacity {self.num_layers}"
            )
        kv = self.layers[layer_idx]
        if self.training:
            return kv.quantize_k(key_states), kv.quantize_v(value_states)
        with torch.no_grad():
            return kv.quantize_k(key_states), kv.quantize_v(value_states)

    def rotation_parameters(self):
        """Yield the learnable Givens angles across all layers."""
        for layer in self.layers:
            for quantizer in (layer.k_quantizer, layer.v_quantizer):
                if quantizer is not None:
                    yield from quantizer.rotation.givens.parameters()


def _dynamic_cache_base():
    """Import ``DynamicCache`` from whichever module this version exposes."""
    try:
        from transformers.cache_utils import DynamicCache
    except ImportError:  # pragma: no cover - older layouts
        from transformers import DynamicCache  # type: ignore
    return DynamicCache


def build_quantized_cache_class():
    """Build the ``DynamicCache`` subclass that delegates to a controller.

    Constructed lazily so importing this module does not require transformers.
    """
    base = _dynamic_cache_base()

    class Qwen25VLQuantizedCache(base):  # type: ignore[misc, valid-type]
        """A ``DynamicCache`` that quantizes K/V on write.

        Holds no ``nn`` state of its own -- the controller owns all parameters.
        Note that this object has no ``.to()``: move the controller instead.
        """

        def __init__(self, controller: Qwen25VLKVController, *args: Any, **kwargs: Any):
            super().__init__(*args, **kwargs)
            self._controller = controller
            self.quantized_updates = 0

        def update(
            self,
            key_states: torch.Tensor,
            value_states: torch.Tensor,
            layer_idx: int,
            *args: Any,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            k, v = self._controller.apply_to(key_states, value_states, layer_idx)
            self.quantized_updates += 1
            # Pass through positionally: the 5.x signature is
            # (key_states, value_states, layer_idx, *args, **kwargs).
            return super().update(k, v, layer_idx, *args, **kwargs)

    return Qwen25VLQuantizedCache


def attach_kv_quantization(
    model: nn.Module,
    *,
    num_bits: int = 4,
    block_size: int | None = None,
    clip_ratio: float = 0.9,
    device: torch.device | str | None = None,
) -> tuple[Qwen25VLKVController, Any]:
    """Build a controller and matching cache sized from the model's own config.

    Dimensions are derived, not hardcoded: ``head_dim`` is absent from
    ``config.json`` and must come from ``hidden_size / num_attention_heads``
    (design issue D10).

    Args:
        model: The Qwen2.5-VL model.
        num_bits: KV quantization bit-width.
        block_size: Rotation block size. ``None`` resolves the largest power of
            two up to 128 that divides ``head_dim``, which gives 128 for the
            real model (``head_dim=128``) and keeps smaller models usable.
        clip_ratio: Absmax clipping ratio.
        device: Device for the controller; defaults to the text tower's device.

    Returns:
        ``(controller, cache)``. Only the controller supports ``.to()``.
    """
    language = find_language_root(model)
    config = language.config
    num_layers = len(language.layers)
    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        head_dim = config.hidden_size // config.num_attention_heads

    if block_size is None:
        block_size = resolve_block_size(head_dim)

    controller = Qwen25VLKVController(
        num_layers=num_layers,
        head_dim=head_dim,
        num_bits=num_bits,
        block_size=block_size,
        clip_ratio=clip_ratio,
    )
    if device is None:
        device = next(language.parameters()).device
    controller.to(device)

    cache_cls = build_quantized_cache_class()
    return controller, cache_cls(controller)
