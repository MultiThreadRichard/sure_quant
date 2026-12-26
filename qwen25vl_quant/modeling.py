"""Model surgery for Qwen2.5-VL: target discovery, vision-MLP padding, wrapping.

Design references: docs/qwen2_5_vl_7b_quant_design.md sections 4.6, 5.4, 5.6.

Two corrections relative to the LLaVA pipeline it is modelled on:

* **I2** -- ``llava_quant/llava_wa/modeling.py`` only checks ``in_features`` and
  silently omits the weight quantizer when ``out_features % block_size != 0``,
  which would leave Qwen's unpadded vision ``gate/up_proj`` reported as
  quantized while still holding BF16 weights. Every target here is either
  wrapped or recorded in :class:`SkippedTarget` with a reason.
* **D1/I9** -- pads are re-zeroed after every weight write; see
  :mod:`qwen25vl_quant.invariants`.

Module paths are *resolved*, never hardcoded. The design document claimed
``model.model.visual.blocks``, but on transformers 5.17 a
``Qwen2_5_VLForConditionalGeneration`` exposes ``model.visual.blocks``: the outer
``.model`` is the ``Qwen2_5_VLModel`` and the vision tower hangs directly off it.
Resolution tries the known layouts and falls back to a typed search, so this
keeps working whether the caller passes the generation wrapper or the inner
model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import torch
from torch import nn

from model.sure_quant_linear import SureQuantLinear
from model.sure_quantizer import SureQuantizer

from .config import (
    KERNEL_BLOCK_SIZE,
    VISION_MLP_ORIGINAL,
    VISION_MLP_PADDED,
    Qwen25VLQuantScope,
    resolve_block_size,
)
from .invariants import _unwrap_linear, iter_vision_mlps

#: Leaf module names never quantized. Matched exactly against the final path
#: component -- substring matching would catch unrelated layers whose parent
#: happens to be called "norm".
EXCLUDE_LEAF_NAMES = frozenset(
    {"lm_head", "embed_tokens", "norm", "norm1", "norm2", "ln_q", "patch_embed"}
)

_VISION_PATHS = ("model.visual", "visual", "model.model.visual")
_LANGUAGE_PATHS = (
    "model.language_model",
    "language_model",
    "model.model.language_model",
)


@dataclass
class QuantTarget:
    """A Linear layer selected for quantization."""

    group: str
    name: str
    module: nn.Linear
    weight_block_size: int | None = None
    activation_block_size: int | None = None


@dataclass
class SkippedTarget:
    """A Linear layer deliberately not quantized, with the reason why."""

    group: str
    name: str
    reason: str
    shape: tuple[int, ...] | None = None


@dataclass
class PreparationReport:
    """Outcome of :func:`prepare_qwen25vl_for_quantization`."""

    targets: list[QuantTarget] = field(default_factory=list)
    skipped: list[SkippedTarget] = field(default_factory=list)
    padded_blocks: int = 0
    pads_zeroed: int = 0
    #: Actual (unpadded, padded) vision-MLP widths, or ``None`` if not padded.
    #: Recorded from the model rather than assumed, so the manifest never
    #: reports 3420/3456 for a model that was padded differently.
    pad_widths: tuple[int, int] | None = None

    def counts_by_group(self) -> dict[str, int]:
        """Number of wrapped targets per group."""
        out: dict[str, int] = {}
        for target in self.targets:
            out[target.group] = out.get(target.group, 0) + 1
        return out


def _try_paths(model: nn.Module, paths: tuple[str, ...]) -> nn.Module | None:
    """Return the first resolvable submodule among ``paths``."""
    for path in paths:
        try:
            return model.get_submodule(path)
        except AttributeError:
            continue
    return None


def find_vision_root(model: nn.Module) -> nn.Module:
    """Locate the vision tower (the module owning ``blocks`` and ``merger``).

    Raises:
        AttributeError: If no vision tower can be found.
    """
    found = _try_paths(model, _VISION_PATHS)
    if found is not None:
        return found
    for _, module in model.named_modules():
        if hasattr(module, "blocks") and hasattr(module, "merger"):
            return module
    raise AttributeError(
        "Could not locate the Qwen2.5-VL vision tower; tried "
        f"{_VISION_PATHS} and a structural search for .blocks + .merger"
    )


def find_language_root(model: nn.Module) -> nn.Module:
    """Locate the text tower (the module owning ``layers`` and ``embed_tokens``).

    Raises:
        AttributeError: If no text tower can be found.
    """
    found = _try_paths(model, _LANGUAGE_PATHS)
    if found is not None:
        return found
    for _, module in model.named_modules():
        if hasattr(module, "layers") and hasattr(module, "embed_tokens"):
            return module
    raise AttributeError(
        "Could not locate the Qwen2.5-VL text tower; tried "
        f"{_LANGUAGE_PATHS} and a structural search for .layers + .embed_tokens"
    )


def find_merger_root(model: nn.Module) -> nn.Module:
    """Locate the PatchMerger."""
    return find_vision_root(model).merger


def _qualified_name(model: nn.Module, target: nn.Module) -> str:
    """Return ``target``'s dotted name within ``model``."""
    for name, module in model.named_modules():
        if module is target:
            return name
    raise ValueError("Submodule is not part of the given model")


def _group_roots(model: nn.Module, scope: Qwen25VLQuantScope) -> list[tuple[str, str, nn.Module]]:
    """Resolve ``(group, root_name, root_module)`` for each in-scope group."""
    roots: list[tuple[str, str, nn.Module]] = []
    if scope.language:
        root = find_language_root(model).layers
        roots.append(("language", _qualified_name(model, root), root))
    if scope.vision:
        root = find_vision_root(model).blocks
        roots.append(("vision", _qualified_name(model, root), root))
    if scope.merger:
        root = find_merger_root(model)
        roots.append(("merger", _qualified_name(model, root), root))
    return roots


def iter_linear_targets(
    model: nn.Module, scope: Qwen25VLQuantScope
) -> Iterator[QuantTarget]:
    """Yield every in-scope, not-yet-wrapped ``nn.Linear``, by qualified name.

    ``patch_embed.proj`` is an ``nn.Conv3d`` and is filtered by the isinstance
    check; it also appears in :data:`EXCLUDE_LEAF_NAMES` so the manifest can
    record it explicitly.

    Linears already inside a ``SureQuantLinear`` are skipped, which makes
    :func:`prepare_qwen25vl_for_quantization` idempotent. The check has to look
    at the *parent*: ``SureQuantLinear`` wraps an ``nn.Linear`` without
    subclassing it, so ``named_modules`` reports the inner ``.linear`` as an
    ordinary Linear and a naive isinstance test on the child never fires.
    """
    for group, root_name, root in _group_roots(model, scope):
        wrapped_children = {
            f"{name}.linear"
            for name, module in root.named_modules()
            if isinstance(module, SureQuantLinear)
        }
        for name, module in root.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if name in wrapped_children:
                continue  # already wrapped; keep preparation idempotent
            leaf = name.rpartition(".")[2]
            if leaf in EXCLUDE_LEAF_NAMES:
                continue
            full_name = f"{root_name}.{name}" if name else root_name
            yield QuantTarget(group=group, name=full_name, module=module)


@torch.no_grad()
def pad_vision_mlp_intermediate(
    model: nn.Module,
    padded: int | None = None,
    block_size: int = KERNEL_BLOCK_SIZE,
) -> int:
    """Zero-pad the vision MLP intermediate width so it is divisible by 128.

    ``gate_proj``/``up_proj`` grow along the output dimension and ``down_proj``
    along its input dimension; the new coordinates are zero, so with a gated MLP
    and an activation satisfying ``act(0) == 0`` (Qwen uses SiLU) the padded
    channels contribute nothing. For the released checkpoint this is
    3420 -> 3456.

    Equivalence is exact in exact arithmetic but *not* bitwise in floating
    point: widening the GEMM changes the reduction order, which measures around
    6e-8 in float32. It is also conditional on the pads staying zero -- see
    :func:`zero_vision_mlp_pads`.

    The unpadded width is recorded on each MLP as ``_surequant_pad_original`` so
    the pad region can be located later without the caller having to remember
    it. The function is idempotent.

    Args:
        model: Model (or submodule) containing the vision tower.
        padded: Target width. Defaults to the next multiple of ``block_size``,
            which yields 3456 for the real model and keeps small test models
            working.
        block_size: Alignment requirement.

    Returns:
        Number of blocks padded; ``0`` if every block was already aligned.
    """
    vision_root = find_vision_root(model)
    changed = 0
    for _, mlp in iter_vision_mlps(vision_root.blocks):
        gate = _unwrap_linear(mlp.gate_proj)
        current = gate.out_features

        if getattr(mlp, "_surequant_pad_original", None) is not None:
            continue  # already padded; idempotent
        target = padded if padded is not None else _round_up(current, block_size)
        if target < current:
            raise ValueError(f"padded={target} is smaller than current width {current}")
        if target % block_size != 0:
            raise ValueError(f"padded={target} must be divisible by {block_size}")
        if target == current:
            continue  # already aligned; nothing to pad

        for proj_name in ("gate_proj", "up_proj"):
            linear = _unwrap_linear(getattr(mlp, proj_name))
            setattr(mlp, proj_name, _grow_out_features(linear, target))

        mlp.down_proj = _grow_in_features(_unwrap_linear(mlp.down_proj), target)

        if hasattr(mlp, "intermediate_size"):
            mlp.intermediate_size = target
        # Remember where the real coordinates end.
        mlp._surequant_pad_original = current
        changed += 1
    return changed


def _round_up(value: int, multiple: int) -> int:
    """Smallest multiple of ``multiple`` that is >= ``value``."""
    return -(-value // multiple) * multiple


def vision_mlp_pad_widths(model: nn.Module) -> tuple[int, int] | None:
    """Return the actual ``(original, padded)`` vision-MLP widths.

    Read off the model so callers and the manifest report what really happened
    rather than the 3420/3456 of the released checkpoint.

    Returns:
        ``(original, padded)``, or ``None`` if no block was padded.
    """
    vision_root = find_vision_root(model)
    for _, mlp in iter_vision_mlps(vision_root.blocks):
        original = getattr(mlp, "_surequant_pad_original", None)
        if original is not None:
            return int(original), int(_unwrap_linear(mlp.gate_proj).out_features)
    return None


def _grow_out_features(linear: nn.Linear, padded: int) -> nn.Linear:
    """Return a copy of ``linear`` with ``padded`` outputs, new rows zeroed."""
    grown = nn.Linear(
        linear.in_features,
        padded,
        bias=linear.bias is not None,
        device=linear.weight.device,
        dtype=linear.weight.dtype,
    )
    grown.weight.zero_()
    grown.weight[: linear.out_features].copy_(linear.weight)
    if linear.bias is not None:
        grown.bias.zero_()
        grown.bias[: linear.out_features].copy_(linear.bias)
    return grown


def _grow_in_features(linear: nn.Linear, padded: int) -> nn.Linear:
    """Return a copy of ``linear`` with ``padded`` inputs, new columns zeroed.

    The bias is carried over unchanged: it belongs to the output dimension.
    """
    grown = nn.Linear(
        padded,
        linear.out_features,
        bias=linear.bias is not None,
        device=linear.weight.device,
        dtype=linear.weight.dtype,
    )
    grown.weight.zero_()
    grown.weight[:, : linear.in_features].copy_(linear.weight)
    if linear.bias is not None:
        grown.bias.copy_(linear.bias)
    return grown


@torch.no_grad()
def zero_vision_mlp_pads(model: nn.Module, original: int | None = None) -> int:
    """Force vision-MLP pad coordinates back to exactly zero.

    Must be called after *every* operation that writes vision MLP weights:
    padding, each ``quantize_weight()`` bake, the end of calibration, and INT4
    restore. Quantization leaves residue on ``gate/up_proj`` pad rows because
    they share a 128-rotation block with real coordinates (design issue D1/I9).

    Re-zeroing does not invalidate the INT4 artifact: the stored codes live in
    the rotation domain, while the pad junk is a product of the inverse
    rotation.

    This function is idempotent.

    Args:
        model: Model (or submodule) containing the vision tower.
        original: Unpadded intermediate size. ``None`` uses the width recorded
            by :func:`pad_vision_mlp_intermediate` on each block.

    Returns:
        Number of tensors actually modified; ``0`` once the invariant holds.
    """
    vision_root = find_vision_root(model)
    changed = 0
    for _, mlp in iter_vision_mlps(vision_root.blocks):
        boundary = original if original is not None else getattr(
            mlp, "_surequant_pad_original", None
        )
        if boundary is None:
            continue  # not padded; no pad region exists

        for proj_name in ("gate_proj", "up_proj"):
            linear = _unwrap_linear(getattr(mlp, proj_name))
            changed += _zero_region(linear.weight[boundary:])
            if linear.bias is not None:
                changed += _zero_region(linear.bias[boundary:])

        down = _unwrap_linear(mlp.down_proj)
        changed += _zero_region(down.weight[:, boundary:])
    return changed


def _zero_region(view: torch.Tensor) -> int:
    """Zero ``view`` in place; return 1 if it held anything non-zero."""
    if view.numel() == 0 or not bool(torch.any(view != 0)):
        return 0
    view.zero_()
    return 1


def build_quantizer(dim: int, cfg, *, block_size: int) -> SureQuantizer:
    """Construct a :class:`SureQuantizer` for ``dim`` from a SureQuant config."""
    quantizer = SureQuantizer(
        dim=dim,
        block_size=block_size,
        num_bits=cfg.num_bits,
        order=cfg.order,
        rotation_strategy="rotation",
        scale_granularity=cfg.weight_scale_granularity,
        clip_ratio=cfg.clip_ratio,
    )
    if getattr(cfg, "dk_loss_type", None) == "grid_crest_ls":
        quantizer.quantizer.refine_steps = 2
        quantizer.quantizer.search_grid = True
    return quantizer


def _set_submodule(model: nn.Module, name: str, value: nn.Module) -> None:
    """Replace the submodule at dotted path ``name``."""
    parent_name, _, child_name = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, child_name, value)


def prepare_qwen25vl_for_quantization(
    model: nn.Module,
    scope: Qwen25VLQuantScope,
    cfg,
    *,
    quantize_weight: bool = True,
    quantize_activation: bool = False,
    enforce_pad_zero: bool = True,
    wrap_linears: bool = True,
) -> PreparationReport:
    """Pad the vision MLP and wrap every in-scope Linear in ``SureQuantLinear``.

    A target whose resolved block size is not 128 is recorded in
    ``report.skipped`` rather than silently left unquantized (design issue I2).

    Args:
        model: The Qwen2.5-VL model, modified in place.
        scope: Which groups to quantize.
        cfg: A validated :class:`SureQuantConfig`.
        quantize_weight: Build weight quantizers.
        quantize_activation: Build activation quantizers (W4A4 simulation).
        enforce_pad_zero: Re-zero vision-MLP pads after padding.
        wrap_linears: Install wrappers at all. ``False`` suits ``kv_only``,
            where wrapping would only add transparent bypasses.

    Returns:
        A :class:`PreparationReport` with wrapped targets and skip reasons.
    """
    report = PreparationReport()

    if scope.vision and scope.pad_vision_intermediate:
        report.padded_blocks = pad_vision_mlp_intermediate(model)
        report.pad_widths = vision_mlp_pad_widths(model)
        if enforce_pad_zero:
            report.pads_zeroed = zero_vision_mlp_pads(model)

    if not wrap_linears:
        return report

    for target in list(iter_linear_targets(model, scope)):
        weight_g: int | None = None
        act_g: int | None = None
        reasons: list[str] = []

        if quantize_weight:
            try:
                weight_g = resolve_block_size(target.module.out_features)
            except ValueError:
                weight_g = None
            if weight_g != KERNEL_BLOCK_SIZE:
                reasons.append(
                    f"out_features={target.module.out_features} resolves to "
                    f"block_size={weight_g}, not {KERNEL_BLOCK_SIZE}"
                )

        if quantize_activation:
            try:
                act_g = resolve_block_size(target.module.in_features)
            except ValueError:
                act_g = None
            if act_g != KERNEL_BLOCK_SIZE:
                reasons.append(
                    f"in_features={target.module.in_features} resolves to "
                    f"block_size={act_g}, not {KERNEL_BLOCK_SIZE}"
                )

        if reasons:
            report.skipped.append(
                SkippedTarget(
                    group=target.group,
                    name=target.name,
                    reason="; ".join(reasons),
                    shape=tuple(target.module.weight.shape),
                )
            )
            continue

        wrapper = SureQuantLinear(
            target.module,
            activation_quantizer=(
                build_quantizer(target.module.in_features, cfg, block_size=act_g)
                if quantize_activation
                else None
            ),
            weight_quantizer=(
                build_quantizer(target.module.out_features, cfg, block_size=weight_g)
                if quantize_weight
                else None
            ),
        )
        _set_submodule(model, target.name, wrapper)

        target.weight_block_size = weight_g
        target.activation_block_size = act_g
        report.targets.append(target)

    if not scope.lm_head:
        report.skipped.append(
            SkippedTarget(group="lm_head", name="lm_head", reason="scope_disabled")
        )
    report.skipped.append(
        SkippedTarget(
            group="vision",
            name="visual.patch_embed.proj",
            reason="conv3d: not an nn.Linear and unsupported by the W4A16 kernel",
        )
    )
    return report
