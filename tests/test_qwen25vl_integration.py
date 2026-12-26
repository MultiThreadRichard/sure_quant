"""Integration tests against a real (tiny) Qwen2.5-VL module.

Covers U3, U4, U5, U11, U14 and the §9.2 integration scenarios from
docs/qwen2_5_vl_7b_quant_design.md, using a randomly initialised two-layer
model rather than the 7B checkpoint so the suite stays CPU-only.

The vision intermediate size is deliberately set to a value that is not a
multiple of 128, mirroring the real 3420 and exercising the pad path.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

pytest.importorskip("transformers", reason="transformers required")

from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration  # noqa: E402

from model.sure_quant_linear import SureQuantLinear  # noqa: E402

from qwen25vl_quant.calibration import calibrate_qwen25vl  # noqa: E402
from qwen25vl_quant.config import (  # noqa: E402
    Qwen25VLQuantScope,
    build_surequant_config,
    describe_model_dimensions,
)
from qwen25vl_quant.invariants import (  # noqa: E402
    PadInvariantError,
    assert_vision_mlp_pads_zero,
    vision_mlp_pad_report,
)
from qwen25vl_quant.kv import Qwen25VLKVController, attach_kv_quantization  # noqa: E402
from qwen25vl_quant.modeling import (  # noqa: E402
    find_language_root,
    find_merger_root,
    find_vision_root,
    iter_linear_targets,
    pad_vision_mlp_intermediate,
    prepare_qwen25vl_for_quantization,
    zero_vision_mlp_pads,
)
from qwen25vl_quant.persistence import (  # noqa: E402
    build_int4_artifact,
    build_manifest,
    restore_int4_weights,
    save_quantized_artifacts,
)

TEXT_LAYERS = 2
VISION_DEPTH = 2
#: Not a multiple of 128, standing in for the real 3420.
VISION_INTERMEDIATE = 100
VISION_PADDED = 128


def build_tiny_model(seed: int = 0) -> Qwen2_5_VLForConditionalGeneration:
    """A randomly initialised Qwen2.5-VL small enough for CPU tests."""
    torch.manual_seed(seed)
    config = Qwen2_5_VLConfig(
        text_config=dict(
            hidden_size=256,
            num_hidden_layers=TEXT_LAYERS,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=512,
            vocab_size=1000,
        ),
        vision_config=dict(
            depth=VISION_DEPTH,
            hidden_size=128,
            num_heads=4,
            intermediate_size=VISION_INTERMEDIATE,
            out_hidden_size=256,
            spatial_merge_size=2,
        ),
    )
    return Qwen2_5_VLForConditionalGeneration(config).eval()


def tiny_cfg(**overrides):
    """A fast calibration config for tests."""
    params = dict(
        calibration_steps=3,
        calibration_batch_size=32,
        dk_sample_size=16,
        device="cpu",
    )
    params.update(overrides)
    return build_surequant_config(**params)


@pytest.fixture
def model() -> Qwen2_5_VLForConditionalGeneration:
    return build_tiny_model()


# --------------------------------------------------------------------------
# Path resolution
# --------------------------------------------------------------------------


def test_module_paths_resolve(model) -> None:
    """Roots are found by resolution, not by a hardcoded dotted path.

    On transformers 5.17 the runtime layout is ``model.visual.blocks``, not the
    ``model.model.visual.blocks`` the design document assumed, so resolution has
    to tolerate both.
    """
    vision = find_vision_root(model)
    language = find_language_root(model)
    merger = find_merger_root(model)

    assert len(vision.blocks) == VISION_DEPTH
    assert len(language.layers) == TEXT_LAYERS
    assert isinstance(merger.mlp[0], nn.Linear)


def test_describe_model_dimensions_derives_head_dim(model) -> None:
    """head_dim is derived; it is absent from config.json (design issue D10)."""
    info = describe_model_dimensions(model)
    assert info["hidden_size"] == 256
    assert info["num_attention_heads"] == 4
    assert info["head_dim"] == 64  # 256 / 4
    assert info["num_key_value_heads"] == 2
    assert info["vision"]["hidden_act"] == "silu"  # pad equivalence needs act(0)==0


# --------------------------------------------------------------------------
# U4: target discovery
# --------------------------------------------------------------------------


def test_u4_target_discovery_counts(model) -> None:
    """7 Linears per text layer, 5 per vision block, 2 in the merger."""
    targets = list(iter_linear_targets(model, Qwen25VLQuantScope()))
    by_group: dict[str, int] = {}
    for target in targets:
        by_group[target.group] = by_group.get(target.group, 0) + 1

    assert by_group["language"] == 7 * TEXT_LAYERS
    assert by_group["vision"] == 5 * VISION_DEPTH
    assert by_group["merger"] == 2
    # The real 7B model: 7*28 + 5*32 + 2 = 358.
    assert 7 * 28 + 5 * 32 + 2 == 358


def test_u4_excludes_norms_and_lm_head(model) -> None:
    names = {t.name for t in iter_linear_targets(model, Qwen25VLQuantScope())}
    assert not any("lm_head" in n for n in names)
    assert not any(n.endswith(("norm", "norm1", "norm2", "ln_q")) for n in names)
    # patch_embed.proj is a Conv3d and must not appear.
    assert not any("patch_embed" in n for n in names)


def test_u4_scope_disables_groups(model) -> None:
    scope = Qwen25VLQuantScope(vision=False, merger=False)
    groups = {t.group for t in iter_linear_targets(model, scope)}
    assert groups == {"language"}


# --------------------------------------------------------------------------
# U3 / U11: padding and the pad invariant
# --------------------------------------------------------------------------


def test_u3_padding_is_idempotent_and_reshapes(model) -> None:
    assert pad_vision_mlp_intermediate(model) == VISION_DEPTH
    mlp = find_vision_root(model).blocks[0].mlp
    assert mlp.gate_proj.out_features == VISION_PADDED
    assert mlp.up_proj.out_features == VISION_PADDED
    assert mlp.down_proj.in_features == VISION_PADDED
    assert mlp._surequant_pad_original == VISION_INTERMEDIATE

    # Idempotent: a second call changes nothing.
    assert pad_vision_mlp_intermediate(model) == 0
    assert mlp.gate_proj.out_features == VISION_PADDED


def test_u3_padding_preserves_vision_block_output(model) -> None:
    """Padding must not change what the vision block computes."""
    block = find_vision_root(model).blocks[0]
    torch.manual_seed(1)
    x = torch.randn(9, 128)

    with torch.no_grad():
        reference = block.mlp(x)
    pad_vision_mlp_intermediate(model)
    with torch.no_grad():
        padded = block.mlp(x)

    assert padded.shape == reference.shape
    assert torch.allclose(padded, reference, atol=1e-6, rtol=0)


def test_u11_zero_pads_is_idempotent_and_assertion_passes(model) -> None:
    pad_vision_mlp_intermediate(model)
    vision_blocks = find_vision_root(model).blocks

    assert_vision_mlp_pads_zero(vision_blocks)
    assert zero_vision_mlp_pads(model) == 0  # already clean

    # Dirty one pad row and confirm detection, then repair.
    with torch.no_grad():
        find_vision_root(model).blocks[0].mlp.gate_proj.weight[VISION_INTERMEDIATE:] = 0.5
    violations = vision_mlp_pad_report(vision_blocks)
    assert len(violations) == 1
    assert violations[0].tensor == "weight"

    with pytest.raises(PadInvariantError, match="non-zero pad"):
        assert_vision_mlp_pads_zero(vision_blocks)

    assert zero_vision_mlp_pads(model) == 1
    assert_vision_mlp_pads_zero(vision_blocks)
    assert zero_vision_mlp_pads(model) == 0


def test_u11_calibration_leaves_pads_zero(model) -> None:
    """The end-to-end guarantee: pads are zero after a full calibration pass."""
    report = prepare_qwen25vl_for_quantization(
        model, Qwen25VLQuantScope(), tiny_cfg(), quantize_weight=True
    )
    assert report.padded_blocks == VISION_DEPTH
    calibrate_qwen25vl(model, tiny_cfg(), targets=report.targets, progress=False)
    assert_vision_mlp_pads_zero(find_vision_root(model).blocks)


def test_pads_would_be_dirty_without_the_fix(model) -> None:
    """Without re-zeroing, calibration leaves non-zero pads (design issue D1).

    Guards against the fix being quietly dropped: if quantization ever stopped
    polluting pads, this test would fail and the invariant could be revisited.
    """
    report = prepare_qwen25vl_for_quantization(
        model, Qwen25VLQuantScope(), tiny_cfg(), quantize_weight=True
    )
    calibrate_qwen25vl(
        model,
        tiny_cfg(),
        targets=report.targets,
        progress=False,
        enforce_pad_zero=False,  # disable the fix
    )
    violations = vision_mlp_pad_report(find_vision_root(model).blocks)
    assert violations, "expected quantization to pollute pads when not re-zeroed"
    assert any(v.module_name.endswith(("gate_proj", "up_proj")) for v in violations)


# --------------------------------------------------------------------------
# U5: wrapping
# --------------------------------------------------------------------------


def test_u5_preparation_wraps_every_target(model) -> None:
    report = prepare_qwen25vl_for_quantization(
        model, Qwen25VLQuantScope(), tiny_cfg(), quantize_weight=True
    )
    counts = report.counts_by_group()
    assert counts["language"] == 7 * TEXT_LAYERS
    assert counts["vision"] == 5 * VISION_DEPTH
    assert counts["merger"] == 2

    wrapped = [m for m in model.modules() if isinstance(m, SureQuantLinear)]
    assert len(wrapped) == len(report.targets)
    for module in wrapped:
        assert module.weight_quantizer is not None
        assert module.activation_quantizer is None  # weight_only


def test_u5_bias_is_not_rotated(model) -> None:
    """Weight rotation must leave bias untouched; it is added post-inverse."""
    language = find_language_root(model)
    before = language.layers[0].self_attn.q_proj.bias.detach().clone()

    report = prepare_qwen25vl_for_quantization(
        model, Qwen25VLQuantScope(), tiny_cfg(), quantize_weight=True
    )
    calibrate_qwen25vl(model, tiny_cfg(), targets=report.targets, progress=False)

    after = find_language_root(model).layers[0].self_attn.q_proj.linear.bias
    assert torch.equal(before, after)


def test_i2_skips_are_recorded_not_silent(model) -> None:
    """A target that cannot be quantized is recorded with a reason (I2)."""
    scope = Qwen25VLQuantScope(pad_vision_intermediate=False)
    report = prepare_qwen25vl_for_quantization(
        model, scope, tiny_cfg(), quantize_weight=True
    )
    # Unpadded vision gate/up_proj (out_features=100) cannot use a 128 block.
    skipped = [s for s in report.skipped if "mlp.gate_proj" in s.name]
    assert skipped, "unpadded vision gate_proj must be recorded as skipped"
    assert "out_features=100" in skipped[0].reason
    # And it must NOT have been wrapped.
    assert not any("mlp.gate_proj" in t.name and t.group == "vision" for t in report.targets)


def test_weight_only_needs_no_activation_data(model) -> None:
    """The weight-only path is data-free (design issue D5)."""
    report = prepare_qwen25vl_for_quantization(
        model, Qwen25VLQuantScope(), tiny_cfg(), quantize_weight=True
    )
    records = calibrate_qwen25vl(
        model, tiny_cfg(), targets=report.targets, activations=None, progress=False
    )
    assert len(records) == len(report.targets)
    assert all(r.weight_record is not None for r in records.values())


def test_wa_mode_requires_activation_data(model) -> None:
    report = prepare_qwen25vl_for_quantization(
        model,
        Qwen25VLQuantScope(),
        tiny_cfg(),
        quantize_weight=True,
        quantize_activation=True,
    )
    assert report.targets
    with pytest.raises(ValueError, match="no activation data"):
        calibrate_qwen25vl(
            model, tiny_cfg(), targets=report.targets, activations=None, progress=False
        )


# --------------------------------------------------------------------------
# Persistence round trip (§9.2 scenario 1)
# --------------------------------------------------------------------------


def test_int4_roundtrip_restores_calibrated_weights(model, tmp_path) -> None:
    """Save then restore must reproduce the baked weights bit for bit (I1)."""
    cfg = tiny_cfg()
    report = prepare_qwen25vl_for_quantization(
        model, Qwen25VLQuantScope(), cfg, quantize_weight=True
    )
    records = calibrate_qwen25vl(model, cfg, targets=report.targets, progress=False)

    baked = {
        name: module.linear.weight.detach().clone()
        for name, module in model.named_modules()
        if isinstance(module, SureQuantLinear)
    }

    manifest = build_manifest(
        model_name="tiny-qwen25vl", mode="weight_only", cfg=cfg,
        report=report, records=records,
    )
    save_quantized_artifacts(tmp_path, records=records, manifest=manifest)

    # Perturb, then restore from the artifact.
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, SureQuantLinear):
                module.linear.weight.add_(1.0)

    artifact = build_int4_artifact(records)
    restored = restore_int4_weights(model, artifact)
    assert restored == len(baked)

    for name, module in model.named_modules():
        if isinstance(module, SureQuantLinear):
            assert torch.equal(module.linear.weight, baked[name]), name

    assert_vision_mlp_pads_zero(find_vision_root(model).blocks)


def test_manifest_accounts_for_every_target(model, tmp_path) -> None:
    cfg = tiny_cfg()
    report = prepare_qwen25vl_for_quantization(
        model, Qwen25VLQuantScope(), cfg, quantize_weight=True
    )
    records = calibrate_qwen25vl(model, cfg, targets=report.targets, progress=False)
    manifest = build_manifest(
        model_name="tiny-qwen25vl", mode="weight_only", cfg=cfg,
        report=report, records=records,
    )

    assert manifest["block_size"] == 128
    assert manifest["givens_pairs_per_block"] == 448
    assert manifest["counts"]["total"] == len(report.targets)
    assert manifest["padded"]["vision_mlp_intermediate"]["pads_zeroed"] is True
    assert all(entry["kernel_compatible"] for entry in manifest["modules"].values())
    assert any(s["reason"].startswith("conv3d") for s in manifest["skipped"])
    assert any(s["reason"] == "scope_disabled" for s in manifest["skipped"])


# --------------------------------------------------------------------------
# U14: KV cache
# --------------------------------------------------------------------------


def test_u14_dynamic_cache_is_not_an_nn_module() -> None:
    """The premise behind the controller design (design issue D4)."""
    from transformers.cache_utils import DynamicCache

    assert not issubclass(DynamicCache, nn.Module)
    assert not hasattr(DynamicCache, "to")


def test_u14_controller_owns_the_parameters(model) -> None:
    controller, cache = attach_kv_quantization(model)
    assert isinstance(controller, Qwen25VLKVController)
    assert controller.num_layers == TEXT_LAYERS
    assert controller.head_dim == 64  # derived: 256 / 4

    state = controller.state_dict()
    assert any("theta" in k for k in state), "Givens angles must be serializable"
    assert any("signs" in k for k in state), "Hadamard signs are persistent buffers"
    assert list(controller.rotation_parameters())

    # The cache itself holds no nn state.
    assert not isinstance(cache, nn.Module)


def test_u14_cache_quantizes_on_update(model) -> None:
    controller, cache = attach_kv_quantization(model, num_bits=4, block_size=64)
    torch.manual_seed(0)
    k = torch.randn(1, 2, 5, 64)
    v = torch.randn(1, 2, 5, 64)

    k_out, v_out = cache.update(k, v, 0)
    assert cache.quantized_updates == 1
    assert k_out.shape == k.shape and v_out.shape == v.shape
    assert k_out.dtype == k.dtype
    # Quantization must actually change the values.
    assert not torch.equal(k_out, k)
    # ...but stay close: 4-bit rotated quantization of unit-scale Gaussians.
    assert float((k_out - k).abs().max()) < 1.0


def test_u14_higher_bitwidth_tracks_the_native_cache(model) -> None:
    """At 8 bits the reconstruction should be much closer than at 4."""
    torch.manual_seed(0)
    k = torch.randn(1, 2, 6, 64)
    v = torch.randn(1, 2, 6, 64)

    errors = {}
    for bits in (4, 8):
        controller, cache = attach_kv_quantization(model, num_bits=bits, block_size=64)
        k_out, _ = cache.update(k, v, 0)
        errors[bits] = float((k_out - k).square().mean())
    assert errors[8] < errors[4]


def test_u14_rejects_out_of_range_layer(model) -> None:
    controller, cache = attach_kv_quantization(model, block_size=64)
    k = torch.randn(1, 2, 3, 64)
    with pytest.raises(IndexError, match="exceeds controller capacity"):
        cache.update(k, k, TEXT_LAYERS + 5)


def test_u14_controller_moves_with_to() -> None:
    """Unlike a DynamicCache, the controller supports .to() (design issue D4)."""
    controller = Qwen25VLKVController(num_layers=2, head_dim=64, block_size=64)
    controller.to(torch.float64)
    theta = controller.layers[0].k_quantizer.rotation.givens.theta
    assert theta.dtype == torch.float64


# --------------------------------------------------------------------------
# §9.3 numerical regression: bypass mode
# --------------------------------------------------------------------------


def test_bypass_wrapper_is_exactly_transparent(model) -> None:
    """Wrapping without quantizers must not perturb the forward pass."""
    language = find_language_root(model)
    linear = language.layers[0].self_attn.q_proj
    torch.manual_seed(2)
    x = torch.randn(3, 256)
    with torch.no_grad():
        reference = linear(x)

    report = prepare_qwen25vl_for_quantization(
        model,
        Qwen25VLQuantScope(),
        tiny_cfg(),
        quantize_weight=False,
        quantize_activation=False,
    )
    assert report.targets
    wrapped = find_language_root(model).layers[0].self_attn.q_proj
    assert isinstance(wrapped, SureQuantLinear)
    with torch.no_grad():
        assert torch.equal(wrapped(x), reference)


def test_disabling_vision_leaves_it_untouched(model) -> None:
    scope = Qwen25VLQuantScope(vision=False, merger=False)
    prepare_qwen25vl_for_quantization(model, scope, tiny_cfg(), quantize_weight=True)
    vision_wrapped = [
        name
        for name, module in model.named_modules()
        if isinstance(module, SureQuantLinear) and "visual" in name
    ]
    assert vision_wrapped == []


# --------------------------------------------------------------------------
# Real 7B dimensions, on the meta device (no weights allocated)
# --------------------------------------------------------------------------


def build_real_shaped_model():
    """A Qwen2.5-VL-7B-shaped model on the meta device.

    Meta tensors carry shape but no storage, so the real 358-layer geometry can
    be checked without a 16 GB download.
    """
    config = Qwen2_5_VLConfig(
        text_config=dict(
            hidden_size=3584,
            num_hidden_layers=28,
            num_attention_heads=28,
            num_key_value_heads=4,
            intermediate_size=18944,
            vocab_size=152064,
        ),
        vision_config=dict(
            depth=32,
            hidden_size=1280,
            num_heads=16,
            intermediate_size=3420,
            out_hidden_size=3584,
            spatial_merge_size=2,
            fullatt_block_indexes=[7, 15, 23, 31],
        ),
    )
    with torch.device("meta"):
        return Qwen2_5_VLForConditionalGeneration(config)


def test_real_model_discovers_exactly_358_layers() -> None:
    """The headline count from the design: 7*28 + 5*32 + 2."""
    model = build_real_shaped_model()
    targets = list(iter_linear_targets(model, Qwen25VLQuantScope()))
    counts: dict[str, int] = {}
    for target in targets:
        counts[target.group] = counts.get(target.group, 0) + 1

    assert counts == {"language": 196, "vision": 160, "merger": 2}
    assert len(targets) == 358


def test_real_model_head_dim_is_derived() -> None:
    info = describe_model_dimensions(build_real_shaped_model())
    assert info["head_dim"] == 128  # 3584 / 28, absent from config.json
    assert info["num_key_value_heads"] == 4  # GQA ratio 7
    assert info["vision"]["intermediate_size"] == 3420
    assert info["vision"]["hidden_act"] == "silu"


def test_real_model_unpadded_vision_mlp_violates_kernel_constraints() -> None:
    """Why padding exists: 3420 breaks both N%128 and K%32."""
    model = build_real_shaped_model()
    offenders = [
        t
        for t in iter_linear_targets(model, Qwen25VLQuantScope())
        if t.module.out_features % 128 or t.module.in_features % 32
    ]
    assert len(offenders) == 96  # 32 blocks * (gate + up + down)
    assert 3420 % 128 == 92
    assert 3420 % 32 == 28


def test_real_model_padding_satisfies_every_kernel_constraint() -> None:
    """After padding, all 358 layers satisfy N%128==0 and K%32==0."""
    model = build_real_shaped_model()
    assert pad_vision_mlp_intermediate(model) == 32

    targets = list(iter_linear_targets(model, Qwen25VLQuantScope()))
    assert len(targets) == 358
    for target in targets:
        assert target.module.out_features % 128 == 0, target.name
        assert target.module.in_features % 32 == 0, target.name

    shapes = {(t.module.out_features, t.module.in_features) for t in targets}
    assert (3456, 1280) in shapes  # padded gate/up_proj
    assert (1280, 3456) in shapes  # padded down_proj


def test_real_model_rotation_state_matches_design_arithmetic() -> None:
    """Locks the corrected D2/D3 figures against the real geometry."""
    from qwen25vl_quant.config import GIVENS_PAIRS_PER_BLOCK

    model = build_real_shaped_model()
    pad_vision_mlp_intermediate(model)
    targets = list(iter_linear_targets(model, Qwen25VLQuantScope()))

    blocks = sum(t.module.out_features // 128 for t in targets)
    assert blocks * GIVENS_PAIRS_PER_BLOCK == 6_388_480
    assert sum(t.module.out_features for t in targets) == 1_825_280


def test_manifest_reports_actual_pad_widths(model) -> None:
    """The manifest must not report 3420/3456 for a differently padded model."""
    cfg = tiny_cfg()
    report = prepare_qwen25vl_for_quantization(
        model, Qwen25VLQuantScope(), cfg, quantize_weight=True
    )
    assert report.pad_widths == (VISION_INTERMEDIATE, VISION_PADDED)

    manifest = build_manifest(
        model_name="tiny", mode="weight_only", cfg=cfg, report=report
    )
    padded = manifest["padded"]["vision_mlp_intermediate"]
    assert padded["original"] == VISION_INTERMEDIATE
    assert padded["padded"] == VISION_PADDED
    assert padded["blocks_padded"] == VISION_DEPTH

    gate = next(k for k in manifest["modules"] if "visual" in k and "gate_proj" in k)
    assert manifest["modules"][gate]["original_weight_shape"] == [
        VISION_INTERMEDIATE,
        128,
    ]
    down = next(k for k in manifest["modules"] if "visual" in k and "down_proj" in k)
    assert manifest["modules"][down]["original_weight_shape"] == [
        128,
        VISION_INTERMEDIATE,
    ]


def test_kv_only_mode_installs_no_wrappers(model) -> None:
    """kv_only touches no Linear, so it should not add bypass wrappers."""
    report = prepare_qwen25vl_for_quantization(
        model,
        Qwen25VLQuantScope(),
        tiny_cfg(),
        quantize_weight=False,
        quantize_activation=False,
        wrap_linears=False,
    )
    assert report.targets == []
    assert not any(isinstance(m, SureQuantLinear) for m in model.modules())
    # Padding still happens: it is a structural change, independent of wrapping.
    assert report.padded_blocks == VISION_DEPTH


# --------------------------------------------------------------------------
# End-to-end forward / decode (§9.2 scenarios 3 and 4)
# --------------------------------------------------------------------------


def build_runnable_model(seed: int = 0) -> Qwen2_5_VLForConditionalGeneration:
    """A tiny model whose M-RoPE sections match its head_dim, so it can run.

    mrope_section must sum to head_dim/2; the library default [16, 24, 24]
    assumes head_dim=128 and fails on a small test config.
    """
    torch.manual_seed(seed)
    config = Qwen2_5_VLConfig(
        text_config=dict(
            hidden_size=256,
            num_hidden_layers=TEXT_LAYERS,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=512,
            vocab_size=1000,
            # head_dim = 64 -> sections must sum to 32.
            rope_parameters={"rope_type": "default", "mrope_section": [8, 12, 12]},
        ),
        vision_config=dict(
            depth=VISION_DEPTH,
            hidden_size=128,
            num_heads=4,
            intermediate_size=VISION_INTERMEDIATE,
            out_hidden_size=256,
            spatial_merge_size=2,
        ),
    )
    return Qwen2_5_VLForConditionalGeneration(config).eval()


def test_quantized_model_still_runs_a_text_forward() -> None:
    """A full forward after quantization must produce finite, correlated logits."""
    model = build_runnable_model()
    input_ids = torch.randint(0, 1000, (1, 12))
    with torch.no_grad():
        reference = model(input_ids=input_ids, use_cache=False).logits

    cfg = tiny_cfg()
    report = prepare_qwen25vl_for_quantization(
        model, Qwen25VLQuantScope(), cfg, quantize_weight=True
    )
    calibrate_qwen25vl(model, cfg, targets=report.targets, progress=False)

    with torch.no_grad():
        quantized = model(input_ids=input_ids, use_cache=False).logits

    assert quantized.shape == reference.shape
    assert torch.isfinite(quantized).all()
    cosine = torch.nn.functional.cosine_similarity(
        reference.flatten(), quantized.flatten(), dim=0
    )
    # Weights are random, not trained, so this is a sanity bound rather than an
    # accuracy claim: 4-bit quantization must not destroy the signal.
    assert float(cosine) > 0.9


def test_quantized_cache_drives_a_real_decode_loop() -> None:
    """Prefill plus several decode steps through the quantizing cache."""
    model = build_runnable_model()
    controller, cache = attach_kv_quantization(model, num_bits=8)
    assert controller.head_dim == 64

    input_ids = torch.randint(0, 1000, (1, 8))
    with torch.no_grad():
        out = model(input_ids=input_ids, past_key_values=cache, use_cache=True)
        assert cache.quantized_updates == TEXT_LAYERS  # one update per layer

        token = out.logits[:, -1:].argmax(-1)
        for step in range(3):
            out = model(
                input_ids=token, past_key_values=cache, use_cache=True
            )
            token = out.logits[:, -1:].argmax(-1)
            assert torch.isfinite(out.logits).all()

    # Every layer updated once per forward: prefill + 3 decode steps.
    assert cache.quantized_updates == TEXT_LAYERS * 4


def test_preparation_is_idempotent_and_never_double_wraps(model) -> None:
    """A second prepare() must be a no-op, not a second layer of wrappers.

    SureQuantLinear wraps an nn.Linear without subclassing it, so named_modules
    reports the inner .linear as an ordinary Linear. A naive isinstance check on
    the child therefore never fires and every layer gets wrapped twice --
    silently doubling the rotation state and breaking the documented load order
    (from_pretrained -> prepare -> load state -> restore int4), which calls
    prepare on a model that may already be wrapped.
    """
    cfg = tiny_cfg()
    first = prepare_qwen25vl_for_quantization(
        model, Qwen25VLQuantScope(), cfg, quantize_weight=True
    )
    assert first.targets

    second = prepare_qwen25vl_for_quantization(
        model, Qwen25VLQuantScope(), cfg, quantize_weight=True
    )
    assert second.targets == [], "second prepare must find nothing left to wrap"

    wrappers = [m for m in model.modules() if isinstance(m, SureQuantLinear)]
    assert len(wrappers) == len(first.targets)
    assert not any(isinstance(w.linear, SureQuantLinear) for w in wrappers)


def test_restore_rejects_corrupt_artifacts(model) -> None:
    """A malformed artifact must fail loudly, not load partial weights."""
    cfg = tiny_cfg()
    report = prepare_qwen25vl_for_quantization(
        model, Qwen25VLQuantScope(), cfg, quantize_weight=True
    )
    records = calibrate_qwen25vl(model, cfg, targets=report.targets, progress=False)
    artifact = build_int4_artifact(records)

    sample = next(iter(artifact["layers"].values()))

    corrupt = {**artifact, "layers": {**artifact["layers"], "no.such.layer": sample}}
    with pytest.raises(KeyError, match="No matching SureQuantLinear"):
        restore_int4_weights(model, corrupt)

    with pytest.raises(ValueError, match="format version"):
        restore_int4_weights(model, {**artifact, "format_version": 99})

    with pytest.raises(ValueError, match="4-bit"):
        restore_int4_weights(model, {**artifact, "num_bits": 8})
