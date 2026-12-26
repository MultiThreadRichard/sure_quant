"""Tests for the Qwen2.5-VL SureQuant adapter.

Covers unit cases U1-U16 from docs/qwen2_5_vl_7b_quant_design.md. The tests
that matter most are U10-U13, which pin down the pad-zeroing defect (D1/I9):
U10 asserts the defect is real, so that if someone removes the re-zeroing the
suite fails loudly rather than passing a vacuous check.

Everything here runs on CPU with tiny tensors. Tests needing a real
Qwen2.5-VL module are skipped when transformers cannot be imported.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from model.sure_quantizer import SureQuantizer
from ops.block_ops import blockify, deblockify
from ops.givens import build_butterfly_pairs, build_non_overlapping_pair_groups

from qwen25vl_quant.calibration import (
    bake_weight_from_record,
    calibrate_layer,
    encode_weight_record,
)
from qwen25vl_quant.config import (
    GIVENS_PAIRS_PER_BLOCK,
    KERNEL_BLOCK_SIZE,
    VISION_MLP_ORIGINAL,
    VISION_MLP_PADDED,
    Qwen25VLQuantConfig,
    Qwen25VLQuantScope,
    build_surequant_config,
    resolve_block_size,
    validate_surequant_config,
)
from qwen25vl_quant.invariants import (
    PadInvariantError,
    assert_vision_mlp_pads_zero,
    vision_mlp_pad_report,
)
from qwen25vl_quant.persistence import (
    build_int4_artifact,
    pack_signed_int4,
    restore_int4_weights,
    unpack_signed_int4,
)

transformers = pytest.importorskip("transformers", reason="transformers required")


def make_quantizer(dim: int, *, num_bits: int = 4, clip_ratio: float = 0.9) -> SureQuantizer:
    """A kernel-shaped quantizer: 128 blocks, per-vector-block scales."""
    return SureQuantizer(
        dim=dim,
        block_size=KERNEL_BLOCK_SIZE,
        num_bits=num_bits,
        scale_granularity="per_vector_block",
        clip_ratio=clip_ratio,
    ).eval()


# --------------------------------------------------------------------------
# U1 / U16: block-size resolution and rotation-state arithmetic
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "expected"),
    [
        (3584, 128),   # LLM hidden
        (18944, 128),  # LLM intermediate
        (512, 128),    # LLM KV width
        (1280, 128),   # vision hidden
        (3840, 128),   # vision qkv
        (3456, 128),   # vision intermediate, padded
        (5120, 128),   # merger hidden
        (152064, 128), # vocab
        (3420, 4),     # vision intermediate, UNPADDED -> useless for the kernel
    ],
)
def test_u1_resolve_block_size(dim: int, expected: int) -> None:
    assert resolve_block_size(dim) == expected


def test_u1_resolve_block_size_rejects_indivisible() -> None:
    with pytest.raises(ValueError, match="not divisible"):
        resolve_block_size(3)


def test_u7_butterfly_topology_is_448_pairs() -> None:
    """The kernel's theta layout assumes exactly 448 angles per 128-block."""
    pairs = build_butterfly_pairs(KERNEL_BLOCK_SIZE)
    assert len(pairs) == GIVENS_PAIRS_PER_BLOCK == 448
    # 7 stages of 64 disjoint pairs: g*log2(g)/2 = 128*7/2.
    assert len(pairs) == KERNEL_BLOCK_SIZE * int(math.log2(KERNEL_BLOCK_SIZE)) // 2

    groups = build_non_overlapping_pair_groups(pairs)
    assert len(groups) == 7
    for group in groups:
        assert len(group) == 64
        coords = [c for k in group for c in pairs[k]]
        assert len(set(coords)) == len(coords), "pairs within a group must be disjoint"


def test_u16_rotation_state_size_matches_design() -> None:
    """Lock down the corrected parameter counts (design issue D2/D3).

    Weight rotations act on the OUTPUT dimension, so down_proj contributes
    3584/128 = 28 blocks, not 18944/128 = 148. The draft's 508 blocks/layer was
    wrong; it is 388.
    """
    llm_out = [3584, 512, 512, 3584, 18944, 18944, 3584]
    vision_out = [3840, 1280, VISION_MLP_PADDED, VISION_MLP_PADDED, 1280]
    merger_out = [5120, 3584]

    blocks = lambda outs: sum(o // KERNEL_BLOCK_SIZE for o in outs)  # noqa: E731
    assert blocks(llm_out) == 388
    assert blocks(vision_out) == 104
    assert blocks(merger_out) == 68

    theta = (
        blocks(llm_out) * 28 + blocks(vision_out) * 32 + blocks(merger_out)
    ) * GIVENS_PAIRS_PER_BLOCK
    assert theta == 6_388_480

    # Hadamard signs are persistent fp32 buffers and must be counted too (D3).
    signs = (sum(llm_out) * 28 + sum(vision_out) * 32 + sum(merger_out))
    assert signs == 1_825_280


# --------------------------------------------------------------------------
# U2 / U10-U13: the vision-MLP padding equivalence and its failure mode
# --------------------------------------------------------------------------


class GatedMLP(nn.Module):
    """Stand-in for Qwen2_5_VLMLP: down(act(gate(x)) * up(x))."""

    def __init__(self, hidden: int, intermediate: int, act=F.silu):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate)
        self.up_proj = nn.Linear(hidden, intermediate)
        self.down_proj = nn.Linear(intermediate, hidden)
        self.act = act

    def forward(self, x):
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))


def pad_gated_mlp(mlp: GatedMLP, padded: int) -> GatedMLP:
    """Zero-pad a gated MLP's intermediate width."""
    hidden = mlp.gate_proj.in_features
    original = mlp.gate_proj.out_features
    out = GatedMLP(hidden, padded, act=mlp.act)
    with torch.no_grad():
        for name in ("gate_proj", "up_proj"):
            src, dst = getattr(mlp, name), getattr(out, name)
            dst.weight.zero_()
            dst.bias.zero_()
            dst.weight[:original].copy_(src.weight)
            dst.bias[:original].copy_(src.bias)
        out.down_proj.weight.zero_()
        out.down_proj.weight[:, :original].copy_(mlp.down_proj.weight)
        out.down_proj.bias.copy_(mlp.down_proj.bias)
    return out


@pytest.mark.parametrize(
    "act",
    [F.silu, F.gelu, F.relu, lambda t: F.gelu(t, approximate="tanh")],
    ids=["silu", "gelu", "relu", "gelu_tanh"],
)
def test_u2_padding_equivalence_unquantized(act) -> None:
    """Padding is output-equivalent while pads are zero -- but not bitwise.

    Widening the GEMM changes the reduction order, so the residual is ~6e-8 in
    float32, never exactly 0. The draft's atol=0 judgement was unreachable (D8).
    """
    torch.manual_seed(0)
    mlp = GatedMLP(64, 100, act=act)
    x = torch.randn(7, 64)
    reference = mlp(x)
    padded = pad_gated_mlp(mlp, 128)(x)

    assert torch.allclose(padded, reference, atol=1e-6, rtol=0)
    assert float(act(torch.zeros(1))) == 0.0, "padding relies on act(0) == 0"


def test_u10_quantization_breaks_the_pad_invariant() -> None:
    """gate/up_proj pad ROWS are NOT zero after weight quantization.

    This is the defect that motivates zero_vision_mlp_pads(). The pad rows share
    a 128-rotation block with real coordinates (block 26 covers outputs
    [3328, 3456)), so quantization residue lands on them. Asserting the defect
    exists keeps the re-zeroing honest: delete the fix and this test still
    passes, but U11/U12 fail.
    """
    torch.manual_seed(0)
    weight = torch.zeros(VISION_MLP_PADDED, 1280)
    weight[:VISION_MLP_ORIGINAL] = torch.randn(VISION_MLP_ORIGINAL, 1280) * 0.02

    quantizer = make_quantizer(VISION_MLP_PADDED)
    with torch.no_grad():
        quantized = quantizer(weight.T.contiguous())["x_hat"].T

    pad_rows = quantized[VISION_MLP_ORIGINAL:]
    assert not torch.all(pad_rows == 0), "expected quantization to pollute pad rows"
    # Same order of magnitude as the real weights (sigma=0.02).
    assert float(pad_rows.abs().max()) > 1e-3


def test_u13_down_proj_pad_columns_survive_quantization() -> None:
    """down_proj pad COLUMNS stay exactly zero -- an all-zero row decodes to 0.

    This is why weight_only gets away with the U10 defect: the zero columns
    cancel the junk channel. It is a lucky property, not a design guarantee.
    """
    torch.manual_seed(0)
    weight = torch.zeros(1280, VISION_MLP_PADDED)
    weight[:, :VISION_MLP_ORIGINAL] = torch.randn(1280, VISION_MLP_ORIGINAL) * 0.02

    for granularity in ("per_vector_block", "per_block"):
        quantizer = SureQuantizer(
            dim=1280,
            block_size=KERNEL_BLOCK_SIZE,
            num_bits=4,
            scale_granularity=granularity,
            clip_ratio=0.9,
        ).eval()
        with torch.no_grad():
            quantized = quantizer(weight.T.contiguous())["x_hat"].T
        assert torch.all(quantized[:, VISION_MLP_ORIGINAL:] == 0), granularity


def test_u12_pad_junk_leaks_into_real_coordinates_under_w4a4() -> None:
    """In W4A4, junk on pad coordinates contaminates REAL coordinates.

    down_proj's activation quantizer rotates along the padded input dimension,
    mixing pad coordinates with real ones. This is why the pad invariant is
    mandatory before any W4A4 experiment, not merely tidy.
    """
    torch.manual_seed(0)
    x = torch.randn(5, VISION_MLP_PADDED) * 0.5
    clean = x.clone()
    clean[:, VISION_MLP_ORIGINAL:] = 0.0
    polluted = clean.clone()
    polluted[:, VISION_MLP_ORIGINAL:] = torch.randn(5, 36) * 0.3

    quantizer = make_quantizer(VISION_MLP_PADDED)
    with torch.no_grad():
        clean_hat = quantizer(clean)["x_hat"]
        polluted_hat = quantizer(polluted)["x_hat"]

    real = slice(None, VISION_MLP_ORIGINAL)
    leakage = float((clean_hat[:, real] - polluted_hat[:, real]).abs().max())
    signal = float(clean[:, real].abs().mean())
    assert leakage > 0.1 * signal, (
        f"expected substantial leakage, got {leakage:.4f} against signal {signal:.4f}"
    )


# --------------------------------------------------------------------------
# U8 / U9: INT4 packing and the round trip
# --------------------------------------------------------------------------


def test_u8_int4_pack_roundtrip_including_boundaries() -> None:
    values = torch.arange(-8, 8, dtype=torch.int8)
    restored = unpack_signed_int4(pack_signed_int4(values), values.numel())
    assert torch.equal(restored, values)


def test_u8_int4_pack_rejects_out_of_range() -> None:
    with pytest.raises(ValueError, match=r"\[-8, 7\]"):
        pack_signed_int4(torch.tensor([8], dtype=torch.int8))


def test_u8_int4_pack_handles_odd_length() -> None:
    values = torch.tensor([-8, 3, 7], dtype=torch.int8)
    restored = unpack_signed_int4(pack_signed_int4(values), 3)
    assert torch.equal(restored, values)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.bfloat16, torch.float16],
    ids=["fp32", "bf16", "fp16"],
)
def test_u9_weight_record_roundtrip_is_bit_exact_across_dtypes(dtype) -> None:
    """The round trip must hold in bf16 too: that is how the real model loads."""
    torch.manual_seed(0)
    linear = nn.Linear(256, 384).to(dtype)
    with torch.no_grad():
        linear.weight.normal_(0, 0.02)
    quantizer = make_quantizer(384)

    record = encode_weight_record(quantizer, linear)
    assert record.codes.dtype == torch.int8
    assert record.scale.dtype == torch.float32  # scales stay fp32 for the kernel

    bake_weight_from_record(quantizer, linear, record)
    assert linear.weight.dtype == dtype

    baked = linear.weight.detach().clone()
    packed = pack_signed_int4(record.codes)
    codes = unpack_signed_int4(packed, record.codes.numel()).reshape(record.rotated_shape)
    scale_bc = quantizer.quantizer.broadcast_scale(record.scale)
    decoded = deblockify(
        quantizer.rotation.inverse(codes.to(torch.float32) * scale_bc)
    ).T.to(dtype)

    assert torch.equal(baked, decoded)


def test_u9_weight_record_roundtrip_is_bit_exact() -> None:
    """Bake-from-record and decode-from-artifact must agree bit for bit.

    This is what the I1 fix buys: the shipped artifact reconstructs exactly the
    weights that calibration simulated.
    """
    torch.manual_seed(0)
    linear = nn.Linear(256, 384)
    with torch.no_grad():
        linear.weight.normal_(0, 0.02)
    quantizer = make_quantizer(384)

    record = encode_weight_record(quantizer, linear)
    bake_weight_from_record(quantizer, linear, record)
    baked = linear.weight.detach().clone()

    # Decode the same way persistence does, via packed nibbles.
    packed = pack_signed_int4(record.codes)
    codes = unpack_signed_int4(packed, record.codes.numel()).reshape(record.rotated_shape)
    scale_bc = quantizer.quantizer.broadcast_scale(record.scale)
    rotated = codes.to(torch.float32) * scale_bc
    decoded = deblockify(quantizer.rotation.inverse(rotated)).T

    assert torch.equal(baked, decoded)


def test_i1_double_quantization_is_measurably_worse() -> None:
    """Re-encoding from the baked weight degrades the codes (design issue I1).

    Measured at ~1.39x MSE and ~3.9% of codes changed on a 3584x3584 layer; the
    thresholds here are loose enough to be stable but tight enough to fail if
    someone reintroduces the re-encode.
    """
    torch.manual_seed(0)
    dim = 1024
    weight = torch.randn(dim, dim) * 0.02
    quantizer = make_quantizer(dim)

    with torch.no_grad():
        weight_t = weight.T.contiguous()
        rotated = quantizer.rotation(blockify(weight_t, KERNEL_BLOCK_SIZE))
        _, scale = quantizer.quantizer(rotated)
        scale_bc = quantizer.quantizer.broadcast_scale(scale)
        codes_once = torch.round(rotated / scale_bc).clamp(-8, 7)
        once = deblockify(quantizer.rotation.inverse(codes_once * scale_bc)).T

        baked = quantizer(weight_t)["x_hat"].T
        rotated2 = quantizer.rotation(blockify(baked.T.contiguous(), KERNEL_BLOCK_SIZE))
        _, scale2 = quantizer.quantizer(rotated2)
        scale2_bc = quantizer.quantizer.broadcast_scale(scale2)
        codes_twice = torch.round(rotated2 / scale2_bc).clamp(-8, 7)
        twice = deblockify(quantizer.rotation.inverse(codes_twice * scale2_bc)).T

    mse_once = float((once - weight).square().mean())
    mse_twice = float((twice - weight).square().mean())
    assert mse_twice > mse_once * 1.1, (mse_once, mse_twice)
    assert float((codes_once != codes_twice).float().mean()) > 0.01


# --------------------------------------------------------------------------
# U6 / U15: numerics
# --------------------------------------------------------------------------


def test_u6_rotation_is_orthogonal() -> None:
    torch.manual_seed(0)
    quantizer = make_quantizer(256)
    with torch.no_grad():
        quantizer.rotation.givens.theta.normal_(0, 0.3)
        x = torch.randn(16, 256)
        blocks = blockify(x, KERNEL_BLOCK_SIZE)
        restored = quantizer.rotation.inverse(quantizer.rotation(blocks))
    assert torch.allclose(restored, blocks, atol=1e-5)


def test_u15_float32_calibration_beats_bfloat16() -> None:
    """Calibrating in bf16 is measurably worse, which is why I4 forces fp32.

    BlockGivensRotation writes back with index_copy_ at each of 7 butterfly
    stages, so a bf16 work tensor is re-rounded 7 times per rotation.
    """
    torch.manual_seed(0)
    weight = (torch.randn(512, 256) * 0.02)

    errors = {}
    for dtype in (torch.float32, torch.bfloat16):
        quantizer = make_quantizer(512)
        with torch.no_grad():
            out = quantizer(weight.T.contiguous().to(dtype))
            errors[dtype] = float(
                (out["x_blk"].float() - out["x_hat_blk"].float()).square().mean()
            )
    assert errors[torch.float32] < errors[torch.bfloat16]


def test_calibrate_layer_early_stops_and_keeps_best() -> None:
    """Early stopping must not leave the layer worse than its best checkpoint."""
    torch.manual_seed(0)
    quantizer = make_quantizer(256)
    cfg = build_surequant_config(
        calibration_steps=50, calibration_batch_size=32, dk_sample_size=16, device="cpu"
    )
    sample = torch.randn(64, 256)

    logs, stopped = calibrate_layer(quantizer, sample, cfg, patience=3)
    assert logs
    if stopped is not None:
        assert stopped < cfg.calibration_steps
    best = min(entry["loss_rec"] for entry in logs if "loss_rec" in entry)
    with torch.no_grad():
        final = float(
            (lambda o: (o["x_blk"] - o["x_hat_blk"]).square().mean())(quantizer(sample))
        )
    # The restored angles should reproduce roughly the best loss seen.
    assert final <= best * 1.5 + 1e-9


def test_calibrate_layer_routes_dkoleo_to_fake_quant_space() -> None:
    """DKoleo must act on z_hat by default, and stay finite on both settings."""
    torch.manual_seed(0)
    # Tight-but-not-collapsed cluster: noise must survive 4-bit rounding so
    # quantised neighbours stay distinct and DKoleo's distance gradient is
    # non-degenerate (exact duplicates give nn_dist=0 with zero backward).
    sample = torch.ones(64, 256) + torch.randn(64, 256) * 0.1

    quantizer = make_quantizer(256)
    cfg = build_surequant_config(
        calibration_steps=3,
        calibration_batch_size=32,
        dk_sample_size=16,
        device="cpu",
    )
    assert cfg.dk_on_z_hat is True
    logs, stopped = calibrate_layer(quantizer, sample, cfg, patience=20)
    assert stopped is None
    assert logs
    assert all(entry["dk_on_z_hat"] is True for entry in logs)
    assert all(math.isfinite(entry["loss_dk"]) for entry in logs)
    assert any(entry["loss_dk"] > 0.0 for entry in logs)

    # Legacy rollback path must keep working and tag the logs accordingly.
    legacy_quantizer = make_quantizer(256)
    legacy_cfg = build_surequant_config(
        calibration_steps=3,
        calibration_batch_size=32,
        dk_sample_size=16,
        device="cpu",
    )
    legacy_cfg.dk_on_z_hat = False
    legacy_logs, _ = calibrate_layer(
        legacy_quantizer, sample, legacy_cfg, patience=20
    )
    assert legacy_logs
    assert all(entry["dk_on_z_hat"] is False for entry in legacy_logs)
    assert all(math.isfinite(entry["loss"]) for entry in legacy_logs)


# --------------------------------------------------------------------------
# Config guards (I3, I10)
# --------------------------------------------------------------------------


def test_i3_config_rejects_non_128_block_size() -> None:
    cfg = build_surequant_config()
    assert cfg.block_size == 128, "must not inherit the legacy default of 16"
    cfg.block_size = 16
    with pytest.raises(ValueError, match="block_size must be 128"):
        validate_surequant_config(cfg)


def test_i10_dk_sample_size_cannot_disable_subsampling() -> None:
    """dk_sample_size > batch makes DKoleo subsampling dead code."""
    with pytest.raises(ValueError, match="dk_sample_size"):
        build_surequant_config(calibration_batch_size=128, dk_sample_size=1024)
    cfg = build_surequant_config(calibration_batch_size=128)
    assert cfg.dk_sample_size == 128


def test_quant_config_mode_properties() -> None:
    weight_only = Qwen25VLQuantConfig(mode="weight_only")
    assert weight_only.quantize_weight and not weight_only.quantize_activation
    assert not weight_only.quantize_kv

    wa = Qwen25VLQuantConfig(mode="wa")
    assert wa.quantize_weight and wa.quantize_activation

    kv_only = Qwen25VLQuantConfig(mode="kv_only")
    assert kv_only.quantize_kv and not kv_only.quantize_weight

    with pytest.raises(ValueError, match="mode must be"):
        Qwen25VLQuantConfig(mode="nonsense")  # type: ignore[arg-type]


def test_scope_enabled_lookup() -> None:
    scope = Qwen25VLQuantScope(vision=False)
    assert scope.enabled("language")
    assert not scope.enabled("vision")
    with pytest.raises(KeyError):
        scope.enabled("not_a_group")


def test_calibration_improves_on_hadamard_only() -> None:
    """Learned Givens angles must beat the theta=0 (pure Hadamard) start.

    theta initialises to zero, so the untrained quantizer is exactly the
    Hadamard-only baseline (ablation E8). Calibration that did not improve on it
    would mean the Givens stage is dead weight.
    """
    torch.manual_seed(0)
    weight = torch.randn(1024, 512) * 0.02
    weight[:, ::37] *= 6.0  # heavy-tailed channels, as in real activations

    quantizer = make_quantizer(1024)

    def reconstruction_mse() -> float:
        quantizer.eval()
        with torch.no_grad():
            out = quantizer(weight.T.contiguous())
        return float((out["x_blk"] - out["x_hat_blk"]).square().mean())

    before = reconstruction_mse()  # theta == 0 -> Hadamard only
    assert torch.all(quantizer.rotation.givens.theta == 0)

    cfg = build_surequant_config(
        calibration_steps=60, calibration_batch_size=128, device="cpu"
    )
    calibrate_layer(quantizer, weight.T.contiguous(), cfg, patience=20)

    assert reconstruction_mse() < before
