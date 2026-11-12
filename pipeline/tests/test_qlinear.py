import pytest
import torch

from ops.block_ops import blockify

from component.calibrate import CalibrationSettings, LayerSearch, _export_layer
from component.grid import Trial
from component.int4 import unpack_signed_int4
from component.qlinear import SureQlinear
from component.rotation import make_quantizer, weight_int4_codes

IN, OUT = 256, 384
ACT_CLIP = 0.9
WEIGHT_CLIP = 0.9


def _spec(clip):
    return {
        "block_size": 128,
        "num_bits": 4,
        "clip_ratio": clip,
        "scale_granularity": "per_vector_block",
        "order": "hadamard_givens",
        "rotation_strategy": "rotation",
    }


def _quantizer(dim, clip, seed):
    torch.manual_seed(seed)
    quantizer = make_quantizer(dim, _spec(clip))
    with torch.no_grad():
        quantizer.rotation.givens.theta.normal_(0.0, 0.5)
    return quantizer.eval()


def _trial(clip):
    return Trial(0, 3, 1e-3, clip, 1.0, 0.8, 0.0, 0.01)


def _layer():
    torch.manual_seed(0)
    weight = torch.randn(OUT, IN) * 0.02
    bias = torch.randn(OUT) * 0.01
    act_q = _quantizer(IN, ACT_CLIP, seed=1)
    weight_q = _quantizer(OUT, WEIGHT_CLIP, seed=2)
    return weight, bias, act_q, weight_q


def _export(weight, act_q, weight_q, device):
    search = LayerSearch(name="layer", in_features=IN, out_features=OUT)
    settings = CalibrationSettings(grid={}, device=device)
    return _export_layer(
        search,
        weight,
        settings,
        _trial(ACT_CLIP),
        act_q.state_dict(),
        _trial(WEIGHT_CLIP),
        weight_q.state_dict(),
    )


def test_codes_reproduce_rotated_fake_quant_with_clipping():
    weight, _, _, weight_q = _layer()
    codes, scale = weight_int4_codes(weight_q, weight)
    assert codes.dtype == torch.int8 and codes.shape == (IN, OUT)
    assert scale.shape == (IN, OUT // 128)
    assert int(codes.min()) >= -8 and int(codes.max()) <= 7

    z = weight_q.rotation(blockify(weight.T.contiguous(), 128))
    z_hat, _ = weight_q.quantizer(z)
    dequant = codes.float() * scale.repeat_interleave(128, dim=1)
    assert torch.allclose(dequant, z_hat.reshape(IN, OUT), atol=1e-6)


def test_export_layer_packs_codes_and_rotation_params():
    weight, _, act_q, weight_q = _layer()
    state = _export(weight, act_q, weight_q, "cpu")
    codes, scale = weight_int4_codes(weight_q, weight)

    assert state["packed_weight"].dtype == torch.uint8
    assert state["packed_weight"].shape == (IN, OUT // 2)
    assert torch.equal(unpack_signed_int4(state["packed_weight"]).to(torch.int8), codes)
    assert torch.equal(state["weight_scale"], scale)
    assert state["out_signs"].shape == (OUT // 128, 128)
    assert state["out_theta"].shape == (OUT // 128, 448)
    assert state["act"]["spec"]["clip_ratio"] == ACT_CLIP


@torch.no_grad()
def _repo_reference(x, weight, bias, act_q, weight_q):
    x2 = x.reshape(-1, IN).float()
    a = act_q(x2)["x_hat"]
    w_hat_t = weight_q(weight.float().T.contiguous())["x_hat"]
    y = a @ w_hat_t + bias.float()
    return y.reshape(*x.shape[:-1], OUT)


@pytest.mark.parametrize("leading", [(1, 1), (1, 4), (2, 5)])
def test_w4a16_linear_matches_repo_fake_quant_reference(gpu, leading):
    weight, bias, act_q, weight_q = _layer()
    state = _export(weight, act_q, weight_q, gpu)
    layer = SureQlinear(state, bias, device=gpu)

    torch.manual_seed(3)
    x = torch.randn(*leading, IN, dtype=torch.float16)
    expected = _repo_reference(x, weight, bias, act_q, weight_q)

    got = layer(x.to(gpu))
    assert got.shape == (*leading, OUT) and got.dtype == torch.float16
    error = float((got.float().cpu() - expected).norm() / expected.norm())
    assert error < 2e-2, error
