import pytest
import torch

from component.cuda_ext import act_rotate_quant
from component.rotation import kernel_rotation_params, make_quantizer

K = 384  # three 128-wide blocks, exercises the block loop


def _spec(clip):
    return {
        "block_size": 128,
        "num_bits": 4,
        "clip_ratio": clip,
        "scale_granularity": "per_vector_block",
        "order": "hadamard_givens",
        "rotation_strategy": "rotation",
    }


def _quantizer(clip, seed):
    torch.manual_seed(seed)
    quantizer = make_quantizer(K, _spec(clip))
    with torch.no_grad():
        quantizer.rotation.givens.theta.normal_(0.0, 0.5)
        quantizer.rotation.hadamard.signs.copy_(torch.randint(0, 2, (K // 128, 128)).float() * 2 - 1)
    return quantizer.eval()


@pytest.mark.parametrize("clip", [0.9, 1.0])
@pytest.mark.parametrize("m", [1, 4, 37, 600])
def test_act_rotate_quant_matches_sure_quantizer(gpu, clip, m):
    quantizer = _quantizer(clip, seed=5).to(gpu)
    signs, theta = kernel_rotation_params(quantizer)
    ang = torch.stack((theta.cos(), theta.sin()), dim=-1).contiguous()

    torch.manual_seed(7)
    x = (torch.randn(m, K) * 1.5).to(torch.float16).to(gpu)
    with torch.no_grad():
        expected = quantizer(x.float())["x_hat"]
    got = act_rotate_quant(x, signs, ang, clip, 7)

    assert got.shape == (m, K) and got.dtype == torch.float16
    error = float((got.float() - expected).norm() / expected.norm())
    assert error < 2e-3, error


def test_act_rotate_quant_zero_block_stays_zero(gpu):
    quantizer = _quantizer(0.9, seed=6).to(gpu)
    signs, theta = kernel_rotation_params(quantizer)
    ang = torch.stack((theta.cos(), theta.sin()), dim=-1).contiguous()
    x = torch.zeros(2, K, dtype=torch.float16, device=gpu)
    got = act_rotate_quant(x, signs, ang, 0.9, 7)
    assert torch.count_nonzero(got) == 0
