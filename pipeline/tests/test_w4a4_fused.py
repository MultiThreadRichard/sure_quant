import pytest
import torch

from component.cuda_ext import act_rotate_quant, w4a16_gemv, w4a4_gemv
from component.rotation import kernel_rotation_params, make_quantizer


def _spec(clip):
    return {
        "block_size": 128,
        "num_bits": 4,
        "clip_ratio": clip,
        "scale_granularity": "per_vector_block",
        "order": "hadamard_givens",
        "rotation_strategy": "rotation",
    }


def _act_params(k, clip, device, seed):
    torch.manual_seed(seed)
    quantizer = make_quantizer(k, _spec(clip))
    with torch.no_grad():
        quantizer.rotation.givens.theta.normal_(0.0, 0.5)
        quantizer.rotation.hadamard.signs.copy_(torch.randint(0, 2, (k // 128, 128)).float() * 2 - 1)
    signs, theta = kernel_rotation_params(quantizer.eval().to(device))
    ang = torch.stack((theta.cos(), theta.sin()), dim=-1).contiguous()
    return signs.contiguous(), ang


@pytest.mark.parametrize(
    "k,n",
    [(384, 256), (4096, 4096), (4096, 11008), (11008, 4096)],
)
@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_w4a4_gemv_matches_act_then_gemv_bitwise(gpu, k, n, m):
    clip, qmax = 0.9, 7
    signs, ang = _act_params(k, clip, gpu, seed=11)
    torch.manual_seed(13)
    packed = torch.randint(0, 256, (k, n // 2), dtype=torch.uint8, device=gpu)
    scale = torch.rand(k, n // 128, device=gpu) * 0.05 + 1e-3
    x = (torch.randn(m, k) * 1.5).to(torch.float16).to(gpu)

    expected = w4a16_gemv(act_rotate_quant(x, signs, ang, clip, qmax), packed, scale)
    got = w4a4_gemv(x, signs, ang, packed, scale, clip, qmax)

    assert got.shape == (m, n) and got.dtype == torch.float16
    assert torch.equal(got, expected)
