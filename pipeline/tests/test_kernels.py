import pytest
import torch

from component.cuda_ext import GEMV_MAX_ROWS, inverse_rotate, w4a16_gemm, w4a16_gemv, w4a16_matmul
from component.int4 import pack_signed_int4
from component.rotation import kernel_rotation_params, make_quantizer


def _reference_gemm(a, codes, scale):
    dequant = codes.float() * scale.repeat_interleave(128, dim=1)
    return a.float() @ dequant


def _relative_error(actual, expected):
    expected = expected.detach().float()
    return float((actual.detach().float() - expected).norm() / expected.norm())


@pytest.mark.parametrize("m", [1, 3, 4, 5, 8, 33])
def test_gemv_and_gemm_match_dequant_reference(gpu, m):
    torch.manual_seed(0)
    k, n = 512, 1024
    a = torch.randn(m, k, device=gpu, dtype=torch.float16)
    codes = torch.randint(-8, 8, (k, n), device=gpu, dtype=torch.int8)
    scale = torch.rand(k, n // 128, device=gpu, dtype=torch.float32) * 0.1 + 0.01
    packed = pack_signed_int4(codes)
    expected = _reference_gemm(a, codes, scale)

    got = w4a16_matmul(a, packed, scale)
    assert got.shape == (m, n) and got.dtype == torch.float16
    assert _relative_error(got, expected) < 1e-2

    if m <= GEMV_MAX_ROWS:
        assert _relative_error(w4a16_gemv(a, packed, scale), expected) < 1e-2
    assert _relative_error(w4a16_gemm(a, packed, scale), expected) < 1e-2


def test_inverse_rotate_matches_repo_rotation_inverse(gpu):
    torch.manual_seed(1)
    n = 256
    quantizer = make_quantizer(
        n,
        {
            "block_size": 128,
            "num_bits": 4,
            "clip_ratio": 1.0,
            "scale_granularity": "per_vector_block",
            "order": "hadamard_givens",
            "rotation_strategy": "rotation",
        },
    )
    with torch.no_grad():
        quantizer.rotation.givens.theta.normal_(0.0, 0.5)
    quantizer.to(gpu).eval()
    signs, theta = kernel_rotation_params(quantizer)

    z = torch.randn(5, n, device=gpu, dtype=torch.float16)
    expected = quantizer.rotation.inverse(z.float().reshape(5, n // 128, 128)).reshape(5, n)
    got = inverse_rotate(z, signs, theta)
    assert got.dtype == torch.float16
    assert _relative_error(got, expected) < 2e-3

    bias = torch.randn(n, device=gpu, dtype=torch.float16)
    fused = inverse_rotate(z, signs, theta, bias)
    assert _relative_error(fused, expected + bias.float()) < 2e-3


@pytest.mark.parametrize("hidden", [256, 4096])
@pytest.mark.parametrize("rows", [1, 5, 600])
def test_rmsnorm_matches_hf_llama_rmsnorm(gpu, hidden, rows):
    from transformers.models.llama.modeling_llama import LlamaRMSNorm

    from component.fused_ops import fuse_rmsnorm

    torch.manual_seed(2)
    norm = LlamaRMSNorm(hidden, eps=1e-5).to(gpu, torch.float16)
    with torch.no_grad():
        norm.weight.copy_(torch.rand(hidden, device=gpu, dtype=torch.float16) + 0.5)
    x = torch.randn(1, rows, hidden, device=gpu, dtype=torch.float16) * 3
    with torch.inference_mode():
        expected = norm(x)
        holder = torch.nn.Sequential(norm)
        assert fuse_rmsnorm(holder) == 1
        got = norm(x)
    assert got.shape == expected.shape and got.dtype == torch.float16
    assert _relative_error(got, expected) < 2e-3
