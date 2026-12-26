import pytest
import torch

from loss.dkoleo import GridCrestLoss
from model.sure_quantizer import SureQuantizer
from qwen25vl_quant.config import build_surequant_config
from qwen25vl_quant.calibration import calibrate_layer


@pytest.mark.parametrize("granularity", ["per_block", "per_vector_block"])
def test_grid_gradient(granularity):
    torch.manual_seed(18)
    q = SureQuantizer(32, 16, 4, scale_granularity=granularity, clip_ratio=.9)
    out = q(torch.randn(12, 32))
    expected = (out["z"] - out["z_hat"]).square().mean() / out["z"].square().mean()
    torch.testing.assert_close(GridCrestLoss(crest_weight=0)(out), expected)
    GridCrestLoss()(out).backward()
    grad = q.rotation.givens.theta.grad
    assert torch.isfinite(grad).all() and grad.norm() > 0


def test_zero_group_and_independent_scales():
    z = torch.tensor([[[0., 0.]], [[1., 2.]], [[3., 1.]]], requires_grad=True)

    def compute(x):
        return GridCrestLoss()(dict(z=x, z_hat=x, scale=x.abs().amax(-1).clamp_min(1e-8) / 6))

    value = compute(z)
    torch.testing.assert_close(value, compute(z * torch.tensor([1., 2., 7.])[:, None, None]))
    value.backward()
    assert torch.isfinite(z.grad).all()


def test_restore_scored_angles():
    torch.manual_seed(41)
    x = torch.randn(16, 128)
    q = SureQuantizer(128, 128, 4, scale_granularity="per_vector_block")
    cfg = build_surequant_config(device="cpu", calibration_steps=4,
                                 calibration_lr=1., dk_loss_type="grid_crest")
    logs, _ = calibrate_layer(q, x, cfg)
    out = q(x)
    assert float((out["x_blk"] - out["x_hat_blk"]).square().mean().detach()) <= min(
        entry["loss_rec"] for entry in logs) + 1e-8
