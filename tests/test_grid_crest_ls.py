import pytest
import torch

from qwen25vl_quant.eval_w4a4 import mme_scores, perplexity
from qwen25vl_quant.config import build_surequant_config
from qwen25vl_quant.modeling import build_quantizer
from qwen25vl_quant.calibration import encode_weight_record, bake_weight_from_record
from quant.fake_quant import BlockUniformQuantizer


@pytest.mark.parametrize('scope,axes', [('per_block', (0, 2)), ('per_vector_block', (2,))])
def test_grid_projection(scope, axes):
    torch.manual_seed(13)
    z = torch.randn(12, 4, 128)
    z[:, 0] = 0
    z[1, 1, 4] = -49
    quant = BlockUniformQuantizer(4, scale_granularity=scope, clip_ratio=.9)
    base = quant(z)[0]
    quant.refine_steps = 2
    quant.search_grid = True
    out, scale = quant(z)
    assert torch.isfinite(out).all() and scale.min() > 0
    assert ((out-z).square().sum(axes) <= (base-z).square().sum(axes)+1e-5).all()
    assert (out-z).norm() < (base-z).norm()


def test_grid_record_roundtrip():
    cfg = build_surequant_config(device='cpu', dk_loss_type='grid_crest_ls')
    q = build_quantizer(256, cfg, block_size=128)
    layer = torch.nn.Linear(128, 256)
    expected = q(layer.weight.T)['x_hat'].T
    record = encode_weight_record(q, layer)
    bake_weight_from_record(q, layer, record)
    torch.testing.assert_close(layer.weight, expected)
    assert record.codes.max() <= 7 and record.codes.min() >= -8


def test_mme_complete_pairs():
    rows = [dict(category='count', question_id=i//2, answer=a, prediction=p)
            for i, (a, p) in enumerate(zip(['yes','no']*2, ['Yes.', 'No', 'yes', 'other']))]
    assert mme_scores(rows)['perception'] == 125
    with pytest.raises(ValueError):
        mme_scores(rows[:-1])


def test_ppl_short_last_window():
    from types import SimpleNamespace
    model = SimpleNamespace(device='cpu', model=lambda **kw: SimpleNamespace(
        last_hidden_state=torch.zeros(1, kw['input_ids'].numel(), 8)), lm_head=lambda x:x)
    result = perplexity(model, torch.arange(7), context=4)
    assert result['tokens'] == 5 and result['ppl'] == pytest.approx(8)


def test_dense_rotation_matches_active_angles():
    from qwen25vl_quant.eval_w4a4 import FrozenRotation
    q = build_quantizer(256, build_surequant_config(device='cpu'), block_size=128)
    with torch.no_grad():
        q.rotation.givens.theta.normal_()
        x = torch.randn(12, 2, 128)
        frozen = FrozenRotation(q)
        torch.testing.assert_close(frozen(x), q.rotation(x), atol=3e-6, rtol=1e-5)
        torch.testing.assert_close(frozen.inverse(frozen(x)), x, atol=3e-6, rtol=1e-5)
