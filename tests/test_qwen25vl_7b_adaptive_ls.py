"""P-AdaptiveLS uses the P rotation and chooses both weight and input scales per layer."""

import pytest
import torch
from torch import nn

from explore_learn import fakequant, rot
from qwen25vl_quant import adaptive_ls as ref
from qwen25vl_quant.calibration_7b import joint_config
from qwen25vl_quant.compare_paired_seeds import expected_selection


def test_adaptive_parent():
    labels = torch.tensor([0, 0, 1, 1])
    assert joint_config("P-AdaptiveLS", labels, "language") == joint_config("P", labels, "language")


def test_balanced_error_and_both_scale_decisions():
    target = torch.ones(4, 1)
    pred = torch.tensor([[1.0], [1.0], [1.0], [3.0]])
    assert ref.balanced_error(pred, target, torch.tensor([0, 0, 0, 1])).item() == 2
    assert ref.balanced_error(pred, target, torch.zeros(4, dtype=torch.long)).item() == 1
    torch.manual_seed(47)
    x, w = torch.randn(4, 256), torch.randn(9, 256)
    labels = torch.tensor([0, 0, 1, 1])
    for mode in ("absmax", "grid_ls"):
        y = fakequant.fq(x, mode) @ fakequant.fq(w, mode).T
        assert ref.select_scale(x, w, y, labels, 0.01)[0] == mode
    assert ref.select_scale(x, w * 0, w.new_zeros(4, 9), labels, 0.01)[0] == "absmax"


def test_budget_ranks_by_relative_improvement_and_excludes_ineligible_layers():
    stats = {
        "one": {"selected": "grid_ls", "p_error": 10.0, "grid_error": 9.0},
        "two": {"selected": "grid_ls", "p_error": 1.0, "grid_error": 0.8},
        "three": {"selected": "grid_ls", "p_error": 2.0, "grid_error": 1.4},
        "four": {"selected": "absmax", "p_error": 0.0, "grid_error": 0.0},
    }
    state = {key: {} for key in stats}
    assert expected_selection(stats) == {"two", "three"}
    assert ref.apply_scale_budget(state, stats, 0.5) == 2
    for name, layer in state.items():
        mode = "grid_ls" if name in {"two", "three"} else "absmax"
        assert layer["weight_scale"] == layer["activation_scale"] == stats[name]["selected"] == mode
    with pytest.raises(ValueError):
        ref.apply_scale_budget({}, stats, 0.5)


def test_grid_ls_and_absmax_are_both_installed():
    torch.manual_seed(34)
    model = nn.ModuleList([nn.Linear(128, 6, bias=False).half() for _ in range(2)])
    targets = dict(model.named_children())
    signs, theta = rot.make_signs(1), torch.zeros(1, 7, 64)
    state = {name: dict(signs=signs, theta=theta) for name in targets}
    trace = {
        name: dict(selected="grid_ls", p_error=1.0, grid_error=score)
        for name, score in (("0", 0.5), ("1", 0.9))
    }
    ref.apply_scale_budget(state, trace, 0.5)
    rows = torch.randn(4, 128).half()
    original = [m.weight.detach().float() for m in model]
    assert fakequant.apply_rotations(model, state, "cpu", targets) == 2
    for i, mode in enumerate(("grid_ls", "absmax")):
        qw = fakequant.fq(rot.rotate(original[i], signs, theta), mode).half()
        qx = fakequant.fq(rot.rotate(rows.float(), signs, theta), mode).half()
        torch.testing.assert_close(model[i].weight, qw)
        torch.testing.assert_close(model[i](rows), torch.nn.functional.linear(qx, qw))


def test_grid_ls_finite_and_never_worse_than_absmax():
    torch.manual_seed(13)
    x = torch.randn(5, 3, 128)
    x[0] = 0
    x[1, 1, 2] = -24
    base = rot.fake_quant_int4(x)
    grid = rot.fake_quant_int4(x, "grid_ls")
    assert grid.isfinite().all()
    assert ((grid - x).square().sum(-1) <= (base - x).square().sum(-1) + 1e-5).all()
    assert (grid - x).norm() < (base - x).norm()
