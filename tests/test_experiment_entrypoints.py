"""Weight-free regression checks for shared objectives and experiment launchers."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from bench_eval.llava_common import derive_quant_label
from loss.total_loss import calibration_loss
from qwen25vl_quant import eval_w4a4
from qwen25vl_quant.w4a4_protocol import METHODS_7B, comparison_row

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def launcher_env(tmp_path):
    stub = tmp_path / "fake python"
    stub.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\nexit "${STUB_RC:-0}"\n')
    stub.chmod(0o755)
    return dict(os.environ, PY=str(stub), DEVICE="cuda:5", BACKGROUND="0", OUTPUT="out dir", STUB_RC="0")


@pytest.mark.parametrize(
    "script,scope",
    [
        ("test_llava_quant_calib_wa.sh", None),
        ("grid_search/grid_search_all_w4a16.sh", "--quantize-vision"),
        ("grid_search/grid_search_llm_w4a16.sh", "--no-quantize-vision"),
    ],
)
def test_llava_wrappers(tmp_path, launcher_env, script, scope):
    cmd = ["bash", ROOT / "llava_quant" / script, "--checkpoint", "model dir"]
    args = subprocess.check_output(cmd, cwd=tmp_path, env=launcher_env, text=True).splitlines()
    module = "grid_search.llava_quant_calib_wa_grid_search" if scope else "llava_quant_calib_wa"
    assert args[:2] == ["-m", "llava_quant." + module]
    assert args[-4:] == ["--output-dir", "out dir", "--checkpoint", "model dir"]
    if scope:
        assert scope in args and scope.replace("vision", "mm-proj") in args
        assert "--no-quantize-activation" in args


def test_explore_launchers(tmp_path, launcher_env):
    folder = tmp_path / "explore_learn"
    checkpoint = folder / "runs/P_all/rot.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    for script in ("run_calib.sh", "run_eval.sh"):
        shutil.copy(ROOT / "explore_learn" / script, folder)
    cmd = ["bash", folder / "run_calib.sh", "P", "--cal-images", "4"]
    subprocess.run(cmd, cwd=tmp_path, env=launcher_env, check=True)
    args = (folder / "logs/calib_P_all.log").read_text().splitlines()
    assert args == [
        "calibrate.py",
        "--variant",
        "P",
        "--name",
        "P_all",
        "--device",
        "cuda:5",
        "--cal-images",
        "4",
    ]

    cmd = ["bash", folder / "run_eval.sh", "P_all"]
    launcher_env["STUB_RC"] = "7"
    assert subprocess.run(cmd, cwd=tmp_path, env=launcher_env).returncode == 7
    args = (folder / "logs/lmms_P_all.log").read_text().splitlines()
    assert "--limit" not in args and f"rot={checkpoint},device=cuda:5,scope=all" in args


def test_comparison_protocol():
    script = (ROOT / "qwen25vl_quant/run_7b_w4a4.sh").read_text()
    assert f"for method in {' '.join(METHODS_7B)}; do" in script
    mme = dict(perception=10, cognition=5, total=15)
    baseline = comparison_row(dict(method="legacy", ppl=6, mme=mme), None)
    assert baseline["ppl_delta_vs_legacy"] == baseline["total_delta_vs_legacy"] == 0
    row = comparison_row(dict(method="P", ppl=5, mme=dict(mme, total=17)), baseline)
    assert row["ppl_delta_vs_legacy"] == -1 and row["total_delta_vs_legacy"] == 2


@pytest.mark.parametrize("on_hat", [False, True])
def test_shared_objective(on_hat):
    cfg = SimpleNamespace(lambda_rec=2, lambda_dk=3, lambda_bal=4, lambda_range=5, dk_on_z_hat=on_hat)
    z = torch.tensor([[[1.0, 2.0]], [[3.0, 2.0]]])
    out = dict(x_blk=z, x_hat_blk=z + 1, z=z, z_hat=z - 1)
    losses = calibration_loss(out, lambda payload: payload["dk_input"].mean(), cfg)
    log = losses.log(8, cfg)
    assert log["step"] == 8 and log["dk_on_z_hat"] is on_hat
    assert log["loss_dk"] == 2 - int(on_hat)
    assert log["loss"] == pytest.approx(2 + 3 * log["loss_dk"] + 4 * 0.25 + 5 * 1.5)


@pytest.mark.parametrize("enabled, expected", [(True, "w4a4"), (False, "w4a16")])
def test_checkpoint_label(tmp_path, enabled, expected):
    config = {"model_quantization": {"quantize_activation": enabled}}
    (tmp_path / "surequant_config.json").write_text(json.dumps(config))
    assert derive_quant_label(tmp_path) == expected


def test_ppl_saved_before_mme(tmp_path, monkeypatch):
    result = dict(method="P", ppl=5, max_pixels=100)
    summary = tmp_path / "P.json"

    def evaluate(model, processor, paths, output, pixels):
        assert json.loads(summary.read_text()) == result
        assert output == tmp_path / "P.jsonl" and pixels == 100
        return {"total": 20}

    monkeypatch.setattr(eval_w4a4, "evaluate_mme", evaluate)
    eval_w4a4.finish_evaluation(None, None, [], tmp_path, result)
    assert json.loads(summary.read_text())["mme"] == {"total": 20}
