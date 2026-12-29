"""Paired seed protocol and opt-in server smoke test."""

import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

from qwen25vl_quant import compare_paired_seeds as paired
from qwen25vl_quant import eval_mmbench
from qwen25vl_quant.calibration_7b import calibrate, select_rows


def test_cli_and_row_sampling():
    argv = ["P", "--question-file", "dev.tsv", "--output", "out", "--all-rounds"]
    assert eval_mmbench.parse_args(argv).row_seed == 0
    c = calibrate
    ids = [
        c.IM_START,
        1,
        2,
        *([c.IMAGE_PAD] * 12),
        c.VISION_END,
        20,
        21,
        c.IM_END,
        c.IM_START,
        3,
        4,
        22,
        23,
        c.IM_END,
    ]
    plans = []
    for seed in (0, 1, 2):
        args = eval_mmbench.parse_args(argv + ["--row-seed", str(seed)])
        plan = select_rows([ids] * 5, 12, args.row_seed)
        assert plan == select_rows([ids] * 5, 12, seed)
        assert plan not in plans
        plans.append(plan)
    assert c.rot.SIGN_SEED == 42
    with pytest.raises(SystemExit):
        eval_mmbench.parse_args(argv + ["--row-seed", "-1"])


def test_row_fingerprint_must_match_within_pairs_and_change_between_seeds():
    assert paired.paired_digest({"b"}, ["a"]) == "b"
    for digests in ({"a", "b"}, {"a"}, set()):
        with pytest.raises(ValueError):
            paired.paired_digest(digests, ["a"])


def test_paired_statistics():
    rows = [{"P": {"accuracy": 0.8}, "P-AdaptiveLS": {"accuracy": x}} for x in (0.79, 0.81, 0.83)]
    out = paired.summarize(rows, [{"a", "b"}, {"b", "c"}, {"a", "b"}])
    assert out["wins"] == 2
    assert out["mean_delta_pp"] == pytest.approx(1)
    assert out["sd_delta_pp"] == pytest.approx(2)
    assert out["paired_t_ci95_pp"] == pytest.approx([-3.9683, 5.9683], abs=0.001)
    assert out["jaccard"]["0-1"] == pytest.approx(1 / 3)
    assert out["jaccard"]["0-2"] == 1
    with pytest.raises(ValueError):
        paired.summarize(rows[:2], [])


def test_seed_protocol_validation():
    item = dict.fromkeys(paired.PROTOCOL_KEYS, "same")
    item.update(
        method="P",
        seed=0,
        smoke=False,
        benchmark="MMBench-dev",
        counts=paired.COUNTS_7B,
        circular_eval=True,
        steps=25,
        cal_images=128,
        capacity=128,
    )
    base = paired.validate(item, "P", 0, False, "same")
    new = {**item, "seed": 1, "sign_seed": 42, "calibration_sha256": "different"}
    assert paired.validate(new, "P", 1, False, "same") == base
    for key, value in [
        ("sign_seed", 1),
        ("seed", 0),
        ("steps", 1),
        ("smoke", True),
        ("question_sha256", "different"),
        ("circular_eval", False),
        ("counts", {}),
    ]:
        with pytest.raises(ValueError):
            paired.validate({**new, key: value}, "P", 1, False, "same")


@pytest.mark.skipif(
    sys.platform != "linux" or os.getenv("RUN_PAIRED_SMOKE") != "1",
    reason="Requires explicit opt-in with a Linux CUDA server",
)
def test_real_paired_smoke():
    repo = Path(__file__).resolve().parents[1]
    day = os.environ.get("RUN_DATE", date.today().isoformat())
    cmd = ["bash", "qwen25vl_quant/run_7b_mmbench_paired.sh", "smoke"]
    if os.getenv("VERIFY_PAIRED_SMOKE_ONLY") == "1":
        cmd.append("compare")
    subprocess.run(cmd, cwd=repo, env={**os.environ, "PY": sys.executable, "RUN_DATE": day}, check=True)
    folder = repo / os.getenv("LOG_ROOT", "logs") / f"P-AdaptiveLS_{day}/paired/smoke/circular"
    data = json.loads((folder / "smoke_check.json").read_text())
    assert data["smoke"] and "statistics" not in data and data["protocol"]["circular_eval"]
    assert [p["seed"] for p in data["pairs"]] == [0, 1, 2]
    assert len({p["calibration_sha256"] for p in data["pairs"]}) == 3
    for pair in data["pairs"]:
        assert 0 < pair["grid_ls_count"] <= 179
        for m in paired.METHODS:
            row = pair[m]
            assert row["num_questions"] == 1 and 2 <= row["num_rounds"] <= 4
            assert row["num_unparsed_outputs"] < row["num_rounds"]


@pytest.mark.parametrize("reuse", [False, True])
def test_paired_launcher_with_stub(tmp_path, reuse):
    repo = Path(__file__).resolve().parents[1]
    stub = tmp_path / "fake python"
    stub.write_text('#!/bin/sh\necho "$@" >> "$CALLS"\n')
    uname = tmp_path / "uname"
    uname.write_text("#!/bin/sh\necho Linux\n")
    for path in (stub, uname):
        path.chmod(0o755)
    calls = tmp_path / "calls"
    env = dict(
        os.environ,
        PY=str(stub),
        RUN_DATE="2026-01-01",
        CALLS=str(calls),
        LOG_ROOT=str(tmp_path),
        GPU_IDS="0",
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        MODEL_DIR="m",
        FLICKR_DIR="data",
        MMBENCH_TSV="q",
        P_ZERO="p0" if reuse else "",
        ADAPTIVE_ZERO="a0" if reuse else "",
    )
    cmd = ["bash", repo / "qwen25vl_quant/run_7b_mmbench_paired.sh", "smoke"]
    subprocess.run(cmd, cwd=tmp_path, env=env, check=True)
    lines = calls.read_text().splitlines()
    runs = [line.split() for line in lines if "quant.eval_mmbench " in line]
    assert [(row[3], int(row[row.index("--row-seed") + 1])) for row in runs] == [
        (method, seed) for seed in range(int(reuse), 3) for method in paired.METHODS
    ]
    assert all("--all-rounds" in row and "--smoke" in row for row in runs)
    assert "--zero-only" in lines[0 if reuse else 2] and "--zero-only" not in lines[-1]
