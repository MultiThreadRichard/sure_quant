"""Server-only integration check. Requires explicit opt-in and local model/data paths."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from qwen25vl_quant.w4a4_protocol import COUNTS_7B, METHODS_7B


@pytest.mark.skipif(
    sys.platform != "linux" or os.getenv("RUN_QWEN7B_MMBENCH_SMOKE") != "1",
    reason="Requires explicit opt-in on a Linux CUDA server",
)
def test_real_7b_mmbench_circular_smoke(tmp_path):
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        ["bash", "qwen25vl_quant/run_7b_mmbench.sh", "smoke", "--all-rounds"],
        cwd=root,
        env={**os.environ, "PY": sys.executable, "OUTPUT": str(tmp_path)},
        check=True,
    )
    folder = tmp_path / "smoke/circular"
    report = json.loads((folder / "smoke_check.json").read_text())
    assert report["methods"] == list(METHODS_7B) and report["counts"] == COUNTS_7B
    assert report["protocol"]["circular_eval"] and 2 <= report["num_rounds"] <= 4
    assert min(report["protocol"]["rows"]["language"]) > 0
    for method in METHODS_7B:
        item = json.loads((folder / f"{method}.json").read_text())
        assert item["smoke"] and item["mmbench"]["num_questions"] == 1
        assert item["mmbench"]["num_unparsed_outputs"] < report["num_rounds"]
        assert item["calibration_sha256"] == report["protocol"]["calibration_sha256"]
