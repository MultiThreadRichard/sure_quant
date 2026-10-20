"""Path setup: read-only reuse of repo core modules, all writes stay under pipeline/."""

from __future__ import annotations

import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
CUDA_SOURCE = REPO_ROOT / "cuda_op" / "opt2" / "w4a16_sm120_ops_opt2.cu"
ACT_CUDA_SOURCE = REPO_ROOT / "cuda_op" / "opt2" / "act_quant_sm120.cu"
W4A4_CUDA_SOURCE = REPO_ROOT / "cuda_op" / "opt2" / "w4a4_sm120_ops.cu"
RMSNORM_CUDA_SOURCE = REPO_ROOT / "cuda_op" / "opt2" / "rmsnorm_sm120.cu"
BUILD_DIR = PIPELINE_ROOT / "build"
RUNS_DIR = PIPELINE_ROOT / "runs"

HOME = Path.home()
DEFAULT_CHECKPOINT = HOME / "workspace" / "models" / "llava-1.5-7b-hf"
DEFAULT_CALIBRATION_PARQUET = (
    HOME / "workspace" / "data" / "flickr30k" / "data" / "test-00000-of-00009.parquet"
)
DEFAULT_INFERENCE_IMAGES = (
    HOME / "workspace" / "awq_learn" / "sample_img" / "sample1.jpg",
    HOME / "workspace" / "awq_learn" / "sample_img" / "sample2.jpg",
)
DEFAULT_PROMPT = "Please describe this image."
DEFAULT_INFERENCE_PROMPT = "Please describe the animal in this image\n"


def ensure_repo_on_path() -> None:
    sys.dont_write_bytecode = True
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


ensure_repo_on_path()
