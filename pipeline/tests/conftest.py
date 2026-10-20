from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

import component  # noqa: E402,F401  (puts the repo root on sys.path)


def _sm120_device() -> str | None:
    if not torch.cuda.is_available():
        return None
    candidates = [index for index in (3, 1) if index < torch.cuda.device_count()]
    candidates += [index for index in range(torch.cuda.device_count()) if index not in candidates]
    for index in candidates:
        if torch.cuda.get_device_capability(index) == (12, 0):
            return f"cuda:{index}"
    return None


@pytest.fixture(scope="session")
def gpu() -> str:
    device = _sm120_device()
    if device is None:
        pytest.skip("requires an sm_120 GPU")
    return device
