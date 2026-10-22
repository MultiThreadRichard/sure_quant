"""Save and load the quantized LLaVA artifact directory (w4a4 or w4a16)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

REPORT_NAME = "calibration_report.json"
FORMAT = "sure_v1"
LEGACY_FORMATS = frozenset({"llava_w4a16"})
VERSION = 1


def artifact_name(mode: str) -> str:
    return f"llava_{mode}.pt"


def _artifact_path(model_dir: str | Path) -> Path:
    matches = sorted(Path(model_dir).glob("llava_w4a*.pt"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one llava_w4a*.pt in {model_dir}, found {len(matches)}")
    return matches[0]


def save_artifact(
    output_dir: str | Path,
    *,
    model_config: Any,
    processor: Any,
    artifact: dict[str, Any],
    report: dict[str, Any],
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_config.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    torch.save(artifact, output_dir / artifact_name(artifact["quant"]["mode"]))
    (output_dir / REPORT_NAME).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return output_dir


def load_artifact(model_dir: str | Path) -> dict[str, Any]:
    artifact = torch.load(_artifact_path(model_dir), map_location="cpu", weights_only=True)
    if artifact.get("format") not in {FORMAT, *LEGACY_FORMATS} or artifact.get("version") != VERSION:
        raise ValueError(f"Unsupported artifact: format={artifact.get('format')} version={artifact.get('version')}")
    return artifact
