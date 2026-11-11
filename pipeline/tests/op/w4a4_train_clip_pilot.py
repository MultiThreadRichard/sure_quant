"""Pilot for the asymmetric rotation-fit weight clip (CUDA_VISIBLE_DEVICES=3).

Runs search_layer on an evenly spaced subset of linear layers for each training weight clip and
reports the exported output relative MSE. Uses the same calibration settings and sampling as
stage1_w4a4_v2_calibrate.py, so the 0.85 column should reproduce calibration_report.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import AutoProcessor, LlavaForConditionalGeneration  # noqa: E402

from component.calibrate import ACTIVATION_CLIP_GRID, CalibrationSettings  # noqa: E402
from component.data import (collect_linear_inputs_uniform, load_parquet_images, make_prompt,  # noqa: E402
                            selected_linear_names, split_train_validation)
from component.grid import expand_grid  # noqa: E402
from component.paths import DEFAULT_CALIBRATION_PARQUET, DEFAULT_CHECKPOINT  # noqa: E402
from component.w4a4_calibrate import WEIGHT_CLIP_GRID, search_layer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--train-clips", type=lambda s: [float(v) for v in s.split(",")],
                        default=[0.85, 0.9, 0.95])
    parser.add_argument("--report", default=str(ROOT / "runs" / "llava_w4a4_v2_asym_01" / "calibration_report.json"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    settings = CalibrationSettings(
        grid={
            "calibration_steps": [200],
            "calibration_lr": [0.005],
            "clip_ratio": [0.9],
            "lambda_rec": [10.0],
            "lambda_dk": [0.8],
            "lambda_bal": [0.0],
            "lambda_range": [0.01],
        },
        device="cuda",
        calibration_samples=128,
        max_vectors_per_layer=1024,
        validation_fraction=0.2,
        seed=42,
        prompt="Please describe this image.",
        calibration_batch_size=128,
        dk_sample_size=1024,
        activation_clip_grid=list(ACTIVATION_CLIP_GRID),
    )
    trials = expand_grid(settings.grid)

    processor = AutoProcessor.from_pretrained(DEFAULT_CHECKPOINT)
    model = LlavaForConditionalGeneration.from_pretrained(
        DEFAULT_CHECKPOINT, torch_dtype=torch.float16, device_map="cuda"
    )
    images = load_parquet_images(DEFAULT_CALIBRATION_PARQUET, "image", settings.calibration_samples)
    names = selected_linear_names(
        model, block_size=settings.block_size, quantize_vision=True, quantize_mm_proj=True,
        quantize_language=True,
    )
    picked = sorted({int(i) for i in np.linspace(0, len(names) - 1, args.layers).round()})
    picked_names = [names[i] for i in picked]
    print(f"{len(names)} layers; pilot on {len(picked)}: {picked_names}", flush=True)

    activations = collect_linear_inputs_uniform(
        model, processor, images, prompt=make_prompt(processor, settings.prompt),
        layer_names=picked_names, max_vectors_per_layer=settings.max_vectors_per_layer, seed=settings.seed,
    )

    report = json.loads(Path(args.report).read_text())["layers"]
    rows = []
    for index in picked:
        name = names[index]
        linear = model.get_submodule(name)
        act_train, act_val = split_train_validation(
            activations.pop(name), settings.validation_fraction, settings.seed + index
        )
        row = {"index": index, "name": name, "by_train_clip": {}}
        for clip in args.train_clips:
            start = time.time()
            choice = search_layer(index, linear.weight, act_train, act_val, trials, settings, WEIGHT_CLIP_GRID,
                                  objective="output", train_weight_clip=clip, weight_quant="asym")
            row["by_train_clip"][str(clip)] = {
                "output_rel_mse": choice.output_rel_mse,
                "weight_clip": choice.weight_clip,
                "act_clip": choice.fit.trial.clip_ratio,
                "seconds": time.time() - start,
            }
            print(f"{name} train {clip}: rel mse {choice.output_rel_mse:.5g} "
                  f"weight clip {choice.weight_clip:g} act clip {choice.fit.trial.clip_ratio:g} "
                  f"({time.time() - start:.0f}s)", flush=True)
        if str(0.85) in row["by_train_clip"] and name in report:
            row["stored_0.85_rel_mse"] = report[name]["output_rel_mse"]
        rows.append(row)
        torch.cuda.empty_cache()

    clips = [str(c) for c in args.train_clips]
    summary = {c: float(np.mean([r["by_train_clip"][c]["output_rel_mse"] for r in rows])) for c in clips}
    print("mean output rel mse by train clip:", {c: f"{v:.5g}" for c, v in summary.items()}, flush=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else ROOT / "runs" / "dev" / "w4a4_v2" / "calibrate" / f"train_clip_pilot_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"train_clips": clips, "summary": summary, "layers": rows}, indent=2))
    print(f"json {out}", flush=True)


if __name__ == "__main__":
    main()
