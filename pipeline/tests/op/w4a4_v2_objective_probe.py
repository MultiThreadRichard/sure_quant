"""Layer-level held-out probe for the W4A4 v2 rotation objective (analysis only, writes no artifact).

Every config is calibrated on uniformly sampled vectors from test-00000 and scored with RTN weights and activations on
held-out vectors from test-00001, the same protocol as calib_probe_w4a4_v2.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
for path in (PIPELINE_ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch  # noqa: E402
from transformers import AutoProcessor, LlavaForConditionalGeneration  # noqa: E402

from calib_probe_w4a4_v2 import DEFAULT_EVAL_PARQUET, DEFAULT_GRID, LAYERS, collect_per_image, uniform_sample  # noqa: E402
from component.calibrate import ACTIVATION_CLIP_GRID, CalibrationSettings  # noqa: E402
from component.data import load_parquet_images, make_prompt, split_train_validation  # noqa: E402
from component.grid import expand_grid  # noqa: E402
from component.paths import DEFAULT_CALIBRATION_PARQUET, DEFAULT_CHECKPOINT, DEFAULT_PROMPT, RUNS_DIR  # noqa: E402
from component.w4a4_calibrate import TRAIN_WEIGHT_CLIP, WEIGHT_CLIP_GRID, _output_rel_mse, search_layer  # noqa: E402


def grid(**overrides) -> dict:
    return {**DEFAULT_GRID, **overrides}


CONFIGS = (
    ("activation_default", "activation", DEFAULT_GRID),
    ("output_lr005_l1", "output", grid(calibration_lr=[0.005], lambda_rec=[1.0], lambda_dk=[0.8],
                                       lambda_bal=[0.0])),
    ("output_lr005_l10", "output", grid(calibration_lr=[0.005], lambda_rec=[10.0], lambda_dk=[0.8],
                                        lambda_bal=[0.0])),
    ("output_lr005_l100", "output", grid(calibration_lr=[0.005], lambda_rec=[100.0], lambda_dk=[0.8],
                                         lambda_bal=[0.0])),
    ("output_lr001_l10", "output", grid(calibration_lr=[0.001], lambda_rec=[10.0], lambda_dk=[0.8],
                                        lambda_bal=[0.0])),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--calib-parquet", default=str(DEFAULT_CALIBRATION_PARQUET))
    parser.add_argument("--eval-parquet", default=str(DEFAULT_EVAL_PARQUET))
    parser.add_argument("--calibration-samples", type=int, default=128)
    parser.add_argument("--eval-samples", type=int, default=32)
    parser.add_argument("--eval-vectors", type=int, default=4096)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--configs", nargs="*", default=None, help="subset of config labels")
    parser.add_argument("--out-dir", default=str(RUNS_DIR / "dev" / "w4a4_v2"))
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = [c for c in CONFIGS if args.configs is None or c[0] in args.configs]

    processor = AutoProcessor.from_pretrained(args.checkpoint)
    model = LlavaForConditionalGeneration.from_pretrained(
        args.checkpoint, torch_dtype=torch.float16, device_map=args.device
    ).eval()
    prompt = make_prompt(processor, DEFAULT_PROMPT)
    calib_images = load_parquet_images(args.calib_parquet, "image", args.calibration_samples)
    eval_images = load_parquet_images(args.eval_parquet, "image", args.eval_samples)

    start = time.time()
    calib = collect_per_image(model, processor, calib_images, prompt, LAYERS)
    evald = collect_per_image(model, processor, eval_images, prompt, LAYERS)
    print(f"collected activations in {time.time() - start:.1f}s", flush=True)

    results = []
    for layer_index, name in enumerate(LAYERS):
        w = model.get_submodule(name).weight.detach().float().to(args.device)
        eval_all = torch.cat([b.float() for b in evald[name]], 0)
        g = torch.Generator().manual_seed(args.seed)
        eval_x = eval_all[torch.randperm(len(eval_all), generator=g)[: args.eval_vectors]].to(args.device)
        y_eval = eval_x @ w.T
        energy_eval = float(y_eval.square().mean())

        for label, objective, grid_values in selected:
            values, _ = uniform_sample(calib[name], 1024, args.seed + layer_index)
            act_train, act_val = split_train_validation(values, 0.2, args.seed + layer_index)
            settings = CalibrationSettings(
                grid=grid_values, device=args.device, max_vectors_per_layer=1024, seed=args.seed,
                prompt=DEFAULT_PROMPT, activation_clip_grid=list(ACTIVATION_CLIP_GRID),
            )
            trials = expand_grid(settings.grid)
            t0 = time.time()
            choice = search_layer(layer_index, model.get_submodule(name).weight, act_train, act_val,
                                  trials, settings, WEIGHT_CLIP_GRID,
                                  objective=objective, train_weight_clip=TRAIN_WEIGHT_CLIP)
            held_out = _output_rel_mse(eval_x, w, y_eval, energy_eval, choice.fit,
                                       choice.fit.trial.clip_ratio, choice.weight_clip)
            row = {
                "layer": name, "config": label, "objective": objective, "trials": len(trials),
                "act_clip": choice.fit.trial.clip_ratio, "weight_clip": choice.weight_clip,
                "trial": choice.fit.trial.label, "val_rel_mse": choice.output_rel_mse,
                "held_out_rel_mse": held_out, "seconds": round(time.time() - t0, 1),
            }
            results.append(row)
            print(json.dumps(row), flush=True)

    out = out_dir / f"objective_probe_{stamp}.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
