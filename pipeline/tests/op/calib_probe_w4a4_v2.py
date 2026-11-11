"""Probe W4A4 v2 calibration choices on a few layers: sampling scheme, sample size, and optimiser steps.

Each config is fit on calibration images (test-00000) and scored on held-out eval images (test-00001),
so the held-out column shows whether a setting generalises rather than only fitting its own validation split.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

import torch  # noqa: E402
from transformers import AutoProcessor, LlavaForConditionalGeneration  # noqa: E402

from component.calibrate import ACTIVATION_CLIP_GRID, CalibrationSettings  # noqa: E402
from component.data import load_parquet_images, make_prompt, model_input_device, split_train_validation  # noqa: E402
from component.grid import expand_grid  # noqa: E402
from component.paths import DEFAULT_CALIBRATION_PARQUET, DEFAULT_CHECKPOINT, DEFAULT_PROMPT, RUNS_DIR  # noqa: E402
from component.w4a4_calibrate import WEIGHT_CLIP_GRID, _output_rel_mse, search_layer  # noqa: E402

DEFAULT_EVAL_PARQUET = Path.home() / "workspace" / "data" / "flickr30k" / "data" / "test-00001-of-00009.parquet"
LAYERS = (
    "language_model.model.layers.0.self_attn.v_proj",
    "language_model.model.layers.10.mlp.down_proj",
    "vision_tower.vision_model.encoder.layers.3.self_attn.v_proj",
)
DEFAULT_GRID = {
    "calibration_steps": [200], "calibration_lr": [0.001, 0.005], "clip_ratio": [0.9],
    "lambda_rec": [1.0, 2.0], "lambda_dk": [0.8, 1.2, 1.5], "lambda_bal": [0.0, 0.1], "lambda_range": [0.01],
}
NARROW_GRID = {
    "calibration_steps": [200], "calibration_lr": [0.005], "clip_ratio": [0.9],
    "lambda_rec": [2.0], "lambda_dk": [0.8], "lambda_bal": [0.0], "lambda_range": [0.01],
}
LONG_GRID = {**NARROW_GRID, "calibration_steps": [800]}
CONFIGS = (
    ("A_buffer_1024_default", "buffer", 1024, DEFAULT_GRID),
    ("B_uniform_1024_default", "uniform", 1024, DEFAULT_GRID),
    ("C_uniform_4096_default", "uniform", 4096, DEFAULT_GRID),
    ("D_uniform_1024_narrow_200", "uniform", 1024, NARROW_GRID),
    ("E_uniform_1024_narrow_800", "uniform", 1024, LONG_GRID),
)


def collect_per_image(model, processor, images, prompt: str, names) -> dict[str, list[torch.Tensor]]:
    store: dict[str, list[torch.Tensor]] = {name: [] for name in names}
    current: dict[str, torch.Tensor] = {}

    def make_hook(name: str):
        def hook(_module, inputs, _output):
            current[name] = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).half().cpu()

        return hook

    handles = [model.get_submodule(name).register_forward_hook(make_hook(name)) for name in names]
    device = model_input_device(model)
    try:
        with torch.inference_mode():
            for image in images:
                inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
                current.clear()
                model(**inputs)
                for name in names:
                    store[name].append(current[name])
    finally:
        for handle in handles:
            handle.remove()
    return store


def buffer_sample(per_image: list[torch.Tensor], max_vectors: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Same keep-policy as component.data.collect_linear_inputs, tracking the source image of each vector."""
    generator = torch.Generator().manual_seed(seed)
    values, owners = None, None
    for image_index, block in enumerate(per_image):
        new_owner = torch.full((len(block),), image_index, dtype=torch.long)
        if values is None:
            values, owners = block, new_owner
        else:
            values, owners = torch.cat((values, block), 0), torch.cat((owners, new_owner), 0)
        if len(values) > max_vectors:
            keep = torch.randperm(len(values), generator=generator)[:max_vectors]
            values, owners = values[keep], owners[keep]
    return values, owners


def uniform_sample(per_image: list[torch.Tensor], max_vectors: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.cat(per_image, 0)
    owners = torch.cat([torch.full((len(b),), i, dtype=torch.long) for i, b in enumerate(per_image)], 0)
    generator = torch.Generator().manual_seed(seed)
    keep = torch.randperm(len(values), generator=generator)[:max_vectors]
    return values[keep], owners[keep]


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
    parser.add_argument("--out-dir", default=str(RUNS_DIR / "dev"))
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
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

    weights = {name: model.get_submodule(name).weight.detach().float().to(args.device) for name in LAYERS}
    results = []
    for layer_index, name in enumerate(LAYERS):
        eval_x_all = torch.cat([b.float() for b in evald[name]], 0)
        g = torch.Generator().manual_seed(args.seed)
        eval_x = eval_x_all[torch.randperm(len(eval_x_all), generator=g)[: args.eval_vectors]].to(args.device)
        w = weights[name]
        y_eval = eval_x @ w.T
        energy_eval = float(y_eval.square().mean())

        for label, scheme, max_vectors, grid in CONFIGS:
            if scheme == "buffer":
                values, owners = buffer_sample(calib[name], max_vectors, args.seed + layer_index)
            else:
                values, owners = uniform_sample(calib[name], max_vectors, args.seed + layer_index)
            act_train, act_val = split_train_validation(values, 0.2, args.seed + layer_index)
            settings = CalibrationSettings(
                grid=grid, device=args.device, max_vectors_per_layer=max_vectors, seed=args.seed,
                prompt=DEFAULT_PROMPT, activation_clip_grid=list(ACTIVATION_CLIP_GRID),
            )
            trials = expand_grid(settings.grid)
            t0 = time.time()
            choice = search_layer(layer_index, model.get_submodule(name).weight, act_train, act_val,
                                  trials, settings, WEIGHT_CLIP_GRID)
            held_out = _output_rel_mse(eval_x, w, y_eval, energy_eval, choice.fit,
                                       choice.fit.trial.clip_ratio, choice.weight_clip)
            row = {
                "layer": name, "config": label, "sample_vectors": int(len(values)),
                "distinct_images": int(len(torch.unique(owners))), "trials": len(trials),
                "act_clip": choice.fit.trial.clip_ratio, "weight_clip": choice.weight_clip,
                "trial": choice.fit.trial.label, "val_rel_mse": choice.output_rel_mse,
                "held_out_rel_mse": held_out, "seconds": round(time.time() - t0, 1),
            }
            results.append(row)
            print(json.dumps(row), flush=True)

    out = out_dir / f"calib_probe_w4a4_v2_{stamp}.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
