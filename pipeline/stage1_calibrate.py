"""Stage 1: grid-searched SureQuant calibration of LLaVA-1.5 or Qwen2.5-VL and export of the W4A16 artifact."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parent
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

import torch  # noqa: E402

from component.artifact import save_artifact  # noqa: E402
from component.calibrate import ACTIVATION_CLIP_GRID, CalibrationSettings, run_calibration  # noqa: E402
from component.data import load_parquet_images, selected_linear_names  # noqa: E402
from component.model_spec import ARCH_CHOICES, resolve_spec  # noqa: E402
from component.paths import (  # noqa: E402
    DEFAULT_CALIBRATION_PARQUET,
    DEFAULT_CHECKPOINT,
    RUNS_DIR,
)


def _float_grid(value: str) -> list[float]:
    values = [float(item) for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("grid cannot be empty")
    return values


def _int_grid(value: str) -> list[int]:
    values = [int(item) for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("grid cannot be empty")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument(
        "--arch",
        choices=ARCH_CHOICES,
        default="auto",
        help="auto reads model_type from the checkpoint config.json",
    )
    parser.add_argument("--calib-parquet", default=str(DEFAULT_CALIBRATION_PARQUET))
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--calibration-samples", type=int, default=128)
    parser.add_argument("--max-vectors-per-layer", type=int, default=1024)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default="Please describe this image.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="defaults to runs/<arch>_w4a4 or runs/<arch>_w4a16 depending on --quantize-activation",
    )
    parser.add_argument("--selection", choices=("per_layer", "global"), default="per_layer")
    parser.add_argument("--calibration-steps", type=_int_grid, default=[200])
    parser.add_argument("--calibration-lr", type=_float_grid, default=[0.001, 0.005])
    parser.add_argument("--clip-ratio-grid", type=_float_grid, default=[0.9])
    parser.add_argument(
        "--activation-clip-grid",
        type=_float_grid,
        default=list(ACTIVATION_CLIP_GRID),
        help="activation-only clip values; the best grid trial is re-fit at each value",
    )
    parser.add_argument("--lambda-rec-grid", type=_float_grid, default=[1.0, 2.0])
    parser.add_argument("--lambda-dk-grid", type=_float_grid, default=[0.8, 1.2, 1.5])
    parser.add_argument("--lambda-bal-grid", type=_float_grid, default=[0.0, 0.1])
    parser.add_argument("--lambda-range-grid", type=_float_grid, default=[0.01])
    parser.add_argument("--calibration-batch-size", type=int, default=128)
    parser.add_argument("--dk-sample-size", type=int, default=1024)
    parser.add_argument("--quantize-vision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--quantize-mm-proj", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--quantize-language", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--quantize-weight",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="int4 weights are required by the artifact; --no-quantize-weight is rejected",
    )
    parser.add_argument(
        "--quantize-activation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="true: W4A4 (activations rotated and int4-quantized); false: W4A16",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    from transformers import AutoProcessor

    spec = resolve_spec(args.arch, args.checkpoint)
    settings = CalibrationSettings(
        grid={
            "calibration_steps": args.calibration_steps,
            "calibration_lr": args.calibration_lr,
            "clip_ratio": args.clip_ratio_grid,
            "lambda_rec": args.lambda_rec_grid,
            "lambda_dk": args.lambda_dk_grid,
            "lambda_bal": args.lambda_bal_grid,
            "lambda_range": args.lambda_range_grid,
        },
        device=args.device,
        calibration_samples=args.calibration_samples,
        max_vectors_per_layer=args.max_vectors_per_layer,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        selection=args.selection,
        prompt=args.prompt,
        calibration_batch_size=args.calibration_batch_size,
        dk_sample_size=args.dk_sample_size,
        quantize_vision=args.quantize_vision,
        quantize_mm_proj=args.quantize_mm_proj,
        quantize_language=args.quantize_language,
        quantize_weight=args.quantize_weight,
        quantize_activation=args.quantize_activation,
        activation_clip_grid=args.activation_clip_grid,
        arch=spec.arch,
    )
    output_dir = args.output_dir or str(RUNS_DIR / f"{spec.output_prefix}_{settings.mode}")
    print(f"arch: {spec.arch}, settings.mode: {settings.mode}, output_dir: {output_dir}")

    start = time.time()
    processor = AutoProcessor.from_pretrained(args.checkpoint)
    model = spec.model_class().from_pretrained(
        args.checkpoint, torch_dtype=torch.float16, device_map=args.device
    )
    spec.pad_model(model)
    if settings.quantize_vision and settings.quantize_mm_proj and settings.quantize_language:
        layer_count = len(
            selected_linear_names(
                model,
                block_size=settings.block_size,
                quantize_vision=True,
                quantize_mm_proj=True,
                quantize_language=True,
                spec=spec,
            )
        )
        if layer_count != spec.expected_layers:
            raise RuntimeError(f"{spec.arch}: selected {layer_count} linears, expected {spec.expected_layers}")
    images = [
        spec.prepare_image(image)
        for image in load_parquet_images(args.calib_parquet, args.image_column, args.calibration_samples)
    ]
    print(f"Loaded {len(images)} calibration images from {args.calib_parquet}", flush=True)

    artifact, report = run_calibration(model, processor, images, settings)
    summary = report["summary"]
    lines = [
        f"Mode: {settings.mode}  layers: {summary['layers']}  selection: {args.selection}  "
        f"weight global trial: {report['global_trial']}"
    ]
    if settings.quantize_activation:
        lines.append(f"mean activation MSE  selected={summary['mean_activation_mse_selected']:.6g}")
    lines.append(
        f"mean weight MSE      selected={summary['mean_weight_mse_selected']:.6g}  "
        f"global={summary['mean_weight_mse_global_trial']:.6g}"
    )
    print("\n".join(lines), flush=True)

    output = save_artifact(
        output_dir,
        model_config=model.config,
        processor=processor,
        artifact=artifact,
        report=report,
    )
    print(f"Saved {settings.mode.upper()} artifact to {output} (elapsed {time.time() - start:.1f}s)")


if __name__ == "__main__":
    main()
