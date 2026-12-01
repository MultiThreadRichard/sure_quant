"""Stage 1 (K-direction W4A4 v2): grid-searched calibration and export for the integer W4A4 path (LLaVA or Qwen2.5-VL)."""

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
from component.calibrate import ACTIVATION_CLIP_GRID, CalibrationSettings  # noqa: E402
from component.data import load_parquet_images, selected_linear_names  # noqa: E402
from component.model_spec import ARCH_CHOICES, resolve_spec  # noqa: E402
from component.paths import DEFAULT_CALIBRATION_PARQUET, DEFAULT_CHECKPOINT, RUNS_DIR  # noqa: E402
from component.w4a4_calibrate import OBJECTIVES, TRAIN_WEIGHT_CLIP, WEIGHT_QUANTS, run_calibration_k  # noqa: E402
from component.lowbit_k128 import ARTIFACT_FILE, FORMAT_BITS, mode_name  # noqa: E402
from component.lowbit_k128_calibrate import run_k128_calibration  # noqa: E402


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
        help="defaults to runs/<arch>_w4a4_v2",
    )
    parser.add_argument("--selection", choices=("per_layer", "global"), default="per_layer")
    parser.add_argument("--calibration-steps", type=_int_grid, default=[200])
    parser.add_argument("--calibration-lr", type=_float_grid, default=[0.005])
    parser.add_argument("--clip-ratio-grid", type=_float_grid, default=[0.9])
    parser.add_argument(
        "--activation-clip-grid",
        type=_float_grid,
        default=list(ACTIVATION_CLIP_GRID),
        help="activation clip values; the best grid trial is re-fit at each value",
    )
    parser.add_argument("--lambda-rec-grid", type=_float_grid, default=[10.0])
    parser.add_argument("--lambda-dk-grid", type=_float_grid, default=[0.8])
    parser.add_argument("--lambda-bal-grid", type=_float_grid, default=[0.0])
    parser.add_argument("--lambda-range-grid", type=_float_grid, default=[0.01])
    parser.add_argument("--calibration-batch-size", type=int, default=128)
    parser.add_argument("--dk-sample-size", type=int, default=1024)
    parser.add_argument("--quantize-vision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--quantize-mm-proj", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--quantize-language", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--layer-limit", type=int, default=None, help="calibrate only the first N layers (smoke runs)")
    parser.add_argument("--rotation-objective", choices=OBJECTIVES, default="output",
                        help="output: fit theta to layer output Y=XW^T (lambda_rec weights the output MSE); "
                             "activation: fit theta to activation reconstruction (previous objective)")
    parser.add_argument("--train-weight-clip", type=float, default=TRAIN_WEIGHT_CLIP,
                        help="weight clip used inside the rotation fit; the exported weight clip is still searched")
    parser.add_argument(
        "--fmt",
        choices=("int4", *FORMAT_BITS),
        default="int4",
        help="int4: the existing integer W4A4 v2 artifact (unchanged). int8, mxfp8, mxfp4, nvfp4: the same "
             "W4A4 v2 search with that element quantizer, saved as k128_lowbit_v2 under runs/checkpoint.",
    )
    parser.add_argument("--weight-quant", choices=WEIGHT_QUANTS, default="sym",
                        help="sym: symmetric int4 weights; asym: int4 weights with a per-block zero point")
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
        activation_clip_grid=args.activation_clip_grid,
        arch=spec.arch,
    )
    if args.fmt == "int4":
        output_dir = args.output_dir or str(RUNS_DIR / f"{spec.output_prefix}_w4a4_v2")
    else:
        output_dir = args.output_dir or str(
            RUNS_DIR / "checkpoint" / f"{spec.output_prefix}_{args.fmt}_{mode_name(args.fmt)}"
        )
    print(f"arch: {spec.arch}, settings.mode: {settings.mode}, output_dir: {output_dir}", flush=True)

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

    if args.fmt != "int4":
        if args.weight_quant != "sym":
            raise SystemExit("the low-bit formats use symmetric weights only (weight_quant=sym)")
        artifact, report = run_k128_calibration(
            model, processor, images, settings, args.fmt, layer_limit=args.layer_limit
        )
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model.config.save_pretrained(out)
        processor.save_pretrained(out)
        torch.save(artifact, out / ARTIFACT_FILE)
        import json

        (out / "calibration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        s = report["summary"]
        print(f"Saved {args.fmt} {mode_name(args.fmt)} artifact to {out}: layers {s['layers']}, "
              f"mean output rel MSE {s['mean_output_rel_mse']:.6g}, elapsed {time.time() - start:.1f}s", flush=True)
        return

    artifact, report = run_calibration_k(
        model, processor, images, settings,
        layer_limit=args.layer_limit,
        rotation_objective=args.rotation_objective,
        train_weight_clip=args.train_weight_clip,
        weight_quant=args.weight_quant,
    )
    summary = report["summary"]
    lines = [
        f"Mode: {settings.mode}  layout: {artifact['quant']['layout']}  layers: {summary['layers']}  "
        f"weight rotation: {artifact['quant']['weight_rotation']}  weight quant: {args.weight_quant}",
        f"mean output rel MSE  {summary['mean_output_rel_mse']:.6g}  max {summary['max_output_rel_mse']:.6g}",
    ]
    print("\n".join(lines), flush=True)

    output = save_artifact(
        output_dir,
        model_config=model.config,
        processor=processor,
        artifact=artifact,
        report=report,
    )
    print(f"Saved W4A4 v2 artifact to {output} (elapsed {time.time() - start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
