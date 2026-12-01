"""Stage 1 for the low-bit formats (int8, mxfp8, mxfp4, nvfp4) in two modes, saved to runs/checkpoint.

Mode is chosen by --quantize-activation:

  off (default)  weight-only W8A16 (int8, mxfp8) or W4A16 (mxfp4, nvfp4). Same calibration as stage1_calibrate.py
                 (grid, per-layer selection, Hadamard + Givens rotation along the output dimension). Artifact
                 layout sure_lowbit_v1 -> pipeline/runs/checkpoint/<arch>_<fmt>_<scope>/lowbit.pt
  on             W8A8 (int8, mxfp8) or W4A4 (mxfp4, nvfp4). The W4A4 v2 search (component/lowbit_k128_calibrate.py):
                 one shared rotation along the input dimension for activations and weights, output-error fit, clip
                 grids. Artifact layout k128_lowbit_v2 -> pipeline/runs/checkpoint/<arch>_<fmt>_<mode>_<scope>/
                 k128_lowbit.pt. Its argument defaults are the W4A4 v2 defaults (stage1_w4a4_v2_calibrate.py).

Scopes:
  language  only the language-model linears
  all       vision blocks + mm_proj (merger) + language model
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parent
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

import torch  # noqa: E402

import stage1_calibrate  # noqa: E402  (reuses its argument grid defaults and calibration settings)
from component.calibrate import ACTIVATION_CLIP_GRID, CalibrationSettings  # noqa: E402
from component.data import load_parquet_images, selected_linear_names  # noqa: E402
from component.lowbit_act import activation_mode  # noqa: E402
from component.lowbit_calibrate import FORMATS, run_lowbit_calibration  # noqa: E402
from component.lowbit_inference import LOWBIT_FILE  # noqa: E402
from component.lowbit_k128 import ARTIFACT_FILE, mode_name  # noqa: E402
from component.lowbit_k128_calibrate import run_k128_calibration  # noqa: E402
from component.model_spec import resolve_spec  # noqa: E402
from component.paths import RUNS_DIR  # noqa: E402

CHECKPOINT_DIR = RUNS_DIR / "checkpoint"
SCOPES = {
    "language": dict(quantize_vision=False, quantize_mm_proj=False, quantize_language=True),
    "all": dict(quantize_vision=True, quantize_mm_proj=True, quantize_language=True),
}
# Argument defaults of stage1_w4a4_v2_calibrate.py, applied when --quantize-activation is given.
W4A4_V2_DEFAULTS = dict(
    calibration_steps=[200],
    calibration_lr=[0.005],
    clip_ratio_grid=[0.9],
    lambda_rec_grid=[10.0],
    lambda_dk_grid=[0.8],
    lambda_bal_grid=[0.0],
    lambda_range_grid=[0.01],
    activation_clip_grid=list(ACTIVATION_CLIP_GRID),
)


def build_parser(argv: list[str] | None = None):
    argv = sys.argv[1:] if argv is None else argv
    parser = stage1_calibrate.build_parser()
    parser.description = __doc__
    parser.set_defaults(quantize_activation=False)
    if "--quantize-activation" in argv:
        parser.set_defaults(**W4A4_V2_DEFAULTS)
    parser.add_argument("--fmt", choices=sorted(FORMATS), required=True)
    parser.add_argument("--scope", choices=sorted(SCOPES), required=True)
    parser.add_argument(
        "--layer-limit",
        type=int,
        default=None,
        help="--quantize-activation only: calibrate the first N linears (smoke runs)",
    )
    # --output-dir is inherited from stage1_calibrate (default None -> see main()).
    return parser


def _grid(args) -> dict:
    return {
        "calibration_steps": args.calibration_steps,
        "calibration_lr": args.calibration_lr,
        "clip_ratio": args.clip_ratio_grid,
        "lambda_rec": args.lambda_rec_grid,
        "lambda_dk": args.lambda_dk_grid,
        "lambda_bal": args.lambda_bal_grid,
        "lambda_range": args.lambda_range_grid,
    }


def _settings(args, spec, scope: dict, quantize_activation: bool) -> CalibrationSettings:
    return CalibrationSettings(
        grid=_grid(args),
        device=args.device,
        num_bits=FORMATS[args.fmt][0],
        calibration_samples=args.calibration_samples,
        max_vectors_per_layer=args.max_vectors_per_layer,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        selection=args.selection,
        prompt=args.prompt,
        calibration_batch_size=args.calibration_batch_size,
        dk_sample_size=args.dk_sample_size,
        quantize_weight=True,
        quantize_activation=quantize_activation,
        activation_clip_grid=args.activation_clip_grid,
        arch=spec.arch,
        **scope,
    )


def _load(args, spec, settings):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.checkpoint)
    model = spec.model_class().from_pretrained(args.checkpoint, torch_dtype=torch.float16, device_map=args.device)
    spec.pad_model(model)
    selected = selected_linear_names(
        model,
        block_size=settings.block_size,
        quantize_vision=settings.quantize_vision,
        quantize_mm_proj=settings.quantize_mm_proj,
        quantize_language=settings.quantize_language,
        spec=spec,
    )
    print(f"Selected {len(selected)} linears", flush=True)
    return model, processor, selected


def _images(args, spec):
    images = [
        spec.prepare_image(image)
        for image in load_parquet_images(args.calib_parquet, args.image_column, args.calibration_samples)
    ]
    print(f"Loaded {len(images)} calibration images from {args.calib_parquet}", flush=True)
    return images


def run_weight_only(args, spec, scope: dict) -> None:
    """W8A16 / W4A16: the stage1_calibrate search with the low-bit element quantizer (sure_lowbit_v1)."""
    if args.layer_limit is not None:
        raise SystemExit("--layer-limit is only supported with --quantize-activation")
    settings = _settings(args, spec, scope, quantize_activation=False)
    output_dir = Path(args.output_dir or CHECKPOINT_DIR / f"{spec.output_prefix}_{args.fmt}_{args.scope}")
    print(f"weight-only {activation_mode(args.fmt, False)}: arch {spec.arch}, fmt {args.fmt}, scope {args.scope}, "
          f"output {output_dir}", flush=True)

    start = time.time()
    model, processor, selected = _load(args, spec, settings)
    if args.scope == "all" and len(selected) != spec.expected_layers:
        raise RuntimeError(f"{spec.arch}: selected {len(selected)} linears, expected {spec.expected_layers}")
    images = _images(args, spec)

    artifact, report = run_lowbit_calibration(model, processor, images, settings, args.fmt)
    artifact["quant"]["quantize_activation"] = False
    artifact["quant"]["act_fmt"] = None
    artifact["quant"]["mode"] = activation_mode(args.fmt, False)
    summary = report["summary"]
    print(f"Layers: {summary['layers']}  mean weight MSE selected={summary['mean_weight_mse_selected']:.6g}  "
          f"global={summary['mean_weight_mse_global_trial']:.6g}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    torch.save(artifact, output_dir / LOWBIT_FILE)
    (output_dir / "calibration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {artifact['quant']['mode']} {args.fmt} {args.scope} artifact to {output_dir} "
          f"(elapsed {time.time() - start:.1f}s)", flush=True)


def run_activation(args, spec, scope: dict) -> None:
    """W8A8 / W4A4: the W4A4 v2 search with the element quantizer (k128_lowbit_v2)."""
    settings = _settings(args, spec, scope, quantize_activation=True)
    mode = mode_name(args.fmt)
    output_dir = Path(args.output_dir or CHECKPOINT_DIR / f"{spec.output_prefix}_{args.fmt}_{mode}_{args.scope}")
    print(f"{mode}: arch {spec.arch}, fmt {args.fmt}, scope {args.scope}, output {output_dir}", flush=True)

    start = time.time()
    model, processor, selected = _load(args, spec, settings)
    if args.scope == "all" and args.layer_limit is None and len(selected) != spec.expected_layers:
        raise RuntimeError(f"{spec.arch}: selected {len(selected)} linears, expected {spec.expected_layers}")
    images = _images(args, spec)

    artifact, report = run_k128_calibration(
        model, processor, images, settings, args.fmt, layer_limit=args.layer_limit
    )
    s = report["summary"]
    print(f"Layers: {s['layers']}  mean output rel MSE {s['mean_output_rel_mse']:.6g}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    torch.save(artifact, output_dir / ARTIFACT_FILE)
    (output_dir / "calibration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {mode} {args.fmt} {args.scope} artifact to {output_dir} (elapsed {time.time() - start:.1f}s)",
          flush=True)


def main() -> None:
    args = build_parser().parse_args()
    if not args.quantize_weight:
        raise SystemExit("--no-quantize-weight is not supported")
    spec = resolve_spec(args.arch, args.checkpoint)
    scope = SCOPES[args.scope]
    if args.quantize_activation:
        run_activation(args, spec, scope)
    else:
        run_weight_only(args, spec, scope)


if __name__ == "__main__":
    main()
