"""CLI entry point for quantizing Qwen2.5-VL.

Design reference: docs/qwen2_5_vl_7b_quant_design.md section 5.10.

Weight-only (the default and the deployment path) needs no calibration images::

    python -m qwen25vl_quant.run_quant \\
      --model Qwen/Qwen2.5-VL-7B-Instruct \\
      --output outputs/qwen25vl_7b_w4a16 \\
      --mode weight_only

W4A4 simulation does::

    python -m qwen25vl_quant.run_quant --mode wa \\
      --calibration-data data/qwen25vl_calib.jsonl ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .calibration import calibrate_qwen25vl
from .config import (
    Qwen25VLQuantConfig,
    Qwen25VLQuantScope,
    build_surequant_config,
    describe_model_dimensions,
)
from .invariants import assert_vision_mlp_pads_zero
from .modeling import find_vision_root, prepare_qwen25vl_for_quantization
from .persistence import build_manifest, save_quantized_artifacts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calibrate and save a SureQuant-quantized Qwen2.5-VL model."
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--output", required=True, help="Artifact output directory")
    parser.add_argument(
        "--mode",
        choices=("weight_only", "wa", "kv_only", "weight_kv"),
        default="weight_only",
    )
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--num-bits", type=int, default=4)
    parser.add_argument("--clip-ratio", type=float, default=0.9)
    parser.add_argument(
        "--calibration-data",
        help="JSONL manifest; required for --mode wa (weight-only is data-free)",
    )
    parser.add_argument("--max-vectors-per-layer", type=int, default=512)
    parser.add_argument("--calibration-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--calibration-lr", type=float, default=0.005)
    parser.add_argument("--dk-loss-type", choices=("legacy", "crest", "grid_crest", "grid_crest_ls", "projected_qgr"), default="legacy")
    parser.add_argument("--patience", type=int, default=20, help="Early-stop patience")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--device-map",
        default=None,
        help="Passed to from_pretrained; needs accelerate. Omit for a plain load.",
    )
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
        help="Base model dtype; calibration always runs in float32 (issue I4)",
    )
    parser.add_argument(
        "--quantize-vision", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--quantize-language", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--quantize-merger", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--quantize-lm-head", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--pad-vision-intermediate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pad 3420 -> 3456 so the vision MLP satisfies the 128-block rule",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)

    dtypes = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }

    from transformers import Qwen2_5_VLForConditionalGeneration

    print(f"Loading {args.model} ...")
    load_kwargs = {"dtype": dtypes[args.dtype]}
    if args.device_map:
        # device_map needs accelerate; fall back to a plain load plus .to().
        load_kwargs["device_map"] = args.device_map
    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model, **load_kwargs
        )
    except ValueError as exc:
        if "accelerate" not in str(exc):
            raise
        print("accelerate unavailable; loading without device_map and moving manually")
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model, dtype=dtypes[args.dtype]
        ).to(args.device)
    model = model.eval()

    dimensions = describe_model_dimensions(model)
    print("Resolved model dimensions:")
    print(json.dumps(dimensions, indent=2, default=str))

    surequant = build_surequant_config(
        block_size=args.block_size,
        num_bits=args.num_bits,
        clip_ratio=args.clip_ratio,
        calibration_steps=args.calibration_steps,
        calibration_lr=args.calibration_lr,
        dk_loss_type=args.dk_loss_type,
        calibration_batch_size=args.batch_size,
        device=args.device,
    )
    scope = Qwen25VLQuantScope(
        language=args.quantize_language,
        vision=args.quantize_vision,
        merger=args.quantize_merger,
        lm_head=args.quantize_lm_head,
        pad_vision_intermediate=args.pad_vision_intermediate,
    )
    config = Qwen25VLQuantConfig(surequant=surequant, scope=scope, mode=args.mode)

    report = prepare_qwen25vl_for_quantization(
        model,
        scope,
        surequant,
        quantize_weight=config.quantize_weight,
        quantize_activation=config.quantize_activation,
        # kv_only touches no Linear, so skip wrapping entirely rather than
        # installing transparent bypass wrappers.
        wrap_linears=config.quantize_weight or config.quantize_activation,
    )
    print(
        f"Wrapped {len(report.targets)} Linear layers "
        f"({report.counts_by_group()}); padded {report.padded_blocks} vision blocks; "
        f"{len(report.skipped)} skipped"
    )
    for skipped in report.skipped:
        print(f"  skip {skipped.name}: {skipped.reason}")

    activations = None
    if config.quantize_activation:
        if not args.calibration_data:
            raise SystemExit(
                "--mode wa requires --calibration-data; only weight-only is data-free"
            )
        from .data import collect_qwen25vl_calibration, load_calibration_manifest
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(args.model)
        samples = load_calibration_manifest(args.calibration_data)
        activations = collect_qwen25vl_calibration(
            model,
            processor,
            samples,
            max_vectors_per_layer=args.max_vectors_per_layer,
            seed=args.seed,
            target_names={t.name for t in report.targets},
        )

    records = calibrate_qwen25vl(
        model,
        surequant,
        targets=report.targets,
        activations=activations,
        patience=args.patience,
    )

    if scope.vision and scope.pad_vision_intermediate:
        assert_vision_mlp_pads_zero(find_vision_root(model).blocks)
        print("Vision-MLP pad invariant holds.")

    manifest = build_manifest(
        model_name=args.model,
        mode=args.mode,
        cfg=surequant,
        report=report,
        records=records,
        padded=scope.pad_vision_intermediate,
    )
    output = save_quantized_artifacts(args.output, records=records, manifest=manifest)
    print(f"Wrote artifacts to {output}")

    mses = [r.weight_mse for r in records.values() if r.weight_mse is not None]
    if mses:
        print(f"Mean weight MSE over {len(mses)} layers: {sum(mses) / len(mses):.6e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
