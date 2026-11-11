"""W4A4 v2 asym calibration on a flickr30k + ShareGPT4V-COCO image mix (variants X1-X4).

Algorithm and hyperparameters are the stage1 defaults; only the calibration image list changes.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[2]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

import torch  # noqa: E402

from component.artifact import save_artifact  # noqa: E402
from component.calibrate import ACTIVATION_CLIP_GRID, CalibrationSettings  # noqa: E402
from component.data import load_image_files, load_parquet_images  # noqa: E402
from component.paths import DEFAULT_PROMPT, HOME, RUNS_DIR  # noqa: E402
from component.w4a4_calibrate import run_calibration_k  # noqa: E402
from stage1_w4a4_v2_calibrate import build_parser  # noqa: E402

# variant -> (flickr30k images taken from the first rows, ShareGPT4V COCO images sampled at random)
VARIANTS = {"X1": (64, 64), "X2": (32, 96), "X3": (96, 32), "X4": (0, 128)}

SHAREGPT_ROOT = HOME / "workspace" / "data" / "ShareGPT4V" / "data"
SHAREGPT_JSON = HOME / "workspace" / "data" / "ShareGPT4V" / "sharegpt4v_instruct_gpt4-vision_cap100k.json"
LOG_DIR = RUNS_DIR / "dev" / "w4a4_v2" / "calib_data"


def coco_image_paths(json_path: Path, seed: int, count: int) -> list[str]:
    entries = json.loads(json_path.read_text())
    unique = sorted({e["image"] for e in entries if e.get("image", "").startswith("coco/")})
    return random.Random(seed).sample(unique, count)


def build_images(variant: str, seed: int, parquet: str, column: str) -> tuple[list, dict]:
    flickr_count, coco_count = VARIANTS[variant]
    flickr = load_parquet_images(parquet, column, flickr_count)
    coco_rel = coco_image_paths(SHAREGPT_JSON, seed, coco_count)
    coco = load_image_files([SHAREGPT_ROOT / rel for rel in coco_rel])
    manifest = {
        "variant": variant,
        "seed": seed,
        "flickr30k_parquet": str(parquet),
        "flickr30k_rows": list(range(flickr_count)),
        "sharegpt4v_coco": coco_rel,
    }
    return flickr + coco, manifest


def main() -> None:
    own = argparse.ArgumentParser()
    own.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    own.add_argument("--dry-run", action="store_true", help="build the image mix and manifest, skip calibration")
    own_args = own.parse_args()

    output_dir = RUNS_DIR / f"llava_w4a4_v2_asym_{own_args.variant}"
    args = build_parser().parse_args(["--weight-quant", "asym", "--output-dir", str(output_dir)])

    images, manifest = build_images(own_args.variant, args.seed, args.calib_parquet, args.image_column)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest_path = LOG_DIR / f"calib_images_{own_args.variant}_{stamp}.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(f"Built {len(images)} calibration images for {own_args.variant} "
          f"({VARIANTS[own_args.variant][0]} flickr30k + {VARIANTS[own_args.variant][1]} COCO), "
          f"manifest: {manifest_path}", flush=True)
    if own_args.dry_run:
        return

    from transformers import AutoProcessor, LlavaForConditionalGeneration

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
        calibration_samples=len(images),
        max_vectors_per_layer=args.max_vectors_per_layer,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        selection=args.selection,
        prompt=DEFAULT_PROMPT,
        calibration_batch_size=args.calibration_batch_size,
        dk_sample_size=args.dk_sample_size,
        quantize_vision=args.quantize_vision,
        quantize_mm_proj=args.quantize_mm_proj,
        quantize_language=args.quantize_language,
        activation_clip_grid=args.activation_clip_grid,
    )
    print(f"settings.mode: {settings.mode}, output_dir: {output_dir}", flush=True)

    start = time.time()
    processor = AutoProcessor.from_pretrained(args.checkpoint)
    model = LlavaForConditionalGeneration.from_pretrained(
        args.checkpoint, torch_dtype=torch.float16, device_map=args.device
    )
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
