"""Stage 2: load a quantized artifact (LLaVA or Qwen2.5-VL, w4a4 or w4a16) and answer prompts through the opt2 SM120 kernels."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parent
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from component.data import load_image_files  # noqa: E402
from component.cuda_ext import warm_up  # noqa: E402
from component.inference import generate_answers, load_quantized_model, model_mode  # noqa: E402
from component.model_spec import ARCH_CHOICES, resolve_spec  # noqa: E402
from component.paths import (  # noqa: E402
    DEFAULT_INFERENCE_IMAGES,
    DEFAULT_INFERENCE_PROMPT,
    RUNS_DIR,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=str(RUNS_DIR / "llava_w4a16"))
    parser.add_argument(
        "--arch",
        choices=ARCH_CHOICES,
        default="auto",
        help="auto reads model_type from the model dir; an explicit value must match it",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--images", nargs="+", default=[str(p) for p in DEFAULT_INFERENCE_IMAGES])
    # parser.add_argument("--prompt", default=DEFAULT_INFERENCE_PROMPT)
    parser.add_argument("--prompt", default="Please describe this image.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--output-json")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    spec = resolve_spec(args.arch, args.model_dir)
    start = time.time()
    model, processor = load_quantized_model(args.model_dir, device=args.device)
    print(
        f"Loaded {spec.arch} {model_mode(model)} model from {args.model_dir} in {time.time() - start:.1f}s",
        flush=True,
    )
    print(model)

    start = time.time()
    warm_up()
    print(f"Kernels ready in {time.time() - start:.1f}s", flush=True)

    images = [spec.prepare_image(image) for image in load_image_files(args.images)]
    start = time.time()
    answers = generate_answers(
        model, processor, images, prompt=args.prompt, max_new_tokens=args.max_new_tokens
    )
    print(f"Generated {len(answers)} answers in {time.time() - start:.1f}s")
    results = []
    for path, answer in zip(args.images, answers):
        print(f"\n===== {path} =====\nAssistant: {answer}")
        results.append({"image": path, "assistant": answer})
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
