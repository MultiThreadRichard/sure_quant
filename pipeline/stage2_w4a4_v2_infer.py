"""Stage 2 for the integer W4A4 artifact (layout k128_int4_v2): load it and answer prompts through the s8 kernels."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parent
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from component.data import load_image_files, make_prompt, model_input_device  # noqa: E402
from component.decode import generate_graphed_llava  # noqa: E402
from component.paths import DEFAULT_INFERENCE_IMAGES, RUNS_DIR  # noqa: E402
from component.w4a4_calibrate import load_w4a4_v2  # noqa: E402
from component.w4a4_int_inference import load_w4a4_int_llava  # noqa: E402


def generate_answers_graphed(model, processor, images, *, prompt: str, max_new_tokens: int) -> list[str]:
    device = model_input_device(model)
    prompt_text = make_prompt(processor, prompt)
    eos = processor.tokenizer.eos_token_id
    answers = []
    for image in images:
        inputs = processor(images=image, text=prompt_text, return_tensors="pt").to(device)
        inputs = {**inputs, "pixel_values": inputs["pixel_values"].to(model.dtype)}
        new_tokens = generate_graphed_llava(
            model, inputs, max_new_tokens=max_new_tokens, eos_token_id=eos, suppress_eos=False
        )
        text = processor.batch_decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True)[0]
        answers.append(text.strip())
    return answers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=str(RUNS_DIR / "llava_w4a4_v2"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--images", nargs="+", default=[str(p) for p in DEFAULT_INFERENCE_IMAGES])
    parser.add_argument("--prompt", default="Please describe this image.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--decode",
        choices=("graph", "generate"),
        default="generate",
        help="graph: static KV cache with CUDA-graph decode steps; generate: HF dynamic cache",
    )
    parser.add_argument("--output-json")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    artifact = load_w4a4_v2(args.model_dir)
    print(f"Artifact layout {artifact['quant']['layout']}, weight rotation {artifact['quant']['weight_rotation']}, "
          f"{len(artifact['layers'])} quantized linears", flush=True)

    start = time.time()
    model, processor = load_w4a4_int_llava(args.model_dir, device=args.device)
    print(f"Loaded w4a4_int model from {args.model_dir} in {time.time() - start:.1f}s", flush=True)

    images = load_image_files(args.images)
    start = time.time()
    if args.decode == "graph":
        answers = generate_answers_graphed(
            model, processor, images, prompt=args.prompt, max_new_tokens=args.max_new_tokens
        )
    else:
        from component.inference import generate_answers

        answers = generate_answers(
            model, processor, images, prompt=args.prompt, max_new_tokens=args.max_new_tokens
        )
    print(f"Generated {len(answers)} answers in {time.time() - start:.1f}s", flush=True)
    results = []
    for path, answer in zip(args.images, answers):
        print(f"\n===== {path} =====\nAssistant: {answer}", flush=True)
        results.append({"image": path, "assistant": answer})
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
