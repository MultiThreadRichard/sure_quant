"""Stage 2 for the low-bit artifacts: int8, mxfp8, mxfp4, nvfp4, in W*A16 and W*A* modes.

The artifact type is detected from the model directory written by stage1_lowbit.py:

  k128_lowbit.pt  (W8A8 / W4A4, layout k128_lowbit_v2): component/lowbit_k128.py. Each linear rotates its input,
                  fake-quantizes it, and multiplies by the dequantized rotated weight.
  lowbit.pt       (W8A16 / W4A16, layout sure_lowbit_v1): component/lowbit_inference.py. Each linear is a stock
                  fp16 nn.Linear with the dequantized weight.

Inference is PyTorch only (no CUDA kernel). stage2_w4a4_v2_infer.py and stage2_infer.py are not changed.
"""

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
from component.inference import generate_answers  # noqa: E402
from component.lowbit_inference import is_lowbit_dir, load_lowbit_artifact, load_lowbit_model  # noqa: E402
from component.lowbit_k128 import (  # noqa: E402
    LAYOUT as K128_LAYOUT,
    is_k128_lowbit_dir,
    load_k128_artifact,
    load_k128_lowbit_model,
)
from component.model_spec import ARCH_CHOICES, resolve_spec  # noqa: E402
from component.paths import DEFAULT_INFERENCE_IMAGES  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="runs/checkpoint/<...> written by stage1_lowbit.py")
    parser.add_argument(
        "--arch",
        choices=ARCH_CHOICES,
        default="auto",
        help="auto reads model_type from the model dir; an explicit value must match it",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--images", nargs="+", default=[str(p) for p in DEFAULT_INFERENCE_IMAGES])
    parser.add_argument("--prompt", default="Please describe this image.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--output-json")
    return parser


def load(model_dir: str, device: str):
    """Return (model, processor, description) for either artifact type."""
    if is_k128_lowbit_dir(model_dir):
        artifact = load_k128_artifact(model_dir)
        if artifact["quant"].get("layout") != K128_LAYOUT:
            raise SystemExit(f"{model_dir}: unexpected layout {artifact['quant'].get('layout')!r}")
        model, processor = load_k128_lowbit_model(model_dir, device=device)
        return model, processor, f"{artifact['quant']['mode']} {artifact['fmt']} (k128_lowbit_v2)", artifact
    if is_lowbit_dir(model_dir):
        artifact = load_lowbit_artifact(model_dir)
        if artifact["quant"].get("quantize_activation"):
            raise SystemExit(f"{model_dir}: activation-quantized sure_lowbit_v1 artifacts are not supported here; "
                             "re-run stage1_lowbit.py --quantize-activation")
        model, processor = load_lowbit_model(model_dir, device=device)
        return model, processor, f"{artifact['quant']['mode']} {artifact['fmt']} (sure_lowbit_v1)", artifact
    raise SystemExit(f"{model_dir}: no k128_lowbit.pt or lowbit.pt found (run stage1_lowbit.py first)")


def main() -> None:
    args = build_parser().parse_args()
    spec = resolve_spec(args.arch, args.model_dir)

    start = time.time()
    model, processor, description, artifact = load(args.model_dir, args.device)
    print(f"Loaded {description} from {args.model_dir} in {time.time() - start:.1f}s; "
          f"{len(artifact['layers'])} low-bit linears", flush=True)

    images = [spec.prepare_image(image) for image in load_image_files(args.images)]
    start = time.time()
    answers = generate_answers(model, processor, images, prompt=args.prompt, max_new_tokens=args.max_new_tokens)
    print(f"Generated {len(answers)} answers in {time.time() - start:.1f}s", flush=True)
    results = []
    for path, answer in zip(args.images, answers):
        print(f"\n===== {path} =====\nAssistant: {answer}", flush=True)
        results.append({"image": path, "assistant": answer})
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
