"""Kernel-level CUDA time of one decode step (eager static-cache path) for a W4A16 artifact."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from component.data import load_image_files, make_prompt  # noqa: E402
from component.decode import generate_graphed_llava  # noqa: E402
from component.inference import load_quantized_model  # noqa: E402
from component.paths import DEFAULT_INFERENCE_IMAGES, DEFAULT_INFERENCE_PROMPT  # noqa: E402


def kernel_table(model, inputs, n_tokens: int, eos: int) -> dict[str, tuple[float, int]]:
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        generate_graphed_llava(model, inputs, max_new_tokens=n_tokens, eos_token_id=eos, suppress_eos=True, use_graph=False)
        torch.cuda.synchronize()
    table: dict[str, tuple[float, int]] = {}
    for event in prof.key_averages():
        if event.device_type.name == "CUDA" and event.count:
            table[event.key] = (event.device_time_total, event.count)
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--w4a16-dir", default=str(PIPELINE_ROOT / "runs" / "smoke" / "w4a16"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fuse-shared-inputs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fuse-norms", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--top", type=int, default=25)
    args = parser.parse_args()

    model, processor = load_quantized_model(
        args.w4a16_dir,
        device=args.device,
        fuse_shared_inputs=args.fuse_shared_inputs,
        fuse_norms=args.fuse_norms,
    )
    image = load_image_files(DEFAULT_INFERENCE_IMAGES[:1])[0]
    inputs = processor(images=image, text=make_prompt(processor, DEFAULT_INFERENCE_PROMPT), return_tensors="pt").to(args.device)
    eos = processor.tokenizer.eos_token_id
    with torch.inference_mode():
        generate_graphed_llava(model, inputs, max_new_tokens=4, eos_token_id=eos, suppress_eos=True, use_graph=False)
        prefill = kernel_table(model, inputs, 1, eos)
        full = kernel_table(model, inputs, 33, eos)

    decode: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    for key, (time_us, count) in full.items():
        base_time, base_count = prefill.get(key, (0.0, 0))
        time_us -= base_time
        count -= base_count
        if count > 0 and time_us > 0:
            decode[key] = [time_us, count]
    steps = 32
    total = sum(t for t, _ in decode.values())
    kernels = sum(c for _, c in decode.values())
    print(f"decode GPU time per step: {total / steps / 1000:.3f} ms, kernels per step: {kernels / steps:.1f}")
    for key, (time_us, count) in sorted(decode.items(), key=lambda kv: -kv[1][0])[: args.top]:
        print(f"{time_us / steps:9.1f} us/step  {count / steps:6.1f} calls/step  {key[:110]}")


if __name__ == "__main__":
    main()
