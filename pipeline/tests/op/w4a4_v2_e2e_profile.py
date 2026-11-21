"""End-to-end LLaVA timing for the integer W4A4 artifact: prefill, per-token decode, peak memory, kernel profile.

Decode time per token is (T(N tokens) - T(1 token)) / (N - 1) with greedy generation on the first DEFAULT_INFERENCE
image. The profiler difference between the N-token and 1-token runs gives kernel launches and CUDA time per decode
token. Run with CUDA_VISIBLE_DEVICES=3.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from component.data import load_image_files, make_prompt, model_input_device  # noqa: E402
from component.decode import generate_graphed_llava  # noqa: E402
from component.paths import DEFAULT_CHECKPOINT, DEFAULT_INFERENCE_IMAGES, RUNS_DIR  # noqa: E402


def load(variant: str, model_dir: str):
    if variant == "w4a4_int":
        from component.w4a4_int_inference import load_w4a4_int_model

        return load_w4a4_int_model(model_dir, device="cuda")
    from transformers import AutoProcessor, LlavaForConditionalGeneration

    processor = AutoProcessor.from_pretrained(str(DEFAULT_CHECKPOINT))
    model = LlavaForConditionalGeneration.from_pretrained(
        str(DEFAULT_CHECKPOINT), torch_dtype=torch.float16, device_map="cuda"
    ).eval()
    return model, processor


def decode_fn(model, inputs, decode: str, eos: int):
    if decode == "generate":
        def run(n_new: int) -> torch.Tensor:
            return model.generate(**inputs, max_new_tokens=n_new, min_new_tokens=n_new, do_sample=False)
        return run

    def run(n_new: int) -> torch.Tensor:
        return generate_graphed_llava(model, inputs, max_new_tokens=n_new, eos_token_id=eos, suppress_eos=True)
    return run


def timed_generate(run, n_new: int) -> float:
    torch.cuda.synchronize()
    start = time.perf_counter()
    run(n_new)
    torch.cuda.synchronize()
    return time.perf_counter() - start


def profiled(run, n_new: int) -> dict:
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        run(n_new)
        torch.cuda.synchronize()
    kernels = {}
    for evt in prof.key_averages():
        if evt.device_type == torch.autograd.DeviceType.CUDA:
            kernels[evt.key] = {"count": evt.count, "cuda_us": evt.device_time_total}
    return kernels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("w4a4_int", "fp16"), default="w4a4_int")
    parser.add_argument("--model-dir", default=str(RUNS_DIR / "llava_w4a4_v2_asym_02"))
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--decode", choices=("generate", "graph"), default="generate")
    parser.add_argument("--out-dir", default=str(RUNS_DIR / "dev" / "w4a4_v2" / "probe"))
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.cuda.reset_peak_memory_stats()
    model, processor = load(args.variant, args.model_dir)
    torch.cuda.synchronize()
    weights_bytes = torch.cuda.memory_allocated()
    print(f"[{args.variant}] weights resident {weights_bytes / 2**20:.1f} MiB", flush=True)

    image = load_image_files(DEFAULT_INFERENCE_IMAGES[:1])[0]
    prompt = make_prompt(processor, "Please describe this image.")
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(model_input_device(model))
    prompt_len = inputs["input_ids"].shape[1]

    eos = processor.tokenizer.eos_token_id
    if args.decode == "graph":
        inputs = {**inputs, "pixel_values": inputs["pixel_values"].to(model.dtype)}
    run = decode_fn(model, inputs, args.decode, eos)
    ids = run(args.new_tokens)
    ids_check = None
    if args.decode == "graph":
        ref = decode_fn(model, inputs, "generate", eos)(args.new_tokens)
        ids_check = {"graph_tokens": ids[0].tolist(), "generate_tokens": ref[0, -args.new_tokens:].tolist()}

    for _ in range(2):
        timed_generate(run, 8)

    t1 = [timed_generate(run, 1) for _ in range(args.reps)]
    tn = [timed_generate(run, args.new_tokens) for _ in range(args.reps)]
    prefill_ms = statistics.median(t1) * 1e3
    decode_ms = (statistics.median(tn) - statistics.median(t1)) / (args.new_tokens - 1) * 1e3

    torch.cuda.reset_peak_memory_stats()
    timed_generate(run, args.new_tokens)
    peak_bytes = torch.cuda.max_memory_allocated()

    k1 = profiled(run, 1)
    kn = profiled(run, args.new_tokens)
    steps = args.new_tokens - 1
    launches_per_token = (sum(v["count"] for v in kn.values()) - sum(v["count"] for v in k1.values())) / steps
    cuda_ms_per_token = (sum(v["cuda_us"] for v in kn.values()) - sum(v["cuda_us"] for v in k1.values())) / steps / 1e3
    top = sorted(
        ((k, (v["cuda_us"] - k1.get(k, {"cuda_us": 0.0})["cuda_us"]) / steps,
          (v["count"] - k1.get(k, {"count": 0})["count"]) / steps) for k, v in kn.items()),
        key=lambda item: -item[1],
    )[:12]

    result = {
        "variant": args.variant,
        "decode": args.decode,
        "tokens_check": ids_check,
        "model_dir": args.model_dir,
        "prompt_tokens": int(prompt_len),
        "new_tokens": args.new_tokens,
        "weights_resident_mib": weights_bytes / 2**20,
        "peak_allocated_mib_during_generate": peak_bytes / 2**20,
        "prefill_ms_incl_vision": prefill_ms,
        "decode_ms_per_token": decode_ms,
        "decode_kernel_launches_per_token": launches_per_token,
        "decode_cuda_ms_per_token": cuda_ms_per_token,
        "top_decode_kernels_us_per_token": [
            {"kernel": k[:120], "cuda_us_per_token": t, "launches_per_token": c} for k, t, c in top
        ],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    (out_dir / f"e2e_{args.variant}_{args.decode}_{stamp}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    main()
